"""
Discovery - stage 1 of the agent loop.

The agent finds its own listing URLs with Anakin's map() rather than working
from a hardcoded list. That is what makes this agentic rather than a linear
scraper: nothing here knows which hackathons exist when the run starts.

Unstop needs a two-stage traversal, established in checkpoint 1:

  hackathons   root --map(search="hackathon")--> individual listings
                    (one hop; listings surface directly)

  internships  root --map(search="internship")--> category pages
                    --map(category)--> individual listings
                    (two hops; the root only ever yields categories)

Mapping the root for "internship" returns zero listings, which looks like
"internships are unavailable" but is really "you stopped one hop early".

Map results are cached to disk, so repeated runs cost no Anakin credits.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

from anakin import Anakin
from anakin.errors import (
    AnakinError,
    AuthenticationError,
    InsufficientCreditsError,
)

from scout.config import Settings

log = logging.getLogger(__name__)

# --------------------------------------------------------------- patterns ---

# An individual listing: /<section>/<slug>-<numeric id>. The trailing id is
# what separates a listing from an index page (/hackathons) or a marketing
# page (/employers/employer-branding/hackathons).
LISTING_RE = re.compile(
    r"^https?://(?:www\.)?unstop\.com/"
    r"(hackathons|internships|competitions|jobs|workshops-webinars|o)/"
    r"([^/?#]*?-(\d{4,}))(?:[/?#]|$)",
    re.I,
)

# Internship CATEGORY pages are singular: /internship/<category>. These are
# the second-hop seeds, not listings themselves.
CATEGORY_RE = re.compile(
    r"^https?://(?:www\.)?unstop\.com/internship/([a-z0-9-]+)/?$", re.I
)

SECTION_TO_KIND = {
    "hackathons": "hackathon",
    "internships": "internship",
    "competitions": "competition",
    "jobs": "job",
    "workshops-webinars": "workshop",
    "o": "opportunity",
}

UNSTOP_ROOT = "https://unstop.com"

# Mapping the SITE ROOT surfaces mostly archived listings (max id ~1.2M, zero
# above 1.5M). Mapping the SECTION INDEX surfaces current ones (max id ~1.76M,
# 15 above 1.5M). The ?oppstatus=open filter the site UI applies is a
# client-side SPA param - map() returns byte-identical results with and
# without it - so the index URL, not the query string, is what matters.
SECTION_INDEX = {
    "hackathon": "https://unstop.com/hackathons",
    "internship": "https://unstop.com/internships",
    "competition": "https://unstop.com/competitions",
}


@dataclass(frozen=True)
class DiscoveredListing:
    """One listing URL the agent found on its own."""

    url: str
    kind: str
    listing_id: str
    slug: str
    found_via: str  # the page this was discovered from - keeps the trail auditable

    @property
    def title_guess(self) -> str:
        """Rough human label from the slug, for progress output before scraping."""
        words = self.slug.rsplit(f"-{self.listing_id}", 1)[0].replace("-", " ")
        return words.strip().title() or self.url


@dataclass
class DiscoveryReport:
    """What a discovery run actually did - surfaced in the UI and the README."""

    listings: list[DiscoveredListing] = field(default_factory=list)
    map_calls: int = 0
    cache_hits: int = 0
    categories_followed: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    duration_s: float = 0.0

    @property
    def by_kind(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for l in self.listings:
            out[l.kind] = out.get(l.kind, 0) + 1
        return out


def parse_listing(url: str, *, found_via: str) -> DiscoveredListing | None:
    """Return a DiscoveredListing if `url` is an individual listing, else None."""
    m = LISTING_RE.match(url.strip())
    if not m:
        return None
    section, slug, listing_id = m.group(1).lower(), m.group(2), m.group(3)
    return DiscoveredListing(
        url=url.split("?")[0].rstrip("/"),
        kind=SECTION_TO_KIND.get(section, section),
        listing_id=listing_id,
        slug=slug,
        found_via=found_via,
    )


# ------------------------------------------------------------------ cache ---


class MapCache:
    """Disk cache for map() results so dev runs don't burn Anakin credits."""

    def __init__(self, directory: Path, *, enabled: bool = True) -> None:
        self.dir = directory / "map"
        self.enabled = enabled
        if enabled:
            self.dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _key(url: str, **params: object) -> str:
        blob = json.dumps({"url": url, **params}, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:32]

    def get(self, url: str, **params: object) -> list[str] | None:
        if not self.enabled:
            return None
        p = self.dir / f"{self._key(url, **params)}.json"
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))["links"]
        except (OSError, ValueError, KeyError):
            return None

    def put(self, url: str, links: list[str], **params: object) -> None:
        if not self.enabled:
            return
        try:
            (self.dir / f"{self._key(url, **params)}.json").write_text(
                json.dumps({"url": url, "links": links, "cached_at": time.time()}),
                encoding="utf-8",
            )
        except OSError as e:
            log.warning("map cache write failed: %s", e)


# -------------------------------------------------------------- discoverer ---

ProgressFn = Callable[[str], None]


class Discoverer:
    """
    Finds listing URLs on Unstop.

    Owns no scraping logic - it answers only "what is out there?". The
    extraction layer decides what those pages say.
    """

    def __init__(
        self,
        settings: Settings,
        client: Anakin | None = None,
        *,
        on_progress: ProgressFn | None = None,
    ) -> None:
        self.settings = settings
        self._client = client
        self._owns_client = client is None
        self.cache = MapCache(settings.cache_dir, enabled=settings.cache_enabled)
        self.on_progress = on_progress or (lambda _msg: None)
        self.report = DiscoveryReport()

    # -- lifecycle ---------------------------------------------------------

    def __enter__(self) -> Discoverer:
        return self

    def __exit__(self, *_: object) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()

    @property
    def client(self) -> Anakin:
        if self._client is None:
            self._client = Anakin(api_key=self.settings.anakin_api_key)
        return self._client

    # -- map with cache ----------------------------------------------------

    def _map(self, url: str, *, search: str | None = None, limit: int | None = None,
             depth: int = 2) -> list[str]:
        limit = limit if limit is not None else self.settings.discovery_limit
        params = {"search": search, "limit": limit, "depth": depth}

        cached = self.cache.get(url, **params)
        if cached is not None:
            self.report.cache_hits += 1
            log.debug("map cache hit %s (%s)", url, search)
            return cached

        t0 = time.time()
        try:
            res = self.client.map(url, limit=limit, depth=depth, search=search)
        except (AuthenticationError, InsufficientCreditsError):
            # Account-level faults: never retry, never swallow. The caller
            # must not mistake these for "this site has nothing".
            raise
        except AnakinError as e:
            msg = f"map({url}, search={search!r}) failed: {type(e).__name__}: {e}"
            log.warning(msg)
            self.report.errors.append(msg)
            return []

        links = list(res.links or [])
        self.report.map_calls += 1
        self.cache.put(url, links, **params)
        log.debug("map %s (%s) -> %d links in %.1fs",
                  url, search, len(links), time.time() - t0)
        return links

    # -- stage 1: sections whose listings surface from the root ------------

    def _discover_direct(self, search: str) -> list[DiscoveredListing]:
        """
        Map the section index first, then the site root as a fallback pool.

        Order matters: the index carries current listings, the root carries
        the archive. Results are returned newest-first by listing id.
        """
        found: list[DiscoveredListing] = []
        seen: set[str] = set()

        sources = []
        idx = SECTION_INDEX.get(search)
        if idx:
            sources.append((idx, None))
        sources.append((UNSTOP_ROOT, search))

        for url, term in sources:
            self.on_progress(f"Mapping {url.split('//')[-1]}...")
            links = self._map(url, search=term)
            hits = 0
            for u in links:
                l = parse_listing(u, found_via=url)
                if l and l.listing_id not in seen:
                    seen.add(l.listing_id)
                    found.append(l)
                    hits += 1
            self.on_progress(f"  {len(links)} links -> {hits} new listings")

        # Listing ids increase over time on Unstop, so descending id is a
        # cheap recency proxy. Scraping newest-first means most pages we pay
        # for are live, before any deadline filtering happens.
        found.sort(key=lambda l: int(l.listing_id), reverse=True)
        self.on_progress(
            f"  {len(found)} unique listings, newest id {found[0].listing_id if found else 'n/a'}"
        )
        return found

    # -- stage 2: sections that hide listings behind category pages --------

    def _discover_via_categories(
        self, search: str, *, prefer: Sequence[str], max_categories: int
    ) -> list[DiscoveredListing]:
        self.on_progress(f"Mapping unstop.com for {search!r} (category hop)...")
        links = self._map(UNSTOP_ROOT, search=search)

        categories = [u.rstrip("/") for u in links if CATEGORY_RE.match(u.rstrip("/"))]
        categories = _dedupe(categories)
        if not categories:
            self.on_progress(f"  no category pages found for {search!r}")
            return []

        ranked = _rank_by_preference(categories, prefer)[:max_categories]
        self.on_progress(
            f"  {len(categories)} categories, following {len(ranked)}: "
            + ", ".join(c.rsplit('/', 1)[-1] for c in ranked)
        )

        found: list[DiscoveredListing] = []
        workers = max(1, min(self.settings.scrape_concurrency, len(ranked)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(self._map, cat, limit=self.settings.discovery_limit): cat
                for cat in ranked
            }
            for fut in as_completed(futures):
                cat = futures[fut]
                try:
                    cat_links = fut.result()
                except (AuthenticationError, InsufficientCreditsError):
                    raise
                except Exception as e:  # noqa: BLE001
                    self.report.errors.append(f"category {cat}: {e}")
                    continue
                hits = [
                    l for l in (parse_listing(u, found_via=cat) for u in cat_links) if l
                ]
                found.extend(hits)
                self.on_progress(
                    f"  {cat.rsplit('/', 1)[-1]}: {len(hits)} listings"
                )

        self.report.categories_followed = [c.rsplit("/", 1)[-1] for c in ranked]
        return found

    # -- public ------------------------------------------------------------

    def discover(
        self,
        *,
        kinds: Iterable[str] = ("hackathon",),  # internships CUT for time
        limit: int | None = None,
        prefer_categories: Sequence[str] = ("pune", "remote", "work-from-home",
                                            "summer", "software", "it"),
        max_categories: int = 3,
    ) -> DiscoveryReport:
        """
        Run discovery and return a report.

        `limit` caps how many listings are returned (defaults to
        settings.max_listings) so a demo run stays fast. Discovery itself
        stays wide - the cap is applied after collection, interleaved across
        kinds so one section cannot crowd out the other.
        """
        t0 = time.time()
        kinds = list(kinds)
        buckets: dict[str, list[DiscoveredListing]] = {}

        if "hackathon" in kinds:
            buckets["hackathon"] = self._discover_direct("hackathon")

        if "internship" in kinds:
            buckets["internship"] = self._discover_via_categories(
                "internship", prefer=prefer_categories, max_categories=max_categories
            )

        for extra in (k for k in kinds if k not in ("hackathon", "internship")):
            buckets[extra] = self._discover_direct(extra)

        # Dedupe globally by listing id - the same opportunity can appear in
        # more than one section.
        seen: set[str] = set()
        for kind, items in buckets.items():
            unique = []
            for l in items:
                if l.listing_id in seen:
                    continue
                seen.add(l.listing_id)
                unique.append(l)
            buckets[kind] = unique

        cap = limit if limit is not None else self.settings.max_listings
        self.report.listings = _interleave(buckets, cap)
        self.report.duration_s = time.time() - t0

        self.on_progress(
            f"Discovered {len(self.report.listings)} listings "
            f"({self.report.by_kind}) in {self.report.duration_s:.1f}s "
            f"[{self.report.map_calls} map calls, "
            f"{self.report.cache_hits} cached]"
        )
        return self.report


# ----------------------------------------------------------------- helpers ---


def _dedupe(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for i in items:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def _rank_by_preference(urls: Sequence[str], prefer: Sequence[str]) -> list[str]:
    """
    Order category pages so profile-relevant ones are followed first.

    A Pune-based student gets /internship/internship-in-pune before
    /internship/international. Unmatched categories keep their original order
    behind the matched ones.
    """
    def score(u: str) -> tuple[int, int]:
        low = u.lower()
        for rank, term in enumerate(prefer):
            if term in low:
                return (0, rank)
        return (1, 0)

    return [u for u in sorted(urls, key=score)]


def _interleave(
    buckets: dict[str, list[DiscoveredListing]], cap: int
) -> list[DiscoveredListing]:
    """
    Round-robin across kinds up to `cap`.

    Taking the first N of a concatenated list would let 115 hackathons bury
    every internship. Interleaving keeps both kinds represented under a
    small demo budget.
    """
    if cap <= 0:
        return []
    out: list[DiscoveredListing] = []
    queues = {k: list(v) for k, v in buckets.items() if v}
    while queues and len(out) < cap:
        for kind in list(queues):
            if not queues[kind]:
                del queues[kind]
                continue
            out.append(queues[kind].pop(0))
            if len(out) >= cap:
                break
    return out
