"""
The agent loop: discover -> scrape -> reason -> act.

Extraction and scoring are deliberately ONE LLM call per listing, not two.
The model already has to read the page to pull fields out; asking it to also
judge fit in the same pass halves both latency and the number of places a
malformed response can break the run.

Blurbs are generated only for the top matches - they are the expensive,
least-reusable output.
"""

from __future__ import annotations

import concurrent.futures as cf
import csv
import hashlib
import io
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml
from anakin import Anakin
from anakin.errors import AnakinError

from scout.config import Settings
from scout.discover import DiscoveredListing, Discoverer
from scout.llm import LLMError, LLMJSONError, LLMProvider, build_provider

log = logging.getLogger(__name__)

ProgressFn = Callable[[str], None]


# ----------------------------------------------------------------- profile ---


def load_profile(path: Path) -> dict[str, Any]:
    """Load the candidate profile. Returns {} rather than raising."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, yaml.YAMLError) as e:
        log.warning("could not read profile %s: %s", path, e)
        return {}


def profile_summary(profile: dict[str, Any]) -> str:
    """Compact profile text for the prompt. Kept short - it is sent per listing."""
    if not profile:
        return "No profile supplied; score on general student suitability."
    edu = profile.get("education", {}) or {}
    skills = profile.get("skills", {}) or {}
    loc = profile.get("location_preference", {}) or {}
    cons = profile.get("constraints", {}) or {}
    parts = [
        f"Name: {profile.get('name', 'candidate')}",
        f"Status: {profile.get('headline', '')}",
        f"Education: year {edu.get('year', '?')} {edu.get('degree', '')} "
        f"{edu.get('branch', '')}, {edu.get('institution', '')}, {edu.get('city', '')}",
        f"Strong skills: {', '.join(skills.get('strong', []) or [])}",
        f"Working knowledge: {', '.join(skills.get('working', []) or [])}",
        f"Interests: {', '.join(profile.get('interests', []) or [])}",
        f"Seeking: {', '.join(profile.get('seeking', []) or [])}",
        f"Preferred modes: {', '.join(loc.get('modes', []) or [])}; "
        f"cities: {', '.join(loc.get('cities', []) or [])}; "
        f"relocation ok: {loc.get('relocation_ok', False)}",
        f"Eligibility notes: {(cons.get('eligibility_notes') or '').strip()}",
    ]
    return "\n".join(p for p in parts if p.strip())


# ------------------------------------------------------------------ result ---


@dataclass
class ScoredListing:
    """A listing after extraction + scoring. Every field degrades gracefully."""

    url: str
    kind: str = "hackathon"
    title: str = ""
    organiser: str = ""
    mode: str = ""
    start_date: str = ""
    end_date: str = ""
    deadline: str = ""
    team_size: str = ""
    eligibility: str = ""
    prize: str = ""
    tags: list[str] = field(default_factory=list)
    fit_score: int = 0
    rationale: str = ""
    blurb: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error


@dataclass
class RunResult:
    listings: list[ScoredListing] = field(default_factory=list)
    discovered: int = 0
    scraped: int = 0
    scored: int = 0
    failed: int = 0
    cache_hits: int = 0
    duration_s: float = 0.0
    errors: list[str] = field(default_factory=list)

    @property
    def ranked(self) -> list[ScoredListing]:
        return sorted(
            [l for l in self.listings if l.ok],
            key=lambda l: l.fit_score,
            reverse=True,
        )


# ------------------------------------------------------------ scrape cache ---


class ScrapeCache:
    """Disk cache for scraped markdown - the expensive part of a cold run."""

    def __init__(self, directory: Path, *, enabled: bool = True) -> None:
        self.dir = directory / "scrape"
        self.enabled = enabled
        if enabled:
            self.dir.mkdir(parents=True, exist_ok=True)

    def _p(self, url: str) -> Path:
        return self.dir / f"{hashlib.sha256(url.encode()).hexdigest()[:32]}.md"

    def get(self, url: str) -> str | None:
        if not self.enabled:
            return None
        p = self._p(url)
        if not p.exists():
            return None
        try:
            return p.read_text(encoding="utf-8")
        except OSError:
            return None

    def put(self, url: str, markdown: str) -> None:
        if not self.enabled or not markdown:
            return
        try:
            self._p(url).write_text(markdown, encoding="utf-8")
        except OSError as e:
            log.warning("scrape cache write failed: %s", e)


# ------------------------------------------------------------------ prompts ---

EXTRACT_SCORE_SYSTEM = """\
You read a scraped hackathon/competition listing and return structured data \
AND a fit judgement for one specific candidate, in a single JSON object.

Return EXACTLY this shape, no extra keys:
{
  "title": string,
  "organiser": string,
  "mode": "online" | "offline" | "hybrid" | "unknown",
  "start_date": string,
  "end_date": string,
  "deadline": string,
  "team_size": string,
  "eligibility": string,
  "prize": string,
  "tags": [string],
  "fit_score": integer 0-100,
  "rationale": string
}

Rules:
- Use "" for any field the page does not state. Never invent facts.
- Dates: prefer YYYY-MM-DD. If only a text date is present, keep it verbatim.
- prize: keep the currency symbol and magnitude as written.
- tags: 2-5 lowercase topic tags (e.g. "ai", "web3", "fintech", "robotics").
- fit_score reflects THIS candidate: skill overlap, interest overlap,
  eligibility, and logistics (mode/location/deadline runway). An ineligible
  or already-closed listing scores below 25 no matter how attractive.
- rationale: ONE sentence, max 25 words, naming the concrete reason for the
  score. No hedging, no restating the title.
- Refer to the candidate as "the candidate" or "they" - never guess gender.
- Output raw JSON only."""

BLURB_SYSTEM = """\
You write a short application blurb a student can paste into a hackathon \
registration form.

Rules:
- 2-3 sentences, first person, max 60 words.
- Name the specific event and one concrete reason the candidate fits it.
- Mention at most two real skills from the candidate profile.
- No flattery, no "I am excited to", no exclamation marks.
- Output the blurb text only - no quotes, no preamble, no JSON."""


# ------------------------------------------------------------------- steps ---


def scrape_listing(
    client: Anakin, settings: Settings, cache: ScrapeCache, url: str
) -> tuple[str, bool]:
    """Return (markdown, from_cache). Empty markdown means failure."""
    hit = cache.get(url)
    if hit is not None:
        return hit, True
    doc = client.scrape(
        url,
        formats=["markdown"],
        use_browser=settings.scrape_use_browser,
        country=settings.scrape_country,
    )
    md = doc.markdown or ""
    cache.put(url, md)
    return md, False


def extract_and_score(
    provider: LLMProvider,
    listing: DiscoveredListing,
    markdown: str,
    profile_text: str,
) -> ScoredListing:
    """One LLM call: structured fields + fit score + rationale."""
    out = ScoredListing(url=listing.url, kind=listing.kind)

    if not markdown.strip():
        out.error = "empty markdown from scrape"
        return out

    # Trim: listing pages run ~3-4k chars, but cap defensively so one bloated
    # page cannot blow the context or the token budget.
    body = markdown[:12000]
    user = (
        f"CANDIDATE PROFILE\n{profile_text}\n\n"
        f"LISTING PAGE (scraped markdown)\n{body}"
    )

    try:
        data = provider.complete_json(EXTRACT_SCORE_SYSTEM, user)
    except LLMJSONError as e:
        out.error = f"unparseable model output: {e}"
        return out
    except LLMError as e:
        out.error = f"llm error: {e}"
        return out

    if not isinstance(data, dict):
        out.error = f"expected a JSON object, got {type(data).__name__}"
        return out

    out.title = _s(data.get("title")) or listing.title_guess
    out.organiser = _s(data.get("organiser"))
    out.mode = _s(data.get("mode")) or "unknown"
    out.start_date = _s(data.get("start_date"))
    out.end_date = _s(data.get("end_date"))
    out.deadline = _s(data.get("deadline"))
    out.team_size = _s(data.get("team_size"))
    out.eligibility = _s(data.get("eligibility"))
    out.prize = _s(data.get("prize"))
    out.rationale = _s(data.get("rationale"))

    tags = data.get("tags")
    out.tags = [_s(t) for t in tags][:5] if isinstance(tags, list) else []
    out.fit_score = _clamp_score(data.get("fit_score"))
    return out


def generate_blurb(
    provider: LLMProvider, scored: ScoredListing, profile_text: str
) -> str:
    user = (
        f"CANDIDATE PROFILE\n{profile_text}\n\n"
        f"EVENT\nTitle: {scored.title}\nOrganiser: {scored.organiser}\n"
        f"Mode: {scored.mode}\nTags: {', '.join(scored.tags)}\n"
        f"Why it fits: {scored.rationale}"
    )
    try:
        return provider.complete(BLURB_SYSTEM, user, max_tokens=4000).strip()
    except LLMError as e:
        log.warning("blurb failed for %s: %s", scored.url, e)
        return ""


# -------------------------------------------------------------------- run ---


def run(
    settings: Settings,
    *,
    limit: int | None = None,
    top_n_blurbs: int = 3,
    on_progress: ProgressFn | None = None,
) -> RunResult:
    """Full agent loop. Never raises for per-listing failures."""
    say = on_progress or (lambda _m: None)
    t0 = time.time()
    result = RunResult()

    profile = load_profile(settings.profile_path)
    profile_text = profile_summary(profile)
    provider = build_provider(settings)
    cache = ScrapeCache(settings.cache_dir, enabled=settings.cache_enabled)

    # 1. DISCOVER -----------------------------------------------------------
    say("Discovering listings on Unstop...")
    with Discoverer(settings, on_progress=say) as d:
        report = d.discover(limit=limit)
        client = d.client
        listings = report.listings
        result.discovered = len(listings)
        result.errors.extend(report.errors)

        if not listings:
            result.duration_s = time.time() - t0
            say("No listings discovered.")
            return result

        # 2. SCRAPE ---------------------------------------------------------
        say(f"Scraping {len(listings)} listings...")
        pages: dict[str, str] = {}
        workers = max(1, min(settings.scrape_concurrency, len(listings)))
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(scrape_listing, client, settings, cache, l.url): l
                for l in listings
            }
            done = 0
            for fut in cf.as_completed(futs):
                l = futs[fut]
                done += 1
                try:
                    md, cached = fut.result()
                except AnakinError as e:
                    result.errors.append(f"scrape {l.url}: {type(e).__name__}: {e}")
                    say(f"  [{done}/{len(listings)}] FAILED {l.title_guess[:40]}")
                    continue
                if not md:
                    result.errors.append(f"scrape {l.url}: empty")
                    continue
                pages[l.url] = md
                result.cache_hits += int(cached)
                say(
                    f"  [{done}/{len(listings)}] "
                    f"{'cached' if cached else 'fetched'} "
                    f"{len(md):,}ch  {l.title_guess[:38]}"
                )
        result.scraped = len(pages)

    # 3. REASON: extract + score in one call per listing ---------------------
    say(f"Extracting and scoring {len(pages)} listings (1 LLM call each)...")
    scored: list[ScoredListing] = []
    workers = max(1, min(settings.scrape_concurrency, len(pages) or 1))
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(extract_and_score, provider, l, pages[l.url], profile_text): l
            for l in listings
            if l.url in pages
        }
        done = 0
        for fut in cf.as_completed(futs):
            l = futs[fut]
            done += 1
            try:
                s = fut.result()
            except Exception as e:  # noqa: BLE001 - one listing must not kill the run
                s = ScoredListing(url=l.url, kind=l.kind, error=f"{type(e).__name__}: {e}")
            scored.append(s)
            if s.ok:
                say(f"  [{done}/{len(futs)}] {s.fit_score:3}  {s.title[:46]}")
            else:
                result.errors.append(f"score {l.url}: {s.error}")
                say(f"  [{done}/{len(futs)}] ERR  {l.title_guess[:44]}")

    result.listings = scored
    result.scored = sum(1 for s in scored if s.ok)
    result.failed = sum(1 for s in scored if not s.ok)

    # 4. ACT: blurbs for the top matches only -------------------------------
    top = result.ranked[:top_n_blurbs]
    if top:
        say(f"Writing application blurbs for the top {len(top)}...")
        for s in top:
            s.blurb = generate_blurb(provider, s, profile_text)
            say(f"  blurb: {s.title[:50]}")

    result.duration_s = time.time() - t0
    say(
        f"Done in {result.duration_s:.1f}s - "
        f"{result.scored} scored, {result.failed} failed, "
        f"{result.cache_hits} cached scrapes"
    )
    return result


# ------------------------------------------------------------------- export ---

CSV_COLUMNS = [
    "rank", "fit_score", "title", "organiser", "kind", "mode",
    "start_date", "end_date", "deadline", "team_size", "eligibility",
    "prize", "tags", "rationale", "blurb", "url",
]


def to_csv(result: RunResult) -> str:
    """
    Ranked results as CSV text.

    Callers writing this to a file must use utf-8-sig: prize strings contain
    the rupee sign, which Excel misreads without a BOM (and which crashes a
    cp1252 console outright).
    """
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, extrasaction="ignore")
    w.writeheader()
    for i, s in enumerate(result.ranked, 1):
        row = asdict(s)
        row["rank"] = i
        row["tags"] = ", ".join(s.tags)
        w.writerow({k: row.get(k, "") for k in CSV_COLUMNS})
    return buf.getvalue()


# ------------------------------------------------------------------ helpers ---


def _s(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v.strip()
    if isinstance(v, (int, float, bool)):
        return str(v)
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def _clamp_score(v: Any) -> int:
    """Models sometimes return "85", 85.0, or nonsense. Land on 0-100."""
    try:
        n = int(round(float(v)))
    except (TypeError, ValueError):
        return 0
    return max(0, min(100, n))
