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
import datetime as dt
import hashlib
import io
import json
import logging
import re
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
    is_open: bool = True
    deadline_date: str = ""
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

EXTRACT_SCORE_SYSTEM_TMPL = """\
Today's date is {today}. Use it to judge whether a listing is still open - \
do NOT infer recency from the page's tone or from your training data.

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
  "rationale": string,
  "is_open": true | false
}

Rules:
- Use "" for any field the page does not state. Never invent facts.
- Dates: prefer YYYY-MM-DD. If only a text date is present, keep it verbatim.
- is_open: true if registration is still open as of {today}, false if the
  deadline has passed or the page says registration is closed/ended. If the
  page gives no date and no closed/ended wording, use true.
- deadline: the registration close date. If the page shows a relative hint
  such as "6 days left", convert it using {today}.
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


# ---------------------------------------------------------------- liveness ---

# Formats seen in real Unstop data: ISO dates, ISO timestamps with offsets,
# and human text like "30 Sep 26".
_DATE_FORMATS = (
    "%Y-%m-%d", "%d %b %y", "%d %b %Y", "%d %B %Y", "%d/%m/%Y", "%Y/%m/%d",
    "%b %d, %Y", "%B %d, %Y", "%b %d %Y", "%B %d %Y", "%d-%m-%Y", "%d.%m.%Y",
    "%d %b, %Y", "%d %B, %Y", "%m/%d/%Y", "%Y%m%d",
)


def parse_deadline(raw: str) -> dt.date | None:
    """Best-effort date out of whatever the model returned. None if unknown."""
    if not raw or not raw.strip():
        return None
    text = raw.strip()

    # ISO timestamp with or without offset: 2026-10-17T22:29:48+05:30
    try:
        return dt.datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        pass

    # Bare ISO date hiding inside a longer string.
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", text)
    if m:
        try:
            return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            pass

    for fmt in _DATE_FORMATS:
        try:
            return dt.datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


# Unstop occasionally serves its generic SPA shell instead of the listing.
# Extraction then faithfully reports the site's own <title> and nothing else,
# which reaches the table as a contentless row.
_SHELL_MARKERS = (
    "unstop - competitions",
    "competitions, quizzes, hackathons",
    "scholarships and internships for students",
)


def looks_usable(s: "ScoredListing") -> bool:
    """
    Reject rows that carry no real listing content.

    A page that returned the site shell has the site's title and empty
    everything else. Showing that in a ranked table makes the whole agent
    look broken, so it is treated as a scrape failure, not a result.
    """
    title = (s.title or "").strip().lower()
    if not title:
        return False
    if any(m in title for m in _SHELL_MARKERS):
        return False
    # No organiser AND no dates at all means extraction found nothing real.
    if not s.organiser.strip() and not s.deadline.strip() and not s.start_date.strip():
        return False
    return True


# Hard floor. Nothing closing before this ships, whatever the date strings
# look like. Deliberately blunt: "unparseable therefore keep" let a whole
# table of 2024 listings through in production, and a stale listing on screen
# is worse than a missing one.
HARD_CUTOFF = dt.date(2026, 9, 1)

# Any 4-digit year anywhere in a date-ish string. This is the backstop for
# formats parse_deadline does not recognise - we may not know WHICH day in
# 2024 something closed, but "2024" alone is enough to reject it.
_YEAR_RE = re.compile(r"\b(19|20)(\d{2})\b")

# Wording that means closed regardless of any date on the page.
_CLOSED_MARKERS = (
    "registration closed", "registrations closed", "registration is closed",
    "closed", "expired", "ended", "deadline passed", "no longer accepting",
)


def scan_years(*texts: str) -> list[int]:
    """Every 4-digit year mentioned across the given strings."""
    out: list[int] = []
    for t in texts:
        if t:
            out.extend(int(m.group(0)) for m in _YEAR_RE.finditer(t))
    return out


def is_live(
    s: "ScoredListing", today: dt.date, cutoff: dt.date | None = None
) -> tuple[bool, str]:
    """
    Decide whether a listing is still open. Returns (live, reason).

    Rejection is layered so that no single parsing failure can let a stale
    listing through:

      1. a parsed deadline before the cutoff
      2. ANY year mentioned in the date fields that is before the cutoff year
         - catches formats parse_deadline cannot read
      3. the model reporting is_open=false
      4. closed/expired wording in the deadline or rationale text

    The cutoff is max(today, HARD_CUTOFF): a listing must close in the future
    AND no earlier than the hard floor.
    """
    floor = max(today, cutoff or HARD_CUTOFF)

    d = parse_deadline(s.deadline)
    if d is not None:
        s.deadline_date = d.isoformat()
        if d < floor:
            return False, f"deadline {d.isoformat()} before {floor.isoformat()}"

    # Backstop: an unreadable date string that still names an old year.
    years = scan_years(s.deadline, s.end_date, s.start_date)
    if years and max(years) < floor.year:
        return False, f"only mentions year(s) {sorted(set(years))}"

    if not s.is_open:
        return False, "model reported registration closed"

    blob = f"{s.deadline} {s.rationale}".lower()
    for marker in _CLOSED_MARKERS:
        if marker in blob:
            return False, f"text says {marker!r}"

    # Nothing proves it is open either - but an unknown date with no other
    # red flag is kept, since a missing deadline is common on live pages.
    return True, "open"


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
    today: dt.date | None = None,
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
        # NB: plain str.replace, not .format() - the prompt embeds a literal
        # JSON schema whose braces would be parsed as format placeholders.
        system = EXTRACT_SCORE_SYSTEM_TMPL.replace(
            "{today}", (today or dt.date.today()).isoformat()
        )
        data = provider.complete_json(system, user)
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
    out.is_open = data.get("is_open") is not False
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
    require_live: bool = True,
    max_scrape_factor: float = 3.0,
    today: dt.date | None = None,
    on_progress: ProgressFn | None = None,
) -> RunResult:
    """
    Full agent loop. Never raises for per-listing failures.

    When `require_live` is set, listings whose deadline has already passed are
    dropped and replaced: the loop keeps pulling the next batch of candidates
    until it has `limit` live ones, the candidate pool is exhausted, or it has
    scraped `limit * max_scrape_factor` pages. The cap is what stops a fully
    archived pool from scraping forever.
    """
    say = on_progress or (lambda _m: None)
    today = today or dt.date.today()
    t0 = time.time()
    result = RunResult()

    target = limit if limit is not None else settings.max_listings
    scrape_cap = max(target, int(target * max_scrape_factor))

    profile = load_profile(settings.profile_path)
    profile_text = profile_summary(profile)
    provider = build_provider(settings)
    cache = ScrapeCache(settings.cache_dir, enabled=settings.cache_enabled)

    # 1. DISCOVER - take the whole pool, newest-first; the cap is applied
    # later, after we know which listings are actually live.
    say("Discovering listings on Unstop...")
    with Discoverer(settings, on_progress=say) as d:
        report = d.discover(limit=10_000)
        client = d.client
        candidates = report.listings
        result.discovered = len(candidates)
        result.errors.extend(report.errors)

        if not candidates:
            result.duration_s = time.time() - t0
            say("No listings discovered.")
            return result

        say(
            f"{len(candidates)} candidates; need {target} live "
            f"(scrape cap {scrape_cap})"
        )

        live: list[ScoredListing] = []
        expired: list[ScoredListing] = []
        cursor = 0
        scraped_total = 0

        while len(live) < target and cursor < len(candidates) and scraped_total < scrape_cap:
            need = target - len(live)
            batch = candidates[cursor : cursor + max(need, 4)]
            cursor += len(batch)
            batch = batch[: max(0, scrape_cap - scraped_total)]
            if not batch:
                break

            # --- 2. SCRAPE the batch ---
            say(f"Scraping batch of {len(batch)} (have {len(live)}/{target} live)...")
            pages: dict[str, str] = {}
            workers = max(1, min(settings.scrape_concurrency, len(batch)))
            with cf.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {
                    pool.submit(scrape_listing, client, settings, cache, l.url): l
                    for l in batch
                }
                for fut in cf.as_completed(futs):
                    l = futs[fut]
                    try:
                        md, cached = fut.result()
                    except AnakinError as e:
                        result.errors.append(f"scrape {l.url}: {type(e).__name__}: {e}")
                        continue
                    if not md:
                        result.errors.append(f"scrape {l.url}: empty")
                        continue
                    pages[l.url] = md
                    result.cache_hits += int(cached)
            scraped_total += len(pages)
            result.scraped += len(pages)

            # --- 3. REASON: extract + score, one call per listing ---
            say(f"  scoring {len(pages)}...")
            workers = max(1, min(settings.scrape_concurrency, len(pages) or 1))
            with cf.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {
                    pool.submit(
                        extract_and_score, provider, l, pages[l.url],
                        profile_text, today,
                    ): l
                    for l in batch
                    if l.url in pages
                }
                for fut in cf.as_completed(futs):
                    l = futs[fut]
                    try:
                        sc = fut.result()
                    except Exception as e:  # noqa: BLE001
                        sc = ScoredListing(url=l.url, kind=l.kind,
                                           error=f"{type(e).__name__}: {e}")
                    if not sc.ok:
                        result.errors.append(f"score {l.url}: {sc.error}")
                        continue
                    if not looks_usable(sc):
                        result.errors.append(
                            f"unusable (page shell / no content): {l.url}"
                        )
                        say(f"    skip (no content) {l.title_guess[:38]}")
                        continue
                    if require_live:
                        live_ok, why = is_live(sc, today)
                        if not live_ok:
                            expired.append(sc)
                            result.errors.append(f"expired {sc.url}: {why}")
                            say(f"    skip ({why}) {sc.title[:34]}")
                            continue
                    live.append(sc)
                    say(f"    [{len(live)}/{target}] {sc.fit_score:3}  {sc.title[:40]}")

        result.listings = live[:target]
        result.scored = len(result.listings)
        result.failed = len(expired)

        if expired:
            say(f"Filtered out {len(expired)} expired listings.")
        if len(result.listings) < target:
            say(
                f"WARNING: only {len(result.listings)} live listings found "
                f"(wanted {target}); scraped {scraped_total} of "
                f"{len(candidates)} candidates."
            )

    # 4. ACT: blurbs for the top matches only
    top = result.ranked[:top_n_blurbs]
    if top:
        say(f"Writing application blurbs for the top {len(top)}...")
        for sc in top:
            sc.blurb = generate_blurb(provider, sc, profile_text)
            say(f"  blurb: {sc.title[:50]}")

    result.duration_s = time.time() - t0
    say(
        f"Done in {result.duration_s:.1f}s - {result.scored} live, "
        f"{result.failed} expired, {result.cache_hits} cached scrapes"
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
