"""
Checkpoint 1 - prove Anakin can read Unstop before we build anything on top.

Runs the real pipeline shape, not a toy:
  1. map()    - can the agent DISCOVER individual listing URLs itself?
  2. scrape() - plain first, escalating to use_browser=True if thin/blocked
  3. field audit - are title/dates/prize/eligibility/team-size actually present?

Full markdown is written to .cache/checkpoint1/ for inspection.

Usage:  python scripts/verify_anakin.py [listing_url]
"""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from anakin import Anakin
from anakin.errors import (
    AnakinError,
    AuthenticationError,
    InsufficientCreditsError,
)


class NotASiteVerdict(RuntimeError):
    """
    Raised when the probe fails for a reason that says nothing about the
    target site - bad key, no credits. Pivoting on one of these would be
    throwing away a working plan over a billing problem.
    """

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / ".cache" / "checkpoint1"
MAP_ROOT = "https://unstop.com"

# Individual listings live at /<section>/<slug>-<numeric-id>, e.g.
#   https://unstop.com/hackathons/hack24-hackathon-bit-mesra-ranchi-742682
# The trailing numeric id is what separates a real listing from an index
# page (/hackathons) or a marketing page (/employers/...//hackathons).
LISTING_RE = re.compile(
    r"unstop\.com/(?:hackathons|internships|competitions|jobs|workshops-webinars|o)"
    r"/[^/?#]*-\d{4,}(?:[/?#]|$)",
    re.I,
)

BLOCKERS = [
    "enable javascript", "please enable js", "you need to enable",
    "just a moment", "checking your browser", "captcha",
    "access denied", "attention required", "cf-browser-verification",
]

# The fields the extraction schema needs. Regexes are deliberately loose -
# we are testing for PRESENCE of the data, not parsing it yet.
FIELDS: dict[str, list[str]] = {
    "title":       [r"^#\s+\S", r"^##\s+\S"],
    "organiser":   [r"organis", r"organiz", r"hosted by", r"presented by"],
    "dates":       [r"\b\d{1,2}\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)",
                    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\s+\d{1,2}",
                    r"\b\d{4}-\d{2}-\d{2}\b", r"starts?\s+on", r"ends?\s+on"],
    "deadline":    [r"deadline", r"last date", r"registration ends",
                    r"apply by", r"closes on", r"days? left", r"register by"],
    "prize":       [r"prize", r"reward", r"worth", r"₹", r"\brs\.?\s*\d", r"\$\s*\d",
                    r"inr\s*\d"],
    "eligibility": [r"eligibil", r"who can apply", r"eligible", r"undergraduate",
                    r"b\.?tech", r"all years", r"students?\b"],
    "team_size":   [r"team size", r"team of", r"members?\b", r"individual",
                    r"solo", r"participation"],
    "mode":        [r"\bonline\b", r"\boffline\b", r"hybrid", r"virtual", r"in[- ]person"],
    "register_cta":[r"register", r"apply now", r"participate"],
}


def banner(t: str) -> None:
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


def audit(md: str) -> dict[str, bool]:
    low = md.lower()
    found = {}
    for field, pats in FIELDS.items():
        found[field] = any(
            re.search(p, low, re.M | re.I) for p in pats
        )
    return found


def show_audit(found: dict[str, bool]) -> int:
    hits = sum(found.values())
    for field, ok in found.items():
        print(f"    [{'x' if ok else ' '}] {field}")
    print(f"    -> {hits}/{len(found)} fields present")
    return hits


def dump(name: str, md: str | None) -> Path | None:
    if not md:
        return None
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.md"
    p.write_text(md, encoding="utf-8")
    return p


def show_markdown(md: str, chars: int) -> None:
    print(f"    ---------- first {chars} chars of markdown ----------")
    for line in md[:chars].splitlines():
        print("    | " + line)
    print("    " + "-" * 52)


def discover(client: Anakin) -> list[str]:
    banner("STEP 1  map() - can the agent find listing URLs on its own?")
    listings: list[str] = []
    seen: set[str] = set()

    for search in ("hackathon", "internship"):
        t0 = time.time()
        try:
            res = client.map(MAP_ROOT, limit=120, depth=2, search=search)
        except AuthenticationError as e:
            raise NotASiteVerdict(
                f"Anakin rejected the API key (401): {e}\n"
                "  This is an account problem, NOT an Unstop problem. "
                "Unstop remains untested."
            ) from e
        except InsufficientCreditsError as e:
            raise NotASiteVerdict(
                f"Anakin account is out of credits: {e}\n"
                "  This is a billing problem, NOT an Unstop problem."
            ) from e
        except AnakinError as e:
            print(f"  search={search!r}: {type(e).__name__} -> {e}")
            continue
        links = res.links or []
        matches = [u for u in links if LISTING_RE.search(u)]
        print(f"  search={search!r}: {len(links)} links, "
              f"{len(matches)} individual listings ({time.time() - t0:.1f}s)")
        for u in matches:
            if u not in seen:
                seen.add(u)
                listings.append(u)

    print(f"\n  {len(listings)} unique listing URLs discovered. Sample:")
    for u in listings[:12]:
        print("   -", u)
    return listings


def try_scrape(client: Anakin, url: str, *, use_browser: bool) -> tuple[str | None, float]:
    mode = "use_browser=True" if use_browser else "plain"
    print(f"\n  -> scrape [{mode}] {url}")
    t0 = time.time()
    try:
        doc = client.scrape(
            url,
            formats=["markdown"],
            use_browser=use_browser,
            country="in",
            force_fresh=True,
        )
    except AnakinError as e:
        el = time.time() - t0
        print(f"     {type(e).__name__} after {el:.1f}s -> {e}")
        return None, el
    el = time.time() - t0
    md = doc.markdown or ""
    low = md.lower()
    blocked = [b for b in BLOCKERS if b in low]
    print(f"     status={doc.status} cached={doc.cached} {el:.1f}s "
          f"chars={len(md):,}")
    if blocked:
        print(f"     BLOCKER SIGNALS: {blocked}")
    return md, el


def main() -> int:
    started = time.time()
    if not os.getenv("ANAKIN_API_KEY"):
        print("ANAKIN_API_KEY not set. Put it in .env")
        return 2

    override = sys.argv[1] if len(sys.argv) > 1 else None

    with Anakin() as client:
        # ---- step 1: discovery ----
        if override:
            listings = [override]
            print(f"Using supplied URL: {override}")
        else:
            try:
                listings = discover(client)
            except NotASiteVerdict as e:
                banner("BLOCKED - no verdict on Unstop")
                print(f"  {e}")
                print("\n  => DO NOT PIVOT. Fix the key, then re-run this probe.")
                return 3
            if not listings:
                banner("VERDICT: map() found no individual listings")
                print("  Discovery is the foundation of the agent loop.")
                print("  => PIVOT to Devpost.")
                return 1

        # ---- step 2: scrape an individual listing ----
        banner("STEP 2  scrape() an individual listing")
        target = listings[0]
        best_md, best_mode, best_hits = "", "none", -1

        md, _ = try_scrape(client, target, use_browser=False)
        if md:
            print("\n  Field audit [plain]:")
            hits = show_audit(audit(md))
            best_md, best_mode, best_hits = md, "plain", hits

        # Escalate if plain looks thin or missing the fields that matter.
        if best_hits < 6 or len(best_md) < 800:
            print("\n  Plain scrape insufficient - escalating to a real browser.")
            elapsed = time.time() - started
            if elapsed > 15 * 60:
                banner("TIME LIMIT: 15 minutes elapsed before browser scrape")
                print("  => PIVOT to Devpost per your hard rule.")
                return 1
            md_b, _ = try_scrape(client, target, use_browser=True)
            if md_b:
                print("\n  Field audit [use_browser=True]:")
                hits_b = show_audit(audit(md_b))
                if hits_b > best_hits:
                    best_md, best_mode, best_hits = md_b, "use_browser=True", hits_b

        # ---- step 3: show the evidence ----
        banner(f"STEP 3  the actual markdown  [{best_mode}]")
        if best_md:
            p = dump("listing_" + best_mode.replace("=", "").replace(" ", ""), best_md)
            print(f"  full markdown saved to: {p}")
            print(f"  total chars: {len(best_md):,}\n")
            show_markdown(best_md, 3000)
        else:
            print("  No markdown recovered from any mode.")

    # ---- verdict ----
    elapsed = time.time() - started
    banner("VERDICT")
    print(f"  elapsed        : {elapsed / 60:.1f} min")
    print(f"  listings found : {len(listings)}")
    print(f"  best mode      : {best_mode}")
    print(f"  fields present : {best_hits}/{len(FIELDS)}")

    ok = best_hits >= 6 and len(best_md) >= 800
    if ok:
        print("\n  => Unstop is VIABLE. Proceed with the planned architecture.")
        print(f"  => Set ANAKIN_USE_BROWSER={'true' if 'browser' in best_mode else 'false'}")
        return 0
    print("\n  => Unstop did NOT yield clean listing content.")
    print("  => PIVOT to Devpost per your hard rule.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
