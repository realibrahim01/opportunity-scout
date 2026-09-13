"""
Checkpoint 1 - prove Anakin can read Unstop before we build anything on top of it.

Runs three probes and prints a verdict:
  A. scrape() plain          - cheap path, works if the page is server-rendered
  B. scrape(use_browser=True)- real browser render, for JS-heavy pages
  C. map(search=...)         - can the agent DISCOVER listing URLs itself?

Usage:  python scripts/verify_anakin.py [listing_url]
"""

from __future__ import annotations

import os
import sys
import time

from dotenv import load_dotenv

load_dotenv()

from anakin import Anakin
from anakin.errors import (
    AnakinError,
    AuthenticationError,
    InsufficientCreditsError,
    InvalidRequestError,
    JobFailedError,
    JobTimeoutError,
    NetworkError,
    RateLimitError,
    ServerError,
)

DEFAULT_LISTING = "https://unstop.com/hackathons"
MAP_ROOT = "https://unstop.com"

# Signals that we got a real listing page and not a JS shell / bot wall.
GOOD_SIGNALS = [
    "hackathon", "internship", "deadline", "register", "eligibility",
    "prize", "apply", "organis", "organiz", "team",
]
BAD_SIGNALS = [
    "enable javascript", "please enable js", "you need to enable",
    "just a moment", "checking your browser", "captcha",
    "access denied", "attention required",
]


def banner(t: str) -> None:
    print(f"\n{'=' * 68}\n{t}\n{'=' * 68}")


def assess(md: str | None) -> tuple[int, list[str], list[str]]:
    """Return (length, good signals hit, bad signals hit)."""
    if not md:
        return 0, [], []
    low = md.lower()
    return (
        len(md),
        [s for s in GOOD_SIGNALS if s in low],
        [s for s in BAD_SIGNALS if s in low],
    )


def show(md: str | None, n: int = 1200) -> None:
    if not md:
        print("  <no markdown returned>")
        return
    print("  ---------- first %d chars ----------" % n)
    for line in md[:n].splitlines():
        print("  | " + line)
    print("  ------------------------------------")


def probe_scrape(client: Anakin, url: str, *, use_browser: bool) -> str | None:
    label = "B. scrape(use_browser=True)" if use_browser else "A. scrape() plain"
    banner(f"{label}\n   {url}")
    t0 = time.time()
    try:
        doc = client.scrape(
            url,
            formats=["markdown", "links"],
            use_browser=use_browser,
            country="in",          # Unstop is India-facing; use an IN exit node
            force_fresh=True,      # don't let a cached empty doc fool the check
        )
    except JobTimeoutError as e:
        print(f"  TIMEOUT after {time.time() - t0:.1f}s -> {e}")
        return None
    except JobFailedError as e:
        print(f"  JOB FAILED -> {e}")
        return None
    except AnakinError as e:
        print(f"  {type(e).__name__} -> {e}")
        return None

    n, good, bad = assess(doc.markdown)
    print(f"  status={doc.status}  cached={doc.cached}  {time.time() - t0:.1f}s")
    print(f"  markdown chars = {n:,}")
    print(f"  links returned = {len(doc.links or [])}")
    print(f"  content signals found : {good or 'NONE'}")
    print(f"  blocker signals found : {bad or 'none'}")
    show(doc.markdown)
    return doc.markdown


def probe_map(client: Anakin) -> list[str]:
    banner(f"C. map(search='hackathon')\n   {MAP_ROOT}")
    t0 = time.time()
    try:
        res = client.map(MAP_ROOT, limit=60, depth=2, search="hackathon")
    except AnakinError as e:
        print(f"  {type(e).__name__} -> {e}")
        return []
    links = res.links or []
    print(f"  {len(links)} links in {time.time() - t0:.1f}s (total_links={res.total_links})")
    for u in links[:25]:
        print("   -", u)
    if len(links) > 25:
        print(f"   ... and {len(links) - 25} more")
    return links


def main() -> int:
    url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_LISTING

    if not os.getenv("ANAKIN_API_KEY"):
        print("ANAKIN_API_KEY is not set. Put it in .env  (see .env.example)")
        return 2

    try:
        client = Anakin()
    except AnakinError as e:
        print(f"Could not construct client: {e}")
        return 2

    with client:
        plain = probe_scrape(client, url, use_browser=False)
        n_plain, good_plain, bad_plain = assess(plain)

        browser = None
        if n_plain < 800 or bad_plain or len(good_plain) < 2:
            print("\n  -> plain scrape looks thin/blocked; retrying with a real browser.")
            browser = probe_scrape(client, url, use_browser=True)
        n_browser, good_browser, bad_browser = assess(browser)

        links = probe_map(client)

    # ---------------- verdict ----------------
    banner("VERDICT")
    best_n = max(n_plain, n_browser)
    best_good = good_browser if n_browser >= n_plain else good_plain
    best_bad = bad_browser if n_browser >= n_plain else bad_plain
    mode = "use_browser=True" if n_browser > n_plain else "plain scrape"

    readable = best_n >= 800 and len(best_good) >= 2 and not best_bad
    listing_links = [l for l in links if any(
        k in l.lower() for k in ("hackathon", "internship", "competition", "/o/")
    )]

    print(f"  READ  : {'OK' if readable else 'FAILED'}  "
          f"({best_n:,} chars via {mode})")
    print(f"  MAP   : {'OK' if listing_links else 'FAILED'}  "
          f"({len(listing_links)} listing-shaped URLs of {len(links)})")

    if readable and listing_links:
        print("\n  => Unstop is viable. Proceed with the planned architecture.")
        print(f"  => Use {mode} in the scrape layer.")
        return 0
    print("\n  => Unstop is NOT viable as-is. Recommend pivoting the source to Devpost.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
