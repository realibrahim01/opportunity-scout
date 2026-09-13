"""
Offline tests for discovery logic. No API key or network needed.

Covers the URL classification that broke checkpoint 1 (plural vs singular
sections), plus the interleave and preference-ranking helpers.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scout.discover import (
    DiscoveredListing,
    _interleave,
    _rank_by_preference,
    parse_listing,
)

# (url, expected kind or None)  - real URLs captured during checkpoint 1.
URL_CASES: list[tuple[str, str | None]] = [
    # --- real individual listings ---
    ("https://unstop.com/hackathons/hack24-hackathon-bit-mesra-ranchi-742682",
     "hackathon"),
    ("https://unstop.com/internships/marketing-internship-ab-infotech-solutions-pvt-ltd-1749729",
     "internship"),
    ("https://unstop.com/competitions/mucraft-microcontroller-mania-hackathon-sphinx-mnit-jaipur-799969",
     "competition"),
    ("https://unstop.com/workshops-webinars/seize-the-ultimate-innovation-showcase-741482",
     "workshop"),
    # --- index / marketing / category pages: must NOT be listings ---
    ("https://unstop.com/hackathons", None),
    ("https://unstop.com/internship", None),
    ("https://unstop.com/internship/summer", None),
    ("https://unstop.com/internship/internship-in-pune", None),
    ("https://unstop.com/employers/employer-branding/hackathons", None),
    ("https://unstop.com/employers/employer-branding/data-science-hackathons", None),
    ("https://unstop.com/find-a-mentor?skills=coding:hackathons-and-coding", None),
    # --- edge cases ---
    ("https://unstop.com/hackathons/short-12", None),          # id too short
    ("https://unstop.com/hackathons/no-trailing-id", None),    # no numeric id
    ("https://example.com/hackathons/fake-hackathon-123456", None),  # wrong host
    ("https://www.unstop.com/hackathons/with-www-prefix-654321", "hackathon"),
    ("https://unstop.com/hackathons/trailing-slash-778899/", "hackathon"),
    ("https://unstop.com/hackathons/query-string-112233?ref=home", "hackathon"),
]


def test_urls() -> tuple[int, int]:
    print("=" * 70)
    print("URL CLASSIFICATION")
    print("=" * 70)
    p = f = 0
    for url, expected in URL_CASES:
        got = parse_listing(url, found_via="test")
        actual = got.kind if got else None
        if actual == expected:
            label = f"{actual}" if actual else "not-a-listing"
            print(f"  ok    {label:16} {url[:70]}")
            p += 1
        else:
            print(f"  FAIL  expected {expected!r}, got {actual!r}\n          {url}")
            f += 1
    return p, f


def test_id_extraction() -> tuple[int, int]:
    print()
    print("=" * 70)
    print("ID / SLUG EXTRACTION")
    print("=" * 70)
    p = f = 0
    l = parse_listing(
        "https://unstop.com/hackathons/hack24-hackathon-bit-mesra-ranchi-742682",
        found_via="root",
    )
    checks = [
        ("listing_id", l.listing_id, "742682"),
        ("kind", l.kind, "hackathon"),
        ("found_via", l.found_via, "root"),
        ("title_guess", l.title_guess, "Hack24 Hackathon Bit Mesra Ranchi"),
    ]
    for name, got, want in checks:
        if got == want:
            print(f"  ok    {name:12} = {got!r}")
            p += 1
        else:
            print(f"  FAIL  {name:12} got {got!r}, want {want!r}")
            f += 1
    return p, f


def test_dedupe_and_interleave() -> tuple[int, int]:
    print()
    print("=" * 70)
    print("INTERLEAVE (small budget must not bury one kind)")
    print("=" * 70)
    p = f = 0

    def mk(kind: str, n: int) -> list[DiscoveredListing]:
        return [
            DiscoveredListing(f"https://unstop.com/{kind}s/x-{i}", kind, str(i),
                              f"x-{i}", "test")
            for i in range(n)
        ]

    # 100 hackathons, 20 internships, budget 10 -> should be ~5/5, not 10/0.
    out = _interleave({"hackathon": mk("hackathon", 100),
                       "internship": mk("internship", 20)}, 10)
    counts = {k: sum(1 for l in out if l.kind == k) for k in ("hackathon", "internship")}
    if len(out) == 10 and counts["hackathon"] == 5 and counts["internship"] == 5:
        print(f"  ok    balanced under budget: {counts}")
        p += 1
    else:
        print(f"  FAIL  expected 5/5 of 10, got {counts} (total {len(out)})")
        f += 1

    # One kind empty -> fill entirely from the other, no crash.
    out2 = _interleave({"hackathon": mk("hackathon", 8), "internship": []}, 5)
    if len(out2) == 5 and all(l.kind == "hackathon" for l in out2):
        print("  ok    single-kind fallback")
        p += 1
    else:
        print(f"  FAIL  single-kind fallback returned {len(out2)}")
        f += 1

    # Budget larger than supply -> return everything available.
    out3 = _interleave({"hackathon": mk("hackathon", 3)}, 50)
    if len(out3) == 3:
        print("  ok    budget exceeds supply")
        p += 1
    else:
        print(f"  FAIL  expected 3, got {len(out3)}")
        f += 1

    # Zero budget.
    if _interleave({"hackathon": mk("hackathon", 5)}, 0) == []:
        print("  ok    zero budget returns empty")
        p += 1
    else:
        print("  FAIL  zero budget should return empty")
        f += 1
    return p, f


def test_preference() -> tuple[int, int]:
    print()
    print("=" * 70)
    print("CATEGORY PREFERENCE (profile-aware ordering)")
    print("=" * 70)
    p = f = 0
    cats = [
        "https://unstop.com/internship/international",
        "https://unstop.com/internship/government-internship",
        "https://unstop.com/internship/internship-in-pune",
        "https://unstop.com/internship/summer",
        "https://unstop.com/internship/internship-in-bangalore",
    ]
    ranked = _rank_by_preference(cats, ("pune", "remote", "summer"))
    first = ranked[0].rsplit("/", 1)[-1]
    if first == "internship-in-pune":
        print(f"  ok    Pune ranked first: {first}")
        p += 1
    else:
        print(f"  FAIL  expected internship-in-pune first, got {first}")
        f += 1

    if ranked[1].endswith("summer"):
        print("  ok    second preference honoured (summer)")
        p += 1
    else:
        print(f"  FAIL  expected summer second, got {ranked[1]}")
        f += 1

    if len(ranked) == len(cats):
        print("  ok    no categories dropped")
        p += 1
    else:
        print(f"  FAIL  dropped categories: {len(ranked)} vs {len(cats)}")
        f += 1
    return p, f


def main() -> int:
    total_p = total_f = 0
    for fn in (test_urls, test_id_extraction, test_dedupe_and_interleave,
               test_preference):
        p, f = fn()
        total_p += p
        total_f += f
    print()
    print("=" * 70)
    print(f"RESULT: {total_p} passed, {total_f} failed")
    print("=" * 70)
    return 1 if total_f else 0


if __name__ == "__main__":
    raise SystemExit(main())
