"""
Run the full agent loop in the terminal and write a CSV.

Usage:
    python scripts/run_pipeline.py [limit] [--no-blurbs]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scout.config import load_settings
from scout.pipeline import run, to_csv


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    limit = int(args[0]) if args else None
    blurbs = 0 if "--no-blurbs" in sys.argv else 3

    settings = load_settings()
    result = run(settings, limit=limit, top_n_blurbs=blurbs,
                 on_progress=lambda m: print(m, flush=True))

    print()
    print("=" * 78)
    print("RANKED RESULTS")
    print("=" * 78)
    for i, s in enumerate(result.ranked, 1):
        print(f"\n{i:2}. [{s.fit_score:3}] {s.title}")
        print(f"    {s.organiser}  |  {s.mode}  |  deadline {s.deadline or '?'}")
        print(f"    team: {s.team_size or '?'}  |  prize: {s.prize or '-'}")
        print(f"    tags: {', '.join(s.tags) or '-'}")
        print(f"    why : {s.rationale}")
        if s.blurb:
            print(f"    blurb: {s.blurb}")

    out = Path("exports"); out.mkdir(exist_ok=True)
    csv_path = out / "opportunities.csv"
    # utf-8-sig so Excel renders the rupee sign in prize strings.
    csv_path.write_text(to_csv(result), encoding="utf-8-sig")

    print()
    print("=" * 78)
    print(f"  discovered {result.discovered} | scraped {result.scraped} | "
          f"scored {result.scored} | failed {result.failed}")
    print(f"  cached scrapes {result.cache_hits} | {result.duration_s:.1f}s")
    print(f"  CSV -> {csv_path}")
    if result.errors:
        print(f"  errors ({len(result.errors)}):")
        for e in result.errors[:6]:
            print(f"    - {e[:110]}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
