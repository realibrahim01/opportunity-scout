"""
Run discovery against live Unstop and print what the agent found.

Usage:
    python scripts/run_discovery.py [limit]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scout.config import load_settings
from scout.discover import Discoverer


def main() -> int:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    settings = load_settings(require_llm=False)

    print("=" * 72)
    print(f"budget: {limit or settings.max_listings} listings  |  "
          f"pool: {settings.discovery_limit}  |  "
          f"cache: {'on' if settings.cache_enabled else 'OFF'}")
    print("=" * 72)

    t0 = time.time()
    with Discoverer(settings, on_progress=lambda m: print(m)) as d:
        report = d.discover(limit=limit)

    print()
    print("=" * 72)
    print("DISCOVERED")
    print("=" * 72)
    for i, l in enumerate(report.listings, 1):
        print(f"{i:3}. [{l.kind:11}] {l.title_guess[:58]}")
        print(f"     {l.url}")

    print()
    print("=" * 72)
    print(f"  total        : {len(report.listings)}")
    print(f"  by kind      : {report.by_kind}")
    print(f"  map calls    : {report.map_calls}  (cache hits: {report.cache_hits})")
    print(f"  categories   : {report.categories_followed}")
    print(f"  errors       : {report.errors or 'none'}")
    print(f"  wall time    : {time.time() - t0:.1f}s")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
