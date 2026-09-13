"""
Offline test for the defensive JSON parser. No API key or network needed.

Feeds `salvage_json` the ways a chatty/reasoning model actually mangles JSON
and asserts we still recover the payload.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scout.llm import LLMJSONError, salvage_json

EXPECT = {"title": "AI Hackathon", "prize": 50000}

CASES: list[tuple[str, str, object]] = [
    ("clean json", '{"title": "AI Hackathon", "prize": 50000}', EXPECT),
    (
        "fenced with language tag",
        '```json\n{"title": "AI Hackathon", "prize": 50000}\n```',
        EXPECT,
    ),
    ("fenced bare", '```\n{"title": "AI Hackathon", "prize": 50000}\n```', EXPECT),
    (
        "leading prose",
        'Here is the extracted data:\n\n{"title": "AI Hackathon", "prize": 50000}',
        EXPECT,
    ),
    (
        "trailing commentary",
        '{"title": "AI Hackathon", "prize": 50000}\n\nLet me know if you need more.',
        EXPECT,
    ),
    (
        "reasoning trace",
        '<think>The page mentions a prize of 50000 rupees, so I will use that.</think>\n'
        '{"title": "AI Hackathon", "prize": 50000}',
        EXPECT,
    ),
    (
        "reasoning trace + fence + prose",
        '<thinking>Parsing now.</thinking>\nSure! Here you go:\n'
        '```json\n{"title": "AI Hackathon", "prize": 50000}\n```\nHope that helps.',
        EXPECT,
    ),
    (
        "trailing comma",
        '{"title": "AI Hackathon", "prize": 50000,}',
        EXPECT,
    ),
    (
        "braces inside string values",
        '{"title": "AI {Hackathon}", "prize": 50000}',
        {"title": "AI {Hackathon}", "prize": 50000},
    ),
    (
        "escaped quotes inside strings",
        '{"title": "The \\"Big\\" Hackathon", "prize": 50000}',
        {"title": 'The "Big" Hackathon', "prize": 50000},
    ),
    (
        "array payload",
        '```json\n[{"title": "A"}, {"title": "B"}]\n```',
        [{"title": "A"}, {"title": "B"}],
    ),
    (
        "nested objects with prose",
        'Result:\n{"listing": {"title": "AI Hackathon", "meta": {"prize": 50000}}}',
        {"listing": {"title": "AI Hackathon", "meta": {"prize": 50000}}},
    ),
    (
        "null and unicode",
        '{"title": "Hack\\u00e9thon", "prize": null}',
        {"title": "Hackéthon", "prize": None},
    ),
]

SHOULD_FAIL = [
    ("empty string", ""),
    ("whitespace only", "   \n  "),
    ("pure prose, no json", "I could not find any structured data on that page."),
]


def main() -> int:
    passed = failed = 0

    print("=" * 66)
    print("RECOVERABLE CASES")
    print("=" * 66)
    for name, raw, expect in CASES:
        try:
            got = salvage_json(raw)
        except LLMJSONError as e:
            print(f"  FAIL  {name}\n          raised: {e}")
            failed += 1
            continue
        if got == expect:
            print(f"  ok    {name}")
            passed += 1
        else:
            print(f"  FAIL  {name}\n          got:      {got!r}\n          expected: {expect!r}")
            failed += 1

    print()
    print("=" * 66)
    print("CASES THAT MUST RAISE LLMJSONError")
    print("=" * 66)
    for name, raw in SHOULD_FAIL:
        try:
            got = salvage_json(raw)
        except LLMJSONError:
            print(f"  ok    {name} (raised as expected)")
            passed += 1
        else:
            print(f"  FAIL  {name} should have raised, returned {got!r}")
            failed += 1

    print()
    print("=" * 66)
    print(f"RESULT: {passed} passed, {failed} failed")
    print("=" * 66)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
