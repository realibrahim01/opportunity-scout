"""
Find out EXACTLY what a live Nemotron response looks like.

Specifically: does the reasoning trace come back inside <think> tags in
`content`, or as a separate `reasoning_content` field on the message?
Dumps the whole response object rather than assuming either way.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scout.config import load_settings
from scout.llm import LLMJSONError, salvage_json

# Deliberately messy input, close to what a scraped listing looks like.
MESSY = """
# AI Agents Hackathon 2026

*Hosted by* **Anakin Skywalker Pvt. Ltd.**

Register now! | 1,240 registered | 3 days left

## About
Build an agentic AI product. Online. Teams of 1-4.
Prize pool: Rs. 50,000. Open to all undergraduate students.
Registration closes 20 Sep 2026.
"""

SYSTEM = (
    "You extract structured data from scraped web pages. "
    "Return a JSON object with keys: title, organiser, mode, prize, "
    "team_size_max, deadline, eligibility."
)


def main() -> int:
    settings = load_settings()
    cfg = settings.llm
    print("=" * 72)
    print(f"model    : {cfg.model}")
    print(f"base_url : {cfg.base_url}")
    print(f"key      : {cfg.redacted_key}")
    print("=" * 72)

    from openai import OpenAI

    client = OpenAI(base_url=cfg.base_url, api_key=cfg.api_key, max_retries=0, timeout=120.0)

    try:
        resp = client.chat.completions.create(
            model=cfg.model,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": MESSY},
            ],
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            max_tokens=2000,
        )
    except Exception as e:
        print(f"\nLIVE CALL FAILED: {type(e).__name__}: {e}")
        return 2

    msg = resp.choices[0].message

    print("\n--- 1. message object attributes -------------------------------")
    for attr in sorted(dir(msg)):
        if attr.startswith("_"):
            continue
        try:
            val = getattr(msg, attr)
        except Exception:
            continue
        if callable(val):
            continue
        preview = repr(val)
        if len(preview) > 120:
            preview = preview[:120] + "..."
        print(f"  {attr:24} = {preview}")

    print("\n--- 2. full model_dump() ---------------------------------------")
    try:
        dumped = msg.model_dump()
        print(json.dumps(dumped, indent=2, default=str)[:2500])
    except Exception as e:
        print(f"  model_dump failed: {e}")
        dumped = {}

    content = msg.content or ""
    reasoning = getattr(msg, "reasoning_content", None) or ""

    print("\n--- 3. where did the reasoning go? -----------------------------")
    print(f"  content length            : {len(content):,}")
    print(f"  reasoning_content length  : {len(reasoning):,}")
    print(f"  '<think>' in content      : {'<think>' in content.lower()}")
    print(f"  content starts with brace : {content.lstrip()[:1] in ('{', '[')}")

    print("\n--- 4. raw content (first 1500 chars) --------------------------")
    print(content[:1500] if content else "  <empty>")

    if reasoning:
        print("\n--- 5. raw reasoning_content (first 800 chars) -----------------")
        print(reasoning[:800])

    print("\n--- 6. does salvage_json() handle it as-is? --------------------")
    try:
        parsed = salvage_json(content)
        print("  PARSED OK:")
        print(json.dumps(parsed, indent=2)[:1200])
    except LLMJSONError as e:
        print(f"  FAILED: {e}")

    # Persist for later reference.
    out = Path(__file__).resolve().parent.parent / ".cache" / "nemotron_probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"content": content, "reasoning_content": reasoning, "dump": dumped},
            indent=2, default=str,
        ),
        encoding="utf-8",
    )
    print(f"\n  full response saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
