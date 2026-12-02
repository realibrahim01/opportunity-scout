# 🔭 Opportunity Scout

**An agent that finds hackathons and internships on its own, reads each listing, judges how well it fits you, and drafts your application.**

Built solo in ~48 hours for the **Anakin Forge Hackathon** (Sep 2026) and deployed on Streamlit Cloud.

**Live demo:** _add your Streamlit Cloud URL_

---

## What it does

1. **Discover.** Uses Anakin's `map()` to find listing URLs on Unstop by itself. Nothing in the code knows which events exist when a run starts.
2. **Scrape.** Pulls each listing page as markdown with Anakin, in parallel, with an on-disk cache.
3. **Reason.** One LLM call per listing extracts the fields (title, organiser, mode, dates, deadline, team size, eligibility, prize, tags) **and** scores fit against your profile from 0 to 100, with a written rationale.
4. **Filter.** Drops anything closed or stale with a layered check (parsed deadline, any old year in the date fields, the model's own `is_open`, and "closed / expired" wording).
5. **Act.** Ranks what is left, writes a short application blurb for the top matches, and exports everything as CSV.

```
Unstop ──map()──▶ listing URLs ──scrape()──▶ markdown ──LLM──▶ fields + fit score
                                                             │
                                      ranked table + blurbs ◀┘──▶ CSV
```

## Design decisions worth reading

- **Extraction and scoring share one call.** The model has to read the page to pull fields anyway, so asking it to judge fit in the same pass halves latency and the number of places a malformed response can break a run.
- **Two-hop discovery for internships.** Mapping Unstop's root for "hackathon" yields listings directly. Mapping it for "internship" only yields category pages, so the agent maps those too. Stopping one hop early looks like "no internships exist".
- **JSON salvage.** Reasoning models sometimes wrap or truncate JSON. `scout/llm.py` extracts the first balanced object and strips reasoning text before giving up on a response.
- **Everything is cached.** Scrapes, `map()` results and LLM responses are cached to disk, so repeat runs cost no API credits and demos are instant.
- **Explainable scoring.** Your profile in `profile.yaml` carries the weights, and the UI shows them:

| Factor | Weight |
| --- | --- |
| Skill match | 0.30 |
| Eligibility | 0.25 |
| Interest match | 0.20 |
| Logistics (mode, location, deadline runway) | 0.15 |
| Prestige / reward | 0.10 |

- **Blurbs only for the top matches.** They are the most expensive and least reusable output.

## Stack

Python · [Anakin](https://anakin.io) SDK (discovery + scraping) · Nemotron 3 via NVIDIA NIM (any OpenAI-compatible endpoint works) · Streamlit · Pydantic · pandas · PyYAML

## Run it locally

```bash
git clone https://github.com/realibrahim01/opportunity-scout.git
cd opportunity-scout
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env    # then paste your ANAKIN_API_KEY and NVIDIA_API_KEY
streamlit run app.py
```

Or run the whole loop in the terminal and print a ranked table:

```bash
python scripts/run_pipeline.py 10            # score up to 10 listings
python scripts/run_pipeline.py 10 --no-blurbs
```

### Configuration (`.env`)

| Variable | What it does | Default |
| --- | --- | --- |
| `ANAKIN_API_KEY` | Anakin key for `map()` and scraping | required |
| `LLM_PROVIDER` / `NVIDIA_API_KEY` | LLM provider and key | `nvidia` |
| `LLM_MODEL` | Model id; swap without touching code | `nvidia/nemotron-3-super-120b-a12b` |
| `LLM_BASE_URL` | Any OpenAI-compatible endpoint | NVIDIA NIM |
| `SCOUT_MAX_LISTINGS` | Listings scraped and scored per run | `18` |
| `SCOUT_DISCOVERY_LIMIT` | Links `map()` may return before filtering | `120` |
| `SCOUT_SCRAPE_CONCURRENCY` | Parallel scrape workers | `4` |
| `SCOUT_CACHE_ENABLED` | Cache scrapes and LLM calls to disk | `true` |

To use OpenAI instead, set `LLM_PROVIDER=openai`, `OPENAI_API_KEY`, `LLM_MODEL` and `LLM_BASE_URL=https://api.openai.com/v1`.

### Your profile

Edit `profile.yaml` (or the sidebar in the app) to change skills, interests, location preferences, constraints and scoring weights. Weights must sum to 1.0.

## Project layout

```
app.py                 Streamlit UI: profile → run agent → ranked table → CSV
scout/discover.py      Stage 1: discovery with Anakin map(), two-hop traversal, map cache
scout/pipeline.py      The agent loop: scrape → extract + score → filter → blurbs → CSV
scout/llm.py           OpenAI-compatible provider, retries/backoff, JSON salvage, response cache
scout/config.py        Settings from .env / Streamlit secrets
scripts/               CLI runners and the checks used while building (verify_anakin, probe_nemotron, …)
profile.yaml           Default candidate profile and scoring weights
```

## Diagnostics

The app has a collapsed **Diagnostics** panel with the deployment pre-flight checks. It is the fastest way to prove that a deployed container can reach both Anakin and the model.

## What's next

- Sources beyond Unstop (Devfolio, Internshala, company career pages)
- Scheduled runs with a weekly digest
- Feedback loop: mark listings you applied to and re-weight the rubric

---

Built by [Ibrahim Shaikh](https://github.com/realibrahim01).
