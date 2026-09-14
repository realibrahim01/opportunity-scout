"""
Opportunity Scout - Streamlit UI.

Single page: profile -> run agent -> ranked table with reasoning -> CSV.

The deployment pre-flight checks live on in the "Diagnostics" expander at the
bottom. They are collapsed rather than deleted because they are the fastest
way to prove, live, that the deployed container really reaches Anakin and the
model.
"""

from __future__ import annotations

import platform
import sys
import time

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Opportunity Scout", page_icon="🔭", layout="wide")

# ----------------------------------------------------------------- config ---

try:
    from scout.config import load_settings
    from scout.pipeline import load_profile, profile_summary, run, to_csv

    settings = load_settings(require_llm=False)
    boot_error = None
except Exception as e:  # noqa: BLE001 - never show a blank page
    settings = None
    boot_error = f"{type(e).__name__}: {e}"

st.title("🔭 Opportunity Scout")
st.caption(
    "An agent that discovers hackathons on Unstop with Anakin, reads each "
    "listing, reasons about fit against your profile, and writes you an "
    "application blurb."
)

if boot_error:
    st.error(f"Startup failed:\n\n{boot_error}")
    st.stop()

anakin_ok = bool(settings.anakin_api_key)
llm_ok = settings.llm.provider != "unconfigured"

if not (anakin_ok and llm_ok):
    missing = [n for n, ok in (("ANAKIN_API_KEY", anakin_ok),
                               ("NVIDIA_API_KEY", llm_ok)) if not ok]
    st.error(
        f"Missing secret(s): {', '.join(missing)}. "
        "Add them under Manage app → Settings → Secrets."
    )

# ---------------------------------------------------------------- sidebar ---

profile = load_profile(settings.profile_path)

with st.sidebar:
    st.header("Profile")
    if profile:
        edu = profile.get("education", {}) or {}
        skills = profile.get("skills", {}) or {}
        loc = profile.get("location_preference", {}) or {}
        st.markdown(f"**{profile.get('name', 'Candidate')}**")
        st.caption(profile.get("headline", ""))
        st.markdown(
            f"- **Year** {edu.get('year', '?')} · {edu.get('branch', '')}\n"
            f"- **Institution** {edu.get('institution', '')}, {edu.get('city', '')}\n"
            f"- **Modes** {', '.join(loc.get('modes', []) or [])}\n"
            f"- **Cities** {', '.join(loc.get('cities', []) or [])}\n"
            f"- **Relocate** {'yes' if loc.get('relocation_ok') else 'no'}"
        )
        st.markdown("**Strong skills**")
        st.markdown(" ".join(f"`{s}`" for s in (skills.get("strong") or [])))
        st.markdown("**Interests**")
        st.markdown(" ".join(f"`{s}`" for s in (profile.get("interests") or [])))
        with st.expander("Raw profile (profile.yaml)"):
            st.code(profile_summary(profile), language="text")
    else:
        st.warning("profile.yaml could not be read.")

    st.divider()
    st.header("Run settings")
    n_listings = st.slider(
        "Listings to scrape", 3, 40, settings.max_listings,
        help="Each uncached listing costs one Anakin scrape (~30s). "
             "Cached listings return instantly.",
    )
    n_blurbs = st.slider("Blurbs for top N", 0, 10, 3)
    use_cache = st.checkbox(
        "Use cache", value=settings.cache_enabled,
        help="Reuses scraped pages and model answers from disk.",
    )

# ------------------------------------------------------------------- run ---

if "result" not in st.session_state:
    st.session_state.result = None

col_run, col_meta = st.columns([1, 3])
with col_run:
    go = st.button("▶  Run agent", type="primary", use_container_width=True,
                   disabled=not (anakin_ok and llm_ok))
with col_meta:
    st.caption(
        f"Model `{settings.llm.model}` · discovery pool {settings.discovery_limit} "
        f"· source unstop.com/hackathons"
    )

if go:
    import dataclasses

    run_settings = dataclasses.replace(settings, cache_enabled=use_cache)
    log_box = st.empty()
    lines: list[str] = []

    def say(msg: str) -> None:
        lines.append(msg)
        log_box.code("\n".join(lines[-14:]), language="text")

    t0 = time.time()
    with st.status("Running the agent loop...", expanded=True) as status:
        try:
            result = run(run_settings, limit=n_listings,
                         top_n_blurbs=n_blurbs, on_progress=say)
            st.session_state.result = result
            status.update(
                label=f"Done in {time.time() - t0:.1f}s - "
                      f"{result.scored} live, {result.failed} expired/filtered",
                state="complete",
            )
        except Exception as e:  # noqa: BLE001
            status.update(label=f"Run failed: {type(e).__name__}", state="error")
            st.exception(e)

# --------------------------------------------------------------- results ---

result = st.session_state.result

if result is not None and result.ranked:
    ranked = result.ranked

    a, b, c, d = st.columns(4)
    a.metric("Discovered", result.discovered)
    b.metric("Live", result.scored)
    c.metric("Top score", ranked[0].fit_score)
    d.metric("Run time", f"{result.duration_s:.0f}s")

    st.subheader("Ranked matches")

    df = pd.DataFrame(
        [
            {
                "#": i,
                "Score": s.fit_score,
                "Title": s.title,
                "Organiser": s.organiser,
                "Mode": s.mode,
                "Deadline": (s.deadline or "")[:10],
                "Team": s.team_size,
                "Prize": s.prize,
                "Why this score": s.rationale,
                "Link": s.url,
            }
            for i, s in enumerate(ranked, 1)
        ]
    )

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Score": st.column_config.ProgressColumn(
                "Score", min_value=0, max_value=100, format="%d"
            ),
            "Link": st.column_config.LinkColumn("Link", display_text="open"),
            "Why this score": st.column_config.TextColumn(width="large"),
        },
    )

    st.download_button(
        "⬇  Download ranked CSV",
        data=to_csv(result).encode("utf-8-sig"),  # BOM so Excel renders ₹
        file_name="opportunities.csv",
        mime="text/csv",
        type="primary",
    )

    # -- blurbs ------------------------------------------------------------
    with_blurbs = [s for s in ranked if s.blurb]
    if with_blurbs:
        st.subheader("Application blurbs")
        st.caption("Generated for the top matches. Copy straight into the form.")
        for s in with_blurbs:
            with st.expander(f"[{s.fit_score}] {s.title}", expanded=False):
                st.write(s.blurb)
                st.caption(f"{s.organiser} · {s.mode} · deadline {s.deadline or '?'}")
                st.link_button("Open listing", s.url)

    if result.errors:
        with st.expander(f"Run warnings ({len(result.errors)})"):
            for e in result.errors:
                st.text(e[:300])

elif result is not None:
    st.warning("The run produced no scored listings. See diagnostics below.")
    if result.errors:
        for e in result.errors[:10]:
            st.text(e[:300])
else:
    st.info("Set your profile in the sidebar, then press **Run agent**.")

# ----------------------------------------------------------- diagnostics ---

st.divider()
with st.expander("Diagnostics - deployment pre-flight", expanded=False):
    st.caption(
        "Evidence that this deployed container reaches both APIs. "
        "Kept from the deployment checkpoint."
    )
    st.write(
        {
            "python": sys.version.split()[0],
            "platform": platform.system(),
            "streamlit": st.__version__,
            "model": settings.llm.model,
            "anakin_key": "present" if anakin_ok else "MISSING",
            "llm_key": settings.llm.redacted_key if llm_ok else "MISSING",
            "cache": "on" if settings.cache_enabled else "off",
        }
    )

    d1, d2 = st.columns(2)
    with d1:
        if st.button("Test Anakin", use_container_width=True, disabled=not anakin_ok):
            with st.spinner("Calling Anakin..."):
                try:
                    from anakin import Anakin

                    t0 = time.time()
                    with Anakin(api_key=settings.anakin_api_key) as client:
                        res = client.map("https://unstop.com", limit=10)
                    n = len(res.links or [])
                    msg = f"Reachable - {n} links in {time.time() - t0:.1f}s"
                    st.success(msg) if n else st.warning(msg)
                except Exception as e:  # noqa: BLE001
                    st.error(f"{type(e).__name__}: {e}")
    with d2:
        if st.button("Test Nemotron", use_container_width=True, disabled=not llm_ok):
            with st.spinner("Calling the model..."):
                try:
                    from scout.llm import build_provider

                    t0 = time.time()
                    reply = build_provider(settings).complete(
                        "You are a terse assistant.",
                        "Reply with exactly the word: ready",
                        max_tokens=2000,
                    )
                    st.success(f"OK in {time.time() - t0:.1f}s")
                    st.code((reply or "<empty>")[:200])
                except Exception as e:  # noqa: BLE001
                    st.error(f"{type(e).__name__}: {e}")

st.caption(
    "Anakin `map()` discovers listing URLs · Anakin `scrape()` reads each page "
    "as markdown · Nemotron 3 extracts fields and scores fit in one call."
)
