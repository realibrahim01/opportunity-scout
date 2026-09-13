"""
Opportunity Scout - Streamlit entry point.

Right now this is the deployment health check (checkpoint 2a). It exists to
answer one question before any pipeline code depends on the answer:

    can a deployed Streamlit Cloud container reach Anakin and NVIDIA
    using secrets supplied through the dashboard?

"Hello World" would prove the container boots. It would not catch the thing
that actually breaks deploys: secrets plumbing. So this page reports config
state and runs real (cheap) calls against both APIs on demand.

The ranked-listing UI replaces this body once discovery lands.
"""

from __future__ import annotations

import platform
import sys
import time

import streamlit as st

st.set_page_config(
    page_title="Opportunity Scout",
    page_icon="🔭",
    layout="centered",
)

st.title("🔭 Opportunity Scout")
st.caption(
    "Autonomous agent that discovers hackathons and internships, reasons about "
    "fit against your profile, and produces ranked, actionable output."
)

st.success("Deployment is live. This page is the pre-flight check.")

# ---------------------------------------------------------------- runtime ---

with st.expander("Runtime", expanded=False):
    st.write(
        {
            "python": sys.version.split()[0],
            "platform": platform.system(),
            "streamlit": st.__version__,
        }
    )

# ----------------------------------------------------------------- config ---

st.subheader("Configuration")

try:
    from scout.config import ConfigError, PROVIDERS, load_settings

    settings = load_settings(require_llm=False)
    cfg_error: str | None = None
except Exception as e:  # noqa: BLE001 - surface anything, never blank-page
    settings = None
    cfg_error = f"{type(e).__name__}: {e}"

if cfg_error:
    st.error(f"Could not load configuration:\n\n{cfg_error}")
    st.stop()

anakin_ok = bool(settings.anakin_api_key)
llm_ok = settings.llm.provider != "unconfigured"

col1, col2 = st.columns(2)
with col1:
    st.metric("Anakin key", "present" if anakin_ok else "MISSING")
    if anakin_ok:
        k = settings.anakin_api_key
        st.caption(f"`{k[:6]}...{k[-4:]}` ({len(k)} chars)")
with col2:
    st.metric("LLM key", "present" if llm_ok else "MISSING")
    if llm_ok:
        st.caption(f"`{settings.llm.redacted_key}`")

if llm_ok:
    st.caption(
        f"Model **{settings.llm.model}** via `{settings.llm.base_url}` "
        f"(temp {settings.llm.temperature}, top_p {settings.llm.top_p})"
    )

st.caption(
    f"Scrape budget **{settings.max_listings}** listings per run · "
    f"discovery pool {settings.discovery_limit} · "
    f"cache {'on' if settings.cache_enabled else 'OFF'}"
)

if not (anakin_ok and llm_ok):
    st.warning(
        "Missing keys. Locally these come from `.env`; on Streamlit Community "
        "Cloud add them under **Manage app → Settings → Secrets** in TOML form:\n\n"
        "```toml\n"
        'ANAKIN_API_KEY = "ask_..."\n'
        'NVIDIA_API_KEY = "nvapi-..."\n'
        "```"
    )

# ------------------------------------------------------------ live checks ---

st.subheader("Live connectivity")
st.caption(
    "These make real API calls. Anakin maps a trivial page; the LLM answers a "
    "two-token prompt. Both are deliberately cheap."
)

c1, c2 = st.columns(2)

with c1:
    if st.button("Test Anakin", use_container_width=True, disabled=not anakin_ok):
        with st.spinner("Calling Anakin..."):
            try:
                from anakin import Anakin

                t0 = time.time()
                with Anakin(api_key=settings.anakin_api_key) as client:
                    # A page that actually has links, so a zero result means
                    # something is wrong rather than "example.com is sparse".
                    res = client.map("https://unstop.com", limit=10)
                n = len(res.links or [])
                elapsed = time.time() - t0
                if n:
                    st.success(f"Reachable - {n} links mapped in {elapsed:.1f}s")
                else:
                    st.warning(
                        f"Authenticated, but 0 links returned in {elapsed:.1f}s - "
                        "check credits or rate limits."
                    )
            except Exception as e:  # noqa: BLE001
                st.error(f"{type(e).__name__}: {e}")

with c2:
    if st.button("Test Nemotron", use_container_width=True, disabled=not llm_ok):
        with st.spinner("Calling the model..."):
            try:
                from scout.llm import build_provider

                t0 = time.time()
                provider = build_provider(settings)
                reply = provider.complete(
                    "You are a terse assistant.",
                    "Reply with exactly the word: ready",
                    max_tokens=2000,
                )
                st.success(f"OK in {time.time() - t0:.1f}s")
                st.code((reply or "<empty>")[:300])
            except Exception as e:  # noqa: BLE001
                st.error(f"{type(e).__name__}: {e}")

st.divider()
st.caption(
    "Checkpoint 1 passed: Anakin reads Unstop listings as clean markdown "
    "without a browser render. Discovery module is next."
)
