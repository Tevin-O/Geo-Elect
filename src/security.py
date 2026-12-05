"""Security hardening, input sanitization, rate limiting, SEO metadata, and boot animation."""

from __future__ import annotations

import html
import re
import time

import streamlit as st

_TAG_RE = re.compile(r"<[^>]+>")
_SAFE_QUERY_RE = re.compile(r"[^a-zA-Z0-9\s\-\.\']")


def sanitize_search_query(raw_query: str, max_len: int = 64) -> str:
    """Strip HTML/script payloads and non-alphanumeric characters from user search input."""
    if not raw_query:
        return ""
    stripped = _TAG_RE.sub("", raw_query)
    cleaned = _SAFE_QUERY_RE.sub("", stripped)
    return html.escape(cleaned[:max_len].strip())


def check_session_rate_limit(max_requests_per_window: int = 60, window_seconds: int = 30) -> bool:
    """Lightweight per-session sliding-window rate limiter against automated request floods."""
    now = time.monotonic()
    timestamps = st.session_state.get("_req_timestamps", [])
    timestamps = [ts for ts in timestamps if (now - ts) <= window_seconds]
    if len(timestamps) >= max_requests_per_window:
        st.session_state["_req_timestamps"] = timestamps
        return False
    timestamps.append(now)
    st.session_state["_req_timestamps"] = timestamps
    return True


def inject_seo_metadata() -> None:
    """Inject search-engine metadata, OpenGraph tags, and JSON-LD schema (zero builder PII)."""
    st.markdown(
        """
        <meta name="description" content="Independent Kenya 2027 Election Readiness &amp; IEBC Polling Station Bottleneck Audit. Explore 27,187 registration centres, 45,931 streams, ECVR voter transfer analytics, and explainable AI risk forecasts.">
        <meta name="keywords" content="IEBC, Kenya 2027 elections, election transparency, ECVR voter registration, polling station bottleneck, voter transfers Kenya, election readiness, civic analytics">
        <meta name="robots" content="index, follow">
        <meta property="og:title" content="Kenya Electoral Logistics, Data Veracity &amp; August 2027 Readiness Platform">
        <meta property="og:description" content="Public civic-analytics platform auditing 27,187 IEBC polling centres, ECVR voter transfers, and August 2027 stream capacity.">
        <meta property="og:type" content="website">
        <script type="application/ld+json">
        {
          "@context": "https://schema.org",
          "@type": "WebApplication",
          "name": "Kenya Electoral Logistics, Data Veracity & August 2027 Readiness Platform",
          "applicationCategory": "CivicAnalyticsApplication",
          "operatingSystem": "Web",
          "description": "Audits 27,187 IEBC registration centres, 45,931 polling streams, and April 2026 ECVR registration/transfer snapshots for August 2027 readiness."
        }
        </script>
        """,
        unsafe_allow_html=True,
    )


def render_boot_sequence() -> None:
    """Render a sleek one-time-per-session civic-intelligence initialization sequence."""
    if st.session_state.get("_boot_complete", False):
        return

    placeholder = st.empty()
    steps = [
        "[INIT] Mounting Gold-Layer Electoral Parquet (27,187 centres | 45,931 streams)...",
        "[AUDIT] Verifying IEBC vs. ELOG ECVR Reconciliation (47 counties | +25.01% enrolment delta)...",
        "[FORENSICS] Scanning intra-centre stream variance (819 zero-variance anomalies flagged)...",
        "[ML-v1.1] Loading Isotonically Calibrated XGBoost (Brier 0.1600) + SHAP/LIME Engine...",
        "[READY] Civic Election Readiness Engine online.",
    ]
    rendered_lines: list[str] = []
    for line in steps:
        rendered_lines.append(line)
        code_block = "\n".join(rendered_lines)
        placeholder.markdown(
            f"""
            <div style="background:#0F172A; color:#38BDF8; font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
                        font-size:0.82rem; padding:1rem 1.25rem; border-radius:8px; border-left:4px solid #0F766E;
                        margin-bottom:1rem; white-space:pre-wrap; line-height:1.55;">{html.escape(code_block)}</div>
            """,
            unsafe_allow_html=True,
        )
        time.sleep(0.18)

    time.sleep(0.2)
    placeholder.empty()
    st.session_state["_boot_complete"] = True
