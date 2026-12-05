"""Security hardening, bot deterrence, input sanitization, rate limiting, SEO, and boot UI."""

from __future__ import annotations

import html
import re
import time

import streamlit as st

_TAG_RE = re.compile(r"<[^>]+>")
_SAFE_QUERY_RE = re.compile(r"[^a-zA-Z0-9\s\-\.\']")

_ROGUE_BOT_TOKENS = (
    "gptbot",
    "ccbot",
    "claudebot",
    "anthropic-ai",
    "bytespider",
    "scrapy",
    "python-requests",
    "aiohttp",
    "httpx",
    "curl/",
    "wget/",
    "selenium",
    "playwright",
    "puppeteer",
    "headlesschrome",
)


def sanitize_search_query(raw_query: str, max_len: int = 64) -> str:
    """Strip HTML/script payloads and unsafe characters from user search input."""
    if not raw_query:
        return ""
    stripped = _TAG_RE.sub("", raw_query)
    cleaned = _SAFE_QUERY_RE.sub("", stripped)
    return html.escape(cleaned[:max_len].strip())


def check_session_rate_limit(max_requests_per_window: int = 60, window_seconds: int = 30) -> bool:
    """Sliding-window per-session rate limiter against automated request floods."""
    now = time.monotonic()
    timestamps = st.session_state.get("_req_timestamps", [])
    timestamps = [ts for ts in timestamps if (now - ts) <= window_seconds]
    if len(timestamps) >= max_requests_per_window:
        st.session_state["_req_timestamps"] = timestamps
        return False
    timestamps.append(now)
    st.session_state["_req_timestamps"] = timestamps
    return True


def is_rogue_bot_request() -> bool:
    """Detect automated scrapers, headless browsers, or rogue AI crawlers via User-Agent."""
    try:
        headers = st.context.headers
        ua = str(headers.get("User-Agent", "")).lower()
    except Exception:
        return False
    if not ua:
        return False
    return any(token in ua for token in _ROGUE_BOT_TOKENS)


def render_404_page(requested_route: str = "") -> None:
    """Render a clean, institutional 404 screen without exposing internal paths."""
    safe_route = sanitize_search_query(requested_route, max_len=40)
    st.markdown(
        f"""
        <div style="background:#FFFFFF; border:1px solid #CBD5E1; border-left:5px solid #991B1B;
                    border-radius:8px; padding:2rem; margin:2rem auto; max-width:680px; text-align:left;">
            <div style="font-size:0.8rem; font-weight:700; color:#991B1B; letter-spacing:0.08em; text-transform:uppercase;">
                HTTP 404 — Resource Not Found
            </div>
            <h2 style="margin:0.4rem 0 0.75rem 0; color:#1B365D;">The requested view could not be found</h2>
            <p style="color:#475569; font-size:0.95rem; line-height:1.6;">
                The page or route <code>{safe_route or 'requested'}</code> does not exist on this platform.
                Use the button below to return to the Kenya 2027 Electoral Logistics &amp; Readiness Dashboard.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Return to Main Dashboard"):
        st.query_params.clear()
        st.rerun()


def render_safe_error_screen() -> None:
    """Display a generic institutional error notice without leaking stack traces or internals."""
    st.markdown(
        """
        <div style="background:#FFFFFF; border:1px solid #CBD5E1; border-left:5px solid #B45309;
                    border-radius:8px; padding:1.75rem; margin:1.5rem auto; max-width:720px;">
            <div style="font-size:0.8rem; font-weight:700; color:#B45309; letter-spacing:0.08em; text-transform:uppercase;">
                Service Notice
            </div>
            <h3 style="margin:0.35rem 0 0.6rem 0; color:#1B365D;">Temporary Processing Interruption</h3>
            <p style="color:#475569; font-size:0.94rem; margin:0;">
                The platform encountered an unexpected input or state error and safely halted execution.
                Please refresh the page or reset your filters to continue.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def inject_seo_metadata() -> None:
    """Inject search-engine metadata, OpenGraph tags, and JSON-LD schema (Authors: Anonymous)."""
    st.markdown(
        """
        <meta name="description" content="Kenya Election Watch 2027: Independent IEBC polling station bottleneck audit, ECVR voter transfer analytics, and August 2027 election readiness recommendations across 27,187 centres.">
        <meta name="keywords" content="IEBC, Kenya 2027 elections, election transparency, IEBC voter registration, ECVR transfers, polling station bottleneck, Kenya election readiness, voter turnout audit">
        <meta name="author" content="Anonymous">
        <meta name="robots" content="index, follow">
        <meta property="og:title" content="Kenya Election Watch 2027 | IEBC Capacity &amp; Readiness Platform">
        <meta property="og:description" content="Independent civic audit of 27,187 IEBC polling centres, 45,931 streams, and August 2027 election preparedness recommendations. Authors: Anonymous.">
        <meta property="og:type" content="website">
        <script type="application/ld+json">
        {
          "@context": "https://schema.org",
          "@type": "WebApplication",
          "name": "Kenya Election Watch 2027 — IEBC Capacity & Readiness Platform",
          "applicationCategory": "CivicAnalyticsApplication",
          "operatingSystem": "Web",
          "author": {
            "@type": "Organization",
            "name": "Anonymous"
          },
          "description": "Independent audit of 27,187 IEBC registration centres, 45,931 polling streams, ECVR voter transfers, and August 2027 stream-allocation recommendations."
        }
        </script>
        """,
        unsafe_allow_html=True,
    )


def render_boot_sequence(preload_steps: list[tuple[int, str, object]] | None = None) -> None:
    """Render a 5-6s civic-intelligence boot animation while preloading cached assets."""
    if st.session_state.get("_boot_complete", False):
        return

    placeholder = st.empty()
    progress_bar = st.progress(0)
    steps = preload_steps or [
        (15, "[BOOT 1/6] Initializing Kenya Election Watch 2027 Civic Telemetry Engine...", None),
        (32, "[DATA 2/6] Mounting Gold-Layer IEBC Register (27,187 centres | 45,931 streams | 22.02M voters)...", None),
        (50, "[RECON 3/6] Reconciling IEBC Press Release vs. ELOG ECVR Snapshot (47 counties | +25.01% delta)...", None),
        (68, "[AUDIT 4/6] Scanning intra-centre stream variance (819 zero-variance anomalies isolated)...", None),
        (86, "[ML-v1.1 5/6] Loading Isotonically Calibrated XGBoost (Brier 0.1600) + SHAP & LIME Explainers...", None),
        (100, "[READY 6/6] Security shields active (XSRF + Input Sanitizer + Bot Filter). Launching Dashboard...", None),
    ]
    rendered_lines: list[str] = []
    for pct, line, loader_fn in steps:
        t0 = time.monotonic()
        rendered_lines.append(line)
        code_block = "\n".join(rendered_lines)
        placeholder.markdown(
            f"""
            <div style="background:#0F172A; color:#38BDF8; font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
                        font-size:0.86rem; padding:1.25rem 1.5rem; border-radius:8px; border-left:5px solid #0F766E;
                        box-shadow:0 4px 14px rgba(15,23,42,0.18); margin-bottom:0.75rem; white-space:pre-wrap; line-height:1.65;">
<span style="color:#10B981; font-weight:700;">&gt;_ CIVIC ELECTION READINESS ENGINE v1.1 — SYSTEM VERIFICATION</span>
{html.escape(code_block)}</div>
            """,
            unsafe_allow_html=True,
        )
        progress_bar.progress(pct)
        if callable(loader_fn):
            loader_fn()
        elapsed = time.monotonic() - t0
        if elapsed < 0.85:
            time.sleep(0.85 - elapsed)

    time.sleep(0.35)
    placeholder.empty()
    progress_bar.empty()
    st.session_state["_boot_complete"] = True
