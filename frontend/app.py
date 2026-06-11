"""
RepeatRadar — Streamlit Frontend
Full UI for PhD manuscript repetition detection & fixing.
"""

import os
import json
import requests
import streamlit as st

BACKEND = os.getenv("BACKEND_URL", "http://localhost:8080")

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RepeatRadar",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background — light theme */
    .stApp { background-color: #f5f7fa; color: #1a2035; }

    /* Header */
    .rr-header {
        background: linear-gradient(135deg, #3b4fd8 0%, #2d3fc7 100%);
        border-bottom: none;
        padding: 1.5rem 2rem;
        margin-bottom: 2rem;
        border-radius: 0 0 12px 12px;
    }
    .rr-title { font-size: 2rem; font-weight: 700; color: #ffffff; letter-spacing: -0.5px; }
    .rr-subtitle { color: #c5cbf5; font-size: 0.9rem; margin-top: 0.25rem; }

    /* Cards */
    .pair-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.07);
    }
    .pair-card-high   { border-left: 4px solid #ef4444; }
    .pair-card-medium { border-left: 4px solid #f59e0b; }
    .pair-card-low    { border-left: 4px solid #22c55e; }

    /* Chunk boxes */
    .chunk-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        font-size: 0.85rem;
        line-height: 1.6;
        color: #334155;
        margin-top: 0.5rem;
    }
    .chunk-label {
        font-size: 0.75rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.25rem;
    }

    /* Badges */
    .badge { display: inline-block; padding: 0.2rem 0.6rem; border-radius: 20px; font-size: 0.75rem; font-weight: 600; }
    .badge-high   { background: #fee2e2; color: #dc2626; }
    .badge-medium { background: #fef3c7; color: #d97706; }
    .badge-low    { background: #dcfce7; color: #16a34a; }

    /* Metric cards */
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.07);
    }
    .metric-number { font-size: 2rem; font-weight: 700; color: #1a2035; }
    .metric-label  { font-size: 0.8rem; color: #64748b; margin-top: 0.25rem; }

    /* Fix box */
    .fix-box {
        background: #f0fdf4; border: 1px solid #86efac;
        border-radius: 8px; padding: 0.75rem 1rem;
        font-size: 0.85rem; line-height: 1.6; color: #166534; margin-top: 0.5rem;
    }

    /* Accepted fix */
    .accepted-box {
        background: #eff6ff; border: 1px solid #93c5fd;
        border-radius: 8px; padding: 0.75rem 1rem;
        font-size: 0.85rem; color: #1d4ed8; margin-top: 0.5rem;
    }

    /* Hide streamlit branding */
    #MainMenu, footer, header { visibility: hidden; }

    /* Step pills */
    .step-pill {
        display: inline-block; background: #e2e8f0; color: #64748b;
        border-radius: 20px; padding: 0.3rem 0.9rem;
        font-size: 0.8rem; font-weight: 600; margin-right: 0.5rem;
    }
    .step-pill-active { background: #3b4fd8; color: #ffffff; }
    .step-pill-done   { background: #dcfce7; color: #166534; }
</style>
""", unsafe_allow_html=True)


# ── Session state ──────────────────────────────────────────────────────────────
def init_state():
    defaults = {
        "step": 1,           # 1=upload, 2=analyse, 3=review
        "doc_id": None,
        "filename": None,
        "total_chunks": 0,
        "results": None,
        "fixes": {},         # pair_key -> accepted fix
        "suggestions": {},   # pair_index -> {strategy: suggested_text}
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ── Helpers ────────────────────────────────────────────────────────────────────
def api(method, path, timeout_override=None, **kwargs):
    try:
        t = timeout_override or 300
        r = getattr(requests, method)(f"{BACKEND}{path}", timeout=t, **kwargs)
        return r
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to backend. Make sure the server is running on port 8080.")
        st.stop()
    except requests.exceptions.ReadTimeout:
        st.error("Request timed out. The embedding is still running in the background — wait 1 minute and click Run Analysis again (it will load from cache).")
        st.stop()


def all_pairs():
    if not st.session_state.results:
        return []
    r = st.session_state.results
    return r.get("high", []) + r.get("medium", []) + r.get("low", [])


def severity_color(sev):
    return {"high": "#ef4444", "medium": "#f59e0b", "low": "#22c55e"}.get(sev, "#fff")


def step_pills(current):
    steps = [(1, "Upload"), (2, "Analyse"), (3, "Review & Fix")]
    html = ""
    for num, label in steps:
        if num < current:
            cls = "step-pill step-pill-done"
            icon = "✓ "
        elif num == current:
            cls = "step-pill step-pill-active"
            icon = ""
        else:
            cls = "step-pill"
            icon = ""
        html += f'<span class="{cls}">{icon}{num}. {label}</span>'
    st.markdown(html, unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)


# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="rr-header">
    <div class="rr-title">🔍 RepeatRadar</div>
    <div class="rr-subtitle">PhD manuscript repetition detector & fixer — powered by Gemini</div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — UPLOAD
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.step == 1:
    step_pills(1)
    st.markdown("### Upload your manuscript")
    st.markdown("Upload a PDF or DOCX file. The tool will chunk it, embed it, and detect repetitions.")

    uploaded = st.file_uploader(
        "Choose a file",
        type=["pdf", "docx"],
        label_visibility="collapsed"
    )

    if uploaded:
        col1, col2 = st.columns([1, 3])
        with col1:
            if st.button("🚀 Upload & Start", use_container_width=True, type="primary"):
                with st.spinner("Uploading and parsing document..."):
                    r = api("post", "/api/v1/documents/upload",
                            files={"file": (uploaded.name, uploaded.getvalue())})
                if r.ok:
                    data = r.json()
                    st.session_state.doc_id = data["doc_id"]
                    st.session_state.filename = data["filename"]
                    st.session_state.total_chunks = data["total_chunks"]
                    st.session_state.step = 2
                    st.success(f"✅ Uploaded — {data['total_chunks']} chunks extracted")
                    st.rerun()
                else:
                    st.error(f"Upload failed: {r.text}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — EMBED & ANALYSE
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.step == 2:
    step_pills(2)
    doc_id = st.session_state.doc_id

    st.markdown(f"### Analysing: `{st.session_state.filename}`")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-number" style="color:#3b4fd8">{st.session_state.total_chunks}</div>
            <div class="metric-label">Chunks extracted</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-number" style="color:#8892a4">—</div>
            <div class="metric-label">Pairs found</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-number" style="color:#8892a4">—</div>
            <div class="metric-label">Need attention</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.info(f"""
    **Two steps will run:**
    1. **Embed** — sends each chunk to Gemini for embedding (~1-2 min, runs once then cached)
    2. **Analyse** — compares all chunks using FAISS, scores repetitions (~5 sec)
    """)

    if st.button("🔬 Run Analysis", type="primary", use_container_width=False):
        # Step 1: Embed
        import time as _time

        total = st.session_state.total_chunks

        # Start embedding (runs in background on server)
        r = api("post", f"/api/v1/analysis/embed/{doc_id}")
        if not r or not r.ok:
            st.error(f"Embedding failed: {r.json().get('detail', r.text) if r else 'No response'}")
            st.stop()

        embed_status = r.json().get("status")

        if embed_status == "already_cached":
            st.success("✅ Embeddings loaded from cache")
        else:
            # Poll progress until done
            progress_bar = st.progress(1, text=f"Preparing to embed {total} chunks...")
            status_text = st.empty()
            _time.sleep(2)

            while True:
                try:
                    p = api("get", f"/api/v1/analysis/progress/{doc_id}")
                    if p and p.ok:
                        pdata = p.json()
                        pct = max(pdata.get("percentage", 0), 1)
                        current = pdata.get("current", 0)
                        total_n = pdata.get("total", total)
                        status = pdata.get("status", "")
                        progress_bar.progress(pct, text=f"Embedding {current} / {total_n} chunks")
                        status_text.markdown(f"**{pct}% complete** — do not close this tab")
                        if status == "done" or pct >= 100:
                            break
                except Exception:
                    pass
                _time.sleep(2)

            progress_bar.progress(100, text="Embedding complete ✅")
            status_text.empty()
            st.success(f"✅ Embedding complete — {total} chunks embedded")

        # Step 2: Analyse
        with st.spinner("Detecting repetitions..."):
            r = api("post", f"/api/v1/analysis/analyse/{doc_id}")
        if not r.ok:
            st.error(f"Analysis failed: {r.json().get('detail', r.text)}")
            st.stop()

        data = r.json()
        st.session_state.results = data["results"]
        st.session_state.step = 3
        st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("← Upload different file", use_container_width=False):
        for k in ["step","doc_id","filename","total_chunks","results","fixes","suggestions"]:
            st.session_state[k] = None if k in ["doc_id","filename","results"] else (
                {} if k in ["fixes","suggestions"] else (1 if k == "step" else 0)
            )
        st.session_state.step = 1
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — REVIEW & FIX
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.step == 3:
    step_pills(3)
    doc_id = st.session_state.doc_id
    results = st.session_state.results
    pairs = all_pairs()
    fixes = st.session_state.fixes
    summary = results.get("summary", {})

    # ── Summary bar ───────────────────────────────────────────────────────────
    st.markdown(f"### Results: `{st.session_state.filename}`")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-number">{results.get('total', 0)}</div>
            <div class="metric-label">Total pairs</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-number" style="color:#ef4444">{summary.get('high', 0)}</div>
            <div class="metric-label">🔴 High</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-number" style="color:#f59e0b">{summary.get('medium', 0)}</div>
            <div class="metric-label">🟡 Medium</div>
        </div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-number" style="color:#22c55e">{summary.get('low', 0)}</div>
            <div class="metric-label">🟢 Low</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Filter ────────────────────────────────────────────────────────────────
    col_f1, col_f2, _ = st.columns([1, 1, 3])
    with col_f1:
        show_filter = st.selectbox(
            "Show",
            ["All", "🔴 High", "🟡 Medium", "🟢 Low", "✅ Fixed"],
            label_visibility="collapsed"
        )
    with col_f2:
        show_fixed = st.checkbox("Hide fixed", value=False)

    # ── Pairs list ────────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)

    if not pairs:
        st.success("🎉 No repetitions detected above the threshold. Your manuscript looks clean!")
    else:
        for idx, pair in enumerate(pairs):
            sev = pair["severity"]
            icon = pair["severity_icon"]
            sim = pair["similarity"]
            pair_key = f"{pair['chunk_a']['id']}_{pair['chunk_b']['id']}"
            is_fixed = pair_key in fixes

            # Apply filter
            if show_filter == "🔴 High" and sev != "high": continue
            if show_filter == "🟡 Medium" and sev != "medium": continue
            if show_filter == "🟢 Low" and sev != "low": continue
            if show_filter == "✅ Fixed" and not is_fixed: continue
            if show_fixed and is_fixed: continue

            with st.container():
                # Card header
                col_h1, col_h2, col_h3 = st.columns([3, 2, 1])
                with col_h1:
                    st.markdown(
                        f"**{icon} Pair {idx+1}** &nbsp;&nbsp;"
                        f"<span style='color:#64748b;font-size:0.85rem'>"
                        f"Similarity: {sim:.0%} &nbsp;·&nbsp; Score: {pair['score']}</span>",
                        unsafe_allow_html=True
                    )
                with col_h2:
                    st.markdown(
                        f"<span style='color:#64748b;font-size:0.8rem'>"
                        f"p.{pair['chunk_a']['page']} ↔ p.{pair['chunk_b']['page']}</span>",
                        unsafe_allow_html=True
                    )
                with col_h3:
                    if is_fixed:
                        st.markdown("✅ **Fixed**")

                # Two chunks side by side
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown(
                        f"<div class='chunk-label'>📍 {pair['chunk_a']['chapter']}</div>"
                        f"<div class='chunk-box'>{pair['chunk_a']['text'][:400]}"
                        f"{'…' if len(pair['chunk_a']['text']) > 400 else ''}</div>",
                        unsafe_allow_html=True
                    )
                with col_b:
                    st.markdown(
                        f"<div class='chunk-label'>📍 {pair['chunk_b']['chapter']}</div>"
                        f"<div class='chunk-box'>{pair['chunk_b']['text'][:400]}"
                        f"{'…' if len(pair['chunk_b']['text']) > 400 else ''}</div>",
                        unsafe_allow_html=True
                    )

                # Signals
                signals = pair.get("signals", {})
                sig_parts = []
                if signals.get("signpost", {}).get("found_in_a") or signals.get("signpost", {}).get("found_in_b"):
                    sig_parts.append("🔖 Signpost detected → intentional recall")
                sig_text = " &nbsp;·&nbsp; ".join(sig_parts) if sig_parts else ""
                if sig_text:
                    st.markdown(
                        f"<div style='color:#64748b;font-size:0.78rem;margin-top:0.3rem'>{sig_text}</div>",
                        unsafe_allow_html=True
                    )

                # Fix panel
                if not is_fixed:
                    with st.expander("🛠 Fix this repetition", expanded=(sev == "high")):
                        strategy = st.radio(
                            "Strategy",
                            ["rewrite", "shorten", "reference"],
                            horizontal=True,
                            key=f"strat_{idx}",
                            help="rewrite=different phrasing | shorten=one recall sentence | reference=pointer only"
                        )

                        col_btn1, col_btn2, _ = st.columns([1, 1, 3])
                        with col_btn1:
                            suggest_btn = st.button(
                                "✨ Get suggestion",
                                key=f"suggest_{idx}",
                                use_container_width=True
                            )
                        with col_btn2:
                            ignore_btn = st.button(
                                "👁 Ignore",
                                key=f"ignore_{idx}",
                                use_container_width=True
                            )

                        if suggest_btn:
                            with st.spinner("Asking Gemini for a fix..."):
                                r = api("post", f"/api/v1/analysis/fix/{doc_id}",
                                        json={"pair_index": idx, "strategy": strategy})
                            if r.ok:
                                fix_data = r.json()["fix"]
                                if idx not in st.session_state.suggestions:
                                    st.session_state.suggestions[idx] = {}
                                st.session_state.suggestions[idx][strategy] = fix_data["suggested_text"]
                                st.rerun()
                            else:
                                st.error(f"Fix failed: {r.json().get('detail', r.text)}")

                        if ignore_btn:
                            # Mark as "fixed" with original text to hide it
                            fixes[pair_key] = {
                                "accepted_text": pair["chunk_b"]["text"],
                                "fix_strategy": "ignored",
                                "original_text": pair["chunk_b"]["text"],
                            }
                            st.session_state.fixes = fixes
                            st.rerun()

                        # Show suggestion if available
                        if idx in st.session_state.suggestions and strategy in st.session_state.suggestions[idx]:
                            suggestion = st.session_state.suggestions[idx][strategy]
                            st.markdown(
                                "<div style='color:#64748b;font-size:0.8rem;margin-top:0.75rem'>💡 Suggested replacement for Chunk B:</div>",
                                unsafe_allow_html=True
                            )
                            edited = st.text_area(
                                "Edit suggestion (optional)",
                                value=suggestion,
                                height=120,
                                key=f"edit_{idx}_{strategy}",
                                label_visibility="collapsed"
                            )
                            if st.button(f"✅ Accept this fix", key=f"accept_{idx}", type="primary"):
                                r = api("post", f"/api/v1/analysis/accept/{doc_id}",
                                        json={
                                            "pair_index": idx,
                                            "accepted_text": edited,
                                            "fix_strategy": strategy
                                        })
                                if r.ok:
                                    fixes[pair_key] = {
                                        "accepted_text": edited,
                                        "fix_strategy": strategy,
                                        "original_text": pair["chunk_b"]["text"],
                                        "chunk_b_chapter": pair["chunk_b"]["chapter"],
                                        "chunk_b_page": pair["chunk_b"]["page"],
                                    }
                                    st.session_state.fixes = fixes
                                    st.success("Fix accepted!")
                                    st.rerun()
                                else:
                                    st.error(f"Accept failed: {r.json().get('detail', r.text)}")
                else:
                    # Show accepted fix
                    fix_info = fixes[pair_key]
                    if fix_info.get("fix_strategy") != "ignored":
                        st.markdown(
                            f"<div class='chunk-label' style='margin-top:0.5rem'>✅ Accepted fix ({fix_info['fix_strategy']})</div>"
                            f"<div class='accepted-box'>{fix_info['accepted_text']}</div>",
                            unsafe_allow_html=True
                        )

                st.markdown("<hr style='border-color:#e2e8f0;margin:1rem 0'>", unsafe_allow_html=True)

        # ── Export fixes ──────────────────────────────────────────────────────
        if fixes:
            st.markdown("### 📥 Export accepted fixes")
            st.markdown(
                f"**{len([f for f in fixes.values() if f.get('fix_strategy') != 'ignored'])} fixes accepted** — "
                "copy these into your manuscript."
            )

            r = api("get", f"/api/v1/analysis/fixes/{doc_id}")
            if r.ok:
                fixes_data = r.json()
                export_text = "REPEATRADAR — ACCEPTED FIXES\n"
                export_text += "=" * 50 + "\n\n"
                for key, fix in fixes_data.get("fixes", {}).items():
                    if fix.get("fix_strategy") == "ignored":
                        continue
                    export_text += f"Chapter: {fix.get('chunk_b_chapter', 'Unknown')}\n"
                    export_text += f"Page: {fix.get('chunk_b_page', '?')}\n"
                    export_text += f"Strategy: {fix.get('fix_strategy', '?')}\n"
                    export_text += f"\nORIGINAL:\n{fix.get('original_text', '')}\n"
                    export_text += f"\nREPLACE WITH:\n{fix.get('accepted_text', '')}\n"
                    export_text += "\n" + "-" * 40 + "\n\n"

                st.download_button(
                    "📥 Download fixes as .txt",
                    data=export_text,
                    file_name=f"repeatradar_fixes_{doc_id}.txt",
                    mime="text/plain",
                    type="primary"
                )

    # ── Reset button ───────────────────────────────────────────────────────────
    st.markdown("<br><br>", unsafe_allow_html=True)
    if st.button("← Analyse another document"):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()