import os

os.environ["STREAMLIT_WATCHER_TYPE"] = "none"
import streamlit as st

from rag import get_answer


# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Docster — Stripe API Assistant",
    page_icon="📘",
    layout="wide"
)


# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
/* Method badges */
.badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 4px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    font-family: monospace;
    margin-right: 6px;
}
.badge-get    { background: #1a7f4b; color: #d4f5e2; }
.badge-post   { background: #1a5fa8; color: #d4e8f7; }
.badge-delete { background: #9b1a1a; color: #f7d4d4; }
.badge-put    { background: #7a5c00; color: #fff3cd; }
.badge-patch  { background: #5a2d8a; color: #ead4f7; }

/* Endpoint path */
.endpoint-path {
    font-family: monospace;
    font-size: 0.95rem;
    font-weight: 600;
    color: #e2e8f0;
}

/* Source card */
.source-card {
    background: #1e2533;
    border: 1px solid #2d3748;
    border-radius: 8px;
    padding: 14px 16px;
    margin-bottom: 12px;
}

.source-summary {
    color: #94a3b8;
    font-size: 0.85rem;
    margin-top: 4px;
    margin-bottom: 8px;
}

.source-tags {
    color: #60a5fa;
    font-size: 0.78rem;
    font-style: italic;
}
</style>
""", unsafe_allow_html=True)


# ── Header ────────────────────────────────────────────────────────────────────

st.markdown("## 📘 Docster")
st.caption("AI-powered Stripe API Documentation Assistant")
st.divider()


# ── Session state ─────────────────────────────────────────────────────────────

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ── Render a source card ──────────────────────────────────────────────────────

def render_source_card(i, source):
    endpoint = source.metadata.get("endpoint", "Unknown")
    method   = source.metadata.get("method", "N/A").upper()
    summary  = source.metadata.get("summary", "")
    tags     = source.metadata.get("tags", "")

    badge_class = {
        "GET":    "badge-get",
        "POST":   "badge-post",
        "DELETE": "badge-delete",
        "PUT":    "badge-put",
        "PATCH":  "badge-patch",
    }.get(method, "badge-get")

    tags_html = f'<div class="source-tags">🏷 {tags}</div>' if tags else ""

    st.markdown(f"""
<div class="source-card">
  <span class="badge {badge_class}">{method}</span>
  <span class="endpoint-path">{endpoint}</span>
  <div class="source-summary">{summary}</div>
  {tags_html}
</div>
""", unsafe_allow_html=True)

    with st.expander(f"📄 View full documentation chunk — Source {i}"):
        st.code(source.page_content, language="markdown")


# ── Chat input ────────────────────────────────────────────────────────────────

question = st.chat_input("Ask something about the Stripe API...")


# ── Handle new question ───────────────────────────────────────────────────────

if question:
    with st.spinner("Searching documentation and generating answer..."):
        result = get_answer(question)
        answer  = result["answer"]
        sources = result["sources"]

        st.session_state.chat_history.append({
            "question": question,
            "answer":   answer,
            "sources":  sources,
        })


# ── Display conversation history ──────────────────────────────────────────────

for chat in st.session_state.chat_history:

    with st.chat_message("user"):
        st.markdown(chat["question"])

    with st.chat_message("assistant"):
        st.markdown(chat["answer"])

        st.markdown("**📚 Sources Retrieved:**")
        for i, source in enumerate(chat["sources"]):
            render_source_card(i + 1, source)