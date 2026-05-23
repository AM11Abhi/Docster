import os

os.environ["STREAMLIT_WATCHER_TYPE"] = "none"
import streamlit as st

from rag import get_answer


# Page configuration
st.set_page_config(
    page_title="Docster",
    page_icon="📘",
    layout="wide"
)


# Title
st.title("📘 Docster")
st.caption("AI-powered API Documentation Assistant")


# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# Chat input
question = st.chat_input(
    "Ask something about the Stripe API..."
)


# Handle question
if question:

    with st.spinner("Thinking..."):

        result = get_answer(question)

        answer = result["answer"]
        sources = result["sources"]

        # Save conversation
        st.session_state.chat_history.append({
            "question": question,
            "answer": answer,
            "sources": sources
        })


# Display chat history
for chat in st.session_state.chat_history:

    # User message
    with st.chat_message("user"):
        st.markdown(chat["question"])

    # Assistant message
    with st.chat_message("assistant"):

        st.markdown(chat["answer"])

        # Sources section
        with st.expander("Sources"):

            for i, source in enumerate(chat["sources"]):

                endpoint = source.metadata.get("endpoint", "Unknown")
                method = source.metadata.get("method", "N/A")
                summary = source.metadata.get("summary", "")

                st.markdown(f"## Source {i+1}")

                st.markdown(
                    f"""
**Endpoint:** `{method} {endpoint}`

**Summary:** {summary}
"""
                )

                st.code(
                    source.page_content[:1000],
                    language="markdown"
                )