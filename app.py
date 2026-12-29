import streamlit as st
import asyncio
import os
import tempfile
import uuid
from chain.final_chain import ask
from ingestion.ingest import ingest
from config.vectordb import create_client, delete_collection

st.set_page_config(page_title="Corrective RAG Engine", layout="wide")
st.title("Corrective RAG Chatbot")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "qdrant_client" not in st.session_state:
    st.session_state.qdrant_client = create_client()

# --- SIDEBAR: BRING YOUR OWN KEY (BYOK) ---
with st.sidebar:
    st.header("Bring Your Own Key")
    st.caption("This app uses a Bring-Your-Own-Key model. No API keys are pre-configured; keys stay in your browser session only and are never saved.")

    groq_api_key = st.text_input(
        "Groq API Key (Required)",
        key="groq_api_key",
        type="password",
        placeholder="gsk_...",
        help="Required for generating answers. Create a key at console.groq.com/keys"
    ).strip()

    if groq_api_key:
        st.success("Groq Key Active")
    else:
        st.warning("Groq Key Required")
        st.markdown("[Get a free Groq key](https://console.groq.com/keys)")

    with st.expander("Optional API Keys"):
        cohere_key = st.text_input(
            "Cohere API Key (Re-Ranking)",
            key="cohere_api_key",
            type="password",
            placeholder="Optional",
            help="For cross-encoder reranking. If blank, original retrieval order is used."
        ).strip()
        if cohere_key:
            st.caption("Cohere Active")
        else:
            st.markdown("[Get free Cohere key](https://dashboard.cohere.com/api-keys)")

        tavily_key = st.text_input(
            "Tavily API Key (Web Search Fallback)",
            key="tavily_api_key",
            type="password",
            placeholder="Optional",
            help="For live web fallback when document context is weak."
        ).strip()
        if tavily_key:
            st.caption("Tavily Active")
        else:
            st.markdown("[Get free Tavily key](https://app.tavily.com/)")

    st.markdown("---")
    st.markdown("### Architecture")
    st.caption("- In-Memory Hybrid Vector DB (Qdrant)\n- Dense BGE + Sparse BM25\n- Multi-Query Expansion\n- CRAG Relevance Evaluation\n- Cross-Encoder Re-Ranking")

# Main page key banner if missing
if not groq_api_key:
    st.info("To get started, paste your free **[Groq API Key](https://console.groq.com/keys)** in the sidebar on the left.")

uploaded_file = st.file_uploader("Upload a PDF to chat with", type="pdf")

MAX_FILE_SIZE = 50 * 1024 * 1024

if uploaded_file and "ingested" not in st.session_state:

    if uploaded_file.size > MAX_FILE_SIZE:
        st.error(f"File too large. Maximum size is {MAX_FILE_SIZE // (1024*1024)}MB.")
        st.stop()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    with st.spinner("Ingesting document and indexing vectors..."):
        asyncio.run(ingest(tmp_path, client=st.session_state.qdrant_client))

    os.unlink(tmp_path)
    st.session_state.ingested = True
    st.session_state.messages = []
    st.success("Document ready! You can now ask questions below.")

if "ingested" in st.session_state:

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        st.chat_message(msg["role"]).write(msg["content"])

    question = st.chat_input("Ask a question about your document...")

    if question:
        if not groq_api_key:
            st.error("**Groq API Key required.** Please paste your key in the sidebar on the left to generate answers.")
            st.stop()

        st.chat_message("user").write(question)
        st.session_state.messages.append({"role": "user", "content": question})

        with st.spinner("Thinking and generating source-grounded response..."):
            try:
                answer, sources = asyncio.run(
                    ask(
                        question,
                        session_id=st.session_state.session_id,
                        groq_api_key=groq_api_key,
                        cohere_api_key=cohere_key,
                        tavily_api_key=tavily_key,
                        client=st.session_state.qdrant_client,
                    )
                )
            except Exception as e:
                err_str = str(e).lower()
                if "authentication" in err_str or "invalid api key" in err_str or "401" in err_str:
                    answer = "**Groq Authentication Error**: The Groq API key entered in the sidebar is invalid or expired. Please update your key in the sidebar."
                    sources = []
                else:
                    raise e

        st.chat_message("assistant").write(answer)
        if sources:
            with st.expander("Sources Attribution"):
                for source in sources:
                    st.write(source)

        st.session_state.messages.append({"role": "assistant", "content": answer})

    st.divider()
    if st.button("End Session & Clear Data"):
        client = st.session_state.get("qdrant_client")
        if client is not None:
            delete_collection(client)
            client.close()
        st.session_state.clear()
        st.rerun()

elif not uploaded_file:
    st.info("Please upload a PDF document above to begin.")
