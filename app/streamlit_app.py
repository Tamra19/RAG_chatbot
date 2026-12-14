import copy
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import streamlit as st

# Ensure the project root is on sys.path when executed via `streamlit run app/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag_service import ChatResponse, RAGService
from documents.loader import DirectoryLoader, load_uploaded_files
from documents.models import Document
from memory.conversation_store import ConversationStore

SAMPLE_DATA_DIR = PROJECT_ROOT / "sample_data"
CHAT_HISTORY_PATH = PROJECT_ROOT / "chat_history" / "conversations.json"


def init_session_state() -> None:
    """Initializes persistent Streamlit state across reruns."""
    if "conversation_store" not in st.session_state:
        st.session_state.conversation_store = ConversationStore(CHAT_HISTORY_PATH)

    if "conversations" not in st.session_state:
        st.session_state.conversations = st.session_state.conversation_store.load_all()

    if "active_conversation_id" not in st.session_state:
        st.session_state.active_conversation_id = ConversationStore.generate_id()

    if "history_panel_open" not in st.session_state:
        st.session_state.history_panel_open = True

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "doc_config_sig" not in st.session_state:
        st.session_state.doc_config_sig = (True, ())

    if "skipped_uploads" not in st.session_state:
        st.session_state.skipped_uploads = []

    if "rag_service" not in st.session_state:
        try:
            with st.spinner("Loading documents and building FAISS index..."):
                st.session_state.rag_service = RAGService(
                    data_directory=str(SAMPLE_DATA_DIR)
                )
        except ValueError as err:
            st.error(f"Configuration error: {err}")
            st.info(
                "Add `GEMINI_API_KEY` to a `.env` file in the project root, or enter one below for this session."
            )
            with st.form("api_key_form"):
                api_key = st.text_input("Gemini API Key", type="password")
                submitted = st.form_submit_button("Save Key & Start")
                if submitted:
                    if not api_key.strip():
                        st.warning("Please enter a valid API key.")
                    else:
                        os.environ["GEMINI_API_KEY"] = api_key.strip()
                        st.session_state.rag_service = RAGService(
                            data_directory=str(SAMPLE_DATA_DIR)
                        )
                        st.rerun()
            st.stop()


def start_new_chat(service: RAGService) -> None:
    """Starts a fresh conversation while keeping saved chats in history."""
    service.clear_memory()
    st.session_state.messages = []
    st.session_state.active_conversation_id = ConversationStore.generate_id()


def activate_conversation(service: RAGService, conversation: Dict[str, Any]) -> None:
    """Loads a saved conversation into the active chat pane and restores RAG memory."""
    messages = copy.deepcopy(conversation.get("messages", []))
    st.session_state.active_conversation_id = conversation["id"]
    st.session_state.messages = messages
    service.load_conversation_history(
        messages,
        previous_query=str(conversation.get("previous_query", "")),
    )


def persist_active_conversation(service: RAGService, store: ConversationStore) -> None:
    """Saves the current chat messages and updates the cached history list."""
    store.save_conversation(
        conversation_id=st.session_state.active_conversation_id,
        messages=st.session_state.messages,
        previous_query=service.previous_query,
    )
    st.session_state.conversations = store.load_all()


def format_conversation_time(iso_str: str) -> str:
    """Formats an ISO-8601 timestamp into a compact local display string."""
    if not iso_str:
        return ""
    try:
        dt = datetime.fromisoformat(iso_str)
        if dt.tzinfo is not None:
            dt = dt.astimezone()
        return dt.strftime("%b %d, %H:%M")
    except ValueError:
        return ""


def filter_conversations(
    conversations: List[Dict[str, Any]],
    search_query: str,
) -> List[Dict[str, Any]]:
    """Filters conversations by matching title or message text."""
    needle = search_query.strip().lower()
    if not needle:
        return conversations

    matched: List[Dict[str, Any]] = []
    for conv in conversations:
        title = str(conv.get("title", "")).lower()
        if needle in title:
            matched.append(conv)
            continue
        if any(needle in str(m.get("content", "")).lower() for m in conv.get("messages", [])):
            matched.append(conv)
    return matched


def build_corpus_documents(
    include_sample_data: bool,
    uploaded_files: List[Any],
    data_dir: Path = SAMPLE_DATA_DIR,
) -> Tuple[List[Document], List[str]]:
    """
    Combines optional sample_data documents with browser-uploaded files.
    Uploaded files override sample documents if they share the same filename.
    """
    docs_by_source: Dict[str, Document] = {}

    if include_sample_data:
        for doc in DirectoryLoader(str(data_dir)).load():
            docs_by_source[str(doc.metadata.get("source", "Unknown"))] = doc

    skipped: List[str] = []
    if uploaded_files:
        file_payloads = [(f.name, f.getvalue()) for f in uploaded_files]
        uploaded_docs, skipped = load_uploaded_files(file_payloads)
        for doc in uploaded_docs:
            docs_by_source[str(doc.metadata.get("source", "Unknown"))] = doc

    return list(docs_by_source.values()), skipped


def serialize_chunks(response: ChatResponse) -> List[Dict[str, Any]]:
    """Converts RetrievedChunk dataclasses into plain dicts for session state storage."""
    return [
        {
            "source": chunk.source,
            "chunk_index": chunk.chunk_index,
            "text": chunk.text,
            "distance": chunk.distance,
        }
        for chunk in response.retrieved_chunks
    ]


def render_assistant_metadata(sources: List[str], chunks: List[Dict[str, Any]]) -> None:
    """Renders consulted source filenames and an expandable FAISS chunk inspector."""
    if sources:
        st.caption(f"Sources consulted: {', '.join(sources)}")

    if chunks:
        with st.expander(f"Inspect retrieved chunks ({len(chunks)})"):
            for rank, chunk in enumerate(chunks, start=1):
                st.markdown(
                    f"**#{rank} — {chunk['source']}** "
                    f"(chunk `{chunk['chunk_index']}`, L2 distance: `{chunk['distance']:.4f}`)"
                )
                st.text(chunk["text"])
                if rank < len(chunks):
                    st.divider()


def render_sidebar(service: RAGService) -> None:
    """Renders document upload, RAG configuration controls, and memory management."""
    with st.sidebar:
        st.header("Documents")
        include_sample_data = st.checkbox(
            "Include sample_data",
            value=True,
            help="Keep the built-in sample documents indexed alongside any uploaded files.",
        )
        uploaded_files = st.file_uploader(
            "Upload .txt, .md, or .pdf files",
            type=["txt", "md", "pdf"],
            accept_multiple_files=True,
            help="Uploaded .txt, .md, and .pdf files are chunked and indexed into FAISS in memory for this session.",
        )

        upload_sig = tuple((f.name, f.size) for f in uploaded_files) if uploaded_files else ()
        current_doc_sig = (include_sample_data, upload_sig)

        if current_doc_sig != st.session_state.doc_config_sig:
            documents, skipped = build_corpus_documents(include_sample_data, uploaded_files or [])
            chunk_count = service.rebuild_index(documents=documents)
            service.previous_query = ""
            st.session_state.doc_config_sig = current_doc_sig
            st.session_state.skipped_uploads = skipped
            st.session_state.sidebar_notice = (
                f"Indexed {len(documents)} document(s) into {chunk_count} chunk(s)."
            )

        if st.session_state.skipped_uploads:
            st.warning(
                "Skipped files: " + ", ".join(st.session_state.skipped_uploads)
            )

        stats = service.get_stats()
        col1, col2 = st.columns(2)
        col1.metric("Documents", stats["document_count"])
        col2.metric("Chunks", stats["chunk_count"])

        if stats["sources"]:
            with st.expander(f"Indexed sources ({stats['document_count']})"):
                for src in stats["sources"]:
                    st.markdown(f"- `{src}`")
        else:
            st.info("No documents indexed. Upload a file or enable sample_data.")

        st.divider()
        st.header("RAG Settings")

        st.subheader("Retrieval & Memory")
        top_k = st.slider(
            "Top-K retrieved chunks",
            min_value=1,
            max_value=10,
            value=service.top_k,
            step=1,
            help="Number of top matching chunks sent to Gemini as context.",
        )
        service.top_k = top_k

        max_turns = st.slider(
            "Memory window (turns)",
            min_value=1,
            max_value=10,
            value=service.max_turns,
            step=1,
            help="Number of recent user/assistant turns retained in conversation memory.",
        )
        if max_turns != service.max_turns:
            service.set_max_turns(max_turns)

        st.divider()
        st.subheader("Chunking")
        chunk_size = st.number_input(
            "Chunk size (characters)",
            min_value=100,
            max_value=2000,
            value=service.chunk_size,
            step=50,
        )
        overlap = st.number_input(
            "Chunk overlap (characters)",
            min_value=0,
            max_value=500,
            value=service.overlap,
            step=20,
        )

        invalid_chunking = overlap >= chunk_size
        if invalid_chunking:
            st.warning("Chunk overlap must be strictly less than chunk size.")

        if st.button("Apply & Rebuild Index", disabled=invalid_chunking, use_container_width=True):
            documents, skipped = build_corpus_documents(include_sample_data, uploaded_files or [])
            chunk_count = service.rebuild_index(
                documents=documents,
                chunk_size=int(chunk_size),
                overlap=int(overlap),
            )
            st.session_state.skipped_uploads = skipped
            st.session_state.sidebar_notice = (
                f"Index rebuilt: {len(documents)} document(s), {chunk_count} chunk(s)."
            )
            st.rerun()

        if notice := st.session_state.pop("sidebar_notice", None):
            st.success(notice)

        st.divider()
        st.subheader("Conversation")
        if st.button("New Chat & Reset Memory", use_container_width=True):
            start_new_chat(service)
            st.rerun()


def render_chat_history() -> None:
    """Renders all past messages stored in session state."""
    if not st.session_state.messages:
        st.info(
            "Ask a question about your indexed documents below, or upload `.txt`, `.md`, or `.pdf` files from the sidebar."
        )
        return

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_assistant_metadata(
                    sources=msg.get("sources", []),
                    chunks=msg.get("chunks", []),
                )


def render_history_window(service: RAGService, store: ConversationStore) -> None:
    """Renders the separate collapsible right-hand conversation history window."""
    with st.container(border=True):
        header_col, min_col = st.columns([1.4, 1.1], vertical_alignment="center")
        with header_col:
            st.subheader("History")
        with min_col:
            if st.button(
                "➖ Minimize",
                key="minimize_history_btn",
                use_container_width=True,
                help="Minimize conversation history window",
            ):
                st.session_state.history_panel_open = False
                st.rerun()

        if st.button(
            "+ New Chat",
            key="new_chat_history_btn",
            type="primary",
            use_container_width=True,
        ):
            start_new_chat(service)
            st.rerun()

        search_query = st.text_input(
            "Search conversations",
            key="history_search",
            placeholder="Search history...",
            label_visibility="collapsed",
        )

        conversations = st.session_state.conversations
        filtered = filter_conversations(conversations, search_query)

        with st.container(height=350, border=False):
            if not conversations:
                st.caption("No saved conversations yet. Send a message to create one.")
            elif not filtered:
                st.caption("No conversations match your search.")
            else:
                for conv in filtered:
                    conv_id = conv["id"]
                    is_active = conv_id == st.session_state.active_conversation_id
                    msg_count = len(conv.get("messages", []))
                    time_label = format_conversation_time(str(conv.get("updated_at", "")))
                    meta_caption = f"{msg_count} msg{'s' if msg_count != 1 else ''}" + (
                        f" · {time_label}" if time_label else ""
                    )

                    open_col, del_col = st.columns([4.2, 1.0], vertical_alignment="top")
                    with open_col:
                        if st.button(
                            str(conv.get("title", "Untitled")),
                            key=f"open_conv_{conv_id}",
                            type="primary" if is_active else "secondary",
                            use_container_width=True,
                            help=meta_caption,
                        ):
                            activate_conversation(service, conv)
                            st.rerun()
                        st.caption(meta_caption)
                    with del_col:
                        if st.button(
                            "🗑️",
                            key=f"del_conv_{conv_id}",
                            use_container_width=True,
                            help="Delete conversation",
                        ):
                            store.delete_conversation(conv_id)
                            st.session_state.conversations = store.load_all()
                            if is_active:
                                start_new_chat(service)
                            st.rerun()

        if conversations:
            st.divider()
            if st.button(
                "Clear All History",
                key="clear_all_history_btn",
                use_container_width=True,
            ):
                store.clear_all()
                st.session_state.conversations = []
                start_new_chat(service)
                st.rerun()


def render_header() -> None:
    """Renders the page title and, when minimized, a top-right History toggle button."""
    if st.session_state.history_panel_open:
        st.title("Custom RAG AI Chatbot")
        st.caption("TF-IDF → Truncated SVD → FAISS Similarity Search → Gemini Flash")
        return

    title_col, toggle_col = st.columns([4.4, 1.2], vertical_alignment="center")
    with title_col:
        st.title("Custom RAG AI Chatbot")
        st.caption("TF-IDF → Truncated SVD → FAISS Similarity Search → Gemini Flash")
    with toggle_col:
        saved_count = len(st.session_state.conversations)
        if st.button(
            f"◀ History ({saved_count})",
            key="restore_history_btn",
            use_container_width=True,
            help="Open conversation history window",
        ):
            st.session_state.history_panel_open = True
            st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Custom RAG AI Chatbot",
        page_icon="🤖",
        layout="wide",
    )

    init_session_state()
    service: RAGService = st.session_state.rag_service
    store: ConversationStore = st.session_state.conversation_store

    render_sidebar(service)
    render_header()

    if st.session_state.history_panel_open:
        chat_col, history_col = st.columns([2.35, 1.05], gap="large", vertical_alignment="top")
    else:
        _, chat_col, _ = st.columns([0.1, 2.8, 0.1])
        history_col = None

    with chat_col:
        chat_box = st.container(height=470, border=False, autoscroll=True)
        with chat_box:
            render_chat_history()

        has_chunks = service.get_stats()["chunk_count"] > 0
        input_placeholder = (
            "Ask a question about your documents..."
            if has_chunks
            else "Upload a document or enable sample_data to start chatting..."
        )

        if prompt := st.chat_input(input_placeholder, disabled=not has_chunks):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with chat_box:
                with st.chat_message("user"):
                    st.markdown(prompt)

                with st.chat_message("assistant"):
                    with st.spinner("Searching documents and generating answer..."):
                        try:
                            response = service.ask(prompt)
                        except RuntimeError as err:
                            st.warning(str(err))
                            st.session_state.messages.append(
                                {
                                    "role": "assistant",
                                    "content": str(err),
                                    "sources": [],
                                    "chunks": [],
                                }
                            )
                            persist_active_conversation(service, store)
                            st.rerun()

                    chunks_data = serialize_chunks(response)
                    st.markdown(response.answer)
                    render_assistant_metadata(response.sources, chunks_data)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": response.answer,
                    "sources": response.sources,
                    "chunks": chunks_data,
                }
            )
            persist_active_conversation(service, store)
            st.rerun()

    if history_col is not None:
        with history_col:
            render_history_window(service, store)


if __name__ == "__main__":
    main()
