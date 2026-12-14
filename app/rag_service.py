import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

from documents.chunker import TextChunker
from documents.loader import DirectoryLoader
from documents.models import Document
from generation.gemini import GeminiProvider
from generation.provider import LLMProvider
from memory.conversation_memory import ConversationMemory
from retrieval.index import VectorIndex
from retrieval.vectorizer import Vectorizer


@dataclass
class RetrievedChunk:
    """Represents a single retrieved chunk and its similarity distance."""
    source: str
    chunk_index: int
    text: str
    distance: float


@dataclass
class ChatResponse:
    """Structured output from a single RAG turn for CLI or web UI consumption."""
    answer: str
    sources: List[str]
    retrieved_chunks: List[RetrievedChunk]


class RAGService:
    """
    UI-agnostic orchestration service for the RAG pipeline.
    Handles ingestion, chunking, indexing, retrieval, memory, and generation
    without terminal I/O or process exits.
    """

    def __init__(
        self,
        data_directory: str = "sample_data",
        chunk_size: int = 500,
        overlap: int = 80,
        target_dimensions: int = 50,
        max_turns: int = 4,
        top_k: int = 3,
        llm_provider: Optional[LLMProvider] = None,
        auto_build: bool = True,
    ):
        load_dotenv()

        self.data_directory = data_directory
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.target_dimensions = target_dimensions
        self.max_turns = max_turns
        self.top_k = top_k

        self.llm: LLMProvider = llm_provider if llm_provider is not None else GeminiProvider()
        self.memory = ConversationMemory(max_turns=max_turns)
        self.previous_query = ""

        self.documents: List[Document] = []
        self.chunks: List[Document] = []
        self.index: Optional[VectorIndex] = None

        if auto_build:
            self.rebuild_index()

    def rebuild_index(
        self,
        documents: Optional[List[Document]] = None,
        chunk_size: Optional[int] = None,
        overlap: Optional[int] = None,
    ) -> int:
        """
        Loads (if not provided), chunks, vectorizes, and indexes documents.
        Returns the total number of indexed chunks.
        """
        if chunk_size is not None:
            self.chunk_size = chunk_size
        if overlap is not None:
            self.overlap = overlap

        if documents is None:
            loader = DirectoryLoader(self.data_directory)
            documents = loader.load()

        self.documents = documents

        if not self.documents:
            self.chunks = []
            self.index = None
            return 0

        chunker = TextChunker(chunk_size=self.chunk_size, overlap=self.overlap)
        self.chunks = chunker.chunk_documents(self.documents)

        if not self.chunks:
            self.index = None
            return 0

        vectorizer = Vectorizer(target_dimensions=self.target_dimensions)
        self.index = VectorIndex(vectorizer=vectorizer)
        self.index.build_index(self.chunks)
        return len(self.chunks)

    def ask(self, query: str, top_k: Optional[int] = None) -> ChatResponse:
        """
        Processes a user query through retrieval, prompt construction, LLM generation,
        and conversational memory update.
        """
        clean_query = query.strip()
        if not clean_query:
            return ChatResponse(
                answer="Please enter a question.",
                sources=[],
                retrieved_chunks=[],
            )

        if self.index is None or self.index.index is None or self.index.index.ntotal == 0:
            raise RuntimeError("No documents are currently indexed. Please load or upload documents first.")

        # Combine with previous query so FAISS captures context for short follow-ups
        search_query = f"{self.previous_query} {clean_query}" if self.previous_query else clean_query
        k = top_k if top_k is not None else self.top_k

        results = self.index.search(search_query, top_k=k)
        context = "\n\n---\n\n".join([doc.text for doc, _ in results])
        history_str = self.memory.get_history_string()

        answer = self.llm.generate_answer(
            query=clean_query,
            context=context,
            history=history_str,
        )

        self.memory.add_interaction(clean_query, answer)
        self.previous_query = clean_query

        retrieved_chunks: List[RetrievedChunk] = []
        sources: List[str] = []
        for doc, distance in results:
            source = str(doc.metadata.get("source", "Unknown"))
            chunk_idx = int(doc.metadata.get("chunk_index", 0))
            retrieved_chunks.append(
                RetrievedChunk(
                    source=source,
                    chunk_index=chunk_idx,
                    text=doc.text,
                    distance=distance,
                )
            )
            if source not in sources:
                sources.append(source)

        return ChatResponse(
            answer=answer,
            sources=sources,
            retrieved_chunks=retrieved_chunks,
        )

    def clear_memory(self) -> None:
        """Resets conversational history and follow-up search state."""
        self.memory.clear()
        self.previous_query = ""

    def load_conversation_history(
        self,
        messages: List[Dict[str, Any]],
        previous_query: str = "",
    ) -> None:
        """
        Restores sliding-window memory and follow-up search context from a
        previously saved list of chat messages.
        """
        self.clear_memory()

        pending_user: Optional[str] = None
        last_user: str = ""
        for msg in messages:
            role = msg.get("role")
            content = str(msg.get("content", ""))
            if role == "user":
                pending_user = content
                last_user = content
            elif role == "assistant" and pending_user is not None:
                self.memory.add_interaction(pending_user, content)
                pending_user = None

        self.previous_query = previous_query or last_user

    def set_max_turns(self, max_turns: int) -> None:
        """Updates the sliding-window memory size without discarding recent turns."""
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1.")
        self.max_turns = max_turns
        self.memory.max_turns = max_turns
        if len(self.memory.history) > max_turns:
            self.memory.history = self.memory.history[-max_turns:]

    def get_stats(self) -> Dict[str, Any]:
        """Returns summary statistics for the active corpus and index."""
        return {
            "document_count": len(self.documents),
            "chunk_count": len(self.chunks),
            "sources": [str(doc.metadata.get("source", "Unknown")) for doc in self.documents],
        }
