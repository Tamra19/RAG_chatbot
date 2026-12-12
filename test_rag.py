import io
import os
import pytest
import numpy as np
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from documents.models import Document
from documents.loader import DirectoryLoader, clean_markdown_text, load_uploaded_files
from documents.chunker import TextChunker
from retrieval.vectorizer import Vectorizer
from retrieval.index import VectorIndex
from memory.conversation_memory import ConversationMemory
from generation.gemini import GeminiProvider
from generation.provider import LLMProvider
from app.rag_service import ChatResponse, RAGService, RetrievedChunk
from app.streamlit_app import build_corpus_documents, serialize_chunks

# --- 1. Document Loading Tests ---
def test_document_model():
    doc = Document(text="Hello", metadata={"source": "test.txt"})
    assert doc.text == "Hello"
    assert doc.metadata["source"] == "test.txt"

def test_loader_missing_dir():
    # Edge case: Missing directory
    loader = DirectoryLoader("non_existent_directory")
    docs = loader.load()
    assert len(docs) == 0

# --- 2. Chunking Tests ---
def test_chunker_basic():
    chunker = TextChunker(chunk_size=10, overlap=2)
    doc = Document(text="1234567890ABCDEF") # 16 characters
    chunks = chunker.chunk_documents([doc])
    
    assert len(chunks) == 2
    assert chunks[0].text == "1234567890" # length 10
    assert chunks[1].text == "90ABCDEF" # length 8, overlap is "90"
    
def test_chunker_short_document():
    # Edge case: Document is shorter than chunk size
    chunker = TextChunker(chunk_size=100, overlap=10)
    doc = Document(text="Short")
    chunks = chunker.chunk_documents([doc])
    assert len(chunks) == 1
    assert chunks[0].text == "Short"
    
def test_chunker_empty_document():
    # Edge case: Empty document
    chunker = TextChunker(chunk_size=100, overlap=10)
    doc = Document(text="")
    chunks = chunker.chunk_documents([doc])
    assert len(chunks) == 0

# --- 3. Vectorization Tests ---
def test_vectorizer_insufficient_svd():
    # Edge case: Not enough documents for SVD. It should bypass gracefully.
    vectorizer = Vectorizer(target_dimensions=50)
    vectorizer.fit(["Hello world", "Hello universe"])
    vecs = vectorizer.transform(["Hello world"])
    assert vecs.shape[0] == 1 # 1 vector returned
    assert vecs.shape[1] > 0  # Should have dimensions
    
def test_vectorizer_empty_query():
    # Edge case: Empty query passed to vectorizer
    vectorizer = Vectorizer(target_dimensions=50)
    vectorizer.fit(["Hello world", "Hello universe"])
    vec = vectorizer.transform([""])
    # TF-IDF of empty string is all zeros
    assert np.all(vec == 0)

# --- 4. Retrieval & FAISS Tests ---
def test_vector_index_search():
    vectorizer = Vectorizer(target_dimensions=50)
    index = VectorIndex(vectorizer=vectorizer)
    
    docs = [Document(text="Cats are great"), Document(text="Dogs are great")]
    index.build_index(docs)
    
    # Valid query
    results = index.search("Cats", top_k=1)
    assert len(results) == 1
    assert "Cats" in results[0][0].text
    
def test_vector_index_empty_query():
    # Edge case: Empty query passed to search
    vectorizer = Vectorizer(target_dimensions=50)
    index = VectorIndex(vectorizer=vectorizer)
    index.build_index([Document(text="Cats are great")])
    
    results = index.search("", top_k=3)
    assert len(results) == 0

# --- 5. Memory Tests ---
def test_memory_sliding_window():
    # Edge case: More turns than memory allows
    mem = ConversationMemory(max_turns=2)
    mem.add_interaction("Q1", "A1")
    mem.add_interaction("Q2", "A2")
    mem.add_interaction("Q3", "A3") # This should push Q1 out
    
    history = mem.get_history_string()
    assert "Q1" not in history
    assert "A1" not in history
    assert "Q2" in history
    assert "Q3" in history

# --- 6. Provider Tests ---
def test_gemini_invalid_api_key():
    # Edge case: Invalid API key handling
    os.environ["GEMINI_API_KEY"] = "fake_key_123"
    provider = GeminiProvider(model_name="gemini-3.5-flash")
    
    # Should not crash the app, but return the API error text gracefully
    answer = provider.generate_answer("test query", "test context")
    assert "Error" in answer or "API_KEY_INVALID" in answer


# --- 7. Frontend & RAGService Tests ---
class _MockLLM(LLMProvider):
    def __init__(self):
        self.calls = []

    def generate_answer(self, query: str, context: str, history: str = "") -> str:
        self.calls.append({"query": query, "context": context, "history": history})
        return f"Mock answer for: {query}"


class _FakeUpload:
    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._data


def test_load_uploaded_files_cleaning_and_skipping():
    docs, skipped = load_uploaded_files(
        [
            ("guide.md", b"Line one\n\n   line two"),
            ("blank.txt", b"   \n\t  "),
        ]
    )
    assert len(docs) == 1
    assert docs[0].text == "Line one line two"
    assert docs[0].metadata["source"] == "guide.md"
    assert skipped == ["blank.txt (empty)"]


def test_rag_service_ask_memory_and_rebuild():
    mock_llm = _MockLLM()
    service = RAGService(llm_provider=mock_llm, auto_build=False)
    docs = [
        Document(text="Refunds are allowed within 30 days of purchase.", metadata={"source": "refund.txt"}),
        Document(text="Standard shipping takes 3 to 5 business days.", metadata={"source": "shipping.txt"}),
    ]
    chunk_count = service.rebuild_index(documents=docs, chunk_size=200, overlap=20)
    assert chunk_count == 2

    res1 = service.ask("What is the refund policy?", top_k=1)
    assert res1.answer == "Mock answer for: What is the refund policy?"
    assert res1.sources == ["refund.txt"]
    assert len(res1.retrieved_chunks) == 1

    res2 = service.ask("What is the time limit?", top_k=1)
    assert "What is the refund policy?" in mock_llm.calls[1]["history"]
    assert res2.sources == ["refund.txt"]

    service.set_max_turns(1)
    assert len(service.memory.history) == 1

    service.clear_memory()
    assert service.memory.history == []
    assert service.previous_query == ""


def test_rag_service_empty_index_raises():
    service = RAGService(llm_provider=_MockLLM(), auto_build=False)
    with pytest.raises(RuntimeError):
        service.ask("Any question")


def test_build_corpus_documents_and_serialize_chunks(tmp_path):
    (tmp_path / "sample.txt").write_text("Original sample text", encoding="utf-8")

    # Upload overrides same-named sample file and adds new file
    uploads = [
        _FakeUpload("sample.txt", b"Updated upload text"),
        _FakeUpload("extra.md", b"Extra markdown text"),
    ]
    combined, skipped = build_corpus_documents(True, uploads, data_dir=tmp_path)
    assert skipped == []
    by_src = {d.metadata["source"]: d.text for d in combined}
    assert by_src == {
        "sample.txt": "Updated upload text",
        "extra.md": "Extra markdown text",
    }

    response = ChatResponse(
        answer="ok",
        sources=["extra.md"],
        retrieved_chunks=[RetrievedChunk(source="extra.md", chunk_index=0, text="Extra markdown text", distance=0.25)],
    )
    serialized = serialize_chunks(response)
    assert serialized == [
        {"source": "extra.md", "chunk_index": 0, "text": "Extra markdown text", "distance": 0.25}
    ]


# --- 8. PDF & Markdown Format Support Tests ---
def _make_pdf_bytes(pages_text, password: str = "") -> bytes:
    """Helper to generate a real in-memory PDF with optional text per page and password."""
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)

    for text in pages_text:
        page = writer.add_blank_page(width=612, height=792)
        if text:
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
            )
            escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)

    if password:
        writer.encrypt(password)

    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_clean_markdown_text_preserves_content_and_identifiers():
    md = (
        "# Shipping Guide\n"
        "Use `api_key` and **express delivery** for [tracking](https://example.com).\n"
        "- Item one\n"
        "> Important note_value stays intact.\n"
    )
    cleaned = " ".join(clean_markdown_text(md).split())
    assert cleaned == "Shipping Guide Use api_key and express delivery for tracking. Item one Important note_value stays intact."


def test_directory_loader_supports_txt_md_and_pdf(tmp_path):
    (tmp_path / "notes.txt").write_text("Plain text warranty details", encoding="utf-8")
    (tmp_path / "faq.md").write_text("# FAQ\nReturns take **14 days**.", encoding="utf-8")
    (tmp_path / "manual.PDF").write_bytes(
        _make_pdf_bytes(["Warranty certificate page one", "Extended coverage page two"])
    )

    docs = DirectoryLoader(str(tmp_path)).load()
    by_src = {d.metadata["source"]: d.text for d in docs}

    assert set(by_src.keys()) == {"faq.md", "manual.PDF", "notes.txt"}
    assert by_src["faq.md"] == "FAQ Returns take 14 days."
    assert "Warranty certificate page one" in by_src["manual.PDF"]
    assert "Extended coverage page two" in by_src["manual.PDF"]


def test_load_uploaded_files_pdf_edge_cases():
    valid_pdf = _make_pdf_bytes(["Annual subscription includes cloud backups."])
    empty_pdf = _make_pdf_bytes([""])
    encrypted_pdf = _make_pdf_bytes(["Secret document"], password="secret")

    docs, skipped = load_uploaded_files(
        [
            ("policy.pdf", valid_pdf),
            ("scan.pdf", empty_pdf),
            ("locked.pdf", encrypted_pdf),
            ("broken.pdf", b"not a valid pdf"),
            ("archive.zip", b"PK\x03\x04"),
        ]
    )

    assert len(docs) == 1
    assert docs[0].metadata["source"] == "policy.pdf"
    assert docs[0].text == "Annual subscription includes cloud backups."
    assert skipped == [
        "scan.pdf (empty)",
        "locked.pdf (encrypted PDF)",
        "broken.pdf (corrupt or unreadable PDF)",
        "archive.zip (unsupported file type)",
    ]


def test_rag_service_retrieves_across_txt_md_and_pdf(tmp_path):
    (tmp_path / "shipping.txt").write_text("Standard shipping takes 5 business days.", encoding="utf-8")
    (tmp_path / "returns.md").write_text("## Refunds\nFull refunds apply within 30 days.", encoding="utf-8")
    (tmp_path / "warranty.pdf").write_bytes(_make_pdf_bytes(["Hardware warranty covers battery defects for 2 years."]))

    service = RAGService(data_directory=str(tmp_path), llm_provider=_MockLLM())
    assert service.get_stats()["document_count"] == 3

    res_pdf = service.ask("Does the hardware warranty cover battery defects?", top_k=1)
    assert res_pdf.sources == ["warranty.pdf"]

    service.clear_memory()
    res_md = service.ask("How many days for full refunds?", top_k=1)
    assert res_md.sources == ["returns.md"]

    service.clear_memory()
    res_txt = service.ask("How long does standard shipping take?", top_k=1)
    assert res_txt.sources == ["shipping.txt"]
