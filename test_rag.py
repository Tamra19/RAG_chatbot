import os
import pytest
import numpy as np

from documents.models import Document
from documents.loader import DirectoryLoader
from documents.chunker import TextChunker
from retrieval.vectorizer import Vectorizer
from retrieval.index import VectorIndex
from memory.conversation_memory import ConversationMemory
from generation.gemini import GeminiProvider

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
    provider = GeminiProvider(model_name="gemini-1.5-flash")
    
    # Should not crash the app, but return the API error text gracefully
    answer = provider.generate_answer("test query", "test context")
    assert "Error" in answer or "API_KEY_INVALID" in answer
