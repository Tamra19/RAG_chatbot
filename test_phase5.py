from documents.loader import DirectoryLoader
from documents.chunker import TextChunker
from retrieval.vectorizer import Vectorizer
from retrieval.index import VectorIndex

def main():
    # 1. Load and Chunk
    loader = DirectoryLoader("sample_data")
    docs = loader.load()
    
    chunker = TextChunker(chunk_size=500, overlap=80)
    chunks = chunker.chunk_documents(docs)
    
    # 2. Build the FAISS Index
    vectorizer = Vectorizer(target_dimensions=50)
    index = VectorIndex(vectorizer=vectorizer)
    
    print(f"Building index with {len(chunks)} chunks...")
    index.build_index(chunks)
    
    # 3. Search the Index
    # We use "Refunds" with exact capitalization here to ensure our basic TF-IDF matches it.
    query = "Tell me about Refunds and digital products."
    print(f"\nQuery: '{query}'")
    
    # Retrieve the top 2 closest chunks
    results = index.search(query, top_k=2)
    
    # 4. Display Results
    print("\n--- Search Results ---")
    for i, (doc, distance) in enumerate(results, 1):
        print(f"Rank {i}")
        print(f"Distance Score: {distance:.4f} (Lower distance = more similar)")
        print(f"Source Document: {doc.metadata['source']}")
        print(f"Text Preview: {doc.text[:70]}...\n")

if __name__ == "__main__":
    main()
