from documents.loader import DirectoryLoader
from documents.chunker import TextChunker
from retrieval.vectorizer import Vectorizer
import numpy as np

def main():
    # 1. Load and chunk our real sample documents
    loader = DirectoryLoader("sample_data")
    docs = loader.load()
    
    chunker = TextChunker(chunk_size=500, overlap=80)
    chunks = chunker.chunk_documents(docs)
    
    chunk_texts = [c.text for c in chunks]
    print(f"Total chunks to vectorize: {len(chunk_texts)}\n")
    
    # 2. Initialize and Fit the Vectorizer
    vectorizer = Vectorizer(target_dimensions=50)
    vectorizer.fit(chunk_texts)
    
    # 3. Transform the chunks into vectors
    vectors = vectorizer.transform(chunk_texts)
    
    # 4. Inspect the results
    print(f"Vector matrix shape: {vectors.shape}")
    print(f"Data type: {vectors.dtype}")
    print("\nPreview of the first chunk's vector (first 5 dimensions):")
    print(vectors[0][:5])
    
    # 5. Transform a new user query using the same fitted vectorizer
    query = "What is the refund policy?"
    query_vector = vectorizer.transform([query])
    
    print(f"\nQuery vector shape: {query_vector.shape}")
    print("Preview of the query vector (first 5 dimensions):")
    print(query_vector[0][:5])

if __name__ == "__main__":
    main()
