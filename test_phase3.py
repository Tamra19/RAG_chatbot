from documents.models import Document
from documents.chunker import TextChunker

def main():
    # 1. Create a large fake document (600 characters)
    # 200 'A's, 200 'B's, and 200 'C's
    long_text = ("A" * 200) + ("B" * 200) + ("C" * 200)
    dummy_doc = Document(text=long_text, metadata={"source": "alphabet_soup.txt"})
    
    print(f"Original document length: {len(dummy_doc.text)} characters.")
    
    # 2. Initialize our chunker
    chunk_size = 500
    overlap = 80
    chunker = TextChunker(chunk_size=chunk_size, overlap=overlap)
    
    # 3. Perform chunking
    chunks = chunker.chunk_documents([dummy_doc])
    
    print(f"Chunk size: {chunk_size}, Overlap: {overlap}")
    print(f"Total chunks generated: {len(chunks)}\n")
    
    # 4. Display results
    for chunk in chunks:
        print(f"--- Chunk {chunk.metadata['chunk_index']} ---")
        print(f"Length: {len(chunk.text)} characters")
        print(f"Metadata: {chunk.metadata}")
        # Print a small preview of the beginning and end of the chunk
        preview = f"{chunk.text[:30]} ... {chunk.text[-30:]}"
        print(f"Text Preview: {preview}\n")

if __name__ == "__main__":
    main()
