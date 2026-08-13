import os
from dotenv import load_dotenv
from documents.loader import DirectoryLoader
from documents.chunker import TextChunker
from retrieval.vectorizer import Vectorizer
from retrieval.index import VectorIndex
from generation.gemini import GeminiProvider

def main():
    # Load environment variables from .env file
    load_dotenv()
    
    # Check for API key before running
    if not os.environ.get("GEMINI_API_KEY"):
        print("WARNING: GEMINI_API_KEY is not set in your environment or .env file.")
        print("Cannot test Gemini API connection. Please add your key to a .env file and run again.")
        return

    print("--- Phase 7: Gemini Integration ---\n")
    
    # 1. Setup Retrieval Pipeline
    print("Setting up retrieval pipeline...")
    loader = DirectoryLoader("sample_data")
    chunks = TextChunker(chunk_size=500, overlap=80).chunk_documents(loader.load())
    
    vectorizer = Vectorizer(target_dimensions=50)
    index = VectorIndex(vectorizer=vectorizer)
    index.build_index(chunks)
    
    # 2. Retrieve Relevant Chunks
    query = "How long does standard delivery take?"
    print(f"\nUser Query: '{query}'")
    
    results = index.search(query, top_k=2)
    
    # 3. Construct Context String
    # We join the text of all retrieved chunks together, separated by newlines
    context_text = "\n\n---\n\n".join([doc.text for doc, score in results])
    print(f"\nRetrieved {len(results)} chunks to use as context.")
    
    # 4. Generate Answer via Gemini
    print("\nSending Context and Query to Gemini Flash...")
    llm = GeminiProvider()
    answer = llm.generate_answer(query=query, context=context_text)
    
    print("\n================== GEMINI'S ANSWER ==================")
    print(answer)
    print("=====================================================")

if __name__ == "__main__":
    main()
