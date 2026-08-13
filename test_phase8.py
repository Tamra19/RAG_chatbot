import os
from dotenv import load_dotenv
from documents.loader import DirectoryLoader
from documents.chunker import TextChunker
from retrieval.vectorizer import Vectorizer
from retrieval.index import VectorIndex
from generation.gemini import GeminiProvider
from memory.conversation_memory import ConversationMemory

def main():
    load_dotenv()
    if not os.environ.get("GEMINI_API_KEY"):
        print("WARNING: GEMINI_API_KEY is not set.")
        print("Cannot test Gemini API connection. Please add your key to .env and run again.")
        return

    print("--- Phase 8: Conversational Memory ---\n")
    
    loader = DirectoryLoader("sample_data")
    chunks = TextChunker(chunk_size=500, overlap=80).chunk_documents(loader.load())
    
    vectorizer = Vectorizer(target_dimensions=50)
    index = VectorIndex(vectorizer=vectorizer)
    index.build_index(chunks)
    
    llm = GeminiProvider()
    memory = ConversationMemory(max_turns=4)
    
    # --- Turn 1 ---
    query_1 = "What is the refund policy?"
    print(f"User: {query_1}")
    
    # Retrieval & Generation
    results_1 = index.search(query_1, top_k=2)
    context_1 = "\n".join([doc.text for doc, _ in results_1])
    answer_1 = llm.generate_answer(query_1, context_1, memory.get_history_string())
    
    print(f"Assistant: {answer_1}\n")
    # Save to memory
    memory.add_interaction(query_1, answer_1)
    
    # --- Turn 2 (Follow-up) ---
    query_2 = "What is the time limit?"
    print(f"User: {query_2}")
    
    # THE RAG MEMORY PROBLEM:
    # If we just search FAISS for "What is the time limit?", it has no idea what we are 
    # talking about because it lacks the word "refund".
    # A simple solution is to combine the current query with the previous query for FAISS search.
    search_query = f"{query_1} {query_2}" 
    
    results_2 = index.search(search_query, top_k=2)
    context_2 = "\n".join([doc.text for doc, _ in results_2])
    
    # But we only pass the original short query and the history to the LLM
    answer_2 = llm.generate_answer(query_2, context_2, memory.get_history_string())
    
    print(f"Assistant: {answer_2}\n")
    memory.add_interaction(query_2, answer_2)
    
    print("--- Current Memory State ---")
    print(memory.get_history_string())

if __name__ == "__main__":
    main()
