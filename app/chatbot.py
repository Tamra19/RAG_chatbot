import os
import sys
from dotenv import load_dotenv

# Import our custom RAG modules
from documents.loader import DirectoryLoader
from documents.chunker import TextChunker
from retrieval.vectorizer import Vectorizer
from retrieval.index import VectorIndex
from generation.gemini import GeminiProvider
from memory.conversation_memory import ConversationMemory

class RAGChatbot:
    """
    The master class that ties together ingestion, chunking, retrieval, 
    memory, and generation into a cohesive command-line application.
    """
    def __init__(self, data_directory: str = "sample_data"):
        load_dotenv()
        if not os.environ.get("GEMINI_API_KEY"):
            print("===========================================================")
            print(" ERROR: GEMINI_API_KEY environment variable is missing.")
            print(" Please create a .env file with your API key to run this.")
            print("===========================================================")
            sys.exit(1)
            
        print("Initializing Chatbot... Please wait while we read the documents.")
        
        # 1. Document Ingestion
        loader = DirectoryLoader(data_directory)
        docs = loader.load()
        if not docs:
            print(f"Warning: No documents found in {data_directory}. The bot won't know anything!")
            
        # 2. Chunking (500 chars, 80 overlap)
        chunker = TextChunker(chunk_size=500, overlap=80)
        chunks = chunker.chunk_documents(docs)
        
        # 3. Vectorization & FAISS Index Building (using max 50 dimensions)
        vectorizer = Vectorizer(target_dimensions=50)
        self.index = VectorIndex(vectorizer=vectorizer)
        
        if chunks:
            self.index.build_index(chunks)
            print(f"Index built successfully with {len(chunks)} text chunks.")
        
        # 4. Generation & Memory Configuration
        self.llm = GeminiProvider()
        self.memory = ConversationMemory(max_turns=4)
        
        # We store the previous user query to help FAISS find relevant context 
        # for short follow-up questions (e.g., "What is the time limit?").
        self.previous_query = ""

    def run(self):
        """Starts the interactive CLI loop."""
        print("\n=================================================")
        print("    Welcome to the Custom RAG AI Chatbot!")
        print("    Ask questions about your sample documents.")
        print("    Type 'exit' or 'quit' to end the session.")
        print("    Type 'clear' to reset conversation memory.")
        print("=================================================\n")
        
        while True:
            try:
                user_input = input("You: ").strip()
            except (KeyboardInterrupt, EOFError):
                break
                
            if not user_input:
                continue
                
            if user_input.lower() in ['exit', 'quit']:
                print("\nGoodbye!")
                break
                
            if user_input.lower() == 'clear':
                self.memory.clear()
                self.previous_query = ""
                print("\n[Conversation memory cleared.]\n")
                continue

            self._handle_turn(user_input)
            
    def _handle_turn(self, user_input: str):
        """Processes a single user query through the entire RAG pipeline."""
        
        # Combine current query with the previous query to give FAISS context for follow-ups
        if self.previous_query:
            search_query = f"{self.previous_query} {user_input}"
        else:
            search_query = user_input
            
        # 1. Retrieve the top 3 most relevant chunks
        results = self.index.search(search_query, top_k=3)
        context = "\n\n---\n\n".join([doc.text for doc, _ in results])
        
        # 2. Retrieve Conversation History
        history_str = self.memory.get_history_string()
        
        # 3. Generate Answer
        print("Assistant: [Thinking...]")
        answer = self.llm.generate_answer(query=user_input, context=context, history=history_str)
        
        # Overwrite the [Thinking...] text
        print(f"\rAssistant: {answer}")
        
        # 4. Provide transparency by listing the source files used
        if results:
            sources = list(set([doc.metadata.get("source", "Unknown") for doc, _ in results]))
            print(f"  [Sources consulted: {', '.join(sources)}]\n")
        
        # 5. Update Memory State
        self.memory.add_interaction(user_input, answer)
        self.previous_query = user_input

if __name__ == "__main__":
    bot = RAGChatbot()
    bot.run()
