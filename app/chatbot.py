import sys

from app.rag_service import RAGService


class RAGChatbot:
    """
    Command-line interface wrapper around RAGService.
    """

    def __init__(self, data_directory: str = "sample_data"):
        print("Initializing Chatbot... Please wait while we read the documents.")
        try:
            self.service = RAGService(data_directory=data_directory)
        except ValueError as err:
            print("===========================================================")
            print(f" ERROR: {err}")
            print(" Please create a .env file with your API key to run this.")
            print("===========================================================")
            sys.exit(1)

        stats = self.service.get_stats()
        if stats["chunk_count"] == 0:
            print(f"Warning: No documents found in {data_directory}. The bot won't know anything!")
        else:
            print(f"Index built successfully with {stats['chunk_count']} text chunks.")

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

            if user_input.lower() in ["exit", "quit"]:
                print("\nGoodbye!")
                break

            if user_input.lower() == "clear":
                self.service.clear_memory()
                print("\n[Conversation memory cleared.]\n")
                continue

            self._handle_turn(user_input)

    def _handle_turn(self, user_input: str):
        """Processes a single user query through RAGService and prints output."""
        print("Assistant: [Thinking...]")
        try:
            response = self.service.ask(user_input)
        except RuntimeError as err:
            print(f"\rAssistant: {err}\n")
            return

        print(f"\rAssistant: {response.answer}")
        if response.sources:
            print(f"  [Sources consulted: {', '.join(response.sources)}]\n")


if __name__ == "__main__":
    bot = RAGChatbot()
    bot.run()
