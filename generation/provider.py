from abc import ABC, abstractmethod

class LLMProvider(ABC):
    """
    Abstract base class for Language Model providers.
    By enforcing this interface, we ensure our RAG system isn't 
    tightly coupled to one specific AI company (like Google or OpenAI).
    """
    
    @abstractmethod
    def generate_answer(self, query: str, context: str, history: str = "") -> str:
        """
        Generates an answer based on the user's query, retrieved context, and conversation history.
        """
        pass
