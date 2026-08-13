import os
from google import genai
from .provider import LLMProvider

class GeminiProvider(LLMProvider):
    """
    Implementation of LLMProvider using Google's Gemini API.
    """
    def __init__(self, model_name: str = "gemini-2.5-flash"):
        # Never hard-code API keys. Always read from environment variables.
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable is missing.")
            
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

    def generate_answer(self, query: str, context: str) -> str:
        """
        Builds the prompt and calls the Gemini API to generate an answer.
        """
        # We construct a strict prompt instructing the LLM to rely ONLY on the context.
        # This is the primary defense against hallucination in RAG.
        prompt = f"""
You are a helpful customer support assistant. 
Please answer the user's question using ONLY the information provided in the Context below.
If the answer is not contained in the Context, say "I'm sorry, I don't have enough information to answer that."
Do not make up information.

Context:
{context}

User Question:
{query}
"""
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
            )
            return response.text
        except Exception as e:
            return f"Error communicating with Gemini API: {str(e)}"
