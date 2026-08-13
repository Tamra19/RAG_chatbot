from typing import List, Dict

class ConversationMemory:
    """
    Manages the short-term conversation history for the chatbot.
    Maintains a sliding window of the last N turns.
    """
    def __init__(self, max_turns: int = 4):
        # A "turn" consists of one user message and one assistant response.
        self.max_turns = max_turns
        self.history: List[Dict[str, str]] = []
        
    def add_interaction(self, user_message: str, assistant_message: str):
        """
        Records a single back-and-forth interaction.
        """
        self.history.append({
            "user": user_message,
            "assistant": assistant_message
        })
        
        # Keep only the last max_turns
        if len(self.history) > self.max_turns:
            # Remove the oldest interaction from the beginning of the list
            self.history.pop(0)

    def get_history_string(self) -> str:
        """
        Formats the current history into a string that can be injected into the LLM prompt.
        """
        if not self.history:
            return "No previous conversation history."
            
        lines = []
        for turn in self.history:
            lines.append(f"User: {turn['user']}")
            lines.append(f"Assistant: {turn['assistant']}")
            
        return "\n".join(lines)
        
    def clear(self):
        """Resets the memory."""
        self.history = []
