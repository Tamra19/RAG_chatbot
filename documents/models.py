from dataclasses import dataclass, field
from typing import Dict

@dataclass
class Document:
    """
    Represents a piece of text and its associated metadata.
    This will represent both full documents initially, 
    and later, smaller chunks of documents.
    """
    text: str
    metadata: Dict[str, str] = field(default_factory=dict)
