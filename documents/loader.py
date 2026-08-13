import os
from pathlib import Path
from typing import List
from .models import Document

class DirectoryLoader:
    """
    Loads text documents from a given directory.
    """
    def __init__(self, directory_path: str):
        self.directory_path = Path(directory_path)

    def load(self) -> List[Document]:
        documents = []
        if not self.directory_path.exists():
            print(f"Warning: Directory {self.directory_path} does not exist.")
            return documents
            
        # For this phase, we only support .txt files
        for file_path in self.directory_path.glob("*.txt"):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    # Read the text and perform basic cleaning
                    raw_text = f.read()
                    
                    # Clean the text by normalizing whitespace 
                    # (removes excess newlines, tabs, and spaces)
                    clean_text = " ".join(raw_text.split())
                    
                    if not clean_text:
                        continue  # Edge case: skip completely empty documents
                        
                    # Store source metadata
                    metadata = {
                        "source": file_path.name
                    }
                    
                    doc = Document(text=clean_text, metadata=metadata)
                    documents.append(doc)
            except Exception as e:
                print(f"Failed to load {file_path.name}: {e}")
                
        return documents
