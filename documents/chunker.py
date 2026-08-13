from typing import List
from .models import Document

class TextChunker:
    """
    Splits larger documents into smaller, overlapping chunks of text.
    """
    def __init__(self, chunk_size: int = 500, overlap: int = 80):
        if overlap >= chunk_size:
            raise ValueError("Overlap must be strictly less than chunk_size.")
            
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Takes a list of Documents and returns a new list of chunked Documents.
        """
        chunked_docs = []
        
        for doc in documents:
            text = doc.text
            text_length = len(text)
            
            # Edge case: skip empty documents
            if text_length == 0:
                continue
            
            # If the text is shorter than the chunk size, no splitting is needed
            if text_length <= self.chunk_size:
                new_meta = doc.metadata.copy()
                new_meta["chunk_index"] = 0
                chunked_docs.append(Document(text=text, metadata=new_meta))
                continue
                
            start = 0
            chunk_index = 0
            
            while start < text_length:
                end = start + self.chunk_size
                chunk_text = text[start:end]
                
                # Copy original metadata and add chunk-specific info
                new_meta = doc.metadata.copy()
                new_meta["chunk_index"] = chunk_index
                
                chunked_docs.append(Document(text=chunk_text, metadata=new_meta))
                
                # Move the start pointer forward, but step back by the overlap amount
                # so the end of the current chunk is repeated at the start of the next chunk
                start += (self.chunk_size - self.overlap)
                chunk_index += 1
                
        return chunked_docs
