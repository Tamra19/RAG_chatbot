from pathlib import Path
from typing import Iterable, List, Optional, Tuple
from .models import Document


def create_document_from_text(source: str, raw_text: str) -> Optional[Document]:
    """
    Normalizes whitespace in raw text and wraps it in a Document.
    Returns None if the text is empty after cleaning.
    """
    clean_text = " ".join(raw_text.split())
    if not clean_text:
        return None
    return Document(text=clean_text, metadata={"source": source})


def load_uploaded_files(
    files: Iterable[Tuple[str, bytes]],
) -> Tuple[List[Document], List[str]]:
    """
    Decodes in-memory uploaded files (filename, raw_bytes) into Documents.
    Returns (loaded_documents, skipped_filenames).
    """
    documents: List[Document] = []
    skipped: List[str] = []

    for filename, raw_bytes in files:
        try:
            raw_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            try:
                raw_text = raw_bytes.decode("latin-1")
            except UnicodeDecodeError:
                skipped.append(f"{filename} (unsupported encoding)")
                continue

        doc = create_document_from_text(filename, raw_text)
        if doc is None:
            skipped.append(f"{filename} (empty)")
            continue
        documents.append(doc)

    return documents, skipped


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
            
        # Support .txt and .md files in directory loading
        file_paths = sorted(
            list(self.directory_path.glob("*.txt")) + list(self.directory_path.glob("*.md"))
        )
        for file_path in file_paths:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    raw_text = f.read()
                    doc = create_document_from_text(file_path.name, raw_text)
                    if doc is not None:
                        documents.append(doc)
            except Exception as e:
                print(f"Failed to load {file_path.name}: {e}")
                
        return documents
