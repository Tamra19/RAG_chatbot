import io
import re
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from pypdf import PdfReader
from pypdf.errors import PdfReadError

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


def _decode_text_bytes(raw_bytes: bytes) -> str:
    """Decodes text bytes trying UTF-8 (with optional BOM) before Latin-1."""
    try:
        return raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw_bytes.decode("latin-1")


def clean_markdown_text(raw_text: str) -> str:
    """
    Strips common Markdown formatting syntax while preserving readable prose,
    link labels, code contents, and snake_case identifiers.
    """
    text = raw_text
    # Remove fenced code block markers while preserving the code body
    text = re.sub(r"```[a-zA-Z0-9_-]*(?:\r?\n)?", "", text)
    # Convert images and links to their readable labels
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Remove Markdown table separator rows and horizontal rules
    text = re.sub(r"(?m)^\s*\|?[\s:-]+\|[\s|:-]*$", " ", text)
    text = re.sub(r"(?m)^\s*([-*_])\1{2,}\s*$", " ", text)
    # Remove line-leading headings, blockquotes, and list markers
    text = re.sub(r"(?m)^\s{0,3}(?:#{1,6}\s+|>\s*|[-*+]\s+|\d+\.\s+)", "", text)
    # Replace table column pipes and inline code/bold/italic markers
    text = text.replace("|", " ").replace("`", "")
    text = re.sub(r"\*{1,3}([^*\n]+?)\*{1,3}", r"\1", text)
    text = re.sub(r"(?<!\w)_{1,2}([^_\n]+?)_{1,2}(?!\w)", r"\1", text)
    return text


def _extract_txt_text(raw_bytes: bytes) -> str:
    return _decode_text_bytes(raw_bytes)


def _extract_md_text(raw_bytes: bytes) -> str:
    return clean_markdown_text(_decode_text_bytes(raw_bytes))


def _extract_pdf_text(raw_bytes: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
    except PdfReadError as err:
        raise ValueError("corrupt or unreadable PDF") from err

    if reader.is_encrypted:
        # Some PDFs use an empty owner password that still permits reading
        try:
            decrypted = reader.decrypt("")
        except Exception as err:
            raise ValueError("encrypted PDF") from err
        if not decrypted:
            raise ValueError("encrypted PDF")

    pages_text: List[str] = []
    for page in reader.pages:
        try:
            extracted = page.extract_text() or ""
        except Exception:
            extracted = ""
        if extracted.strip():
            pages_text.append(extracted)

    return "\n".join(pages_text)


TEXT_EXTRACTORS: Dict[str, Callable[[bytes], str]] = {
    ".txt": _extract_txt_text,
    ".md": _extract_md_text,
    ".pdf": _extract_pdf_text,
}

SUPPORTED_EXTENSIONS = tuple(TEXT_EXTRACTORS.keys())


def extract_document_from_bytes(
    filename: str, raw_bytes: bytes
) -> Tuple[Optional[Document], Optional[str]]:
    """
    Extracts text from raw file bytes according to file extension (.txt, .md, .pdf)
    and returns (Document, None) on success or (None, skip_reason) on failure/empty.
    """
    ext = Path(filename).suffix.lower()
    extractor = TEXT_EXTRACTORS.get(ext)
    if extractor is None:
        return None, f"{filename} (unsupported file type)"

    try:
        raw_text = extractor(raw_bytes)
    except UnicodeDecodeError:
        return None, f"{filename} (unsupported encoding)"
    except ValueError as err:
        return None, f"{filename} ({err})"
    except Exception as err:
        return None, f"{filename} (read error: {err})"

    doc = create_document_from_text(filename, raw_text)
    if doc is None:
        return None, f"{filename} (empty)"

    return doc, None


def load_uploaded_files(
    files: Iterable[Tuple[str, bytes]],
) -> Tuple[List[Document], List[str]]:
    """
    Parses in-memory uploaded files (filename, raw_bytes) into Documents.
    Supports .txt, .md, and .pdf files.
    Returns (loaded_documents, skipped_filenames).
    """
    documents: List[Document] = []
    skipped: List[str] = []

    for filename, raw_bytes in files:
        doc, skip_reason = extract_document_from_bytes(filename, raw_bytes)
        if doc is not None:
            documents.append(doc)
        elif skip_reason is not None:
            skipped.append(skip_reason)

    return documents, skipped


class DirectoryLoader:
    """
    Loads .txt, .md, and .pdf documents from a given directory.
    """

    def __init__(self, directory_path: str):
        self.directory_path = Path(directory_path)

    def load(self) -> List[Document]:
        documents: List[Document] = []
        if not self.directory_path.exists():
            print(f"Warning: Directory {self.directory_path} does not exist.")
            return documents

        file_paths = sorted(
            (
                p
                for p in self.directory_path.iterdir()
                if p.is_file() and p.suffix.lower() in TEXT_EXTRACTORS
            ),
            key=lambda p: p.name,
        )

        for file_path in file_paths:
            try:
                raw_bytes = file_path.read_bytes()
            except Exception as err:
                print(f"Failed to load {file_path.name}: {err}")
                continue

            doc, skip_reason = extract_document_from_bytes(file_path.name, raw_bytes)
            if doc is not None:
                documents.append(doc)
            elif skip_reason and "(empty)" not in skip_reason:
                print(f"Skipped {skip_reason}")

        return documents
