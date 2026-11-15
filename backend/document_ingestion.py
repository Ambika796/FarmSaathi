"""Opt-in ingestion of local agricultural documents into a separate Chroma collection."""

import argparse
import hashlib
import json
import logging
import re
import unicodedata
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable, Sequence

from knowledge_store import ChromaDocumentStore
from database_paths import resolve_document_database_path


logger = logging.getLogger(__name__)
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".html", ".htm"}
DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 150
_BOILERPLATE_TAGS = {
    "aside",
    "footer",
    "form",
    "header",
    "nav",
    "noscript",
    "script",
    "style",
}
_VOID_TAGS = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}
_BOILERPLATE_HINTS = ("breadcrumb", "navigation", "navbar", "footer", "cookie")
_METADATA_FIELDS = (
    "source_url",
    "title",
    "organization",
    "language",
    "crop",
    "topic",
    "publication_date",
)


@dataclass(frozen=True)
class ExtractedDocument:
    text: str
    metadata: dict[str, str]


def _clean_string(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        value = ", ".join(str(item) for item in value)
    return re.sub(r"\s+", " ", str(value)).strip()


def normalize_text(text: str) -> str:
    """Normalize Unicode and line endings while retaining paragraph structure."""
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = text.replace("\u00ad", "")
    text = re.sub(r"(?<=\w)-\n(?=\w)", "", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    normalized: list[str] = []
    blank_pending = False
    for line in lines:
        if not line:
            blank_pending = bool(normalized)
            continue
        if blank_pending and normalized and normalized[-1] != "":
            normalized.append("")
        normalized.append(line)
        blank_pending = False
    return "\n".join(normalized).strip()


def _pdf_pages(path: Path) -> tuple[list[str], dict[str, str]]:
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise RuntimeError(
            "PDF ingestion requires pypdf. Install backend requirements first."
        ) from error

    try:
        reader = PdfReader(str(path))
        pages = [(page.extract_text() or "") for page in reader.pages]
        raw_metadata = reader.metadata or {}
    except Exception as error:
        raise ValueError(f"Could not extract PDF text from {path.name}.") from error

    metadata = {
        "title": _clean_string(raw_metadata.get("/Title")),
        "organization": _clean_string(raw_metadata.get("/Author")),
        "topic": _clean_string(raw_metadata.get("/Subject")),
        "language": _clean_string(raw_metadata.get("/Lang")),
        "source_url": _clean_string(raw_metadata.get("/Source")),
        "publication_date": _pdf_publication_date(raw_metadata),
    }
    return pages, metadata


def _pdf_publication_date(metadata: Any) -> str:
    for key in ("/CreationDate", "/ModDate"):
        value = _clean_string(metadata.get(key))
        match = re.match(r"^D:(\d{4})(\d{2})(\d{2})", value)
        if match:
            return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
    return ""


class _VisibleHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.metadata: dict[str, str] = {}
        self.parts: list[str] = []
        self._skip_stack: list[str] = []
        self._in_title = False
        self._title_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {key.casefold(): value or "" for key, value in attrs}
        tag = tag.casefold()
        if tag == "meta":
            name = (
                attributes.get("name")
                or attributes.get("property")
                or attributes.get("itemprop")
            ).casefold()
            content = _clean_string(attributes.get("content"))
            key_map = {
                "author": "organization",
                "publisher": "organization",
                "og:site_name": "organization",
                "dc.creator": "organization",
                "dcterms.creator": "organization",
                "organization": "organization",
                "og:title": "title",
                "dc.title": "title",
                "dcterms.title": "title",
                "og:url": "source_url",
                "date": "publication_date",
                "dc.date": "publication_date",
                "dcterms.issued": "publication_date",
                "datepublished": "publication_date",
                "article:published_time": "publication_date",
                "language": "language",
                "dc.language": "language",
                "dcterms.language": "language",
                "crop": "crop",
                "topic": "topic",
                "keywords": "topic",
            }
            if name in key_map and content:
                self.metadata.setdefault(key_map[name], content)
        if tag == "link" and attributes.get("rel", "").casefold() == "canonical":
            if attributes.get("href"):
                self.metadata.setdefault("source_url", _clean_string(attributes["href"]))
        if tag == "html" and attributes.get("lang"):
            self.metadata.setdefault("language", _clean_string(attributes["lang"]))

        classes = f"{attributes.get('id', '')} {attributes.get('class', '')}".casefold()
        is_boilerplate = tag in _BOILERPLATE_TAGS or any(
            hint in classes for hint in _BOILERPLATE_HINTS
        )
        if self._skip_stack:
            if tag not in _VOID_TAGS:
                self._skip_stack.append(tag)
            return
        if is_boilerplate:
            if tag not in _VOID_TAGS:
                self._skip_stack.append(tag)
            return
        if tag == "title":
            self._in_title = True
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self.parts.append("\n\n## ")
        elif tag in {"p", "div", "li", "br", "section", "article", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.casefold()
        if self._skip_stack:
            if tag in self._skip_stack:
                reverse_index = self._skip_stack[::-1].index(tag)
                del self._skip_stack[len(self._skip_stack) - reverse_index - 1 :]
            return
        if tag == "title" and self._in_title:
            self._in_title = False
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6", "p", "div", "li", "section", "article", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_stack:
            return
        cleaned = _clean_string(data)
        if not cleaned:
            return
        if self._in_title:
            self._title_parts.append(cleaned)
        else:
            self.parts.append(cleaned)


def _html_document(path: Path) -> ExtractedDocument:
    source = path.read_text(encoding="utf-8-sig", errors="replace")
    parser = _VisibleHTMLParser()
    parser.feed(source)
    parser.close()
    metadata = parser.metadata
    if parser._title_parts:
        metadata.setdefault("title", " ".join(parser._title_parts))
    body = normalize_text(" ".join(parser.parts))
    body = re.sub(r"(?<!\n)(## )", r"\n\1", body)
    return ExtractedDocument(body, metadata)


def _clean_pdf_pages(pages: Sequence[str]) -> list[str]:
    page_marker = re.compile(
        r"^\s*(?:page\s+\d+(?:\s+of\s+\d+)?|[-–—]\s*\d+\s*[-–—])\s*$",
        re.IGNORECASE,
    )
    return [
        "\n".join(
            line for line in page.splitlines() if not page_marker.fullmatch(line)
        )
        for page in pages
    ]


def _sidecar_metadata(path: Path) -> dict[str, str]:
    sidecar = path.with_suffix(".json")
    if not sidecar.is_file():
        return {}
    try:
        value = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid metadata sidecar: {sidecar.name}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Metadata sidecar must contain a JSON object: {sidecar.name}")
    unknown = set(value) - set(_METADATA_FIELDS)
    if unknown:
        logger.warning("Ignoring unsupported metadata fields in %s: %s", sidecar, sorted(unknown))
    return {
        key: _clean_string(value[key])
        for key in _METADATA_FIELDS
        if key in value and _clean_string(value[key])
    }


def extract_document(path: str | Path) -> ExtractedDocument:
    """Extract a local PDF, TXT, or HTML file and merge optional JSON metadata."""
    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Document does not exist: {source_path}")
    suffix = source_path.suffix.casefold()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported document type: {source_path.suffix}")

    metadata: dict[str, str] = {}
    if suffix == ".pdf":
        pages, metadata = _pdf_pages(source_path)
        text = "\n\n".join(_clean_pdf_pages(pages))
    elif suffix == ".txt":
        text = source_path.read_text(encoding="utf-8-sig", errors="replace")
    else:
        extracted = _html_document(source_path)
        text = extracted.text
        metadata = extracted.metadata

    metadata.update(_sidecar_metadata(source_path))
    metadata.setdefault("title", source_path.stem.replace("_", " "))
    normalized = normalize_text(text)
    if not normalized:
        raise ValueError(f"No readable text found in document: {source_path.name}")
    return ExtractedDocument(
        normalized,
        {key: _clean_string(value) for key, value in metadata.items()},
    )


def _split_oversized(text: str, limit: int) -> list[str]:
    pieces: list[str] = []
    remainder = text.strip()
    while len(remainder) > limit:
        boundary = remainder.rfind(" ", 0, limit + 1)
        if boundary < max(1, limit // 2):
            boundary = limit
        pieces.append(remainder[:boundary].strip())
        remainder = remainder[boundary:].strip()
    if remainder:
        pieces.append(remainder)
    return pieces


def _section_chunks(
    text: str,
    chunk_size: int,
    overlap: int,
) -> list[tuple[str, str]]:
    headings: list[tuple[str, list[str]]] = []
    heading = ""
    body: list[str] = []
    for line in text.splitlines():
        match = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", line)
        if match:
            if body or heading:
                headings.append((heading, body))
            heading = match.group(1).strip()
            body = []
        elif line.strip():
            body.append(line.strip())
        elif body and body[-1] != "":
            body.append("")
    if body or heading:
        headings.append((heading, body))
    if not headings:
        headings = [("", [text])]

    output: list[tuple[str, str]] = []
    for section_heading, lines in headings:
        prefix = f"## {section_heading}\n" if section_heading else ""
        body_text = "\n".join(lines).strip()
        budget = max(1, chunk_size - len(prefix))
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", body_text) if part.strip()]
        units: list[str] = []
        for paragraph in paragraphs:
            sentences = re.split(r"(?<=[.!?।])\s+", paragraph)
            for sentence in sentences:
                units.extend(_split_oversized(sentence, budget))
        if not units and section_heading:
            units.append(section_heading)

        section_chunks: list[str] = []
        current = ""
        for unit in units:
            candidate = f"{current} {unit}".strip()
            if current and len(candidate) > budget:
                section_chunks.append(current)
                current = unit
            else:
                current = candidate
        if current:
            section_chunks.append(current)

        prior_body = ""
        for index, value in enumerate(section_chunks):
            if index and overlap:
                value = f"{prior_body[-overlap:]} {value}".strip()
                value = value[-budget:]
            chunk_text = f"{prefix}{value}".strip()
            output.append((section_heading, chunk_text))
            prior_body = section_chunks[index]
    return output


def chunk_document(
    document: ExtractedDocument,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100 characters.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    content_hash = hashlib.sha256(document.text.encode("utf-8")).hexdigest()
    document_id = f"doc-{content_hash}"
    chunks = _section_chunks(document.text, chunk_size, overlap)
    records: list[dict[str, Any]] = []
    for index, (heading, text) in enumerate(chunks):
        chunk_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        record: dict[str, Any] = {
            "document_id": document_id,
            "document_hash": content_hash,
            "chunk_id": f"chunk-{hashlib.sha256(f'{document_id}:{index}:{chunk_hash}'.encode()).hexdigest()}",
            "chunk_index": index,
            "section_heading": heading,
            "text": text,
        }
        record.update({key: document.metadata.get(key, "") for key in _METADATA_FIELDS})
        records.append(record)
    return records


def discover_documents(paths: Iterable[str | Path]) -> list[Path]:
    documents: set[Path] = set()
    for value in paths:
        path = Path(value)
        if path.is_file():
            if path.suffix.casefold() not in SUPPORTED_EXTENSIONS:
                raise ValueError(f"Unsupported document type: {path}")
            documents.add(path.resolve())
        elif path.is_dir():
            documents.update(
                item.resolve()
                for item in path.rglob("*")
                if item.is_file() and item.suffix.casefold() in SUPPORTED_EXTENSIONS
            )
        else:
            raise FileNotFoundError(f"Input path does not exist: {path}")
    return sorted(documents)


def ingest_documents(
    paths: Iterable[str | Path],
    store: ChromaDocumentStore,
    model: Any,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> dict[str, int]:
    document_count = 0
    chunk_count = 0
    for path in discover_documents(paths):
        document = extract_document(path)
        records = chunk_document(document, chunk_size, overlap)
        embeddings = model.encode(
            [record["text"] for record in records],
            convert_to_tensor=False,
        )
        store.add_chunks(records, embeddings)
        document_count += 1
        chunk_count += len(records)
        logger.info("Ingested %s (%s chunks).", path.name, len(records))
    return {"documents": document_count, "chunks": chunk_count}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ingest local agricultural PDF, TXT, and HTML documents into ChromaDB."
    )
    parser.add_argument(
        "--input",
        required=True,
        action="append",
        help="Local file or directory to ingest; may be supplied more than once.",
    )
    parser.add_argument(
        "--db-path",
        required=True,
        help="ChromaDB directory. Explicitly choose the target; no default is used.",
    )
    parser.add_argument(
        "--model",
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        help="Locally cached Sentence Transformers model name or path.",
    )
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    arguments = parser.parse_args(argv)

    try:
        documents = discover_documents(arguments.input)
        if not documents:
            raise ValueError("No supported local PDF, TXT, or HTML documents were found.")
        target_path = Path(arguments.db_path).expanduser().resolve()
        if target_path == (Path(__file__).resolve().parent / "farmsaathi.db").resolve():
            raise ValueError("The ChromaDB path cannot be the SQLite conversation database.")
        target_path = resolve_document_database_path(
            target_path,
            require_existing=False,
        )

        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(arguments.model, local_files_only=True)
        store = ChromaDocumentStore(target_path)
        result = ingest_documents(
            documents,
            store,
            model,
            chunk_size=arguments.chunk_size,
            overlap=arguments.overlap,
        )
        print(
            f"Ingested {result['documents']} document(s), "
            f"processed {result['chunks']} chunk(s) into "
            f"{store.path.resolve()} ({store.COLLECTION_NAME})."
        )
        store.client.close()
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Ingestion failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
