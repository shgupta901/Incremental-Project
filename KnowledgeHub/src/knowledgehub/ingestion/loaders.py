"""Load catalogued PDF pages with their document metadata."""

import json
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader


def load_documents(data_dir: Path) -> list[Document]:
    catalog = data_dir / "metadata" / "document_metadata.json"
    records = json.loads(catalog.read_text(encoding="utf-8"))
    if not records:
        raise ValueError(f"Empty document catalog: {catalog}")

    documents = []
    document_ids = set()
    for record in records:
        document_id = record["document_id"]
        if document_id in document_ids:
            raise ValueError(f"Duplicate document ID in catalog: {document_id}")
        document_ids.add(document_id)

        # The dataset pack's rag_documents directory is stored as data/raw here.
        source = Path(record["file_pdf"]).relative_to("rag_documents")
        metadata = {
            key: value for key, value in record.items()
            if key not in ("file_pdf", "file_txt_mirror") and value is not None
        }
        path = data_dir / "raw" / source
        documents.extend(read_pages(path, {**metadata, "source": source.as_posix(),
                                        "filename": source.name}))
    return documents


def read_pages(pdf, metadata):
    pages = []
    for number, page in enumerate(PdfReader(pdf).pages, start=1):
        text = page.extract_text().replace("\x7f", "-").strip()
        if text:
            pages.append(Document(page_content=text, metadata={**metadata, "page": number}))
    if not pages:
        raise ValueError("PDF has no readable text.")
    return pages
