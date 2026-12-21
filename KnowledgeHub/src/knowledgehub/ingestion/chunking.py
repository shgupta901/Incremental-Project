"""Split each source into small passages for retrieval."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


from knowledgehub.config.settings import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_documents(documents: list[Document], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    chunks = []
    for document in documents:
        document_id = document.metadata["document_id"]
        page = document.metadata["page"]
        parts = splitter.split_documents([document])
        for index, chunk in enumerate(parts, start=1):
            chunk.id = f"{document_id}-p{page}-chunk-{index}"
            chunks.append(chunk)
    return chunks
