"""Open a local Chroma index using Gemini embeddings."""

from google.genai.types import HttpOptions, HttpRetryOptions

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from knowledgehub.config.settings import EMBEDDING_MODEL, STORAGE_DIR, get_gemini_api_key


class GeminiEmbeddings(GoogleGenerativeAIEmbeddings):
    def _build_config(self, **options):
        config = super()._build_config(**options)
        config.http_options = HttpOptions(timeout=30000, retry_options=HttpRetryOptions(
            attempts=3, initial_delay=0.5, max_delay=2, http_status_codes=[408, 429, 500, 502, 503, 504]))
        return config


def open_vector_store() -> Chroma:
    embeddings = GeminiEmbeddings(
        model=EMBEDDING_MODEL, client_args={'timeout': 30}, google_api_key=get_gemini_api_key()
    )
    return Chroma(
        collection_name="knowledgehub_claims_pdf",
        persist_directory=str(STORAGE_DIR / "basic_rag"),
        embedding_function=embeddings,
    )


def sync_index(index: Chroma, chunks: list[Document]) -> int:
    """Upsert the current corpus, then remove chunks no longer present."""
    old_ids = set(index.get(include=[])["ids"])
    current_ids = index.add_documents(chunks) if chunks else []
    stale_ids = old_ids.difference(current_ids)
    if stale_ids:
        index.delete(ids=sorted(stale_ids))
    return len(stale_ids)
