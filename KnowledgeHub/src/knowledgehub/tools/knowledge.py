from knowledgehub.config.settings import SEARCH_MODE
from knowledgehub.ingestion.indexer import open_vector_store
from knowledgehub.retrieval.context import search_filters
from knowledgehub.retrieval.retriever import retrieve


def search_knowledge(query, source_types=None, top_k=5):
    filters = search_filters(source_types=source_types)
    index = None if SEARCH_MODE == "bm25" else open_vector_store()
    docs, _ = retrieve(index, query, mode=SEARCH_MODE, filters=filters, top_k=top_k)
    return [{"chunk_id": doc.id, "text": doc.page_content, **doc.metadata} for doc in docs]
