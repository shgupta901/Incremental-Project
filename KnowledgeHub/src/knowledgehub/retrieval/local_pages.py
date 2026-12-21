from knowledgehub.config.settings import DATA_DIR
from knowledgehub.ingestion.loaders import load_documents
from knowledgehub.ingestion.chunking import chunk_documents


def local_chunks():
    pages = load_documents(DATA_DIR)
    return chunk_documents(pages)


def matches(metadata, filters):
    if not filters:
        return True
    if "$and" in filters:
        return all(matches(metadata, term) for term in filters["$and"])
    field, value = next(iter(filters.items()))
    if isinstance(value, dict):
        return metadata.get(field) in value["$in"]
    return metadata.get(field) == value
