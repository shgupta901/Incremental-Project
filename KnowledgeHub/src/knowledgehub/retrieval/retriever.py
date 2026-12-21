"""Day 33: compare meaning, keywords, and the two rankings combined."""

import re

from knowledgehub.config.settings import CANDIDATES, RRF_K, SEARCH_MODE, TOP_K

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from knowledgehub.retrieval.local_pages import local_chunks, matches


def tokens(text):
    return re.findall(r"[\w-]+", text.lower())


def keyword_search(index, question, filters):
    rows = index.get(where=filters, include=["documents", "metadatas"])
    documents = []
    for chunk_id, text, metadata in zip(rows["ids"], rows["documents"], rows["metadatas"]):
        documents.append(Document(id=chunk_id, page_content=text, metadata=metadata))
    return rank_keywords(documents, question)


def rank_keywords(documents, question):
    if not documents:
        return []
    words = [tokens(doc.metadata["document_id"] + " " + doc.page_content) for doc in documents]
    scores = BM25Okapi(words).get_scores(tokens(question))
    ranked = sorted(zip(scores, documents), key=lambda pair: pair[0], reverse=True)
    return [doc for score, doc in ranked[:CANDIDATES]]


def fuse(dense, keywords):
    scores = {}
    documents = {}
    for ranking in [dense, keywords]:
        for rank, doc in enumerate(ranking, start=1):
            documents[doc.id] = doc
            scores[doc.id] = scores.get(doc.id, 0) + 1 / (RRF_K + rank)
    ordered_ids = sorted(scores, key=scores.get, reverse=True)
    return [documents[key] for key in ordered_ids[:CANDIDATES]]


def retrieve_dense(index, question, filters):
    return {"dense": index.similarity_search(question, k=CANDIDATES, filter=filters)}


def retrieve_bm25(index, question, filters):
    return {"bm25": keyword_search(index, question, filters)}


def retrieve_hybrid(index, question, filters):
    stages = retrieve_dense(index, question, filters) | retrieve_bm25(index, question, filters)
    stages["hybrid"] = fuse(stages["dense"], stages["bm25"])
    return stages


def retrieve(index, question, mode=SEARCH_MODE, source_types=None, top_k=TOP_K, filters=None):
    """Retrieve documents with dense, BM25, or reciprocal-rank-fused search."""
    if filters is None and source_types:
        filters = {"source_type": {"$in": source_types}}

    if index is None and mode == "bm25":
        documents = [doc for doc in local_chunks() if matches(doc.metadata, filters)]
        ranked = rank_keywords(documents, question)
        return ranked[:top_k], {"bm25": [doc.id for doc in ranked]}
    retrievers = {
        "dense": retrieve_dense,
        "bm25": retrieve_bm25,
        "hybrid": retrieve_hybrid,
    }
    stages = retrievers[mode](index, question, filters)
    rankings = {name: [doc.id for doc in docs] for name, docs in stages.items()}
    return stages[mode][:top_k], rankings
