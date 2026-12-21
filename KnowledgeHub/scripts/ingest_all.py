"""Build or refresh the local index from the catalogued PDF corpus."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from knowledgehub.config.settings import DATA_DIR
from knowledgehub.ingestion.chunking import chunk_documents
from knowledgehub.ingestion.indexer import open_vector_store, sync_index
from knowledgehub.ingestion.loaders import load_documents


def main():
    documents = load_documents(DATA_DIR)
    chunks = chunk_documents(documents)
    removed = sync_index(open_vector_store(), chunks)
    print(f"Indexed {len(chunks)} chunks. Removed {removed} stale chunks.")


if __name__ == "__main__":
    main()
