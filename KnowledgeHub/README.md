# KnowledgeHub

A local FastAPI service for searching synthetic motor-insurance documents, answering from cited passages, and preparing claims for human review. Claim outcomes are preliminary; the application does not settle claims.

## Setup and run (Linux/macOS)

Run these commands from the KnowledgeHub project root (the directory containing `requirements.txt` and `pyproject.toml`):

~~~bash
cd ~/Desktop/CODEs/code_Practice/Incremental_Project/KnowledgeHub
python3.11 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

~~~

Python 3.10 or newer is supported. Set `GEMINI_API_KEY` in `.env` to enable Gemini answers and embeddings. Keep the API key private.

Build/update the persistent Chroma index from the supplied PDFs, from the project root with the virtual environment activated:

~~~bash
python scripts/ingest_all.py
~~~

Start the API from the project root, with the virtual environment activated:

~~~bash
python -m uvicorn knowledgehub.api.main:app --app-dir src --reload
~~~

Open the interactive API documentation at [FastAPI docs](http://127.0.0.1:8000/docs).

The application defaults to hybrid search. For keyword-only search without Gemini, set SEARCH_MODE=bm25 and skip indexing. Dense and hybrid retrieval and generated answers require a configured Gemini key.

## Frontend (Streamlit)

The Streamlit UI (`streamlit_app.py` and `frontend/`) runs against the FastAPI backend. Keep the FastAPI server running in one terminal (`http://127.0.0.1:8000`), then start Streamlit in a second terminal from the `KnowledgeHub` project root.

Linux/macOS (`bash`):

~~~bash
source venv/bin/activate
python -m streamlit run streamlit_app.py
~~~

Windows (`PowerShell`):

~~~powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run streamlit_app.py
~~~

Then open the app in your browser (typically [http://localhost:8501](http://localhost:8501)).

- **Backend URL:** Defaults to `http://127.0.0.1:8000`. Set the `KNOWLEDGEHUB_API_URL` environment variable or update **FastAPI Backend URL** in the Streamlit sidebar if your API runs elsewhere.
- **No Gemini key / no vector index:** In **Knowledge & Policy Search**, expand **Retrieval & Metadata Filters**, choose `bm25` as the search mode, and enable **Passages only (skip LLM answer)**.
- **Workspaces:** **Knowledge & Policy Search** (conversational RAG with citations and filters), **Claims & Assessment** (claim lookup, evidence downloads, preliminary LangGraph reports), **Human Review Queue** (submit reports and record approve/reject decisions), and **Cases & Audit Trail** (review status summary and event logs).

## API

The local demo API does not require authentication.

- GET /health - application liveness.
- POST /knowledge/query or POST /conversation - search and answer. Supports mode (bm25, dense, hybrid), top_k, source_types, filename, page and metadata filters. Set passages_only: true to skip generation.
- GET /claims/{claim_id} - fetch an existing claim by ID.
- POST /claims/{claim_id}/preliminary-assessment - generate and persist a preliminary report.
- GET /reviews/generated-reports - list generated reports.
- POST /reviews/{review_id}/submit - submit a saved report for human review.
- GET /reviews/pending and GET /reviews/cases - list pending and tracked reviews.
- POST /reviews/{review_id}/decision - record reviewer approval or rejection with remarks.
- GET /claims/{claim_id}/evidence - list any existing evidence files; GET /claims/{claim_id}/evidence/{index} downloads one.

Example keyword-only query:

~~~powershell
$body = @{ question = "What photographs are required?"; mode = "bm25"; passages_only = $true; top_k = 3 } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/knowledge/query -Method Post -ContentType "application/json" -Body $body
~~~

## API and notebooks

The API exposes document RAG, claim lookup and evidence retrieval, preliminary assessments, and human-review endpoints. The Streamlit UI (`streamlit_app.py` and `frontend/`) provides a browser workspace over these endpoints. Both the API and UI are intentionally unauthenticated local demos; document retrieval is not role-filtered. Search uses the catalogued PDFs in [data/raw](data/raw/). Run [the ingestion script](scripts/ingest_all.py) to sync the vector index with that corpus and remove stale passages. See the [project overview](PROJECT_OVERVIEW.md) for the project structure.

The application includes PDF loading, configurable chunking, Gemini embeddings, persistent Chroma, BM25/dense/hybrid RRF retrieval, optional metadata filtering, conversational RAG, claim lookup and saved preliminary reports,multi-agent orchestration, a human-review queue, SQLite workflow checkpoints and audit events, FastAPI, and a Streamlit frontend. It excludes container deployment, retrieval caching, knowledge-graph search, reranking.

Install optional notebook packages only when needed:

~~~powershell
.\.venv\Scripts\python -m pip install -r requirements-notebooks.txt
~~~

- [Day 32](notebooks/day_32_ingestion_and_basic_rag.ipynb): PDF ingestion, chunking, embeddings, and basic RAG.
- [Day 33](notebooks/day_33_retrieval_and_evaluation.ipynb): compare BM25, dense, hybrid, and cross-encoder-reranked results for one golden question, with Precision@k, Recall@k, and MRR shown in the notebook.
- [Days 36-37](notebooks/day_36_37_claim_review.ipynb): notebook-only coordinator/specialist pattern and human review.
- [Day 40](notebooks/day_40_scorecard.ipynb): evaluate hybrid retrieval across the full golden question set and grade generated answers against golden facts and expected abstentions. Save the aggregate and per-question report to `data/evaluation/hybrid_scorecard.csv`.


## Configuration and data

.env.example lists settings for Gemini models, chunk size and overlap, and retrieval mode. The sample corpus and synthetic records live in data/; the persistent Chroma index, submitted evidence files, applications, and review checkpoints live in storage/. BM25 retrieval without an index reads the local PDFs directly. Scanned PDFs are not OCR-processed.
