# 📄 Enterprise Policy & SOP Assistant (Hybrid RAG)

A production-oriented Retrieval-Augmented Generation (RAG) application that enables users to upload complex PDF documents (such as legal statutes, HR handbooks, and technical manuals) and ask grounded questions with exact page-level citations.

## 🏗️ Architecture & Key Features

* **Hybrid Search (Semantic + Keyword):** Combines dense vector embeddings (**ChromaDB** + `gemini-embedding-001`) with sparse keyword matching (**BM25Okapi**) merged via **Reciprocal Rank Fusion (RRF)** to accurately retrieve both conceptual answers and exact section/code references.
* **Hallucination Guardrails:** Enforces strict JSON structured outputs using **Pydantic** schemas (`response_schema`), low temperature (`0.1`), and mandatory page citations—refusing to answer when information is absent from the source PDF.
* **API Batching & Rate-Limit Resilience:** Automatically slices large multi-hundred-page documents into compliant API batches and paces requests to prevent `429 RESOURCE_EXHAUSTED` quota errors on free-tier endpoints.
* **Clean Decoupled Design:** Separates the core retrieval/generation engine (`rag_engine.py`) from the interactive **Streamlit** frontend (`app.py`).

## 🛠️ Tech Stack

* **Language & Package Manager:** Python 3.11+, `uv`
* **LLM & Embeddings:** Google GenAI SDK (`gemini-3.5-flash-lite`, `gemini-embedding-001`)
* **Vector Database & Search:** ChromaDB, `rank-bm25`
* **Validation & UI:** Pydantic, `pypdf`, Streamlit

## 🚀 Quickstart

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd enterprise-hybrid-rag
   ```

2. **Install dependencies with `uv`:**
   ```bash
   uv sync
   ```

3. **Configure your API key:**
   Create a `.env` file in the project root:
   ```env
   GEMINI_API_KEY=your_google_ai_studio_api_key
   ```

4. **Run the application:**
   ```bash
   uv run streamlit run app.py
   ```

## 🧠 Engineering Challenges Solved

* **Exact Clause Retrieval vs. Semantic Drift:** Pure vector search often confuses similarly worded sections in long legal documents (e.g., Malaysia's Employment Act 1955). Implementing Reciprocal Rank Fusion (RRF) across BM25 and ChromaDB rankings significantly improved precision on exact section lookups.
* **Large Document Ingestion Limits:** Resolved Gemini API batch-size caps (`100` texts/request) and per-minute rate limits during 100+ page PDF indexing by implementing chunk batching and rate-limit pacing.
