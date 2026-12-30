from dotenv import load_dotenv
from pypdf import PdfReader
import chromadb
from rank_bm25 import BM25Okapi
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
import time

load_dotenv()

client = genai.Client()
chroma_client = chromadb.PersistentClient(path="./chroma_db")

class RAGAnswer(BaseModel):
    answer: str = Field(description="Accurate answer based ONLY on the provided context.")
    citations: list[int] = Field(description="List of exact page numbers used to answer.")
    confidence: str = Field(description="High, Medium, or Low based on how well the context answers the question.")

def embed_texts(texts: list[str], batch_size: int = 80) -> list[list[float]]:
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        if i > 0:
            time.sleep(61)  # Wait 1 minute to respect Free Tier RPM (100/min)
        batch = texts[i : i + batch_size]
        response = client.models.embed_content(
            model="gemini-embedding-001",
            contents=batch,
        )
        all_embeddings.extend([e.values for e in response.embeddings])
    return all_embeddings

def ingest_pdf(pdf_path: str, collection_name: str = "company_docs") -> int:
    reader = PdfReader(pdf_path)
    try:
        chroma_client.delete_collection(collection_name)
    except Exception:
        pass
    collection = chroma_client.create_collection(name=collection_name)

    chunks, metadatas, ids = [], [], []
    chunk_id = 0

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        step = 650
        for i in range(0, len(text), step):
            chunk = text[i : i + 800].strip()
            if len(chunk) > 50:
                chunks.append(chunk)
                metadatas.append({"page": page_num})
                ids.append(f"chunk_{chunk_id}")
                chunk_id += 1

    if chunks:
        embeddings = embed_texts(chunks)
        collection.add(documents=chunks, embeddings=embeddings, metadatas=metadatas, ids=ids)
    
    return len(chunks)

def hybrid_retrieve(question: str, collection, top_k: int = 4) -> list[tuple[str, dict]]:
    """Combines Vector Search + BM25 Keyword Search using Reciprocal Rank Fusion (RRF)."""
    all_data = collection.get()
    all_docs = all_data["documents"]
    all_metas = all_data["metadatas"]
    all_ids = all_data["ids"]

    if not all_docs:
        return []

    # 1. Semantic Vector Search
    query_vec = embed_texts([question])[0]
    vec_results = collection.query(query_embeddings=[query_vec], n_results=min(top_k * 2, len(all_docs)))
    vec_ids = vec_results["ids"][0]

    # 2. Exact Keyword Search (BM25)
    tokenized_corpus = [doc.lower().split() for doc in all_docs]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_scores = bm25.get_scores(question.lower().split())
    ranked_bm25_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[: top_k * 2]
    bm25_ids = [all_ids[i] for i in ranked_bm25_indices]

    # 3. Reciprocal Rank Fusion (Merge both rankings cleanly)
    rrf_scores: dict[str, float] = {}
    for rank, doc_id in enumerate(vec_ids):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (60 + rank)
    for rank, doc_id in enumerate(bm25_ids):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (60 + rank)

    best_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]
    id_to_data = {doc_id: (doc, meta) for doc_id, doc, meta in zip(all_ids, all_docs, all_metas)}
    return [id_to_data[doc_id] for doc_id in best_ids]

def ask_question(question: str, collection_name: str = "company_docs") -> RAGAnswer:
    collection = chroma_client.get_or_create_collection(name=collection_name)
    retrieved = hybrid_retrieve(question, collection, top_k=4)

    if not retrieved:
        return RAGAnswer(answer="No documents indexed yet.", citations=[], confidence="Low")

    context_blocks = [f"[Page {meta['page']}]: {doc}" for doc, meta in retrieved]
    context_str = "\n\n---\n\n".join(context_blocks)

    prompt = f"""
    Answer the user's question using ONLY the context below.
    If the answer is not in the context, say "I cannot find this information in the uploaded document" and set confidence to Low.
    Cite the exact page numbers you used.

    CONTEXT:
    {context_str}

    QUESTION: {question}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=RAGAnswer,
            temperature=0.1,
        ),
    )
    return RAGAnswer.model_validate_json(response.text)
