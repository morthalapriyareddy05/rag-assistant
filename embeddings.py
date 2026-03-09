import json
import numpy as np
import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

SIMILARITY_THRESHOLD = 0.6
CHUNK_SIZE = 400  # tokens approx (words)

vector_store = []


def chunk_text(text, chunk_size=CHUNK_SIZE):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def get_embedding(text):
    result = genai.embed_content(
        model="models/text-embedding-004",
        content=text,
        task_type="retrieval_document"
    )
    return result["embedding"]


def get_query_embedding(text):
    result = genai.embed_content(
        model="models/text-embedding-004",
        content=text,
        task_type="retrieval_query"
    )
    return result["embedding"]


def cosine_similarity(a, b):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def build_vector_store(docs_path="docs.json"):
    global vector_store
    vector_store = []

    with open(docs_path, "r") as f:
        docs = json.load(f)

    raw_chunks = []
    for doc in docs:
        chunks = chunk_text(doc["content"])
        for chunk in chunks:
            raw_chunks.append({"title": doc["title"], "content": chunk})

    print(f"[RAG] Generating embeddings for {len(raw_chunks)} chunks via Gemini API...")

    for item in raw_chunks:
        embedding = get_embedding(item["content"])
        vector_store.append({
            "title": item["title"],
            "content": item["content"],
            "embedding": embedding
        })
        print(f"  ✓ Embedded: {item['title']}")

    print(f"[RAG] Vector store ready: {len(vector_store)} chunks, embedding dim: {len(vector_store[0]['embedding'])}")


def retrieve_chunks(query, top_k=3):
    if not vector_store:
        return []

    query_vec = get_query_embedding(query)

    scored = []
    for item in vector_store:
        score = cosine_similarity(query_vec, item["embedding"])
        scored.append((score, item))

    scored.sort(key=lambda x: x[0], reverse=True)

    results = []
    for score, item in scored[:top_k]:
        if score >= SIMILARITY_THRESHOLD:
            results.append({
                "title": item["title"],
                "content": item["content"],
                "score": round(score, 4)
            })

    return results
