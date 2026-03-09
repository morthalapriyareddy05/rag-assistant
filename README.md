# RAG Chat Assistant

A production-style GenAI chat assistant powered by Retrieval-Augmented Generation (RAG) using Google Gemini API (free tier).

## Architecture

```
User Query
    │
    ▼
[Gemini Embedding API]
  models/text-embedding-004 (task_type: retrieval_query)
    │
    ▼
[Vector Store] ← docs.json embedded at startup
  Cosine Similarity Search (768-dim dense vectors)
    │
    ▼
[Top-K Retrieval] (threshold: 0.6, top 3 chunks)
    │
    ▼
[Prompt Builder]
  system = retrieved context chunks + grounding rules
  messages = history (last 5 pairs) + user question
    │
    ▼
[Gemini 1.5 Flash] (temperature=0.2)
    │
    ▼
[Structured JSON Response] → Frontend
```

## RAG Workflow

1. **Ingestion** — `docs.json` is loaded at startup; each document is split into ~400-word chunks
2. **Embedding** — Each chunk is embedded using `models/text-embedding-004` (Gemini Embedding API) with `task_type=retrieval_document`, producing 768-dimensional dense vectors
3. **Storage** — Vectors stored in memory as a list of dicts (no external DB required)
4. **Query Embedding** — User query is embedded with `task_type=retrieval_query` for asymmetric retrieval
5. **Similarity Search** — Cosine similarity computed between query vector and all stored chunk vectors
6. **Threshold Filter** — Chunks with similarity < 0.6 are discarded; if none qualify, a safe fallback is returned
7. **Context Injection** — Top-3 chunks injected into the system prompt with source titles
8. **Generation** — Gemini 1.5 Flash generates a grounded answer using only the retrieved context

## Embedding Strategy

Uses **Google's `text-embedding-004` model** — a state-of-the-art dense embedding model that produces 768-dimensional semantic vectors. Unlike TF-IDF or keyword matching, these embeddings capture **semantic meaning**, enabling retrieval based on intent, not just word overlap.

- Document chunks use `task_type=retrieval_document`
- User queries use `task_type=retrieval_query`
- This asymmetric approach is optimized for question-answering over documents

## Similarity Search

Cosine similarity: `dot(a, b) / (|a| * |b|)`. Scale-invariant and ideal for dense embedding vectors. Threshold set to **0.6** (appropriate for dense semantic embeddings — much higher than TF-IDF thresholds).

## Prompt Design

- System prompt contains retrieved chunks labeled `[1] (Title)`, `[2] (Title)`, etc.
- Explicit grounding rules prevent hallucination: *"Only use information from the context above"*
- Last 5 conversation pairs included as history for multi-turn coherence
- Temperature set to **0.2** for factual, consistent responses
- If no chunks pass the threshold, a safe fallback is returned without calling the LLM

## Project Structure

```
rag-assistant/
├── app.py              # Flask backend, API routes, LLM integration
├── embeddings.py       # Gemini Embedding API, vector store, cosine similarity
├── docs.json           # Knowledge base (10 documents)
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
├── .gitignore          # Excludes .env from git
└── static/
    └── index.html      # Chat UI frontend
```

## Setup Instructions

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd rag-assistant

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your Gemini API key
cp .env.example .env
# Edit .env and set: GEMINI_API_KEY=your_key_here

# 4. Run the server
python app.py

# 5. Open in browser
# http://localhost:5000
```

## Get a Free Gemini API Key

1. Visit https://aistudio.google.com/app/apikey
2. Sign in with your Google account
3. Click **Create API Key**
4. Paste it into your `.env` file

No credit card required. Free tier: 15 requests/min, 1500 requests/day.

## API Reference

### POST `/api/chat`

**Request:**
```json
{
  "sessionId": "abc123",
  "message": "How do I reset my password?"
}
```

**Response:**
```json
{
  "reply": "You can reset your password from Settings > Security...",
  "tokensUsed": 312,
  "retrievedChunks": 3,
  "similarityScores": [0.8821, 0.7643, 0.6112]
}
```

### POST `/api/session/new`
Creates and returns a new session ID.

### POST `/api/session/clear`
Clears conversation history for the given session.

## Error Handling

| Scenario | HTTP Code | Response |
|---|---|---|
| Invalid/missing API key | 401 | `{"error": "Invalid API key"}` |
| Rate limit exceeded | 429 | `{"error": "Rate limit exceeded..."}` |
| Request timeout | 504 | `{"error": "Request timed out..."}` |
| Other API error | 502 | `{"error": "API error: ..."}` |
| Invalid request body | 400 | `{"error": "..."}` |
| No relevant context found | 200 | Safe fallback message, `retrievedChunks: 0` |
