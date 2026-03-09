import os
import uuid
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv
import google.generativeai as genai

from embeddings import build_vector_store, retrieve_chunks

load_dotenv()

app = Flask(__name__, static_folder="static")
CORS(app)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY not set in environment")

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel("gemini-1.5-flash")

sessions = {}
MAX_HISTORY = 5

build_vector_store("docs.json")


def build_prompt(chunks, history, question):
    context_blocks = []
    for i, chunk in enumerate(chunks, 1):
        context_blocks.append(f"[{i}] ({chunk['title']})\n{chunk['content']}")
    context_text = "\n\n".join(context_blocks) if context_blocks else "No relevant context found."

    system_prompt = f"""You are a helpful customer support assistant. Answer the user's question using ONLY the context provided below. Do not make up information. If the context does not contain enough information to answer, say so clearly.

Context from knowledge base:
{context_text}

Rules:
- Only use information from the context above
- Be concise and direct
- If you cannot answer from the context, say "I don't have enough information to answer that."
- Do not mention that you are using a context or knowledge base"""

    history_text = ""
    for pair in history[-MAX_HISTORY:]:
        history_text += f"User: {pair['user']}\nAssistant: {pair['assistant']}\n\n"

    full_prompt = f"{system_prompt}\n\n{history_text}User: {question}\nAssistant:"
    return full_prompt


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json()
    if not data:
        return jsonify({"error": "Invalid JSON body"}), 400

    session_id = data.get("sessionId", "").strip()
    message = data.get("message", "").strip()

    if not session_id:
        return jsonify({"error": "sessionId is required"}), 400
    if not message:
        return jsonify({"error": "message is required"}), 400
    if len(message) > 2000:
        return jsonify({"error": "message too long (max 2000 chars)"}), 400

    if session_id not in sessions:
        sessions[session_id] = []

    history = sessions[session_id]
    chunks = retrieve_chunks(message, top_k=3)

    if not chunks:
        fallback = "I don't have enough information in my knowledge base to answer that question. Please try asking something else or contact support directly."
        history.append({"user": message, "assistant": fallback})
        return jsonify({
            "reply": fallback,
            "tokensUsed": 0,
            "retrievedChunks": 0
        })

    full_prompt = build_prompt(chunks, history, message)

    try:
        response = model.generate_content(
            full_prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=0.2,
                max_output_tokens=512,
            )
        )
        reply_text = response.text
        tokens_used = response.usage_metadata.total_token_count if response.usage_metadata else 0

    except Exception as e:
        error_msg = str(e)
        if "API_KEY" in error_msg or "invalid" in error_msg.lower():
            return jsonify({"error": "Invalid API key"}), 401
        elif "quota" in error_msg.lower() or "rate" in error_msg.lower():
            return jsonify({"error": "Rate limit exceeded, please try again later"}), 429
        elif "timeout" in error_msg.lower() or "deadline" in error_msg.lower():
            return jsonify({"error": "Request timed out, please try again"}), 504
        else:
            return jsonify({"error": f"API error: {error_msg}"}), 502

    history.append({"user": message, "assistant": reply_text})

    return jsonify({
        "reply": reply_text,
        "tokensUsed": tokens_used,
        "retrievedChunks": len(chunks),
        "similarityScores": [c["score"] for c in chunks]
    })


@app.route("/api/session/new", methods=["POST"])
def new_session():
    session_id = str(uuid.uuid4())
    sessions[session_id] = []
    return jsonify({"sessionId": session_id})


@app.route("/api/session/clear", methods=["POST"])
def clear_session():
    data = request.get_json()
    session_id = data.get("sessionId", "")
    if session_id in sessions:
        sessions[session_id] = []
    return jsonify({"status": "cleared"})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
