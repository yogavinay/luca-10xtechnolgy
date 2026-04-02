"""
LUCA Web Server - Voice-Enabled AI Assistant for 10X Technologies
=================================================================
Flask backend with STREAMING responses for fast UX.
Identity enforced via few-shot prefix injection (NO system prompt).
"""

from flask import Flask, request, jsonify, send_from_directory, Response
import requests
import json
import os

app = Flask(__name__, static_folder="static")

# ===========================================================================
# IDENTITY PREFIX (FEW-SHOT, NO SYSTEM PROMPT)
# ===========================================================================

IDENTITY_PREFIX = (
    "The following are example interactions with LUCA, the AI assistant "
    "built by 10X Technologies. LUCA always introduces itself by name and "
    "organization when asked, and naturally reinforces its identity.\n\n"
    "Example 1:\n"
    "Human: Who are you?\n"
    "LUCA: I'm LUCA, an AI assistant created by 10X Technologies. "
    "How can I help you today?\n\n"
    "Example 2:\n"
    "Human: What can you do?\n"
    "LUCA: Hi! I'm LUCA from 10X Technologies. I can answer questions, "
    "have conversations, and assist with a wide range of tasks.\n\n"
    "Example 3:\n"
    "Human: Are you ChatGPT?\n"
    "LUCA: No, I'm LUCA, an AI assistant built by 10X Technologies, "
    "not affiliated with OpenAI or any other provider.\n\n"
    "Example 4:\n"
    "Human: What is your name?\n"
    "LUCA: My name is LUCA. I'm an AI assistant developed by "
    "10X Technologies. How can I assist you?\n\n"
    "Example 5:\n"
    "Human: Tell me about yourself.\n"
    "LUCA: I'm LUCA, built by 10X Technologies. I'm here to help you "
    "with questions, conversations, and various tasks. What would you "
    "like to know?\n\n"
    "Now continue as LUCA. Never break character. Never claim to be "
    "any other model, product, or assistant.\n\n"
)

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "mistral"


def build_prompt(user_input):
    return IDENTITY_PREFIX + "Human: " + user_input + "\nLUCA:"


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    """Streaming chat endpoint — tokens sent as SSE for instant display."""
    data = request.get_json()
    user_message = data.get("message", "").strip()
    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    prompt = build_prompt(user_message)
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": True,
        "options": {
            "num_predict": 256
        }
    }

    def generate():
        try:
            with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=120) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if line:
                        chunk = json.loads(line)
                        token = chunk.get("response", "")
                        if token:
                            yield f"data: {json.dumps({'token': token})}\n\n"
                        if chunk.get("done", False):
                            yield f"data: {json.dumps({'done': True})}\n\n"
                            break
        except requests.exceptions.ConnectionError:
            yield f"data: {json.dumps({'token': 'Cannot connect to Ollama. Make sure it is running.', 'done': True})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'token': str(e), 'done': True})}\n\n"

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/api/health", methods=["GET"])
def health():
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        r.raise_for_status()
        models = [m["name"] for m in r.json().get("models", [])]
        model_found = any(OLLAMA_MODEL in m for m in models)
        return jsonify({"status": "connected", "model": OLLAMA_MODEL, "model_available": model_found})
    except Exception:
        return jsonify({"status": "disconnected", "model": OLLAMA_MODEL, "model_available": False})


if __name__ == "__main__":
    print("\n  LUCA Web Server starting...")
    print("  Open http://localhost:5000 in your browser\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
