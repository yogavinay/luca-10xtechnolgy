"""
LUCA - Voice-Enabled AI Assistant for 10X Technologies
=======================================================
Powered by:
  - Ollama (Mistral) for LLM inference
  - OpenAI Whisper for speech-to-text (ASR)
  - pyttsx3 for text-to-speech (TTS)

Identity enforced via few-shot prefix injection (NO system prompt).
"""

import requests
import json
import sys
import warnings
import numpy as np

warnings.filterwarnings("ignore")

# ===========================================================================
# IDENTITY PREFIX - Few-shot examples (Constraint 1 & 6)
# NO system prompt. Identity comes from demonstration only.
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

# ===========================================================================
# OLLAMA CONFIG (Constraint 2)
# ===========================================================================

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "mistral"

# ===========================================================================
# LLM QUERY - with few-shot identity prefix
# ===========================================================================

def build_prompt(user_input):
    """Build the full prompt with identity prefix. No system role used."""
    return IDENTITY_PREFIX + "Human: " + user_input + "\nLUCA:"


def query_luca(user_input):
    """Send user input to Ollama with few-shot identity prefix.
    
    The prompt is sent entirely in the 'prompt' field.
    There is NO 'system' field - identity comes from few-shot examples.
    """
    prompt = build_prompt(user_input)

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False
    }

    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", "").strip()
    except requests.exceptions.ConnectionError:
        return (
            "[Error] Cannot connect to Ollama. "
            "Make sure Ollama is running: ollama serve"
        )
    except requests.exceptions.Timeout:
        return "[Error] Ollama request timed out. The model may be loading."
    except Exception as e:
        return f"[Error] LLM query failed: {e}"

# ===========================================================================
# ASR MODULE - Whisper (Constraint 3)
# ===========================================================================

_whisper_model = None

def get_whisper_model():
    """Lazy-load whisper model on first use."""
    global _whisper_model
    if _whisper_model is None:
        import whisper
        print("[LUCA] Loading Whisper ASR model (base)...")
        _whisper_model = whisper.load_model("base")
        print("[LUCA] Whisper model loaded.")
    return _whisper_model


def record_audio(duration=5, samplerate=16000):
    """Record audio from microphone."""
    import sounddevice as sd
    print(f"[LUCA] Listening for {duration} seconds...")
    audio = sd.rec(
        int(duration * samplerate),
        samplerate=samplerate,
        channels=1,
        dtype="float32"
    )
    sd.wait()
    print("[LUCA] Recording complete.")
    return audio.flatten()


def transcribe(audio_array):
    """Transcribe audio using Whisper."""
    model = get_whisper_model()
    result = model.transcribe(audio_array, fp16=False)
    return result["text"].strip()

# ===========================================================================
# TTS MODULE - pyttsx3 (Constraint 4)
# ===========================================================================

_tts_engine = None

def get_tts_engine():
    """Lazy-load pyttsx3 engine on first use."""
    global _tts_engine
    if _tts_engine is None:
        import pyttsx3
        _tts_engine = pyttsx3.init()
        # Optional: adjust speech rate
        rate = _tts_engine.getProperty("rate")
        _tts_engine.setProperty("rate", rate - 30)
    return _tts_engine


def speak(text):
    """Speak text aloud using pyttsx3."""
    try:
        engine = get_tts_engine()
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        print(f"[LUCA] TTS error: {e}")

# ===========================================================================
# DUAL INTERACTION MODES (Constraint 5)
# ===========================================================================

BANNER = r"""
  _     _   _  ____    _    
 | |   | | | |/ ___|  / \   
 | |   | | | | |     / _ \  
 | |___| |_| | |___ / ___ \ 
 |_____|_____|\____/_/   \_\

  Voice-Enabled AI Assistant
  by 10X Technologies
  
  Commands: type 'exit', 'quit', or 'bye' to end.
"""


def run_voice_mode():
    """Voice conversation loop (Mode A)."""
    print("\n[LUCA] Voice mode activated. Speak after the prompt.")
    print("[LUCA] Say 'exit', 'quit', or 'bye' to stop.\n")

    # Pre-load models
    get_whisper_model()

    while True:
        try:
            audio = record_audio(duration=5)
            user_input = transcribe(audio)
            print(f"\n  You said: {user_input}")

            if not user_input or user_input.strip() == "":
                print("[LUCA] No speech detected. Try again.")
                continue

            if user_input.lower().strip(" .!?") in ["exit", "quit", "bye"]:
                farewell = "Goodbye! This is LUCA from 10X Technologies signing off."
                print(f"\n  LUCA: {farewell}")
                speak(farewell)
                break

            response = query_luca(user_input)
            print(f"\n  LUCA: {response}")
            speak(response)

        except KeyboardInterrupt:
            farewell = "Goodbye! This is LUCA from 10X Technologies signing off."
            print(f"\n\n  LUCA: {farewell}")
            speak(farewell)
            break


def run_text_mode():
    """Text interaction loop (Mode B)."""
    print("\n[LUCA] Text mode activated. Type your message below.")
    print("[LUCA] Type 'exit', 'quit', or 'bye' to stop.\n")

    while True:
        try:
            user_input = input("  You: ").strip()

            if not user_input:
                continue

            if user_input.lower().strip(" .!?") in ["exit", "quit", "bye"]:
                farewell = "Goodbye! This is LUCA from 10X Technologies signing off."
                print(f"\n  LUCA: {farewell}")
                speak(farewell)
                break

            response = query_luca(user_input)
            print(f"\n  LUCA: {response}\n")
            speak(response)

        except (KeyboardInterrupt, EOFError):
            farewell = "Goodbye! This is LUCA from 10X Technologies signing off."
            print(f"\n\n  LUCA: {farewell}")
            speak(farewell)
            break


def main():
    """Main entry point with mode selection."""
    print(BANNER)

    # Check Ollama connectivity
    print("[LUCA] Checking Ollama connection...")
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        r.raise_for_status()
        models = [m["name"] for m in r.json().get("models", [])]
        if any(OLLAMA_MODEL in m for m in models):
            print(f"[LUCA] Ollama is running. Model '{OLLAMA_MODEL}' found.")
        else:
            print(f"[LUCA] WARNING: Model '{OLLAMA_MODEL}' not found.")
            print(f"[LUCA] Available models: {models}")
            print(f"[LUCA] Run: ollama pull {OLLAMA_MODEL}")
    except Exception:
        print("[LUCA] WARNING: Cannot connect to Ollama at localhost:11434")
        print("[LUCA] Make sure Ollama is running: ollama serve")
        print("[LUCA] Then pull a model: ollama pull mistral")

    # Mode selection
    print("\n  Select interaction mode:")
    print("    (v) Voice - speak to LUCA using your microphone")
    print("    (t) Text  - type messages to LUCA")
    print()

    mode = input("  Enter mode (v/t): ").strip().lower()

    if mode == "v":
        run_voice_mode()
    elif mode == "t":
        run_text_mode()
    else:
        print("[LUCA] Invalid mode. Defaulting to text mode.")
        run_text_mode()

    print("\n[LUCA] Session ended. Thank you!\n")


if __name__ == "__main__":
    main()
