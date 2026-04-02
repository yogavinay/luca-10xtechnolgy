# LUCA - Voice-Enabled AI Assistant

**LUCA** is a voice-enabled AI assistant built for **10X Technologies**, powered entirely by open-source, locally-running models.

## Architecture

| Component | Technology | Purpose |
|-----------|-----------|---------|
| LLM | Ollama + Mistral 7B | Text generation and conversation |
| ASR | OpenAI Whisper (base) | Speech-to-text from microphone |
| TTS | pyttsx3 | Text-to-speech output |
| Identity | Few-shot prefix injection | LUCA identity (no system prompt) |

## Prerequisites

1. **Python 3.9+**
2. **Ollama** - [Download from ollama.com](https://ollama.com)
3. **FFmpeg** - Required by Whisper for audio processing

## Setup

### 1. Install Ollama and pull the model

```bash
# Install Ollama from https://ollama.com
# Then pull the Mistral model:
ollama pull mistral

# Start the Ollama server (if not auto-started):
ollama serve
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Run LUCA

```bash
python luca.py
```

## Usage

On startup, choose your interaction mode:

- **(v) Voice Mode**: Speak to LUCA using your microphone. Whisper transcribes your speech, and LUCA responds with voice.
- **(t) Text Mode**: Type messages to LUCA in the terminal. Responses are printed and spoken aloud.

Type `exit`, `quit`, or `bye` to end the session.

## Identity Enforcement

LUCA's identity is enforced through **few-shot prefix injection** in the user prompt — NOT through a system prompt. Every API call includes example conversations demonstrating LUCA's identity, so the model naturally responds as LUCA from 10X Technologies.
