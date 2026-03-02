# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Required `.env` file in the project root:
```
GEMINI_API_KEY=your_gemini_api_key
HF_API_TOKEN=your_huggingface_token   # only needed for image.py
```

## Running the Applications

```bash
python app.py      # Chatbot UI at http://localhost:5000
python image.py    # Image generator UI at http://localhost:7860
```

There are no test, lint, or build commands configured in this project.

## Architecture

This project has two independent applications:

**`app.py` — Flask Chatbot**
- Single-file Flask app with three routes: `GET /` (serves UI), `POST /chat`, `POST /clear`
- Uses Google Gemini (`gemini-flash-latest`) via `google-generativeai`
- Conversation history is stored in a **global in-memory list** (`conversation_history`) — it resets on server restart and is shared across all browser sessions
- The Gemini API is called with a manually constructed plain-text prompt (not the native multi-turn chat API), prepending a system instruction each time
- Frontend is a single template at `templates/index.html` using vanilla JS `fetch`

**`image.py` — Gradio Image Generator**
- Standalone Gradio app with no connection to `app.py`
- Uses Hugging Face `InferenceClient` (cloud inference, no local GPU required)
- Supports 5 Stable Diffusion model variants selectable at runtime
- Handles HF free-tier rate limits with user-facing error messages

## Key Constraints

- `conversation_history` is a module-level global — not thread-safe and not per-user. Any change to multi-user support requires replacing this with session-based or database storage.
- `requirements.txt` only covers `app.py` dependencies. `image.py` requires `gradio` and `huggingface_hub`, which must be installed separately.
