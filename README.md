# Aquatic Species Identifier Project

Identify aquatic animal species from uploaded images using Agentic AI pipeline, not a simple classification model.

## Features
- Upload aquatic animal images and get species predictions (with explanation, confidence, type, habitat)
- Agent pipeline reasoning, not simple CNN
- Modular, extensible codebase (FastAPI + HTML/JS frontend)
- 30+ species in local JSON database
- Ready for enhanced vision models (CLIP/VIT/LLaVA)

## Folder Structure
```
main.py              # FastAPI backend
agent.py             # Agent multi-step logic
agent_tools.py       # Tool bridge for the LLM controller
agentic_controller.py# ReAct-style LLM agent orchestration
llm_client.py        # Thin wrapper around Ollama chat API
vision_model.py      # Wrapper for vision model
species.json         # Database of species
frontend/index.html  # Simple upload UI
README.md            # This file
```

## Setup Instructions
### 1. Requirements
- Python 3.8+
- pip install fastapi uvicorn pillow
- (Optional for local vision models: torch, transformers)

### 2. (Optional) Enable LLM-Powered Agentic Mode
The backend now supports a local LLM controller powered by Ollama + Llama (default `llama3.2:3b`, optional `llama3.1:8b` for richer reasoning).

1. Install [Ollama](https://ollama.com/download) and ensure the service is running.
2. Pull the default lightweight model (`llama3.2:3b`); optionally grab `llama3.1:8b` for richer reasoning:
   ```
   ollama pull llama3.2:3b
   # optional higher-quality model:
   ollama pull llama3.1:8b
   ```
3. Keep the Ollama service listening on the default port `11434`.

### 3. Start the FastAPI Backend
```bash
pip install fastapi uvicorn
uvicorn main:app --reload
```

### 4. Run the Frontend
- Open `frontend/index.html` in your browser
- Ensure backend is running at http://localhost:8000

### 5. Add Vision Model
- By default, vision_model.py is a stub. Integrate CLIP/VIT for real matching.

## API (Swagger UI)
- Documentation available at http://localhost:8000/docs

### `/upload` (POST)
- Accepts: multipart/form-data (file: image)
- Returns: JSON
```
{
  "species": "...",
  "scientific_name": "...",
  "confidence": 0-100,
  "explanation": "...",
  "habitat": "...",
  "type": "fish/turtle/shark/crab/..."
}
```

## Project Architecture
- **main.py**: FastAPI server, request routing.
- **agent.py**: Agent class, feature extraction, matching, ranking, result and error handling.
- **vision_model.py**: Stub for CLIP/VIT. Replace with real vision backbone as needed.
- **species.json**: Flat JSON DB of aquatic species.
- **frontend/index.html**: HTML/JS upload and results display.

## Improvements & Extensions
- Integrate CLIP or ViT for real vision features (see vision_model.py)
- Add more species and enhance database fields
- Upgrade frontend to React
- Dockerize for deployment
- Add authentication for more advanced features

## License
MIT
