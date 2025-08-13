# COMP-377 Accessibility Agent

## Setup
cd comp377-ai-agent\Backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.template .env
# edit .env with your keys; choose EMBEDDINGS_PROVIDER=local|gemini|openai


## Build vector index (RAG)
# place .txt files in Backend\data
python -m src.rag.ingest


## Run the API
$env:PYTHONPATH = "src"
uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
- `GET /health`
- `POST /chat` → `{ sessionId: string, message: string }`
- `POST /ingest` (dev) → rebuilds FAISS index
- `GET /` → API overview
