# LLM Cost Optimizer

An AI-powered middleware platform designed to help applications reduce LLM API expenses through semantic caching, smart model routing, token usage tracking, and cost analytics.

## Phase 1 Scope (Project Foundation)

- Modular FastAPI backend skeleton (`/health` endpoint, Pydantic settings, async SQLAlchemy session setup)
- PostgreSQL (`pgvector/pgvector:pg16`) + Redis (`redis:7-alpine`) Docker Compose stack
- React + Vite + TypeScript + Tailwind CSS + Lucide React + Recharts dark-mode SaaS dashboard shell with clearly labeled placeholder overview data

## Quickstart

### 1. Environment Setup

```powershell
Copy-Item .env.example .env
```

### 2. Run with Docker Compose

```powershell
docker compose up --build -d
```

- **Backend API**: `http://localhost:8000/health`
- **Frontend Dashboard**: `http://localhost:3000`

### 3. Local Frontend Development

```powershell
cd frontend
npm install
npm run dev
```

### 4. Local Backend Development

```powershell
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

## Chat Completions API (Phase 3.3)

`POST /v1/chat/completions` provides a non-streaming OpenAI-compatible endpoint backed by `OpenAIProviderAdapter`.

- **Request**:
  ```json
  {
    "model": "gpt-4o-mini",
    "messages": [{ "role": "user", "content": "What is the capital of Japan?" }],
    "temperature": 0.2,
    "max_tokens": 256,
    "stream": false
  }
  ```
- **Response**: OpenAI-compatible `chat.completion` JSON with `model`, `choices`, and `usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`).
- **API Key Requirement**: A real `OPENAI_API_KEY` is required **only** for live upstream calls; all automated `pytest` tests use `httpx.MockTransport` and do not call OpenAI.
- **Security & Limits**:
  - **Localhost-only Docker ports**: `docker-compose.yml` binds all published ports (`127.0.0.1:8000`, `3000`, `5432`, `6379`) to loopback so LAN devices cannot reach the stack.
  - **1 MB HTTP request body limit**: `MaxBodySizeMiddleware` (`MAX_REQUEST_BODY_BYTES`, default `1048576`) rejects oversized `Content-Length` or chunked requests with `413 Payload Too Large` before JSON parsing.
  - **Production auth pending**: Client API key authentication and rate limiting are not implemented yet. Access to `POST /v1/chat/completions` is restricted to local development (`APP_ENV` in `development`, `test`, `local`) and fails closed with `403` in `production`. Production deployment still requires proper client authentication and rate limiting.
