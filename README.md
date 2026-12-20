# LLM Cost Optimizer

LLM Cost Optimizer is a FastAPI gateway with a React dashboard for tracking model requests, cache hits, spend, and estimated savings. Sign in to view your usage and manage gateway API keys. A new account has no request history; the dashboard does not generate demo traffic.

## Run the dashboard locally

Use a clean checkout, Docker with Compose, and Python 3. Run these commands from the repository root. No model, Ollama installation, or paid provider key is needed to try the dashboard. The first Docker build downloads images and dependencies.

**1. Create a private development configuration.** This copies the example into a new, git-ignored `.env`, generates a random JWT signing secret for local login, and clears the example upstream key without printing any secrets:

```sh
python -c "from pathlib import Path; import secrets; template = Path('.env.example').read_text(encoding='utf-8'); Path('.env').open('x', encoding='utf-8').write(template.replace('JWT_SECRET_KEY=', 'JWT_SECRET_KEY=' + secrets.token_hex(32)).replace('sk-your-openai-key-here', ''))"
```

If your Python command is `python3`, use that instead. If `.env` already exists, the command stops without overwriting it. Keep your existing settings and ensure `JWT_SECRET_KEY` is nonempty; for this provider-free walkthrough leave `OPENAI_API_KEY` blank and `OPENAI_ENABLED=false` (the Compose default).

**2. Start the local stack.**

```sh
docker compose up --build -d
```

The backend applies its database migrations on startup. Open [readiness](http://localhost:8000/health/ready) and wait for `{"status":"ready","postgres":"ok","redis":"ok"}`. The separate [health endpoint](http://localhost:8000/health) only checks that the API responds. If readiness does not turn green, check `docker compose ps` and `docker compose logs backend`.

**3. Try the dashboard.** Open [Create your account](http://localhost:3000/register), register a local test account, and sign in. Open **API Keys** to manage keys, or return to **Overview** for usage and budget information. You don't need to make a chat request. If sign-in says “Authentication is not configured”, set a random `JWT_SECRET_KEY` in `.env` and run `docker compose up -d backend` to reload it.

The development stack publishes only loopback ports: dashboard `3000`, API `8000`, PostgreSQL `5432`, and Redis `6379`. To stop it, run `docker compose down`; the named data volumes are retained. This quickstart is for local development, not production deployment.

## Check the frontend without Docker

With Node.js 20 or newer, run the following from the repository root. Dependency installation needs a network connection on a fresh machine; the checks themselves use local fixtures and do not call an LLM or require a backend.

```sh
npm ci --prefix frontend
npm test --prefix frontend
npm run build --prefix frontend
```

For live UI development with the backend running on port 8000, use `npm run dev --prefix frontend` and open the URL Vite prints (normally `http://localhost:5173`).

## Optional: send model requests

The non-streaming gateway endpoint is `POST http://localhost:8000/v1/chat/completions`. It requires `Authorization: Bearer <gateway-api-key>` using a key created in the dashboard, **not** the dashboard login token or an upstream provider key. See the [local API docs](http://localhost:8000/docs) for the request schema.

A real completion needs a configured model provider: run a configured Ollama model locally, or explicitly enable and configure OpenAI for potentially billable calls. Neither is part of the dashboard walkthrough. Don't commit `.env` or share any generated keys.
