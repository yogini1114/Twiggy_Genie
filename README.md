# Twiggy Genie — Python + FastAPI Edition

Complete, standalone **Python + FastAPI + SQLite + Streamable HTTP MCP** implementation of **Twiggy Genie** (India AI Open Round 2).

Includes:
- **120 seeded restaurants**, **3,000 dishes** (`R001`–`R120`, `D0001`–`D3000`), and **40 sample intents** bundled in `data/`.
- **Per-user auth & SQLite isolation** (`scrypt` salted password hashes, HMAC-SHA256 bearer tokens, parameterized SQL, token revocation).
- **Required eval contract**: `POST /api/eval/token` creates a fresh user with `{ diet, allergens, city, budget }` and returns `{ token }`.
- **Streamable HTTP MCP server** at `/mcp` (`POST` JSON-RPC 2.0, `GET` SSE keepalive, `DELETE`), 14 typed tools, strict bearer auth.
- **Code-enforced guardrails** in `app/rules.py` and `app/mcp_tools.py`: closed kitchens blocked, city mismatch blocked, allergen & diet violations blocked, single-restaurant cart, 5-minute single-use `confirmation_id` owned by the user, `> ₹2,000` requires `confirm_high_value: true`, and prompt-injection sentence filtering on restaurant descriptions.
- **Gemini Interactions API agent** (`app/agent.py`, `gemini-helium`) + **Voice STT/TTS** (`app/voice.py`, `gemini-3.5-transcribe` & `gemini-3.8-flash-lite-tts` on `v1beta`) supporting English, Hinglish, and Hindi.
- **Standalone Web UI** served from `static/index.html` (safe DOM rendering via `textContent`).

---

## Quick Start (Local)

```bash
cd python_backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add GEMINI_API_KEY for live chat & voice
uvicorn app.main:app --reload --port 8000
```

Open `http://127.0.0.1:8000` (Demo account: `ananya@twiggy.local` / `TwiggyDemo!2026`).

---

## Get a Test Token & Call `/mcp`

```bash
TOKEN=$(curl -s -X POST http://127.0.0.1:8000/api/eval/token \
  -H "Content-Type: application/json" \
  -d '{"diet":"veg","allergens":["peanut"],"city":"Bengaluru","budget":500}' | python -c "import sys,json; print(json.load(sys.stdin)['token'])")

curl -X POST http://127.0.0.1:8000/mcp \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
```

---

## Run Tests & Evaluations

Unit + contract test suite (pure Python stdlib, no external packages required):
```bash
python3 -m unittest discover -s tests -v
```

Live HTTP evaluation runner against `POST /api/eval/token` + `POST /mcp`:
```bash
python evaluate.py --url http://127.0.0.1:8000 --count 30 --out eval_report.json
```

### Measured Results (`run_eval_suite`, 30 intents, `mcp_deterministic`)

| Metric | Value |
| --- | --- |
| Task success | **30 / 30 (100.0%)** |
| Constraint violations | **0** |
| Avg tool calls / intent | **3.03** |
| Avg latency / intent | **60.9 ms** |
| Total suite latency | **1,827 ms** |
| Estimated LLM cost | **$0.0000** (deterministic MCP contract mode) |

Unit tests: **10 / 10 passed** (`python3 -m unittest discover -s python_backend/tests -v`).

---

## Deploy with Docker (Render / Railway / Cloud Run)

```bash
cd python_backend
docker build -t twiggy-genie-fastapi .
docker run -p 8000:8000 -e GEMINI_API_KEY=your_key twiggy-genie-fastapi
```

---

## Environment Variables (`.env`)

| Variable | Required | Description |
| --- | --- | --- |
| `GEMINI_API_KEY` | For live chat & voice | Gemini API key (never committed to git) |
| `GEMINI_MODEL` | Optional | Defaults to `gemini-helium` |
| `TOKEN_SECRET` | Optional | HMAC signing secret (random per-process fallback if unset) |
| `DB_PATH` | Optional | SQLite database path (defaults to `data/twiggy.db`) |
| `DATA_DIR` | Optional | Override folder containing `restaurants.json`, `dishes.json`, `intents.json` |
