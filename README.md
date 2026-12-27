# Twiggy Genie 🍽️

A smart, friendly food-ordering app built with **Python (FastAPI)** and **SQLite**. Tell Genie what you're craving by chat or voice in **English, Hinglish, or Hindi** — it automatically checks your **diet, allergies, budget, and order confirmation** before placing any order.

---

## ✨ Key Features

- **Chat & Voice Ordering** — Search restaurants and dishes with interactive cards and order via text or voice (English, Hinglish & Hindi).
- **Automatic Safety Checks** — Strictly respects your diet (`Veg`, `Jain`, `Egg`, `Non-veg`), avoids selected allergies (`peanut`, `dairy`, `gluten`, `soy`, `egg`, `shellfish`, `tree_nut`), blocks closed kitchens, and requires explicit confirmation before checkout (plus extra confirmation above ₹2,000).
- **Explore Kitchens** — Browse **120 kitchens** and **3,000 dishes** across **6 Indian cities** (Bengaluru, Mumbai, Delhi, Hyderabad, Chennai, Pune) with cuisine, delivery time, open-now, and diet filters.
- **Live Cart & Order Tracking** — Live cart totals (subtotal, delivery fee, GST, budget tracker), group order share link, automatic live order updates (`Placed → Accepted → Preparing → Out for delivery → Delivered`), and cancellation before preparation starts.
- **Built-in Safety Checks Tab** — Run sample food requests against isolated accounts to verify diet, allergy, budget, and confirmation rules (`30/30 passing`, `0 safety violations`).
- **Private User Accounts** — Per-user sign-up/login with salted `scrypt` password hashing, signed bearer tokens, and isolated carts, orders, and chat history stored in SQLite.
- **Developer & MCP Support** — Authenticated Streamable HTTP `/mcp` endpoint and `POST /api/eval/token` contract tucked inside collapsed developer menus so everyday users get a clean UI.

---

## 🛠️ Tech Stack

- **Backend:** Python 3.11+, FastAPI, Uvicorn, Pydantic
- **AI & Voice:** Google GenAI Python SDK (`google-genai`), speech-to-text & text-to-speech
- **Database:** SQLite (`twiggy.db`, auto-created on startup)
- **Web Interface:** Pre-built static web files served directly by FastAPI from `frontend/` (no Node.js or build step required)
- **Deployment:** Docker ready (`Dockerfile` included)

---

## 📁 Project Structure

```text
Twiggy_genie/
├── app/
│   ├── main.py          # FastAPI server, REST/SSE API & web UI serving
│   ├── agent.py         # Gemini assistant runner
│   ├── rules.py         # Diet, allergy, budget, ETA & safety rules
│   ├── store.py         # SQLite store, auth, carts, orders & isolation
│   ├── mcp_tools.py     # Tool definitions & handlers
│   ├── mcp_handler.py   # Streamable HTTP /mcp handler
│   ├── voice.py         # Voice transcription & spoken replies
│   └── eval_runner.py   # Automated safety evaluation runner
├── data/
│   ├── restaurants.json # 120 kitchens across 6 cities
│   ├── dishes.json      # 3,000 dishes with diet & allergen tags
│   └── intents.json     # 40 sample ordering & safety-test requests
├── frontend/            # Pre-built static web UI served by FastAPI
├── tests/
│   └── test_rules.py    # Unit & contract tests
├── evaluate.py          # CLI evaluation runner
├── Dockerfile           # Container deployment config
└── requirements.txt     # Python dependencies
