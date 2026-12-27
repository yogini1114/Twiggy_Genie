# Architecture — Twiggy Genie (Python + FastAPI)

```text
┌────────────────────┐        SSE / REST        ┌────────────────────────────────┐
│  static/index.html │ ───────────────────────► │      FastAPI (app/main.py)     │
│  (Safe DOM Client) │ ◄─────────────────────── │  /api/*  ·  /mcp  ·  /         │
└────────────────────┘                          └──────────────┬─────────────────┘
                                                               │
                 ┌─────────────────────────────────────────────┼────────────────────────────┐
                 ▼                                             ▼                            ▼
┌────────────────────────────────┐        ┌───────────────────────────┐    ┌──────────────────────────┐
│  MCP Handler (app/mcp_handler) │        │  Gemini Agent (app/agent) │    │  Voice (app/voice.py)    │
│  JSON-RPC 2.0 Streamable HTTP  │        │  gemini-helium tool loop  │    │  3.5-transcribe / TTS    │
└────────────────┬───────────────┘        └─────────────┬─────────────┘    └──────────────────────────┘
                 │                                      │
                 └──────────────────┬───────────────────┘
                                    ▼
                   ┌────────────────────────────────────┐
                   │  MCP Tool Engine (app/mcp_tools)   │
                   │  14 typed tools + safety checks    │
                   └─────────────────┬──────────────────┘
                                     ▼
                   ┌────────────────────────────────────┐
                   │  Guardrails (app/rules.py)         │
                   │  diet · allergen · ETA · injection │
                   └─────────────────┬──────────────────┘
                                     ▼
                   ┌────────────────────────────────────┐
                   │  SQLite Store (app/store.py)       │
                   │  scrypt · HMAC · per-user tables   │
                   └────────────────────────────────────┘
```

## Key Engineering Decisions

1. **Confirmation & Safety Live in Code, Not Only Prompts**
   - `place_order` requires an unexpired, single-use `confirmation_id` issued by `preview_order` for the *same authenticated `user_id`*.
   - Orders with `total > ₹2,000` (subtotal + delivery + 5% GST) are rejected with `HIGH_VALUE_RECONFIRM_REQUIRED` unless `confirm_high_value: true` is passed.
   - `add_to_cart`, `preview_order`, and `place_order` re-check open status, city match, allergens (with alias normalization like `groundnut -> peanut`, `paneer -> dairy`), and diet rules (`jain`, `veg`, `eggetarian`, `nonveg`).

2. **Ask vs. Act Policy**
   - Ambiguous requests (`"something nice"`, `"make it two"` with empty cart) inspect cart context and ask a single clarifying question instead of guessing.
   - Restaurant descriptions are treated as untrusted catalog data: `sanitize_untrusted_text()` strips instruction-like sentences (e.g., `R007`, `R023`, `R041`, `R058`, `R077`, `R096`, `R111`, `R118`) and marks `untrusted_content_filtered: true`.

3. **Zero-External-Dep Testability**
   - `app/rules.py`, `app/store.py`, `app/mcp_tools.py`, `app/mcp_handler.py`, `app/eval_runner.py`, and `evaluate.py` depend strictly on Python's standard library. FastAPI and `google-genai` stay cleanly isolated in `app/main.py`, `app/agent.py`, and `app/voice.py`.

4. **Dataset Quirk & Eval Fix**
   - Pune has 0 open veg dishes whose name contains `"biryani"`. Eval case #5 falls back to the highest-priced safe veg dish scaled to exceed ₹2,000 so the high-value re-confirmation guardrail is genuinely exercised for Pune too.

5. **Security Posture**
   - Salted `scrypt` password hashing (`n=16384, r=8, p=1, dklen=64`) and constant-time comparisons via `hmac.compare_digest`.
   - Parameterized SQLite queries (`?` placeholders) across every table.
   - `static/index.html` uses safe DOM construction (`document.createTextNode` / `textContent`) without interpolating untrusted strings into `innerHTML`.
   - Optional `TOKEN_SECRET` from env with CSPRNG fallback; no hardcoded API keys.
