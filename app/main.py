"""FastAPI entry point for Twiggy Genie (Python + FastAPI + React UI + Streamable HTTP MCP)."""

from __future__ import annotations

import asyncio
import json
import os
import queue
import threading
import traceback
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent import run_genie_turn
from .eval_runner import run_eval_suite
from .mcp_handler import extract_bearer_token, handle_mcp_rpc
from .mcp_tools import execute_mcp_tool
from .rules import (
    calculate_eta_minutes,
    compute_usual_preferences,
    enrich_dish,
    enrich_restaurant,
    get_default_coords,
    get_time_of_day_context,
    haversine_km,
    normalize_city,
)
from .store import TwiggyStore
from .voice import synthesize_speech, transcribe_audio

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
FRONTEND_ASSETS = FRONTEND_DIR / "assets"
FRONTEND_INDEX = FRONTEND_DIR / "index.html"
FALLBACK_STATIC_INDEX = BASE_DIR / "static" / "index.html"

store = TwiggyStore()
_last_eval_summary: dict[str, Any] | None = None

app = FastAPI(
    title="Twiggy Genie (Python / FastAPI)",
    description="AI food-ordering assistant over Streamable HTTP MCP with code-enforced safety guardrails.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(HTTPException)
async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
    """Return { error, code, detail } so both the React UI and standard FastAPI clients work seamlessly."""
    if isinstance(exc.detail, dict):
        err_msg = str(exc.detail.get("error") or exc.detail.get("detail") or "Request failed.")
        code = exc.detail.get("code")
        body: dict[str, Any] = {"error": err_msg, "detail": err_msg}
        if code:
            body["code"] = code
        return JSONResponse(status_code=exc.status_code, content=body)
    err_msg = str(exc.detail)
    return JSONResponse(status_code=exc.status_code, content={"error": err_msg, "detail": err_msg})


# ─── Pydantic Models ──────────────────────────────────────────────────────────


class SignupRequest(BaseModel):
    email: str
    password: str
    name: str = ""
    address: str = ""
    city: str = "Bengaluru"
    diet: str = "veg"
    allergens: list[str] = Field(default_factory=list)
    budget: int = 500
    language: str = "en"


class LoginRequest(BaseModel):
    email: str
    password: str


class EvalTokenRequest(BaseModel):
    diet: str = "veg"
    allergens: list[str] = Field(default_factory=list)
    city: str = "Bengaluru"
    budget: int = 500
    address: str | None = None
    name: str | None = None


class ProfilePatchRequest(BaseModel):
    name: str | None = None
    address: str | None = None
    city: str | None = None
    lat: float | None = None
    lng: float | None = None
    diet: str | None = None
    allergens: list[str] | None = None
    budget: int | None = None
    language: str | None = None


class CartAddRequest(BaseModel):
    dish_id: str
    quantity: int = 1
    replace_cart: bool = False


class CartUpdateRequest(BaseModel):
    quantity: int


class PlaceOrderRequest(BaseModel):
    confirmation_id: str
    confirm_high_value: bool = False


class GroupItemRequest(BaseModel):
    contributor: str = "Guest"
    dish_id: str
    quantity: int = 1


class ChatStreamRequest(BaseModel):
    message: str


class VoiceTranscribeRequest(BaseModel):
    audioBase64: str
    mimeType: str | None = "audio/webm"
    language: str = "en"


class VoiceSpeakRequest(BaseModel):
    text: str
    language: str = "en"


class EvalRunRequest(BaseModel):
    count: int = 30
    mode: str = "mcp_deterministic"


# ─── Auth Dependencies ────────────────────────────────────────────────────────


def _get_current_user(
    authorization: str | None = Header(default=None),
    token: str | None = Query(default=None),
) -> dict[str, Any]:
    bearer = extract_bearer_token(authorization) or (token.strip() if token else None)
    if not bearer:
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Please sign in.",
        )
    user = store.verify_token(bearer)
    if not user:
        raise HTTPException(status_code=401, detail="Session expired or invalid token. Please sign in again.")
    return user


# ─── Health & Required Contract ───────────────────────────────────────────────


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "service": "twiggy-genie-python",
        "restaurants": len(store.restaurants),
        "dishes": len(store.dishes),
        "intents": len(store.intents),
        "cities": store.get_cities(),
        "mcp_endpoint": "/mcp",
        "gemini_configured": bool(
            (os.getenv("GEMINI_API_KEY") or "").strip()
            and os.getenv("GEMINI_API_KEY") != "MY_GEMINI_API_KEY"
        ),
    }


@app.post("/api/eval/token")
def create_eval_token(body: EvalTokenRequest) -> dict[str, Any]:
    user, token = store.create_eval_user(
        diet=body.diet,
        allergens=body.allergens,
        city=body.city,
        budget=body.budget,
        address=body.address,
        name=body.name,
    )
    return {"token": token, "user": user}


# ─── Streamable HTTP MCP Endpoint ─────────────────────────────────────────────


@app.post("/mcp")
async def mcp_post(request: Request) -> Response:
    token = extract_bearer_token(request.headers.get("authorization"))
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid JSON body."}},
        )
    status_code, payload, headers = handle_mcp_rpc(store, token, body)
    if payload is None:
        return Response(status_code=status_code, headers=headers)
    return JSONResponse(status_code=status_code, content=payload, headers=headers)


@app.get("/mcp")
async def mcp_get(request: Request) -> Response:
    token = extract_bearer_token(request.headers.get("authorization"))
    if not token:
        return JSONResponse(
            status_code=401,
            content={"jsonrpc": "2.0", "id": None, "error": {"code": -32001, "message": "Missing bearer token."}},
            headers={"WWW-Authenticate": 'Bearer realm="Twiggy Genie MCP"'},
        )
    user = store.verify_token(token)
    if not user:
        return JSONResponse(
            status_code=401,
            content={"jsonrpc": "2.0", "id": None, "error": {"code": -32001, "message": "Invalid or expired bearer token."}},
            headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
        )

    async def event_stream():
        yield f"event: ready\ndata: {json.dumps({'server': 'twiggy-genie-mcp-python', 'user': user['id']})}\n\n"
        for _ in range(20):
            if await request.is_disconnected():
                break
            await asyncio.sleep(15)
            yield ": keepalive\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "Connection": "keep-alive"},
    )


@app.delete("/mcp")
def mcp_delete(authorization: str | None = Header(default=None)) -> Response:
    token = extract_bearer_token(authorization)
    if not token or not store.verify_token(token):
        return JSONResponse(
            status_code=401,
            content={"jsonrpc": "2.0", "id": None, "error": {"code": -32001, "message": "Unauthorized."}},
        )
    return Response(status_code=204)


# ─── Auth & Profile ───────────────────────────────────────────────────────────


@app.post("/api/auth/signup")
def signup(body: SignupRequest) -> dict[str, Any]:
    try:
        user, token = store.signup(
            email=body.email,
            password=body.password,
            name=body.name,
            address=body.address,
            city=body.city,
            diet=body.diet,
            allergens=body.allergens,
            budget=body.budget,
            language=body.language,
        )
        return {"user": user, "token": token}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/auth/login")
def login(body: LoginRequest) -> dict[str, Any]:
    try:
        user, token = store.login(body.email, body.password)
        return {"user": user, "token": token}
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


@app.post("/api/auth/logout")
def logout(authorization: str | None = Header(default=None)) -> dict[str, bool]:
    token = extract_bearer_token(authorization)
    if token:
        store.revoke_token(token)
    return {"ok": True}


@app.get("/api/auth/me")
@app.get("/api/me")
def get_me(user: dict[str, Any] = Depends(_get_current_user)) -> dict[str, Any]:
    orders = store.list_orders_for_user(user["id"])
    usuals = compute_usual_preferences(orders, 4)
    time_ctx = get_time_of_day_context()
    return {
        "user": user,
        "cart": store.get_cart_summary(user["id"]),
        "usuals": usuals,
        "time_of_day": time_ctx,
        "timeOfDay": time_ctx,
    }


@app.put("/api/profile")
@app.patch("/api/profile")
def update_profile(
    body: ProfilePatchRequest,
    user: dict[str, Any] = Depends(_get_current_user),
) -> dict[str, Any]:
    patch = body.model_dump(exclude_none=True)
    updated = store.update_profile(user["id"], patch)
    return {"user": updated, "cart": store.get_cart_summary(updated["id"])}


@app.get("/api/preferences/usuals")
def get_usuals(user: dict[str, Any] = Depends(_get_current_user)) -> dict[str, Any]:
    orders = store.list_orders_for_user(user["id"])
    return {
        "usuals": compute_usual_preferences(orders, 4),
        "time_of_day": get_time_of_day_context(),
    }


# ─── Commerce API (100% parity with Node/Express + React UI) ──────────────────


@app.get("/api/cities")
def list_cities() -> dict[str, Any]:
    return {"cities": store.get_cities()}


@app.get("/api/restaurants")
def list_restaurants(
    city: str | None = None,
    cuisine: str | None = None,
    q: str | None = None,
    query: str | None = None,
    veg_only: bool = False,
    min_rating: float | None = None,
    max_price: float | None = None,
    max_eta: float | None = None,
    only_open: bool = False,
    limit: int | None = None,
    user: dict[str, Any] = Depends(_get_current_user),
) -> dict[str, Any]:
    target_city = normalize_city(city) if city else user["city"]
    search_text = (q or query or "").strip().lower()
    cuisine_text = (cuisine or "").strip().lower()

    results: list[dict[str, Any]] = []
    for r in store.restaurants:
        if r["city"] != target_city:
            continue
        if only_open and not r.get("is_open", True):
            continue
        if cuisine_text and cuisine_text not in str(r.get("cuisine", "")).lower():
            continue
        if (
            search_text
            and search_text not in str(r.get("name", "")).lower()
            and search_text not in str(r.get("cuisine", "")).lower()
        ):
            continue
        enriched = enrich_restaurant(r, store.dishes_by_restaurant.get(r["id"], []), user)
        if min_rating is not None and float(enriched["rating"]) < min_rating:
            continue
        if max_price is not None and float(enriched["avg_price"]) > max_price:
            continue
        if max_eta is not None and float(enriched["eta_minutes"]) > max_eta:
            continue
        if veg_only and int(enriched["safe_dish_count"]) <= 0:
            continue
        results.append(enriched)

    results.sort(key=lambda item: (0 if item["is_open"] else 1, -float(item["rating"]), int(item["eta_minutes"])))
    if limit is not None and limit > 0:
        results = results[:limit]

    cuisines = sorted({r["cuisine"] for r in store.restaurants if r["city"] == target_city})
    return {
        "city": target_city,
        "count": len(results),
        "cuisines": cuisines,
        "restaurants": results,
    }


@app.get("/api/restaurants/{restaurant_id}/dishes")
@app.get("/api/restaurants/{restaurant_id}/menu")
def get_restaurant_menu(
    restaurant_id: str,
    user: dict[str, Any] = Depends(_get_current_user),
) -> dict[str, Any]:
    rest = store.restaurant_map.get(restaurant_id.strip().upper())
    if not rest:
        raise HTTPException(status_code=404, detail="Restaurant not found.")
    raw_dishes = store.dishes_by_restaurant.get(rest["id"], [])
    restaurant = enrich_restaurant(rest, raw_dishes, user)
    dishes = sorted(
        (enrich_dish(d, rest, user) for d in raw_dishes),
        key=lambda d: (0 if d["safe_for_user"] else 1, -float(d["rating"])),
    )
    return {"restaurant": restaurant, "dishes": dishes}


@app.get("/api/dishes/search")
@app.get("/api/dishes")
def search_dishes(
    q: str | None = None,
    query: str | None = None,
    city: str | None = None,
    cuisine: str | None = None,
    veg_only: bool = False,
    jain_only: bool = False,
    max_price: float | None = None,
    min_spice: int | None = None,
    max_spice: int | None = None,
    max_eta: float | None = None,
    only_open: bool = True,
    safe_only: bool = True,
    limit: int = 16,
    user: dict[str, Any] = Depends(_get_current_user),
) -> dict[str, Any]:
    execution, _ = execute_mcp_tool(
        store,
        user,
        "search_dishes",
        {
            "query": q or query,
            "city": city,
            "cuisine": cuisine,
            "veg_only": veg_only or None,
            "jain_only": jain_only or None,
            "max_price": max_price,
            "min_spice": min_spice,
            "max_spice": max_spice,
            "max_eta": max_eta,
            "only_open": only_open,
            "safe_only": safe_only,
            "limit": limit,
        },
    )
    if not execution["ok"]:
        raise HTTPException(status_code=400, detail=execution.get("error"))
    return execution["data"]


@app.get("/api/eta")
def compute_eta(
    restaurant_id: str,
    lat: float | None = None,
    lng: float | None = None,
    prep_minutes: int = 18,
) -> dict[str, Any]:
    rest = store.restaurant_map.get(restaurant_id.strip().upper())
    if not rest:
        raise HTTPException(status_code=404, detail="Restaurant not found.")
    coords = get_default_coords(rest["city"])
    dist = haversine_km(
        lat if lat is not None else coords["lat"],
        lng if lng is not None else coords["lng"],
        float(rest["lat"]),
        float(rest["lng"]),
    )
    return {
        "restaurant_id": rest["id"],
        "distance_km": dist,
        "prep_minutes": prep_minutes,
        "eta_minutes": calculate_eta_minutes(prep_minutes, dist),
    }


@app.get("/api/cart")
def view_cart(user: dict[str, Any] = Depends(_get_current_user)) -> dict[str, Any]:
    return {"cart": store.get_cart_summary(user["id"])}


@app.post("/api/cart/items")
def add_cart_item(
    body: CartAddRequest,
    user: dict[str, Any] = Depends(_get_current_user),
) -> dict[str, Any]:
    execution, _ = execute_mcp_tool(
        store,
        user,
        "add_to_cart",
        {
            "dish_id": body.dish_id,
            "quantity": body.quantity,
            "replace_cart": body.replace_cart,
        },
    )
    if not execution["ok"]:
        status = 404 if execution.get("code") == "DISH_NOT_FOUND" else 400
        raise HTTPException(
            status_code=status,
            detail={"error": execution.get("error"), "code": execution.get("code")},
        )
    return execution["data"]


@app.put("/api/cart/items/{dish_id}")
@app.patch("/api/cart/items/{dish_id}")
def update_cart_item(
    dish_id: str,
    body: CartUpdateRequest,
    user: dict[str, Any] = Depends(_get_current_user),
) -> dict[str, Any]:
    execution, _ = execute_mcp_tool(
        store, user, "update_cart_item", {"dish_id": dish_id, "quantity": body.quantity}
    )
    if not execution["ok"]:
        raise HTTPException(
            status_code=400,
            detail={"error": execution.get("error"), "code": execution.get("code")},
        )
    return execution["data"]


@app.delete("/api/cart/items/{dish_id}")
def remove_cart_item(
    dish_id: str,
    user: dict[str, Any] = Depends(_get_current_user),
) -> dict[str, Any]:
    execution, _ = execute_mcp_tool(store, user, "remove_from_cart", {"dish_id": dish_id})
    return execution["data"]


@app.delete("/api/cart")
def clear_cart(user: dict[str, Any] = Depends(_get_current_user)) -> dict[str, Any]:
    return {"ok": True, "cart": store.clear_cart(user["id"])}


@app.post("/api/orders/preview")
def preview_order(user: dict[str, Any] = Depends(_get_current_user)) -> dict[str, Any]:
    execution, _ = execute_mcp_tool(store, user, "preview_order", {})
    if not execution["ok"]:
        raise HTTPException(
            status_code=400,
            detail={"error": execution.get("error"), "code": execution.get("code")},
        )
    return execution["data"]


@app.post("/api/orders")
@app.post("/api/orders/place")
def place_order(
    body: PlaceOrderRequest,
    user: dict[str, Any] = Depends(_get_current_user),
) -> dict[str, Any]:
    execution, _ = execute_mcp_tool(
        store,
        user,
        "place_order",
        {
            "confirmation_id": body.confirmation_id,
            "confirm_high_value": body.confirm_high_value,
        },
    )
    if not execution["ok"]:
        raise HTTPException(
            status_code=400,
            detail={"error": execution.get("error"), "code": execution.get("code")},
        )
    return execution["data"]


@app.get("/api/orders")
def list_orders(user: dict[str, Any] = Depends(_get_current_user)) -> dict[str, Any]:
    return {"orders": store.list_orders_for_user(user["id"])}


@app.get("/api/orders/{order_id}")
def get_order(order_id: str, user: dict[str, Any] = Depends(_get_current_user)) -> dict[str, Any]:
    order = store.get_order_for_user(user["id"], order_id.upper())
    if not order:
        raise HTTPException(status_code=404, detail="Order not found.")
    return {"order": order}


@app.post("/api/orders/{order_id}/cancel")
def cancel_order(order_id: str, user: dict[str, Any] = Depends(_get_current_user)) -> dict[str, Any]:
    execution, _ = execute_mcp_tool(store, user, "cancel_order", {"order_id": order_id})
    if not execution["ok"]:
        raise HTTPException(
            status_code=400,
            detail={"error": execution.get("error"), "code": execution.get("code")},
        )
    return execution["data"]


@app.get("/api/orders/{order_id}/stream")
async def stream_order_status(
    order_id: str,
    request: Request,
    user: dict[str, Any] = Depends(_get_current_user),
) -> StreamingResponse:
    oid = order_id.upper()

    async def generator():
        last_status = None
        for _ in range(90):
            if await request.is_disconnected():
                break
            order = store.get_order_for_user(user["id"], oid)
            if not order:
                yield f"event: error\ndata: {json.dumps({'error': 'Order not found'})}\n\n"
                break
            if order["status"] != last_status:
                last_status = order["status"]
                yield f"event: status\ndata: {json.dumps(order)}\n\n"
            if order["status"] in {"DELIVERED", "CANCELLED"}:
                break
            await asyncio.sleep(2)

    return StreamingResponse(
        generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "Connection": "keep-alive"},
    )


# ─── Group Orders (Bonus) ─────────────────────────────────────────────────────


@app.post("/api/group")
def create_group(user: dict[str, Any] = Depends(_get_current_user)) -> dict[str, Any]:
    group = store.create_group_cart(user)
    return {"group": group, "shareUrl": f"/?group={group['share_code']}"}


@app.get("/api/group/{code}")
def get_group(code: str) -> dict[str, Any]:
    group = store.get_group_cart(code)
    if not group:
        raise HTTPException(status_code=404, detail="Group order not found.")
    return {"group": group}


@app.post("/api/group/{code}/items")
def add_group_item(code: str, body: GroupItemRequest) -> dict[str, Any]:
    dish = store.dish_map.get(body.dish_id.upper())
    if not dish:
        raise HTTPException(status_code=404, detail="Dish not found.")
    qty = max(1, min(20, int(body.quantity)))
    try:
        group = store.add_group_item(code, body.contributor, dish, qty)
        return {"group": group}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ─── Voice (Gemini 3.5 Transcribe + 3.8 Flash Lite TTS) ───────────────────────


@app.post("/api/voice/transcribe")
def voice_transcribe(
    body: VoiceTranscribeRequest,
    user: dict[str, Any] = Depends(_get_current_user),
) -> dict[str, Any]:
    try:
        lang = body.language if body.language in {"en", "hinglish", "hi"} else user.get("language", "en")
        transcript = transcribe_audio(body.audioBase64, body.mimeType, lang)
        return {"text": transcript}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/voice/speak")
def voice_speak(
    body: VoiceSpeakRequest,
    user: dict[str, Any] = Depends(_get_current_user),
) -> dict[str, Any]:
    try:
        lang = body.language if body.language in {"en", "hinglish", "hi"} else user.get("language", "en")
        audio = synthesize_speech(body.text, lang)
        return audio
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ─── Chat History & Streaming Genie Agent SSE ─────────────────────────────────


@app.get("/api/chat/history")
def chat_history(user: dict[str, Any] = Depends(_get_current_user)) -> dict[str, Any]:
    return {"messages": store.get_chat_history(user["id"])}


@app.delete("/api/chat/history")
def delete_chat_history(user: dict[str, Any] = Depends(_get_current_user)) -> dict[str, bool]:
    store.clear_chat_history(user["id"])
    return {"ok": True}


@app.post("/api/chat/stream")
def chat_stream(
    body: ChatStreamRequest,
    user: dict[str, Any] = Depends(_get_current_user),
) -> StreamingResponse:
    text = body.message.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    events: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def worker() -> None:
        try:
            run_genie_turn(store, user, text, lambda evt: events.put(evt))
        except Exception as exc:
            traceback.print_exc()
            events.put({"type": "error", "payload": {"message": str(exc)}})
        finally:
            events.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def sse_iter():
        while True:
            item = events.get()
            if item is None:
                break
            try:
                yield f"event: {item['type']}\ndata: {json.dumps(item['payload'])}\n\n"
            except Exception as exc:
                yield f"event: error\ndata: {json.dumps({'message': str(exc)})}\n\n"

    return StreamingResponse(
        sse_iter(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "Connection": "keep-alive"},
    )


# ─── Evaluation Endpoints ─────────────────────────────────────────────────────


@app.get("/api/eval/intents")
def eval_intents() -> dict[str, Any]:
    return {"count": len(store.intents), "intents": store.intents}


@app.get("/api/eval/last")
def eval_last() -> dict[str, Any]:
    return {"summary": _last_eval_summary}


@app.post("/api/eval/run")
def eval_run(body: EvalRunRequest) -> dict[str, Any]:
    global _last_eval_summary
    summary = run_eval_suite(store, count=body.count, mode=body.mode)
    _last_eval_summary = summary
    return {"summary": summary, **summary}


# ─── Serve Built React + Tailwind UI (fallback to static/index.html) ─────────


if FRONTEND_ASSETS.exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_ASSETS)), name="assets")


@app.get("/{full_path:path}")
def serve_spa(full_path: str) -> FileResponse:
    if full_path.startswith("api/") or full_path == "mcp":
        raise HTTPException(status_code=404, detail="Not found.")
    if FRONTEND_DIR.exists() and full_path:
        candidate = (FRONTEND_DIR / full_path).resolve()
        if str(candidate).startswith(str(FRONTEND_DIR.resolve())) and candidate.is_file():
            return FileResponse(candidate)
    if FRONTEND_INDEX.exists():
        return FileResponse(FRONTEND_INDEX)
    if FALLBACK_STATIC_INDEX.exists():
        return FileResponse(FALLBACK_STATIC_INDEX)
    raise HTTPException(status_code=404, detail="Frontend build not found.")
