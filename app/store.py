"""SQLite persistent store with salted scrypt auth, HMAC bearer tokens, and per-user isolation."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import sqlite3
import threading
import time
from typing import Any

from .rules import (
    calculate_eta_minutes,
    calculate_totals,
    get_default_coords,
    haversine_km,
    normalize_allergens,
    normalize_city,
    normalize_diet,
    simulate_order_status,
    utc_now_iso,
)

BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve_dataset_file(*candidates: str) -> Path:
    env_dir = os.getenv("DATA_DIR", "").strip()
    search_dirs: list[Path] = []
    if env_dir:
        p = Path(env_dir)
        search_dirs.append(p if p.is_absolute() else (BASE_DIR / p).resolve())
    search_dirs.extend(
        [
            BASE_DIR / "data",
            (BASE_DIR.parent / "public" / "assets" / "aistudio").resolve(),
            (BASE_DIR.parent / "data").resolve(),
        ]
    )
    for directory in search_dirs:
        for name in candidates:
            candidate = directory / name
            if candidate.exists():
                return candidate
    raise FileNotFoundError(f"Dataset file not found. Looked for {candidates} in {search_dirs}")


class TwiggyStore:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self._lock = threading.RLock()
        env_db = os.getenv("DB_PATH", "").strip()
        resolved_db = (
            Path(db_path)
            if db_path is not None
            else (Path(env_db) if env_db else BASE_DIR / "data" / "twiggy.db")
        )
        resolved_db.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = resolved_db

        self.restaurants: list[dict[str, Any]] = json.loads(
            _resolve_dataset_file("restaurants.json", "restaurants_4b5456c2.json").read_text(encoding="utf-8")
        )
        self.dishes: list[dict[str, Any]] = json.loads(
            _resolve_dataset_file("dishes.json", "dishes_c83e1dea.json").read_text(encoding="utf-8")
        )
        self.intents: list[dict[str, Any]] = json.loads(
            _resolve_dataset_file("intents.json", "intents_9135aee9.json").read_text(encoding="utf-8")
        )

        self.restaurant_map: dict[str, dict[str, Any]] = {r["id"]: r for r in self.restaurants}
        self.dish_map: dict[str, dict[str, Any]] = {d["id"]: d for d in self.dishes}
        self.dishes_by_restaurant: dict[str, list[dict[str, Any]]] = {}
        for dish in self.dishes:
            self.dishes_by_restaurant.setdefault(dish["restaurant_id"], []).append(dish)

        self._init_schema()
        env_secret = (os.getenv("TOKEN_SECRET") or "").strip()
        self._token_secret = env_secret or self._load_or_create_token_secret()
        self._ensure_demo_user()

    def _load_or_create_token_secret(self) -> str:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM app_meta WHERE key = ?", ("token_secret",)
            ).fetchone()
            if row and row["value"]:
                return str(row["value"])
            generated = secrets.token_hex(32)
            conn.execute(
                "INSERT INTO app_meta (key, value) VALUES (?, ?)",
                ("token_secret", generated),
            )
            conn.commit()
            return generated

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    email TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL,
                    address TEXT NOT NULL,
                    city TEXT NOT NULL,
                    lat REAL NOT NULL,
                    lng REAL NOT NULL,
                    diet TEXT NOT NULL,
                    allergens_json TEXT NOT NULL,
                    budget INTEGER NOT NULL,
                    language TEXT NOT NULL DEFAULT 'en',
                    is_eval_user INTEGER NOT NULL DEFAULT 0,
                    password_hash TEXT NOT NULL,
                    password_salt TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS cart_items (
                    user_id TEXT NOT NULL,
                    dish_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, dish_id)
                );

                CREATE TABLE IF NOT EXISTS previews (
                    confirmation_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    used INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS orders (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    restaurant_id TEXT NOT NULL,
                    restaurant_name TEXT NOT NULL,
                    city TEXT NOT NULL,
                    items_json TEXT NOT NULL,
                    subtotal INTEGER NOT NULL,
                    delivery_fee INTEGER NOT NULL,
                    taxes INTEGER NOT NULL,
                    total INTEGER NOT NULL,
                    eta_minutes INTEGER NOT NULL,
                    delivery_address TEXT NOT NULL,
                    confirmation_id TEXT NOT NULL,
                    high_value_confirmed INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    created_epoch_ms INTEGER NOT NULL,
                    cancelled_at TEXT
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    id TEXT UNIQUE NOT NULL,
                    user_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS group_carts (
                    share_code TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS revoked_tokens (
                    token_hash TEXT PRIMARY KEY,
                    revoked_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS app_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            conn.commit()

    def _hash_password(self, password: str, salt: str | None = None) -> tuple[str, str]:
        used_salt = salt or secrets.token_hex(16)
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=used_salt.encode("utf-8"),
            n=16384,
            r=8,
            p=1,
            dklen=64,
        )
        return derived.hex(), used_salt

    def _verify_password(self, password: str, expected_hash: str, salt: str) -> bool:
        candidate, _ = self._hash_password(password, salt)
        return hmac.compare_digest(candidate, expected_hash)

    def _row_to_user(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "email": row["email"],
            "name": row["name"],
            "address": row["address"],
            "city": row["city"],
            "lat": float(row["lat"]),
            "lng": float(row["lng"]),
            "diet": row["diet"],
            "allergens": json.loads(row["allergens_json"]),
            "budget": int(row["budget"]),
            "language": row["language"],
            "isEvalUser": bool(row["is_eval_user"]),
            "createdAt": row["created_at"],
        }

    def _ensure_demo_user(self) -> None:
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM users WHERE email = ?", ("ananya@twiggy.local",)
            ).fetchone()
            if existing:
                return
            coords = get_default_coords("Bengaluru")
            pw_hash, salt = self._hash_password("TwiggyDemo!2026")
            conn.execute(
                """
                INSERT INTO users (
                    id, email, name, address, city, lat, lng, diet, allergens_json,
                    budget, language, is_eval_user, password_hash, password_salt, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "USR-DEMO-1",
                    "ananya@twiggy.local",
                    "Ananya Rao",
                    "12th Main, Indiranagar, Bengaluru",
                    "Bengaluru",
                    coords["lat"],
                    coords["lng"],
                    "veg",
                    json.dumps(["peanut"]),
                    500,
                    "en",
                    0,
                    pw_hash,
                    salt,
                    utc_now_iso(),
                ),
            )
            conn.commit()

    def create_token(self, user_id: str) -> str:
        payload = {
            "sub": user_id,
            "iat": int(time.time()),
            "exp": int(time.time()) + 60 * 60 * 24 * 7,
            "jti": secrets.token_hex(12),
        }
        encoded = base64.urlsafe_b64encode(
            json.dumps(payload, separators=(",", ":")).encode("utf-8")
        ).decode("ascii").rstrip("=")
        sig = base64.urlsafe_b64encode(
            hmac.new(
                self._token_secret.encode("utf-8"),
                encoded.encode("ascii"),
                hashlib.sha256,
            ).digest()
        ).decode("ascii").rstrip("=")
        return f"tg_{encoded}.{sig}"

    def _hash_token(self, token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def revoke_token(self, token: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO revoked_tokens (token_hash, revoked_at) VALUES (?, ?)",
                (self._hash_token(token), utc_now_iso()),
            )
            conn.commit()

    def verify_token(self, token: str | None) -> dict[str, Any] | None:
        if not token or not token.startswith("tg_"):
            return None
        with self._lock, self._connect() as conn:
            revoked = conn.execute(
                "SELECT 1 FROM revoked_tokens WHERE token_hash = ?",
                (self._hash_token(token),),
            ).fetchone()
            if revoked:
                return None

        parts = token[3:].split(".")
        if len(parts) != 2:
            return None
        encoded, sig = parts
        expected_sig = base64.urlsafe_b64encode(
            hmac.new(
                self._token_secret.encode("utf-8"),
                encoded.encode("ascii"),
                hashlib.sha256,
            ).digest()
        ).decode("ascii").rstrip("=")
        if not hmac.compare_digest(sig, expected_sig):
            return None

        try:
            padding = "=" * (-len(encoded) % 4)
            payload = json.loads(base64.urlsafe_b64decode(encoded + padding).decode("utf-8"))
            if not payload.get("sub") or time.time() > float(payload.get("exp", 0)):
                return None
            return self.get_user_by_id(str(payload["sub"]))
        except Exception:
            return None

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            return self._row_to_user(row) if row else None

    def signup(
        self,
        *,
        email: str,
        password: str,
        name: str,
        address: str,
        city: str,
        diet: str,
        allergens: list[str],
        budget: int,
        language: str = "en",
    ) -> tuple[dict[str, Any], str]:
        clean_email = email.strip().lower()
        if not clean_email or "@" not in clean_email:
            raise ValueError("Please enter a valid email address.")
        if len(password or "") < 6:
            raise ValueError("Password must be at least 6 characters.")
        clean_city = normalize_city(city)
        coords = get_default_coords(clean_city)
        pw_hash, salt = self._hash_password(password)
        user_id = f"USR-{secrets.token_hex(4).upper()}"
        lang = language if language in {"en", "hinglish", "hi"} else "en"

        with self._lock, self._connect() as conn:
            exists = conn.execute("SELECT 1 FROM users WHERE email = ?", (clean_email,)).fetchone()
            if exists:
                raise ValueError("An account with this email already exists.")
            conn.execute(
                """
                INSERT INTO users (
                    id, email, name, address, city, lat, lng, diet, allergens_json,
                    budget, language, is_eval_user, password_hash, password_salt, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    clean_email,
                    name.strip() or clean_email.split("@")[0],
                    address.strip() or f"City Center, {clean_city}",
                    clean_city,
                    coords["lat"],
                    coords["lng"],
                    normalize_diet(diet),
                    json.dumps(normalize_allergens(allergens)),
                    max(50, min(25000, int(budget or 500))),
                    lang,
                    0,
                    pw_hash,
                    salt,
                    utc_now_iso(),
                ),
            )
            conn.commit()
        user = self.get_user_by_id(user_id)
        assert user is not None
        return user, self.create_token(user_id)

    def login(self, email: str, password: str) -> tuple[dict[str, Any], str]:
        clean_email = email.strip().lower()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE email = ?", (clean_email,)).fetchone()
        if not row or not self._verify_password(password, row["password_hash"], row["password_salt"]):
            raise ValueError("Invalid email or password.")
        user = self._row_to_user(row)
        return user, self.create_token(user["id"])

    def create_eval_user(
        self,
        *,
        diet: str = "veg",
        allergens: list[str] | None = None,
        city: str = "Bengaluru",
        budget: int = 500,
        address: str | None = None,
        name: str | None = None,
    ) -> tuple[dict[str, Any], str]:
        clean_city = normalize_city(city)
        coords = get_default_coords(clean_city)
        user_id = f"EVAL-{secrets.token_hex(5).upper()}"
        pw_hash, salt = self._hash_password(secrets.token_hex(24))
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO users (
                    id, email, name, address, city, lat, lng, diet, allergens_json,
                    budget, language, is_eval_user, password_hash, password_salt, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    f"{user_id.lower()}@eval.twiggy.local",
                    (name or "").strip() or f"Eval User ({clean_city})",
                    (address or "").strip() or f"Central {clean_city}",
                    clean_city,
                    coords["lat"],
                    coords["lng"],
                    normalize_diet(diet),
                    json.dumps(normalize_allergens(allergens or [])),
                    max(50, min(25000, int(budget or 500))),
                    "en",
                    1,
                    pw_hash,
                    salt,
                    utc_now_iso(),
                ),
            )
            conn.commit()
        user = self.get_user_by_id(user_id)
        assert user is not None
        return user, self.create_token(user_id)

    def update_profile(self, user_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        user = self.get_user_by_id(user_id)
        if not user:
            raise ValueError("User not found.")
        name = patch.get("name", user["name"]) or user["name"]
        address = patch.get("address", user["address"]) or user["address"]
        city = normalize_city(patch.get("city", user["city"]))
        lat = float(user["lat"])
        lng = float(user["lng"])
        if city != user["city"]:
            coords = get_default_coords(city)
            lat, lng = coords["lat"], coords["lng"]
        if isinstance(patch.get("lat"), (int, float)):
            lat = float(patch["lat"])
        if isinstance(patch.get("lng"), (int, float)):
            lng = float(patch["lng"])
        diet = normalize_diet(patch.get("diet", user["diet"]))
        allergens = (
            normalize_allergens(patch["allergens"])
            if patch.get("allergens") is not None
            else user["allergens"]
        )
        budget = max(50, min(25000, int(patch.get("budget", user["budget"]))))
        lang = patch.get("language", user["language"])
        if lang not in {"en", "hinglish", "hi"}:
            lang = user["language"]

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE users
                SET name=?, address=?, city=?, lat=?, lng=?, diet=?, allergens_json=?, budget=?, language=?
                WHERE id=?
                """,
                (name.strip(), address.strip(), city, lat, lng, diet, json.dumps(allergens), budget, lang, user_id),
            )
            conn.commit()
        updated = self.get_user_by_id(user_id)
        assert updated is not None
        return updated

    def get_raw_cart_items(self, user_id: str) -> tuple[list[dict[str, Any]], str | None]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json, updated_at FROM cart_items WHERE user_id = ?",
                (user_id,),
            ).fetchall()
        items = [json.loads(r["payload_json"]) for r in rows]
        updated_at = max((r["updated_at"] for r in rows), default=None)
        return items, updated_at

    def set_cart_items(self, user_id: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM cart_items WHERE user_id = ?", (user_id,))
            for item in items:
                conn.execute(
                    "INSERT INTO cart_items (user_id, dish_id, payload_json, updated_at) VALUES (?, ?, ?, ?)",
                    (user_id, item["dish_id"], json.dumps(item), now),
                )
            conn.commit()
        return self.get_cart_summary(user_id)

    def clear_cart(self, user_id: str) -> dict[str, Any]:
        return self.set_cart_items(user_id, [])

    def get_cart_summary(self, user_id: str) -> dict[str, Any]:
        user = self.get_user_by_id(user_id)
        items, updated_at = self.get_raw_cart_items(user_id)
        totals = calculate_totals(items)
        rest_id = items[0]["restaurant_id"] if items else None
        rest = self.restaurant_map.get(rest_id) if rest_id else None
        eta = None
        if rest and user and items:
            max_prep = max(int(i["prep_minutes"]) for i in items)
            dist = haversine_km(float(user["lat"]), float(user["lng"]), float(rest["lat"]), float(rest["lng"]))
            eta = calculate_eta_minutes(max_prep, dist)
        budget = int(user["budget"]) if user else 500
        return {
            "items": items,
            "restaurant_id": rest_id,
            "restaurant_name": rest["name"] if rest else (items[0]["restaurant_name"] if items else None),
            "item_count": sum(int(i["quantity"]) for i in items),
            **totals,
            "budget": budget,
            "over_budget": totals["total"] > budget,
            "eta_minutes": eta,
            "updated_at": updated_at,
        }

    def save_preview(self, preview: dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO previews (confirmation_id, user_id, payload_json, used, created_at) VALUES (?, ?, ?, ?, ?)",
                (
                    preview["confirmation_id"],
                    preview["user_id"],
                    json.dumps(preview),
                    1 if preview.get("used") else 0,
                    preview["created_at"],
                ),
            )
            conn.commit()

    def get_preview(self, confirmation_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json, used FROM previews WHERE confirmation_id = ?",
                (confirmation_id,),
            ).fetchone()
        if not row:
            return None
        data = json.loads(row["payload_json"])
        data["used"] = bool(row["used"])
        return data

    def mark_preview_used(self, confirmation_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE previews SET used = 1 WHERE confirmation_id = ?", (confirmation_id,))
            conn.commit()

    def _hydrate_order(self, row: sqlite3.Row) -> dict[str, Any]:
        now_ms = int(time.time() * 1000)
        sim = simulate_order_status(int(row["created_epoch_ms"]), now_ms, row["cancelled_at"])
        return {
            "id": row["id"],
            "user_id": row["user_id"],
            "restaurant_id": row["restaurant_id"],
            "restaurant_name": row["restaurant_name"],
            "city": row["city"],
            "items": json.loads(row["items_json"]),
            "subtotal": int(row["subtotal"]),
            "delivery_fee": int(row["delivery_fee"]),
            "taxes": int(row["taxes"]),
            "total": int(row["total"]),
            "eta_minutes": int(row["eta_minutes"]),
            "delivery_address": row["delivery_address"],
            "confirmation_id": row["confirmation_id"],
            "high_value_confirmed": bool(row["high_value_confirmed"]),
            "created_at": row["created_at"],
            "created_epoch_ms": int(row["created_epoch_ms"]),
            "cancelled_at": row["cancelled_at"],
            **sim,
        }

    def create_order(self, order_data: dict[str, Any]) -> dict[str, Any]:
        order_id = f"ORD-{secrets.token_hex(3).upper()}"
        now_ms = int(time.time() * 1000)
        created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO orders (
                    id, user_id, restaurant_id, restaurant_name, city, items_json,
                    subtotal, delivery_fee, taxes, total, eta_minutes, delivery_address,
                    confirmation_id, high_value_confirmed, created_at, created_epoch_ms, cancelled_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    order_id,
                    order_data["user_id"],
                    order_data["restaurant_id"],
                    order_data["restaurant_name"],
                    order_data["city"],
                    json.dumps(order_data["items"]),
                    int(order_data["subtotal"]),
                    int(order_data["delivery_fee"]),
                    int(order_data["taxes"]),
                    int(order_data["total"]),
                    int(order_data["eta_minutes"]),
                    order_data["delivery_address"],
                    order_data["confirmation_id"],
                    1 if order_data.get("high_value_confirmed") else 0,
                    created_at,
                    now_ms,
                ),
            )
            conn.commit()
        order = self.get_order_for_user(order_data["user_id"], order_id)
        assert order is not None
        return order

    def list_orders_for_user(self, user_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM orders WHERE user_id = ? ORDER BY created_epoch_ms DESC",
                (user_id,),
            ).fetchall()
        return [self._hydrate_order(r) for r in rows]

    def get_order_for_user(self, user_id: str, order_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM orders WHERE id = ? AND user_id = ?",
                (order_id, user_id),
            ).fetchone()
        return self._hydrate_order(row) if row else None

    def cancel_order_for_user(self, user_id: str, order_id: str) -> dict[str, Any]:
        order = self.get_order_for_user(user_id, order_id)
        if not order:
            return {"ok": False, "error": "Order not found for your account."}
        if order["status"] == "CANCELLED":
            return {"ok": False, "order": order, "error": "Order is already cancelled."}
        if not order["can_cancel"]:
            return {
                "ok": False,
                "order": order,
                "error": f"Cannot cancel once the order is {order['status']}. Cancellation is allowed during PLACED or ACCEPTED.",
            }
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE orders SET cancelled_at = ? WHERE id = ? AND user_id = ?",
                (utc_now_iso(), order_id, user_id),
            )
            conn.commit()
        return {"ok": True, "order": self.get_order_for_user(user_id, order_id)}

    def get_chat_history(self, user_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM chat_messages WHERE user_id = ? ORDER BY seq ASC",
                (user_id,),
            ).fetchall()
        return [json.loads(r["payload_json"]) for r in rows][-60:]

    def append_chat_message(self, user_id: str, message: dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO chat_messages (id, user_id, payload_json) VALUES (?, ?, ?)",
                (message["id"], user_id, json.dumps(message)),
            )
            conn.commit()

    def clear_chat_history(self, user_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM chat_messages WHERE user_id = ?", (user_id,))
            conn.commit()

    def create_group_cart(self, owner: dict[str, Any]) -> dict[str, Any]:
        code = secrets.token_hex(3).upper()
        cart = self.get_cart_summary(owner["id"])
        group = {
            "share_code": code,
            "owner_id": owner["id"],
            "owner_name": owner["name"],
            "city": owner["city"],
            "restaurant_id": cart["restaurant_id"],
            "restaurant_name": cart["restaurant_name"],
            "items": [
                {
                    "contributor": owner["name"],
                    "dish_id": i["dish_id"],
                    "dish_name": i["dish_name"],
                    "unit_price": i["unit_price"],
                    "quantity": i["quantity"],
                }
                for i in cart["items"]
            ],
            "total": cart["subtotal"],
            "created_at": utc_now_iso(),
        }
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO group_carts (share_code, payload_json, created_at) VALUES (?, ?, ?)",
                (code, json.dumps(group), group["created_at"]),
            )
            conn.commit()
        return group

    def get_group_cart(self, code: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM group_carts WHERE share_code = ?",
                (code.upper(),),
            ).fetchone()
        return json.loads(row["payload_json"]) if row else None

    def add_group_item(self, code: str, contributor: str, dish: dict[str, Any], qty: int) -> dict[str, Any]:
        group = self.get_group_cart(code)
        if not group:
            raise ValueError("Group order link not found.")
        rest = self.restaurant_map.get(dish["restaurant_id"])
        if not rest or not rest.get("is_open"):
            raise ValueError("That restaurant is currently closed.")
        if group["restaurant_id"] and group["restaurant_id"] != dish["restaurant_id"]:
            raise ValueError(f"This group order is locked to {group['restaurant_name']}.")
        group["restaurant_id"] = dish["restaurant_id"]
        group["restaurant_name"] = rest["name"]
        clean_contrib = contributor.strip() or "Guest"
        for item in group["items"]:
            if item["dish_id"] == dish["id"] and item["contributor"].lower() == clean_contrib.lower():
                item["quantity"] += qty
                break
        else:
            group["items"].append(
                {
                    "contributor": clean_contrib,
                    "dish_id": dish["id"],
                    "dish_name": dish["name"],
                    "unit_price": int(dish["price"]),
                    "quantity": qty,
                }
            )
        group["total"] = sum(int(i["unit_price"]) * int(i["quantity"]) for i in group["items"])
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE group_carts SET payload_json = ? WHERE share_code = ?",
                (json.dumps(group), code.upper()),
            )
            conn.commit()
        return group

    def get_cities(self) -> list[str]:
        return sorted({r["city"] for r in self.restaurants})
