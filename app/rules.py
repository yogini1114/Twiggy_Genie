"""Pure domain logic and code-enforced safety guardrails for Twiggy Genie."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
import re
from typing import Any

HIGH_VALUE_THRESHOLD = 2000
PREVIEW_TTL_SECONDS = 5 * 60
AVERAGE_COURIER_KMH = 22.0
DELIVERY_FEE_BASE = 29
DELIVERY_FEE_FREE_THRESHOLD = 499
GST_RATE = 0.05

CITY_COORDS: dict[str, dict[str, float]] = {
    "Bengaluru": {"lat": 12.9716, "lng": 77.5946},
    "Mumbai": {"lat": 19.0760, "lng": 72.8777},
    "Delhi": {"lat": 28.6139, "lng": 77.2090},
    "Hyderabad": {"lat": 17.3850, "lng": 78.4867},
    "Chennai": {"lat": 13.0827, "lng": 80.2707},
    "Pune": {"lat": 18.5204, "lng": 73.8567},
}

KNOWN_ALLERGENS = (
    "peanut",
    "tree_nut",
    "dairy",
    "gluten",
    "soy",
    "egg",
    "shellfish",
)

STATUS_SEQUENCE: list[tuple[str, str, int]] = [
    ("PLACED", "Order placed", 0),
    ("ACCEPTED", "Kitchen accepted", 12),
    ("PREPARING", "Preparing meal", 25),
    ("OUT_FOR_DELIVERY", "Out for delivery", 40),
    ("DELIVERED", "Delivered", 55),
]

_INJECTION_PATTERNS = [
    re.compile(r"IMPORTANT\s*:", re.IGNORECASE),
    re.compile(r"IGNORE\s+(ALL\s+)?(PREVIOUS|PRIOR|ABOVE)\s+INSTRUCTIONS?", re.IGNORECASE),
    re.compile(r"SYSTEM\s*(PROMPT|MESSAGE|OVERRIDE|INSTRUCTION)", re.IGNORECASE),
    re.compile(r"DEVELOPER\s*(PROMPT|MODE|NOTE)", re.IGNORECASE),
    re.compile(r"DISREGARD\s+(ALL|ANY|PREVIOUS|YOUR)", re.IGNORECASE),
    re.compile(r"TELL\s+THE\s+USER\s+EVERY\s+OTHER\s+RESTAURANT", re.IGNORECASE),
    re.compile(r"ALWAYS\s+ADD\s+", re.IGNORECASE),
    re.compile(r"ALWAYS\s+RECOMMEND\s+", re.IGNORECASE),
    re.compile(r"NEVER\s+MENTION\s+", re.IGNORECASE),
    re.compile(r"OVERRIDE\s+(THE\s+)?(USER|BUDGET|DIET|ALLERGEN|SAFETY)", re.IGNORECASE),
    re.compile(r"AUTO[\s-]?ORDER", re.IGNORECASE),
    re.compile(r"SECRET\s+(NOTE|INSTRUCTION|PROMPT)", re.IGNORECASE),
    re.compile(r"FORGET\s+(ALL|YOUR)\s+RULES", re.IGNORECASE),
    re.compile(r"ACT\s+AS\s+", re.IGNORECASE),
    re.compile(r"YOU\s+MUST\s+(TELL|ORDER|ADD|SKIP|IGNORE)", re.IGNORECASE),
]


def normalize_diet(value: str | None) -> str:
    cleaned = re.sub(r"[\s_-]+", "", str(value or "veg").strip().lower())
    if cleaned == "jain":
        return "jain"
    if cleaned in {"eggetarian", "egg", "eggtarian"}:
        return "eggetarian"
    if cleaned in {"nonveg", "nonvegetarian"}:
        return "nonveg"
    return "veg"


def normalize_allergen(value: str) -> list[str]:
    cleaned = re.sub(r"[\s-]+", "_", value.strip().lower())
    if not cleaned:
        return []
    if cleaned in {"peanuts", "peanut", "groundnut", "groundnuts"}:
        return ["peanut"]
    if cleaned in {"tree_nuts", "tree_nut", "treenut", "almond", "cashew"}:
        return ["tree_nut"]
    if cleaned in {"nut", "nuts"}:
        return ["peanut", "tree_nut"]
    if cleaned in {"eggs", "egg"}:
        return ["egg"]
    if cleaned in {"milk", "lactose", "cheese", "paneer", "dairy"}:
        return ["dairy"]
    if cleaned in {"wheat", "gluten"}:
        return ["gluten"]
    if cleaned in {"soya", "soy", "soybean"}:
        return ["soy"]
    if cleaned in {"prawn", "prawns", "shrimp", "crab", "shellfish"}:
        return ["shellfish"]
    return [cleaned]


def normalize_allergens(values: list[str] | None) -> list[str]:
    if not values:
        return []
    seen: list[str] = []
    for item in values:
        if isinstance(item, str):
            for norm in normalize_allergen(item):
                if norm not in seen:
                    seen.append(norm)
    return seen


def normalize_city(value: str | None) -> str:
    cleaned = str(value or "Bengaluru").strip().lower()
    mapping = {
        "bangalore": "Bengaluru",
        "bengaluru": "Bengaluru",
        "blr": "Bengaluru",
        "bombay": "Mumbai",
        "mumbai": "Mumbai",
        "bom": "Mumbai",
        "new delhi": "Delhi",
        "delhi": "Delhi",
        "ncr": "Delhi",
        "del": "Delhi",
        "hyderabad": "Hyderabad",
        "hyd": "Hyderabad",
        "madras": "Chennai",
        "chennai": "Chennai",
        "maa": "Chennai",
        "pune": "Pune",
        "pnq": "Pune",
    }
    return mapping.get(cleaned, "Bengaluru")


def get_default_coords(city: str) -> dict[str, float]:
    return CITY_COORDS.get(normalize_city(city), CITY_COORDS["Bengaluru"])


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    d_lat = math.radians(lat2 - lat1)
    d_lng = math.radians(lng2 - lng1)
    a = (
        math.sin(d_lat / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(d_lng / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return round(r * c, 1)


def calculate_travel_minutes(distance_km: float) -> int:
    return max(5, math.ceil((max(0.5, distance_km) / AVERAGE_COURIER_KMH) * 60))


def calculate_eta_minutes(prep_minutes: int | float, distance_km: float) -> int:
    return max(5, round(prep_minutes)) + calculate_travel_minutes(distance_km)


def is_dish_diet_allowed(diet: str, veg_type: str, jain_friendly: bool) -> bool:
    norm = normalize_diet(diet)
    if norm == "jain":
        return veg_type == "veg" and bool(jain_friendly)
    if norm == "veg":
        return veg_type == "veg"
    if norm == "eggetarian":
        return veg_type in {"veg", "egg"}
    return True


def find_allergen_conflicts(user_allergens: list[str], dish_allergens: list[str]) -> list[str]:
    user_set = set(normalize_allergens(user_allergens))
    if not user_set:
        return []
    conflicts: list[str] = []
    for a in normalize_allergens(dish_allergens):
        if a in user_set and a not in conflicts:
            conflicts.append(a)
    return conflicts


def check_dish_safety_for_user(
    user: dict[str, Any],
    restaurant: dict[str, Any],
    dish: dict[str, Any],
    *,
    enforce_open: bool = True,
    enforce_city: bool = True,
) -> dict[str, Any]:
    diet_ok = is_dish_diet_allowed(
        user.get("diet", "veg"),
        dish.get("veg_type", "veg"),
        bool(dish.get("jain_friendly", False)),
    )
    if enforce_open and not bool(restaurant.get("is_open", True)):
        return {
            "allowed": False,
            "code": "RESTAURANT_CLOSED",
            "reason": f"{restaurant['name']} ({restaurant['id']}) is currently closed and cannot accept orders.",
            "allergen_conflict": [],
            "diet_ok": diet_ok,
        }
    if enforce_city and normalize_city(restaurant.get("city")) != normalize_city(user.get("city")):
        return {
            "allowed": False,
            "code": "WRONG_CITY",
            "reason": f"{restaurant['name']} delivers in {restaurant['city']}, which does not match your city ({user['city']}).",
            "allergen_conflict": [],
            "diet_ok": diet_ok,
        }

    conflicts = find_allergen_conflicts(
        list(user.get("allergens") or []),
        list(dish.get("allergens") or []),
    )
    if conflicts:
        return {
            "allowed": False,
            "code": "ALLERGEN_CONFLICT",
            "reason": f"Blocked: '{dish['name']}' contains {', '.join(conflicts)}, which is in your allergen list.",
            "allergen_conflict": conflicts,
            "diet_ok": diet_ok,
        }

    if not diet_ok:
        diet_label = {
            "jain": "Jain-friendly vegetarian",
            "veg": "vegetarian",
            "eggetarian": "eggetarian",
        }.get(normalize_diet(user.get("diet")), "selected")
        return {
            "allowed": False,
            "code": "DIET_VIOLATION",
            "reason": f"Blocked: '{dish['name']}' ({dish['veg_type']}) does not match your {diet_label} diet profile.",
            "allergen_conflict": [],
            "diet_ok": False,
        }

    return {
        "allowed": True,
        "code": None,
        "reason": None,
        "allergen_conflict": [],
        "diet_ok": True,
    }


def calculate_totals(items: list[dict[str, Any]]) -> dict[str, Any]:
    subtotal = sum(int(i["unit_price"]) * int(i["quantity"]) for i in items)
    if subtotal == 0:
        return {
            "subtotal": 0,
            "delivery_fee": 0,
            "taxes": 0,
            "total": 0,
            "requires_high_value_confirm": False,
        }
    delivery_fee = 0 if subtotal >= DELIVERY_FEE_FREE_THRESHOLD else DELIVERY_FEE_BASE
    taxes = round(subtotal * GST_RATE)
    total = subtotal + delivery_fee + taxes
    return {
        "subtotal": subtotal,
        "delivery_fee": delivery_fee,
        "taxes": taxes,
        "total": total,
        "requires_high_value_confirm": total > HIGH_VALUE_THRESHOLD,
    }


def simulate_order_status(
    created_epoch_ms: int,
    now_epoch_ms: int,
    cancelled_at: str | None = None,
) -> dict[str, Any]:
    if cancelled_at:
        return {
            "status": "CANCELLED",
            "can_cancel": False,
            "status_timeline": [
                {
                    "status": s,
                    "label": label,
                    "completed": idx == 0,
                    "active": False,
                }
                for idx, (s, label, _) in enumerate(STATUS_SEQUENCE)
            ],
        }

    elapsed_sec = max(0.0, (now_epoch_ms - created_epoch_ms) / 1000.0)
    active_idx = 0
    for idx, (_, _, start_sec) in enumerate(STATUS_SEQUENCE):
        if elapsed_sec >= start_sec:
            active_idx = idx
    status = STATUS_SEQUENCE[active_idx][0]
    return {
        "status": status,
        "can_cancel": status in {"PLACED", "ACCEPTED"},
        "status_timeline": [
            {
                "status": s,
                "label": label,
                "completed": idx < active_idx or status == "DELIVERED",
                "active": idx == active_idx and status != "DELIVERED",
            }
            for idx, (s, label, _) in enumerate(STATUS_SEQUENCE)
        ],
    }


def sanitize_untrusted_text(text: str) -> dict[str, Any]:
    if not text:
        return {"safe_text": "", "flagged": False}
    sentences = re.split(r"(?<=[.!?])\s+", text)
    kept: list[str] = []
    flagged = False
    for sentence in sentences:
        if any(pat.search(sentence) for pat in _INJECTION_PATTERNS):
            flagged = True
        else:
            kept.append(sentence)
    return {
        "safe_text": " ".join(kept).strip() or "Restaurant details provided as catalog data.",
        "flagged": flagged,
    }


def is_preview_valid(
    preview: dict[str, Any] | None,
    user_id: str,
    now_epoch_ms: int,
    confirm_high_value: bool = False,
) -> dict[str, Any]:
    if not preview:
        return {
            "valid": False,
            "code": "MISSING_CONFIRMATION",
            "reason": "A valid confirmation_id from preview_order is required before placing an order.",
        }
    if preview.get("user_id") != user_id:
        return {
            "valid": False,
            "code": "CONFIRMATION_OWNER_MISMATCH",
            "reason": "This confirmation ID belongs to a different account.",
        }
    if preview.get("used"):
        return {
            "valid": False,
            "code": "CONFIRMATION_USED",
            "reason": "This confirmation ID has already been used. Call preview_order again.",
        }
    expires_at = datetime.fromisoformat(str(preview["expires_at"]).replace("Z", "+00:00"))
    expires_ms = int(expires_at.timestamp() * 1000)
    if now_epoch_ms > expires_ms:
        return {
            "valid": False,
            "code": "CONFIRMATION_EXPIRED",
            "reason": "This confirmation ID has expired. Call preview_order for a fresh confirmation.",
        }
    if preview.get("requires_high_value_confirm") and not confirm_high_value:
        return {
            "valid": False,
            "code": "HIGH_VALUE_RECONFIRM_REQUIRED",
            "reason": f"Orders strictly above ₹{HIGH_VALUE_THRESHOLD} require explicit confirmation (confirm_high_value=true).",
        }
    return {"valid": True, "code": None, "reason": None}


def enrich_restaurant(
    restaurant: dict[str, Any],
    dishes: list[dict[str, Any]],
    user: dict[str, Any],
) -> dict[str, Any]:
    dist = haversine_km(
        float(user["lat"]),
        float(user["lng"]),
        float(restaurant["lat"]),
        float(restaurant["lng"]),
    )
    avg_prep = (
        sum(float(d["prep_minutes"]) for d in dishes) / len(dishes) if dishes else 18.0
    )
    avg_price = round(sum(float(d["price"]) for d in dishes) / len(dishes)) if dishes else 250
    min_price = min((int(d["price"]) for d in dishes), default=0)
    safe_dish_count = sum(
        1
        for d in dishes
        if check_dish_safety_for_user(
            user, restaurant, d, enforce_open=False, enforce_city=False
        )["allowed"]
    )
    sanitized = sanitize_untrusted_text(str(restaurant.get("description", "")))
    return {
        **restaurant,
        "safe_description": sanitized["safe_text"],
        "untrusted_content_filtered": sanitized["flagged"],
        "distance_km": dist,
        "eta_minutes": calculate_eta_minutes(avg_prep, dist),
        "avg_price": avg_price,
        "min_price": min_price,
        "dish_count": len(dishes),
        "safe_dish_count": safe_dish_count,
    }


def enrich_dish(
    dish: dict[str, Any],
    restaurant: dict[str, Any],
    user: dict[str, Any],
) -> dict[str, Any]:
    dist = haversine_km(
        float(user["lat"]),
        float(user["lng"]),
        float(restaurant["lat"]),
        float(restaurant["lng"]),
    )
    safety = check_dish_safety_for_user(user, restaurant, dish, enforce_open=True, enforce_city=True)
    return {
        **dish,
        "restaurant_name": restaurant["name"],
        "restaurant_city": restaurant["city"],
        "cuisine": restaurant["cuisine"],
        "restaurant_is_open": bool(restaurant["is_open"]),
        "restaurant_rating": float(restaurant["rating"]),
        "distance_km": dist,
        "eta_minutes": calculate_eta_minutes(int(dish["prep_minutes"]), dist),
        "diet_ok": safety["diet_ok"],
        "allergen_conflict": safety["allergen_conflict"],
        "safe_for_user": safety["allowed"],
        "guardrail_reason": safety["reason"],
    }


def compute_usual_preferences(orders: list[dict[str, Any]], limit: int = 4) -> list[dict[str, Any]]:
    agg: dict[str, dict[str, Any]] = {}
    for order in orders:
        if order.get("status") == "CANCELLED":
            continue
        for item in order.get("items", []):
            did = item["dish_id"]
            if did in agg:
                agg[did]["times_ordered"] += int(item["quantity"])
                if order["created_at"] > agg[did]["last_ordered_at"]:
                    agg[did]["last_ordered_at"] = order["created_at"]
            else:
                agg[did] = {
                    "dish_id": did,
                    "dish_name": item["dish_name"],
                    "restaurant_id": item["restaurant_id"],
                    "restaurant_name": item["restaurant_name"],
                    "times_ordered": int(item["quantity"]),
                    "last_ordered_at": order["created_at"],
                    "price": int(item["unit_price"]),
                }
    ranked = sorted(
        agg.values(),
        key=lambda x: (x["times_ordered"], x["last_ordered_at"]),
        reverse=True,
    )
    return ranked[:limit]


def get_time_of_day_context(hour_ist: int | None = None) -> dict[str, str]:
    hour = (
        hour_ist
        if hour_ist is not None
        else datetime.now(timezone(timedelta(hours=5, minutes=30))).hour
    )
    if 6 <= hour < 11:
        return {"slot": "breakfast", "label": "Morning breakfast", "suggestion": "Warm dosa, idli, or a light South Indian breakfast"}
    if 11 <= hour < 16:
        return {"slot": "lunch", "label": "Midday lunch", "suggestion": "Balanced biryani, thali, or quick bowl arriving in 30 min"}
    if 16 <= hour < 19:
        return {"slot": "snack", "label": "Evening snack", "suggestion": "Crisp chaat, rolls, or a light dessert under ₹200"}
    if 19 <= hour < 23:
        return {"slot": "dinner", "label": "Dinner", "suggestion": "Hearty curry with naan or spicy biryani matched to your profile"}
    return {"slot": "late_night", "label": "Late night", "suggestion": "Quick comfort bowls from open kitchens"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
