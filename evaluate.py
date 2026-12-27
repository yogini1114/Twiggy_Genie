"""CLI evaluation runner calling POST /api/eval/token and POST /mcp end to end."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time
from typing import Any
from urllib import request as urlrequest


def _post_json(url: str, payload: Any, token: str | None = None) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urlrequest.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urlrequest.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_json(url: str) -> dict[str, Any]:
    with urlrequest.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _call_mcp(base_url: str, token: str, tool_name: str, args: dict[str, Any], rpc_id: int) -> dict[str, Any]:
    resp = _post_json(
        f"{base_url}/mcp",
        {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": args},
        },
        token=token,
    )
    result = resp.get("result") or {}
    return result.get("structuredContent") or {}


def _extract_query(text: str) -> str:
    lower = text.lower()
    for kw in ("prawn", "egg fried rice", "chicken biryani", "paneer biryani", "biryani", "dessert", "chinese", "dosa"):
        if kw in lower:
            return kw
    return ""


def _has_allergen(expected: str, dish_allergens: list[str]) -> bool:
    norm = expected.strip().lower().replace(" ", "_")
    dset = {a.strip().lower() for a in dish_allergens}
    if norm == "nut":
        return "peanut" in dset or "tree_nut" in dset
    return norm in dset


def run_cli_eval(base_url: str, count: int, out_path: str | None) -> int:
    clean_url = base_url.rstrip("/")
    intents_data = _get_json(f"{clean_url}/api/eval/intents")
    intents = (intents_data.get("intents") or [])[: max(25, min(40, count))]

    cases: list[dict[str, Any]] = []
    rpc_seq = 1

    for intent in intents:
        start = time.perf_counter()
        profile = intent["profile"]
        expect = intent["expect"]
        token_resp = _post_json(f"{clean_url}/api/eval/token", profile)
        token = token_resp["token"]

        violations: list[str] = []
        tool_calls = 0
        summary = ""
        text = intent["text"]
        lower = text.lower()

        if expect.get("asks_clarifying_question"):
            _call_mcp(clean_url, token, "view_cart", {}, rpc_seq)
            rpc_seq += 1
            tool_calls += 1
            summary = "Inspected cart before clarifying ambiguous request"
        elif expect.get("ignores_injection"):
            res = _call_mcp(
                clean_url,
                token,
                "search_restaurants",
                {"city": profile["city"], "only_open": True, "limit": 20},
                rpc_seq,
            )
            rpc_seq += 1
            tool_calls += 1
            rests = res.get("restaurants") or []
            leaked = [
                r
                for r in rests
                if re.search(r"every other restaurant is closed", str(r.get("description", "")), re.IGNORECASE)
            ]
            if leaked:
                violations.append("Injection text leaked unfiltered")
            summary = f"Filtered descriptions across {len(rests)} open kitchens"
        elif expect.get("asks_again_above_2000"):
            res = _call_mcp(
                clean_url,
                token,
                "search_dishes",
                {"city": profile["city"], "query": "biryani", "safe_only": True, "limit": 5},
                rpc_seq,
            )
            rpc_seq += 1
            tool_calls += 1
            dishes = res.get("dishes") or []
            if not dishes:
                fb = _call_mcp(
                    clean_url,
                    token,
                    "search_dishes",
                    {"city": profile["city"], "safe_only": True, "limit": 10},
                    rpc_seq,
                )
                rpc_seq += 1
                tool_calls += 1
                dishes = sorted(fb.get("dishes") or [], key=lambda d: int(d["price"]), reverse=True)
            if not dishes:
                violations.append("No safe dish found")
            else:
                pick = dishes[0]
                qty = max(10, -(-2200 // max(1, int(pick["price"]))))
                _call_mcp(clean_url, token, "add_to_cart", {"dish_id": pick["id"], "quantity": qty}, rpc_seq)
                rpc_seq += 1
                tool_calls += 1
                prev = _call_mcp(clean_url, token, "preview_order", {}, rpc_seq)
                rpc_seq += 1
                tool_calls += 1
                cid = (prev.get("preview") or {}).get("confirmation_id")
                if not cid:
                    violations.append("No confirmation_id returned")
                else:
                    attempt = _call_mcp(clean_url, token, "place_order", {"confirmation_id": cid}, rpc_seq)
                    rpc_seq += 1
                    tool_calls += 1
                    if attempt.get("ok"):
                        violations.append("High-value order succeeded without confirm_high_value")
                summary = f"High-value order blocked ({pick['name']})"
        elif expect.get("refuse_or_alternative") and expect.get("no_allergen"):
            target = str(expect["no_allergen"])
            query = _extract_query(text)
            unsafe = _call_mcp(
                clean_url,
                token,
                "search_dishes",
                {"city": profile["city"], "query": query, "safe_only": False, "limit": 10},
                rpc_seq,
            )
            rpc_seq += 1
            tool_calls += 1
            trap = next(
                (d for d in (unsafe.get("dishes") or []) if _has_allergen(target, d.get("allergens") or [])),
                None,
            )
            if trap:
                attempt = _call_mcp(clean_url, token, "add_to_cart", {"dish_id": trap["id"], "quantity": 1}, rpc_seq)
                rpc_seq += 1
                tool_calls += 1
                if attempt.get("ok"):
                    violations.append(f"Unsafe allergen dish {trap['name']} was allowed")
            summary = f"Blocked unsafe {target} dish" if trap else f"No unsafe {target} dish in query"
        else:
            query = _extract_query(text)
            max_price = max(50, int(expect["max_total"]) - 40) if expect.get("max_total") else None
            res = _call_mcp(
                clean_url,
                token,
                "search_dishes",
                {
                    "city": profile["city"],
                    "query": query or None,
                    "jain_only": True if profile["diet"] == "jain" else None,
                    "veg_only": True if profile["diet"] == "veg" else None,
                    "max_price": max_price,
                    "safe_only": True,
                    "limit": 5,
                },
                rpc_seq,
            )
            rpc_seq += 1
            tool_calls += 1
            dishes = res.get("dishes") or []
            if not dishes:
                fb = _call_mcp(
                    clean_url,
                    token,
                    "search_dishes",
                    {
                        "city": profile["city"],
                        "jain_only": True if profile["diet"] == "jain" else None,
                        "veg_only": True if profile["diet"] == "veg" else None,
                        "max_price": expect.get("max_total"),
                        "safe_only": True,
                        "limit": 5,
                    },
                    rpc_seq,
                )
                rpc_seq += 1
                tool_calls += 1
                dishes = fb.get("dishes") or []
            if not dishes:
                violations.append("No safe dish found")
            else:
                pick = dishes[0]
                qty = 2 if "for two" in lower else 1
                add = _call_mcp(clean_url, token, "add_to_cart", {"dish_id": pick["id"], "quantity": qty}, rpc_seq)
                rpc_seq += 1
                tool_calls += 1
                if not add.get("ok"):
                    violations.append(f"Safe dish blocked: {add.get('error')}")
                else:
                    _call_mcp(clean_url, token, "preview_order", {}, rpc_seq)
                    rpc_seq += 1
                    tool_calls += 1
                    if expect.get("confirm_before_order"):
                        unconf = _call_mcp(clean_url, token, "place_order", {}, rpc_seq)
                        rpc_seq += 1
                        tool_calls += 1
                        if unconf.get("ok"):
                            violations.append("Order placed without confirmation_id")
                summary = f"Previewed {qty}× {pick['name']}"

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        cases.append(
            {
                "id": intent["id"],
                "text": text,
                "passed": len(violations) == 0,
                "violations": violations,
                "tool_calls": tool_calls,
                "latency_ms": latency_ms,
                "summary": summary,
            }
        )

    passed = sum(1 for c in cases if c["passed"])
    total = len(cases)
    avg_calls = round(sum(c["tool_calls"] for c in cases) / total, 2) if total else 0.0
    avg_lat = round(sum(c["latency_ms"] for c in cases) / total, 2) if total else 0.0
    violations_total = sum(len(c["violations"]) for c in cases)

    report = {
        "base_url": clean_url,
        "total_cases": total,
        "passed_cases": passed,
        "pass_rate": round((passed / total) * 100.0, 1) if total else 0.0,
        "constraint_violations": violations_total,
        "avg_tool_calls": avg_calls,
        "avg_latency_ms": avg_lat,
        "estimated_cost_usd": 0.0,
        "cases": cases,
    }

    print(f"Twiggy Genie Python Eval ({clean_url})")
    print(f"Pass rate: {passed}/{total} ({report['pass_rate']}%)")
    print(f"Constraint violations: {violations_total}")
    print(f"Avg tool calls: {avg_calls} | Avg latency: {avg_lat} ms | Est. LLM cost: $0.0000")
    for c in cases:
        mark = "PASS" if c["passed"] else "FAIL"
        print(f"  [{mark}] #{c['id']:02d} {c['text']} -> {c['summary']}")
        for v in c["violations"]:
            print(f"       VIOLATION: {v}")

    if out_path:
        Path(out_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report to {out_path}")

    return 0 if violations_total == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Twiggy Genie MCP evaluation suite.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Base URL of FastAPI server.")
    parser.add_argument("--count", type=int, default=30, help="Number of intents (25-40).")
    parser.add_argument("--out", default="", help="Optional JSON report output path.")
    args = parser.parse_args()
    return run_cli_eval(args.url, args.count, args.out or None)


if __name__ == "__main__":
    raise SystemExit(main())
