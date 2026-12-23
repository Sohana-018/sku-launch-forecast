"""Lightweight HTTP API wrapping predict.predict_one() for the React app.

Uses only the Python standard library so no extra web dependency is required.

Usage (from repo root):
  .venv\\Scripts\\python.exe FULL_CODE\\api.py
  .venv\\Scripts\\python.exe FULL_CODE\\api.py --port 8000
"""

from __future__ import annotations

import argparse
import datetime as dt
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import secrets
import string
import sys
from urllib.parse import urlparse

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import catalog  # noqa: E402
import predict as predict_mod  # noqa: E402

_SKU_ALPHABET = string.ascii_uppercase + string.digits


def generate_sku_id() -> str:
    """Generate a unique SKU identifier matching the SKU-XXXXXXXX convention."""
    return "SKU-" + "".join(secrets.choice(_SKU_ALPHABET) for _ in range(8))


def _json_safe(obj: object) -> object:
    """Convert numpy/pandas scalars and non-finite floats into JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, str)) or obj is None:
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if hasattr(obj, "item"):
        try:
            return _json_safe(obj.item())
        except Exception:
            pass
    return str(obj)


def _send_json(handler: BaseHTTPRequestHandler, status: int, payload: dict) -> None:
    body = json.dumps(_json_safe(payload)).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
    handler.send_header("Access-Control-Allow-Headers", "Content-Type")
    handler.end_headers()
    handler.wfile.write(body)


def _build_product_payload(raw: dict) -> dict:
    sku_id = str(raw.get("sku_id") or "").strip() or generate_sku_id()
    sub_category = str(raw.get("sub_category") or "").strip().lower()
    price_raw = raw.get("price_inr")
    try:
        price_inr = float(price_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("price_inr must be a positive number.") from exc
    if not math.isfinite(price_inr) or price_inr <= 0:
        raise ValueError("price_inr must be a positive number.")

    launch_date = str(raw.get("launch_date") or "").strip()
    if not launch_date:
        raise ValueError("launch_date must be YYYY-MM-DD")

    try:
        parsed_launch = dt.date.fromisoformat(launch_date)
    except ValueError as exc:
        raise ValueError("launch_date must be YYYY-MM-DD") from exc
    launch_month = parsed_launch.month

    price_band = str(raw.get("price_band") or "").strip().lower()
    if price_band not in ("value", "mid", "premium"):
        price_band = catalog.price_band_for(sub_category, price_inr)

    marketing_flag = 1 if str(raw.get("marketing_spend_flag") or "0").strip() in ("1", "true", "True") else 0

    return {
        "sku_id": sku_id,
        "sku_name": str(raw.get("sku_name") or "").strip() or sku_id,
        "category": str(raw.get("category") or "").strip().lower(),
        "sub_category": sub_category,
        "colour": str(raw.get("colour") or "").strip(),
        "material": str(raw.get("material") or "").strip(),
        "price_inr": price_inr,
        "price_band": price_band,
        "brand_tier": str(raw.get("brand_tier") or "national_brand").strip().lower(),
        "launch_date": launch_date,
        "launch_month": launch_month,
        "marketing_spend_flag": marketing_flag,
    }


class LaunchApiHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        print(f"[api] {self.address_string()} - {format % args}", flush=True)

    def do_OPTIONS(self) -> None:  # noqa: N802
        _send_json(self, 200, {"ok": True})

    def do_HEAD(self) -> None:  # noqa: N802
        self.send_response(200)
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/")
        if path == "/api/health":
            _send_json(self, 200, {"ok": True, "service": "predict_one"})
            return

        if path == "/api/options":
            try:
                opts = catalog.get_options()
                first, last = catalog.launch_window()
                _send_json(
                    self,
                    200,
                    {
                        "options": opts,
                        "launch_window": {
                            "first": str(first) if first else None,
                            "last": str(last) if last else None,
                        },
                    },
                )
            except FileNotFoundError as exc:
                _send_json(self, 503, {"error": f"Pack data missing: {exc}"})
            except Exception as exc:
                _send_json(self, 500, {"error": str(exc)})
            return

        _send_json(self, 404, {"error": f"Unknown endpoint: {path}"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/")
        if path != "/api/predict-one":
            _send_json(self, 404, {"error": f"Unknown endpoint: {path}"})
            return

        try:
            length = int(self.headers.get("Content-Length") or "0")
            raw_bytes = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw_bytes.decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object.")
            product = _build_product_payload(body)
        except (ValueError, json.JSONDecodeError) as exc:
            _send_json(self, 400, {"error": str(exc)})
            return

        try:
            result = predict_mod.predict_one(product)
            result["sku_id"] = product["sku_id"]
            result["sku_name"] = product["sku_name"]
            _send_json(self, 200, result)
        except FileNotFoundError as exc:
            _send_json(
                self,
                503,
                {"error": f"Model bundle or pack data not found on this machine: {exc}"},
            )
        except (ValueError, KeyError) as exc:
            _send_json(self, 400, {"error": str(exc)})
        except Exception as exc:
            _send_json(self, 500, {"error": str(exc)})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run local HTTP API for live new-product forecasts.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    server = ThreadingHTTPServer((args.host, args.port), LaunchApiHandler)
    print(f"Launchline API listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
