from __future__ import annotations

import argparse
import json
import mimetypes
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import torch

from src.generate import generate_date, load_model
from src.tokenizer import decade_map, month_map, weekday_map


ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "ui"
DEFAULT_CHECKPOINT = ROOT / "kaggle" / "output" / "cvae_date_generator.pt"
DEFAULT_METRICS = ROOT / "kaggle" / "output" / "metrics.json"


class DateGeneratorApp:
    def __init__(self, checkpoint_path: Path, metrics_path: Path):
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.checkpoint = load_model(checkpoint_path, map_location=self.device)
        self.model.to(self.device)
        self.metrics_path = metrics_path

    def generate(self, payload: dict) -> dict:
        weekday = str(payload.get("weekday", "THU"))
        month = str(payload.get("month", "NOV"))
        leap = str(payload.get("leap", "False"))
        decade = str(payload.get("decade", "217"))
        count = int(payload.get("count", 5))
        max_attempts = int(payload.get("max_attempts", 512))
        strict = bool(payload.get("strict", True))

        count = max(1, min(count, 50))
        max_attempts = max(0, min(max_attempts, 5000))

        results = generate_date(
            self.model,
            weekday,
            month,
            leap,
            decade,
            num_samples=count,
            strict=strict,
            max_attempts=max_attempts,
            device=self.device,
        )
        return {
            "condition": {
                "weekday": weekday,
                "month": month,
                "leap": leap,
                "decade": decade,
            },
            "strict": strict,
            "device": str(self.device),
            "results": [asdict(result) for result in results],
        }

    def summary(self) -> dict:
        final_metrics = {}
        if self.metrics_path.exists():
            metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            if metrics:
                final_metrics = metrics[-1]
        return {
            "device": str(self.device),
            "checkpoint_epochs": len(self.checkpoint.get("metrics", [])),
            "available": {
                "weekdays": list(weekday_map.keys()),
                "months": list(month_map.keys()),
                "leaps": ["False", "True"],
                "decades": list(decade_map.keys()),
            },
            "final_metrics": final_metrics,
        }


def make_handler(app: DateGeneratorApp):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/summary":
                self._send_json(app.summary())
                return
            if parsed.path == "/api/generate":
                payload = {key: values[-1] for key, values in parse_qs(parsed.query).items()}
                payload["count"] = int(payload.get("count", 5))
                payload["max_attempts"] = int(payload.get("max_attempts", 512))
                payload["strict"] = str(payload.get("strict", "true")).lower() != "false"
                self._send_json(app.generate(payload))
                return

            path = STATIC_DIR / ("index.html" if parsed.path in {"", "/"} else parsed.path.lstrip("/"))
            if not path.resolve().is_relative_to(STATIC_DIR.resolve()) or not path.exists() or not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            content = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/api/generate":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                self._send_json(app.generate(payload))
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

        def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
            content = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Local UI for the conditional VAE date generator.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--metrics", default=str(DEFAULT_METRICS))
    args = parser.parse_args()

    app = DateGeneratorApp(Path(args.checkpoint), Path(args.metrics))
    server = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    print(f"Date generator UI running at http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()

