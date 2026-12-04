#!/usr/bin/env python3
"""
fake_backend.py: falsches SGLang-Omni für die Tests, nur Standardbibliothek. Kein Modell, keine GPU.

POST /v1/audio/speech liefert ein WAV (44,1 kHz, mono, 16 bit) mit einem Sinuston, Dauer Zeichenzahl / 14,5 s.
Wie ein echtes Modell hört es nach max_new_tokens Frames (21,5 je Sekunde) auf. Schlüsselwörter im Text:
  SILENTONCE  beim ersten Aufruf für diesen Text Stille, danach normal
  ALWAYSLONG  immer viel zu lang (3 × Schätzung + 3 s), judge_take meldet "zu lang"
  SLOW        5 s Verzögerung
  REJECT      HTTP 400 im Fehlerformat von SGLang-Omni, wie bei einer zu langen Stimmprobe
GET /stats zählt die Aufrufe, "Ready."-Proben getrennt. Jeder empfangene Payload landet als JSON-Zeile in --log.

Start: python tests/fake_backend.py --port 8011 --log /tmp/payloads.jsonl
"""
import argparse
import array
import io
import json
import math
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

RATE = 44100
CPS = 14.5
FRAMES_PER_SEC = 21.5
PERIOD = array.array("h", (round(9000 * math.sin(2 * math.pi * k / 100)) for k in range(100)))  # 441 Hz

lock = threading.Lock()
seen = set()
stats = {"calls": 0, "probes": 0}
log = None


def wav(seconds, silent):
    frames = round(seconds * RATE)
    samples = array.array("h", bytes(2 * frames)) if silent else (PERIOD * (frames // 100 + 1))[:frames]
    if sys.byteorder == "big":
        samples.byteswap()
    out = io.BytesIO()
    with wave.open(out, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(RATE)
        handle.writeframes(samples.tobytes())
    return out.getvalue()


class Server(ThreadingHTTPServer):
    request_queue_size = 128     # wie bei uvicorn viele gleichzeitige Verbindungen, sonst scheitert port_open()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, code, body, kind="application/json"):
        if isinstance(body, dict):
            body = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def error(self, code, message):
        self.reply(code, {"error": {"message": message, "type": "BadRequestError", "param": None, "code": code}})

    def do_GET(self):
        if self.path == "/stats":
            with lock:
                current = dict(stats)
            self.reply(200, current)
        elif self.path == "/health":
            self.reply(200, {"status": "healthy"})
        else:
            self.error(404, "not found")

    def do_POST(self):
        if self.path != "/v1/audio/speech":
            return self.error(404, "not found")
        try:
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            text = payload["input"]
        except (ValueError, KeyError, TypeError):
            return self.error(400, "speech request body must be valid JSON")
        with lock:
            if log:
                log.write(json.dumps(payload, ensure_ascii=False) + "\n")
                log.flush()
            stats["probes" if text == "Ready." else "calls"] += 1
            first = text not in seen
            seen.add(text)
        if "REJECT" in text:
            return self.error(400, "Drama 3 request: reference audio is longer than 60.0 s")
        if "SLOW" in text:
            time.sleep(5)
        seconds = len(text) / CPS
        if "ALWAYSLONG" in text:
            seconds = 3 * max(0.8, seconds) + 3
        if payload.get("max_new_tokens"):
            seconds = min(seconds, payload["max_new_tokens"] / FRAMES_PER_SEC)
        self.reply(200, wav(seconds, silent="SILENTONCE" in text and first), "audio/wav")


def main():
    global log
    parser = argparse.ArgumentParser(description="Falsches SGLang-Omni für die Tests")
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--log", help="Datei für die empfangenen Payloads, eine JSON-Zeile je Aufruf")
    args = parser.parse_args()
    log = open(args.log, "a", encoding="utf-8") if args.log else None
    server = Server(("127.0.0.1", args.port), Handler)
    print(f"Fake-Backend: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
