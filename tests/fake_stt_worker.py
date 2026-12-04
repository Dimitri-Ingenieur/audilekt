#!/usr/bin/env python3
"""fake_stt_worker.py: steht in Tests für stt_worker.py. Nur Standardbibliothek, ohne GPU.

Gleiche Aufrufzeile und dasselbe Protokoll wie stt_worker.py: Fortschritt als JSON-Zeilen auf stdout,
am Ende {"done": true, "stats": {...}}, das Transkript als <name>.txt, .srt und .json im --out-dir.
FAKE_STT_SLEEP (Sekunden, Default 6) bestimmt, wie lange der Auftrag läuft.
"""
import argparse
import json
import os
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("source")
parser.add_argument("--out-dir", required=True)
parser.add_argument("--name", default="transcript")
parser.add_argument("--model")
parser.add_argument("--language")
parser.add_argument("--no-diarize", action="store_true")
args = parser.parse_args()

out = Path(args.out_dir)
sleep = float(os.environ.get("FAKE_STT_SLEEP", "6"))
for pct in (5, 30, 60, 90):
    print(json.dumps({"pct": pct, "step": f"Schritt {pct}"}), flush=True)
    time.sleep(sleep / 4)
for extension, body in (("txt", "Hallo.\n"), ("srt", "1\n00:00:00,000 --> 00:00:01,000\nHallo.\n"),
                        ("json", json.dumps({"segments": [{"start": 0, "end": 1, "text": "Hallo."}]}))):
    (out / f"{args.name}.{extension}").write_text(body, encoding="utf-8")
print(json.dumps({"done": True, "stats": {"segments": 1, "language": args.language or "de"}}), flush=True)
