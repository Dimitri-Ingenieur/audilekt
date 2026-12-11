#!/usr/bin/env python3
"""
tts_webui.py: Text eingeben oder DOCX/TXT hochladen, MP3 bekommen. Start in der Conda-Umgebung: python tts_webui.py
Startet Fish Audio Drama 3 (SGLang-Omni) bei Bedarf selbst, Merge und Encoding über ffmpeg.
Dazu eine synchrone Speech-API im Dialekt von SGLang-Omni: POST /v1/audio/speech macht aus einem Satz ein WAV.

Und andersherum: Audio oder Video hochladen, Transkript bekommen (TXT, SRT, JSON), auf derselben Seite.
Whisper und pyannote laufen dafür je Auftrag in einem eigenen Prozess (stt_worker.py) mit dem Python
der Whisper-Umgebung (stt_python). Beide Auftragsarten teilen sich eine Warteschlange, auf der GPU
rechnet also immer nur ein Auftrag.

Einstellungen stehen in config.toml, jede lässt sich per TTS_*-Umgebungsvariable überschreiben.
"""
from __future__ import annotations

import atexit
import base64
import http.client
import io
import ipaddress
import json
import math
import os
import queue
import re
import secrets
import shlex
import shutil
import signal
import site
import socket
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import wave
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from xml.etree import ElementTree as ET

from flask import Flask, abort, jsonify, render_template, request, send_file


# ---------------------------------------------------------------- CONFIG
BASE = Path(__file__).resolve().parent


def _load_config():
    path = BASE / os.environ.get("TTS_CONFIG", "config.toml")
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        sys.exit(f"{path}: {exc}")


_CONFIG = _load_config()
_KNOWN_KEYS = set()


def _env(name, default, cast=str):
    """Reihenfolge: Umgebungsvariable TTS_X, dann Schlüssel x in config.toml, dann Default."""
    key = name.removeprefix("TTS_").lower()
    _KNOWN_KEYS.add(key)
    value = os.environ.get(name)
    if value in (None, ""):
        value = _CONFIG.get(key)
    return cast(value) if value not in (None, "") else default


HOST = _env("TTS_HOST", "0.0.0.0")
PORT = _env("TTS_PORT", 8090, int)
TITLE = _env("TTS_TITLE", "Audilekt")
DATA = BASE / _env("TTS_DATA_DIR", "data")
VOICES = BASE / _env("TTS_VOICES_DIR", "voices")
MAX_UPLOAD_MB = _env("TTS_MAX_UPLOAD_MB", 50, int)
KEEP_DAYS = _env("TTS_KEEP_DAYS", 30, int)

API_TOKEN = _env("TTS_API_TOKEN", "")                    # Bearer-Token für Zugriffe aus dem Netz
TRUST_LOCALHOST = _env("TTS_TRUST_LOCALHOST", 1, int)    # Anfragen von localhost gelten als berechtigt
API_MAX_CHARS = _env("TTS_API_MAX_CHARS", 3000, int)     # längster Text pro API-Anfrage
API_GPU_WAIT_SEC = _env("TTS_API_GPU_WAIT_SEC", 120, int) # so lange auf freien VRAM warten, dann 503
HTTP_THREADS = _env("TTS_HTTP_THREADS", 32, int)         # jede laufende API-Anfrage belegt einen Thread

BACKEND_URL = _env("TTS_BACKEND_URL", "http://127.0.0.1:8010").rstrip("/")
AUTOSTART = _env("TTS_AUTOSTART", 1, int)                # Backend bei Bedarf selbst starten
MODEL_PATH = _env("TTS_MODEL", "./drama-3")              # lokaler Ordner oder Hugging-Face-Repo-ID
if (BASE / MODEL_PATH).is_dir():
    MODEL_PATH = str((BASE / MODEL_PATH).resolve())
ENGINE_MEMORY = _env("TTS_ENGINE_MEM", "0.75")           # Anteil des VRAM für die Engine
MAX_RUNNING = _env("TTS_MAX_RUNNING", "64")              # parallele Requests im Backend
BACKEND_ARGS = shlex.split(_env("TTS_BACKEND_ARGS", "")) # weitere Flags für sgl-omni serve
IDLE_STOP_SEC = _env("TTS_IDLE_STOP_SEC", 600, int)      # selbst gestartetes Backend danach beenden, 0 = nie
START_TIMEOUT_SEC = _env("TTS_START_TIMEOUT_SEC", 1200, int)
MIN_FREE_GIB = _env("TTS_MIN_FREE_GIB", 85.0, float)     # 0.75 Engine + 0.10 Vocoder + 6 GiB Reserve auf 96 GB

CONCURRENCY = _env("TTS_CONCURRENCY", 32, int)           # parallele Requests, höher = mehr GPU-Last
CHUNK_BYTES = _env("TTS_CHUNK_BYTES", 280, int)          # unter der internen Stückelung (~300 Byte)
MAX_DRAWS = _env("TTS_MAX_DRAWS", 3, int)                # Neuversuche je Abschnitt bei Stille/Loop
CPS = _env("TTS_CPS", 14.5, float)                       # Zeichen/s für die Längenschätzung
REQUEST_TIMEOUT_SEC = _env("TTS_REQUEST_TIMEOUT_SEC", 900, int)
# Leer = Server-Defaults (temperature 1.0, top_p 0.9, kein top_k). Laut SGLang-Omni-Quellcode
# lässt ein top_k von 30 einen Stream nach der ersten Phrase verstummen.
SAMPLING = {name: value for name, value in (("temperature", _env("TTS_TEMPERATURE", None, float)),
                                            ("top_p", _env("TTS_TOP_P", None, float)),
                                            ("top_k", _env("TTS_TOP_K", None, int))) if value is not None}

VOICE_URL = _env("TTS_VOICE_URL", "https://huggingface.co/datasets/zhaochenyang20/seed-tts-eval-mini/"
                                   "resolve/main/en/prompt-wavs/common_voice_en_10119832.wav")
VOICE_TEXT = "We asked over twenty different people, and they all said it was his."

READ_TABLES = _env("TTS_READ_TABLES", 1, int)            # DOCX-Tabellen zeilenweise vorlesen
ALLOW_TAGS = _env("TTS_ALLOW_TAGS", 0, int)              # 1 = [whisper] usw. an das Modell durchreichen
SPEAK_ABBREVIATIONS = _env("TTS_SPEAK_ABBREVIATIONS", 1, int)  # "Nr." als "Nummer" vorlesen, siehe _SPOKEN
GAP_SENTENCE_MS = _env("TTS_GAP_SENTENCE_MS", 250, int)
GAP_PARAGRAPH_MS = _env("TTS_GAP_PARAGRAPH_MS", 650, int)
GAP_HEADING_MS = _env("TTS_GAP_HEADING_MS", 900, int)

FFMPEG = _env("TTS_FFMPEG", "/usr/bin/ffmpeg" if Path("/usr/bin/ffmpeg").exists() else "ffmpeg")
MP3_BITRATE = _env("TTS_MP3_BITRATE", "128k")
LOUDNORM = _env("TTS_LOUDNORM", 1, int)

# Transkription (Audio/Video → Text): stt_worker.py läuft je Auftrag als eigener Prozess.
ENABLE_TTS = _env("TTS_ENABLE_TTS", 1, int)              # 0 = nur transkribieren (Rechner ohne Drama 3)
ENABLE_STT = _env("TTS_ENABLE_STT", 1, int)              # 0 = nur vorlesen, alles wie bisher
STT_PYTHON = os.path.expanduser(_env("TTS_STT_PYTHON", sys.executable))  # Python der Whisper-Umgebung
STT_WORKER = (BASE / os.path.expanduser(_env("TTS_STT_WORKER", "stt_worker.py"))).resolve()
STT_MODELS = (BASE / os.path.expanduser(_env("TTS_STT_MODELS_DIR", str(STT_WORKER.parent / "models")))).resolve()
STT_MODEL = _env("TTS_STT_MODEL", "large-v3")            # vorausgewähltes Modell
STT_MAX_UPLOAD_MB = _env("TTS_STT_MAX_UPLOAD_MB", 4096, int)
STT_MIN_FREE_GIB = _env("TTS_STT_MIN_FREE_GIB", 10.0, float)  # weniger frei: unbenutztes TTS-Backend weicht, 0 = nie
STT_KEEP_SOURCE = _env("TTS_STT_KEEP_SOURCE", 0, int)    # 1 = Aufnahme nach dem Transkribieren behalten

for _key in sorted(_CONFIG.keys() - _KNOWN_KEYS):
    print(f"config.toml: unbekannter Schlüssel {_key!r} wird ignoriert", flush=True)

# Eine Einstellung, mit der der Dienst nicht arbeiten kann, soll beim Start auffallen und nicht mitten im Auftrag.
# 0 bei chunk_bytes ergäbe Abschnitte ohne Zeichen, 0 bei concurrency einen Absturz im Auftrag und 0 bei cps eine
# Division durch null in der Längenschätzung.
_SETTING_MINIMUMS = (("TTS_PORT", PORT, 1, "port"), ("TTS_MAX_UPLOAD_MB", MAX_UPLOAD_MB, 1, "max_upload_mb"),
                     ("TTS_HTTP_THREADS", HTTP_THREADS, 1, "http_threads"),
                     ("TTS_API_MAX_CHARS", API_MAX_CHARS, 1, "api_max_chars"),
                     ("TTS_CONCURRENCY", CONCURRENCY, 1, "concurrency"),
                     ("TTS_CHUNK_BYTES", CHUNK_BYTES, 20, "chunk_bytes"),
                     ("TTS_MAX_DRAWS", MAX_DRAWS, 1, "max_draws"), ("TTS_CPS", CPS, 0.1, "cps"),
                     ("TTS_REQUEST_TIMEOUT_SEC", REQUEST_TIMEOUT_SEC, 1, "request_timeout_sec"))
for _name, _value, _minimum, _key in _SETTING_MINIMUMS:
    if _value < _minimum:
        sys.exit(f"{_name} ({_key} in config.toml) ist {_value}, mindestens {_minimum} ist nötig.")

SAMPLE_RATE = 44100
FRAMES_PER_SEC = 21.5        # Codec-Frames je Sekunde, Einheit von max_new_tokens
MAX_FRAMES = 2048
MAX_REFERENCE_BYTES = 10 * 1024 * 1024   # Inline-Stimmprobe dekodiert, wie MAX_REFERENCE_AUDIO_BYTES in SGLang-Omni
JOBS_DIR = DATA / "jobs"
BACKEND_LOG = DATA / "backend.log"
ACTIVE = {"queued", "preparing", "waiting_gpu", "starting", "running", "encoding"}
STT_LOG = DATA / "stt.log"
MEDIA_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".wma", ".aac",
                    ".mp4", ".mkv", ".avi", ".mov", ".webm"}
_MEDIA_SUFFIX = re.compile("(?i)(?:%s)$" % "|".join(re.escape(e) for e in sorted(MEDIA_EXTENSIONS)))
STT_FORMATS = {"txt": "text/plain", "srt": "application/x-subrip", "json": "application/json"}


class BackendError(RuntimeError):
    pass


class BackendRejected(BackendError):
    """Das Backend lehnt die Anfrage ab (HTTP 4xx), etwa wegen einer zu langen Stimmprobe."""


class Cancelled(Exception):
    pass


# ---------------------------------------------------------------- Text aus DOCX/TXT
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_INLINE = {W + t for t in ("hyperlink", "ins", "moveTo", "smartTag", "sdt", "sdtContent",
                           "fldSimple", "customXml", "dir", "bdo")}
_HEADING = re.compile(r"(?i)^(heading|überschrift|berschrift|title|titel|subtitle|untertitel)")
_FALSE = {"0", "false", "off"}


def _run_text(run, out):
    props = run.find(W + "rPr")
    if props is not None:
        hidden = props.find(W + "vanish")
        if hidden is not None and hidden.get(W + "val", "1") not in _FALSE:
            return
    for node in run:
        if node.tag == W + "t":
            out.append(node.text or "")
        elif node.tag in (W + "tab", W + "br", W + "cr"):
            out.append(" ")
        elif node.tag == W + "noBreakHyphen":
            out.append("-")


def _inline_text(parent, out):
    for node in parent:
        if node.tag == W + "r":
            _run_text(node, out)
        elif node.tag in _INLINE:
            _inline_text(node, out)


def _paragraph(par):
    out = []
    _inline_text(par, out)
    kind = "p"
    props = par.find(W + "pPr")
    if props is not None:
        style = props.find(W + "pStyle")
        if style is not None and _HEADING.match(style.get(W + "val", "")):
            kind = "h"
        if props.find(W + "outlineLvl") is not None:
            kind = "h"
    return "".join(out), kind


def _cell_text(cell):
    parts = []
    for node in cell:
        if node.tag == W + "p":
            parts.append(_paragraph(node)[0])
        elif node.tag == W + "tbl":
            parts.extend(_cell_text(c) for row in node.findall(W + "tr") for c in row.findall(W + "tc"))
    return " ".join(p.strip() for p in parts if p.strip())


def _block_items(parent, out):
    for node in parent:
        if node.tag == W + "p":
            out.append(_paragraph(node))
        elif node.tag == W + "tbl" and READ_TABLES:
            for row in node.findall(W + "tr"):
                cells = [t for t in (_cell_text(c) for c in row.findall(W + "tc")) if t]
                if cells:
                    out.append((", ".join(cells), "p"))
        elif node.tag in (W + "sdt", W + "sdtContent", W + "customXml"):
            _block_items(node, out)


def docx_paragraphs(path):
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo("word/document.xml")
        if info.file_size > 300 * 1024 * 1024:
            raise ValueError("document.xml ist zu groß")
        xml = archive.read(info)
    if b"<!DOCTYPE" in xml[:4096]:
        raise ValueError("DOCTYPE in document.xml")
    body = ET.fromstring(xml).find(W + "body")
    if body is None:
        raise ValueError("kein Dokumentkörper")
    out = []
    _block_items(body, out)
    return out


def _decode(raw):
    if raw[:3] == b"\xef\xbb\xbf":
        return raw[3:].decode("utf-8", "replace")
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", "replace")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", "replace")


def txt_paragraphs(path):
    text = _decode(path.read_bytes()).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(\w)-\n(?=[a-zäöü])", r"\1", text)
    blocks = [b for b in re.split(r"\n[ \t]*\n+", text) if b.strip()]
    if len(blocks) == 1:
        lines = [l for l in blocks[0].split("\n") if l.strip()]
        longest = max((len(l) for l in lines), default=0)
        wrapped = (len(lines) > 5 and longest <= 120
                   and sum(len(l) >= 0.7 * longest for l in lines) / len(lines) > 0.6)
        if not wrapped:
            return [(l, "p") for l in lines]
    paragraphs = [(b.replace("\n", " "), "p") for b in blocks]
    # Eine deutlich kürzere erste Zeile ist eine Überschrift, kein umbrochener Satzanfang.
    first = [l for l in blocks[0].split("\n") if l.strip()] if blocks else []
    if len(first) > 1 and len(first[0].strip()) < 0.6 * max(len(l) for l in first[1:]):
        paragraphs[:1] = [(first[0], "h"), (" ".join(first[1:]), "p")]
    return paragraphs


_CHAR_MAP = str.maketrans({"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl",
                           "\u00ad": "", "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "",
                           "\u00a0": " ", "\u2009": " ", "\u202f": " "})

# Aussprache: Abkürzungen und Zeichen, die das Modell sonst buchstabenweise oder falsch liest. Nur eindeutige
# Fälle ohne Grammatikwechsel: "Nr." ist immer "Nummer", "Mio." fehlt dagegen, weil "1 Mio." zu "1 Millionen"
# würde. Ausschalten mit speak_abbreviations = false.
_SPOKEN = {"nr.": "Nummer", "abb.": "Abbildung", "anm.": "Anmerkung", "aufl.": "Auflage", "bsp.": "Beispiel",
           "bspw.": "beispielsweise", "bzw.": "beziehungsweise", "ca.": "circa", "dgl.": "dergleichen",
           "ebd.": "ebenda", "evtl.": "eventuell", "ggf.": "gegebenenfalls", "hrsg.": "Herausgeber",
           "inkl.": "inklusive", "usw.": "und so weiter", "vgl.": "vergleiche", "zzgl.": "zuzüglich",
           "z.b.": "zum Beispiel", "d.h.": "das heißt", "u.a.": "unter anderem", "u.ä.": "und Ähnliches",
           "o.ä.": "oder Ähnliches", "i.d.r.": "in der Regel", "s.o.": "siehe oben", "s.u.": "siehe unten"}


def _spoken_pattern(spoken):
    """Abkürzungen als Muster, Abstand nach jedem Punkt elastisch: "z. B." und "z.B." treffen beide."""
    parts = [re.escape(key).replace(r"\.", r"\.\s*").removesuffix(r"\s*")
             for key in sorted(spoken, key=len, reverse=True)]
    return re.compile(rf"(?<![^\W\d_])(?:{'|'.join(parts)})(?![^\W\d_])", re.IGNORECASE)


_SPOKEN_PATTERN = _spoken_pattern(_SPOKEN)
# "50 %" und "3,50 €" mit dem Abstand davor, damit nach dem Einsetzen kein doppeltes Leerzeichen bleibt.
_SPOKEN_SYMBOLS = ((re.compile(r"(?<=\d)\s*%"), " Prozent"), (re.compile(r"(?<=\d)\s*€"), " Euro"),
                   (re.compile(r"€\s*(?=\d)"), "Euro "))


def _speak(match):
    value = _SPOKEN[re.sub(r"\s+", "", match.group(0)).lower()]
    before = match.string[:match.start()].rstrip()
    if not before or before[-1] in ".!?…:;":
        value = value[:1].upper() + value[1:]
    return value + " "


def clean(text):
    text = unicodedata.normalize("NFC", text).translate(_CHAR_MAP)
    text = re.sub(r"[\x00-\x08\x0e-\x1f]", " ", text)
    text = re.sub(r"<\|.*?\|>", " ", text)
    text = re.sub(r"https?://(?:www\.)?([^/\s]+)\S*", r"\1", text)
    if SPEAK_ABBREVIATIONS:
        text = _SPOKEN_PATTERN.sub(_speak, text)
        for pattern, replacement in _SPOKEN_SYMBOLS:
            text = pattern.sub(replacement, text)
    if not ALLOW_TAGS:
        text = re.sub(r"\s*\[\d+(?:\s*[,;–-]\s*\d+)*\]", "", text)
        text = text.replace("[", "(").replace("]", ")")
    return re.sub(r"\s+", " ", text).strip()


# Ein Punkt, der keinen Satz beendet: Abkürzungen, Initialen und Ketten wie "z. B." oder "i. d. R.".
_NOT_A_STOP = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|cf|al|Fig|Figs|Eq|Eqs|No|Nos|Vol|pp|ca|approx|"
    r"Inc|Ltd|Co|Ref|Refs|Sec|Ch|Dept|Univ|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|"
    r"Nr|Abb|Abs|Abk|Anh|Anm|Art|Aufl|Bd|Bde|Bl|Bsp|bspw|bzw|dgl|ebd|evtl|ff|ggf|Hrsg|Jh|Jhd|Kap|Kl|"
    r"Mio|Mrd|sog|Std|Tel|Str|usw|vgl|Ziff|zzgl|Hr|Hrn)"
    r"|(?:\b[A-Za-zÄÖÜäöüß]\.\s*)+"
    r"|e\.\s?g|i\.\s?e)"
    r"\.?[\"„“”’»)]*\s*$", re.IGNORECASE)

_MONTHS = {"januar", "jänner", "februar", "märz", "april", "mai", "juni", "juli", "august",
           "september", "oktober", "november", "dezember"}
# Nach einer Ordnungszahl ("im 3. Quartal") folgt ein Hauptwort, kein neuer Satz. Andere Großwörter wie
# "Vgl. Kap. 2. Dort steht es." beginnen dagegen einen neuen Satz.
_ORDINAL_FOLLOWERS = _MONTHS | {"quartal", "halbjahr", "jahr", "jahres", "auflage", "kapitel", "abschnitt",
                                "teil", "band", "stock", "stockwerk", "etage", "klasse", "semester", "jahrhundert",
                                "jahrtausend", "vorsitzende", "vorsitzender", "platz", "liga", "weltkrieg",
                                "mannschaft", "person", "seite", "zeile", "absatz", "mal"}
_ORDINAL_END = re.compile(r"\d+\.$")


def _keeps_sentence(piece, next_word):
    """Punkt mitten im Satz statt am Ende: "Am 1. Januar", "im 3. Quartal" und Aufzählungen wie "1. 2."."""
    if not _ORDINAL_END.search(piece):
        return False
    return next_word[:1].isdigit() or next_word.casefold() in _ORDINAL_FOLLOWERS


def sentences(text):
    out, start = [], 0
    for match in re.finditer(r'[.!?…]+["„“”’»)]*\s+', text):
        piece = text[start:match.end()].strip()
        rest = text[match.end():]
        word = re.match(r"\w+", rest)
        if (_NOT_A_STOP.search(piece) or rest[:1].islower()
                or _keeps_sentence(piece, word.group(0) if word else "")):
            continue
        out.append(piece)
        start = match.end()
    if start < len(text) and text[start:].strip():
        out.append(text[start:].strip())
    return out


def _size(text):
    return len(text.encode("utf-8"))


def _split_long(text, limit):
    if _size(text) <= limit:
        return [text]
    for pattern in (r"(?<=[;:])\s+", r"(?<=,)\s+", r"\s+(?=[–—-]\s)", r"\s+"):
        parts = re.split(pattern, text)
        if len(parts) < 2:
            continue
        packed, current = [], ""
        for part in parts:
            candidate = f"{current} {part}".strip()
            if current and _size(candidate) > limit:
                packed.append(current)
                current = part
            else:
                current = candidate
        packed.append(current)
        return [piece for item in packed for piece in _split_long(item, limit)]
    # Letzter Ausweg ohne Trennstelle: an Zeichengrenzen schneiden. Ein Schnitt mitten in einem UTF-8-Zeichen
    # würde dieses Zeichen verlieren (decode mit "ignore"), deshalb zählen hier Bytes je Zeichen.
    pieces, current, size = [], [], 0
    for char in text:
        width = len(char.encode("utf-8"))
        if current and size + width > limit:
            pieces.append("".join(current))
            current, size = [], 0
        current.append(char)
        size += width
    if current:
        pieces.append("".join(current))
    return pieces


def make_chunks(paragraphs):
    chunks = []
    for text, kind in paragraphs:
        pieces, current = [], ""
        for sentence in sentences(text):
            for fragment in _split_long(sentence, CHUNK_BYTES):
                candidate = f"{current} {fragment}".strip()
                if current and _size(candidate) > CHUNK_BYTES:
                    pieces.append(current)
                    current = fragment
                else:
                    current = candidate
        if current:
            pieces.append(current)
        for index, piece in enumerate(pieces):
            last = index == len(pieces) - 1
            if last and not re.search(r'[.!?…:;]["„“”’»)]*$', piece):
                piece += "."
            gap = GAP_SENTENCE_MS if not last else GAP_HEADING_MS if kind == "h" else GAP_PARAGRAPH_MS
            chunks.append({"t": piece, "g": gap})
    return chunks


def parse_document(path):
    if path.suffix == ".docx":
        try:
            paragraphs = docx_paragraphs(path)
        except (zipfile.BadZipFile, KeyError, ET.ParseError, ValueError) as exc:
            raise ValueError("Die Datei lässt sich nicht als DOCX lesen. "
                             "Speichere sie in Word neu als .docx und lade sie erneut hoch.") from exc
    else:
        paragraphs = txt_paragraphs(path)
    return clean_chunks(paragraphs)


def clean_chunks(paragraphs):
    """Absätze bereinigen, leere verwerfen, in Abschnitte teilen. Für Dokumente und die API."""
    cleaned = [(c, kind) for text, kind in paragraphs if re.search(r"\w", c := clean(text))]
    return make_chunks(cleaned)


def text_chunks(text):
    """Text einer API-Anfrage: Absätze an Leerzeilen trennen, dann wie Dokumenttext."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return clean_chunks((block, "p") for block in re.split(r"\n[ \t]*\n+", text))


def text_name(text, limit=60):
    """Name für eingegebenen Text: die erste lesbare Zeile, zu lang an einer Wortgrenze gekürzt.
    Leer, wenn im Text nichts Vorlesbares steht."""
    lines = (clean(match.group()) for match in re.finditer(r"[^\r\n]+", text))
    line = next((l for l in lines if re.search(r"\w", l)), "")
    if len(line) <= limit:
        return line
    space = line.rfind(" ", 0, limit + 1)
    if space > limit // 2:
        return line[:space].rstrip(" ,;:.–—-") + " …"
    return line[:limit] + "…"


# ---------------------------------------------------------------- Audio
_TRIM = "silenceremove=start_periods=1:start_threshold=-50dB:start_silence={}"
_CHUNK_FILTER = ",".join((_TRIM.format("0.02"), "areverse", _TRIM.format("0.08"), "areverse", "volumedetect"))


def wav_seconds(path):
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / handle.getframerate()


def write_silence(path, milliseconds):
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(b"\0\0" * (SAMPLE_RATE * milliseconds // 1000))


def normalize_take(raw, dest):
    """Antwort des Modells nach 44,1 kHz/16 bit mono, Ränder trimmen. Liefert (Sekunden, mean dB)."""
    result = subprocess.run(
        [FFMPEG, "-hide_banner", "-nostats", "-y", "-i", "pipe:0", "-ac", "1", "-ar", str(SAMPLE_RATE),
         "-af", _CHUNK_FILTER, "-c:a", "pcm_s16le", "-f", "wav", str(dest)],
        input=raw, capture_output=True)
    if result.returncode != 0:
        return None
    match = re.search(r"mean_volume:\s*(-?[\d.]+|-inf)\s*dB", result.stderr.decode("utf-8", "replace"))
    return wav_seconds(dest), float(match.group(1)) if match else -math.inf


def estimate_seconds(text):
    return max(0.8, len(text) / CPS)


def judge_take(seconds, mean_db, estimate):
    if seconds < 0.2 or mean_db < -45:
        return "still"
    if seconds < 0.35 * estimate:
        return "zu kurz"
    if seconds > 2.3 * estimate + 1.5:
        return "zu lang"
    return None


def encode_mp3(job, chunks):
    lines = []
    for index, chunk in enumerate(chunks):
        lines.append(f"file 'chunks/{index:06d}.wav'")
        if index < len(chunks) - 1:
            gap = job.dir / f"gap_{chunk['g']}.wav"
            if not gap.exists():
                write_silence(gap, chunk["g"])
            lines.append(f"file '{gap.name}'")
    (job.dir / "concat.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    command = [FFMPEG, "-hide_banner", "-nostats", "-y", "-f", "concat", "-safe", "0", "-i", "concat.txt"]
    if LOUDNORM:
        command += ["-af", "loudnorm=I=-18:TP=-1.5:LRA=11"]
    command += ["-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "libmp3lame", "-b:a", MP3_BITRATE,
                "-id3v2_version", "3", "-metadata", f"title={job.title}",
                "-f", "mp3", "output.part"]
    result = subprocess.run(command, cwd=job.dir, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError("ffmpeg konnte die MP3 nicht schreiben:\n"
                           + result.stderr.decode("utf-8", "replace")[-600:])
    (job.dir / "output.part").replace(job.dir / "output.mp3")


# ---------------------------------------------------------------- Backend (Drama 3)
_no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_address = urllib.parse.urlsplit(BACKEND_URL)
BACKEND_ADDRESS = (_address.hostname or "127.0.0.1", _address.port or 80)
_NET_ERRORS = (urllib.error.URLError, OSError, http.client.HTTPException)


def port_open(timeout=1.0):
    try:
        with socket.create_connection(BACKEND_ADDRESS, timeout):
            return True
    except OSError:
        return False


def speech_request(payload, timeout):
    req = urllib.request.Request(f"{BACKEND_URL}/v1/audio/speech", data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with _no_proxy.open(req, timeout=timeout) as response:
        return response.read()


def backend_answers():
    if not port_open():
        return False
    try:
        answered = len(speech_request({"input": "Ready.", "max_new_tokens": 60}, 300)) > 1000
    except _NET_ERRORS:
        return False
    if answered:
        backend.answered = time.time()
    return answered


_gpu_cache = (0.0, None)


def gpu_info(max_age=3.0):
    global _gpu_cache
    now = time.time()
    if now - _gpu_cache[0] < max_age:
        return _gpu_cache[1]
    info = None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,memory.free",
             "--format=csv,noheader,nounits", "--id=0"], capture_output=True, text=True, timeout=8)
        if result.returncode == 0:
            util, used, total, free = (float(v) for v in result.stdout.strip().split(","))
            info = {"util": round(util), "used_gib": used / 1024, "total_gib": total / 1024, "free_gib": free / 1024}
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    _gpu_cache = (now, info)
    return info


def _log_tail(chars=700, path=BACKEND_LOG):
    try:
        return path.read_text("utf-8", "replace")[-chars:].strip()
    except OSError:
        return ""


def backend_command():
    binary = Path(sys.executable).with_name("sgl-omni")
    codec = Path(MODEL_PATH) / "codec.pth"
    return [str(binary) if binary.exists() else "sgl-omni", "serve", "--model-path", MODEL_PATH,
            "--port", str(BACKEND_ADDRESS[1]), "--tts_engine.gpu_memory_fraction", ENGINE_MEMORY,
            "--tts_engine.factory.max_running_requests", MAX_RUNNING,
            *(["--vocoder.factory.codec_path", str(codec)] if codec.is_file() else []), *BACKEND_ARGS]


def backend_environment():
    env = dict(os.environ, PATH=f"{Path(sys.executable).parent}:{os.environ.get('PATH', '')}")
    # libcudart.so.13 & Co. aus den CUDA-Wheels der Umgebung (braucht sgl_kernel)
    libraries = [str(Path(p) / "nvidia/cu13/lib") for p in site.getsitepackages()]
    env["LD_LIBRARY_PATH"] = ":".join(filter(None, [*libraries, env.get("LD_LIBRARY_PATH")]))
    return env


class Backend:
    def __init__(self):
        self.lock = threading.RLock()
        self.probe_lock = threading.Lock()
        self.proc = None
        self.busy = 0
        self.last_used = time.time()
        self.answered = 0.0          # letzte erfolgreiche Antwort, Probe oder Synthese
        self.starting = False

    def state(self):
        if self.starting:
            return "starting"
        return "ready" if port_open(0.3) else "off"

    def acquire(self):
        with self.lock:
            self.busy += 1

    def release(self):
        with self.lock:
            self.busy -= 1
            self.last_used = time.time()

    def _running(self):
        return self.proc is not None and self.proc.poll() is None

    def _fresh(self):
        """Port offen und vor höchstens 60 s eine Antwort: spart die Probe, etwa bei 1000 Sätzen über die API."""
        return time.time() - self.answered <= 60 and port_open()

    def _answers(self):
        """Antwortet das Backend? Probt nur, wenn die letzte Antwort nicht frisch ist. Probt schon eine andere
        Anfrage, zählt deren Ergebnis, damit parallele Anfragen nicht je eine eigene Probe schicken."""
        if self.probe_lock.acquire(blocking=False):
            try:
                return self._fresh() or backend_answers()
            finally:
                self.probe_lock.release()
        with self.probe_lock:
            return self._fresh()

    def _wait_for_gpu(self, ctx, timeout=None):
        """Wartet, bis das Backend starten darf: genug VRAM frei und keine Transkription im Gang. Whisper hat
        seine Batchgröße am freien VRAM bemessen, ein startendes Backend nähme ihm den Platz. Aufträge warten
        unbegrenzt (sie laufen ohnehin nie neben einer Transkription), API-Anfragen höchstens timeout Sekunden.
        Startet inzwischen eine andere Anfrage das Backend, ist das Warten vorbei."""
        deadline = None if timeout is None else time.time() + timeout
        while not self._running():
            info = gpu_info(0)
            if STT_ACTIVE.is_set():
                reason = "eine Transkription läuft"
            elif info is None or info["free_gib"] >= MIN_FREE_GIB:
                return
            else:
                reason = f"{info['free_gib']:.0f} GB frei, {MIN_FREE_GIB:.0f} GB nötig"
            if deadline is not None and time.time() >= deadline:
                raise BackendError(f"Das Sprachmodell konnte in {timeout} s nicht starten: {reason}.")
            ctx.set("waiting_gpu", reason)
            if ctx.stop.wait(15 if deadline is None else min(15, max(0.0, deadline - time.time()))):
                raise Cancelled

    def ensure_ready(self, ctx, gpu_wait=None):
        """ctx: Job oder ApiContext (stop, set). gpu_wait: höchstens so lange auf VRAM warten, None = unbegrenzt."""
        if self._answers():
            return
        if not AUTOSTART:
            raise BackendError(f"Das Sprachmodell antwortet nicht unter {BACKEND_URL}. "
                               "Starte sgl-omni von Hand oder setze autostart = true.")
        if MODEL_PATH.startswith((".", "/")) and not Path(MODEL_PATH).is_dir():
            raise BackendError(f"Modell nicht gefunden: {MODEL_PATH}. "
                               "Lade es mit: hf download fishaudio/drama-3 --local-dir ./drama-3")
        if not self._running():
            self._wait_for_gpu(ctx, gpu_wait)
        ctx.set("starting")
        self.starting = True
        try:
            with self.lock:
                if not self._running():
                    self.answered = 0.0  # Antworten eines abgestürzten Vorgängers zählen nicht
                    try:
                        with BACKEND_LOG.open("ab") as log:
                            self.proc = subprocess.Popen(backend_command(), env=backend_environment(), stdout=log,
                                                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                                         start_new_session=True, cwd=BASE)
                    except OSError as exc:
                        raise BackendError("sgl-omni lässt sich nicht starten. Läuft das Skript in der "
                                           f"Conda-Umgebung? ({exc})") from exc
                proc = self.proc
            deadline = time.time() + START_TIMEOUT_SEC
            while time.time() < deadline:
                if ctx.stop.is_set():
                    raise Cancelled
                if proc.poll() is not None:
                    raise BackendError("Das Sprachmodell konnte nicht starten. Ende von data/backend.log:\n"
                                       + _log_tail())
                if self._answers():
                    return
                ctx.stop.wait(3)
            raise BackendError(f"Das Sprachmodell war nach {START_TIMEOUT_SEC} s nicht bereit. "
                               "Ende von data/backend.log:\n" + _log_tail())
        finally:
            self.starting = False

    def stop(self, grace=30):
        with self.lock:
            proc, self.proc = self.proc, None
            self.answered = 0.0
            if proc is None:
                return
            group = proc.pid
            try:
                os.killpg(group, signal.SIGTERM)
            except ProcessLookupError:
                proc.poll()
                return
            deadline = time.time() + grace
            while time.time() < deadline:
                proc.poll()
                try:
                    os.killpg(group, 0)
                except ProcessLookupError:
                    return
                time.sleep(0.5)
            try:
                os.killpg(group, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(10)


backend = Backend()


# ---------------------------------------------------------------- Aufträge
class Job:
    FIELDS = ("id", "name", "source", "voice", "created", "finished", "status", "detail", "error",
              "total", "done", "audio_sec", "factor", "warnings", "kind", "options", "percent", "stats")

    def __init__(self, **values):
        self.id = self.name = self.source = self.voice = ""
        self.created = self.finished = 0.0
        self.status, self.detail, self.error = "queued", "", ""
        self.total = self.done = 0
        self.audio_sec = 0.0
        self.factor = None
        self.warnings = []
        self.kind = "tts"            # "tts": Text → MP3, "stt": Audio/Video → Transkript
        self.options = {}            # stt: model, language, diarize
        self.percent = 0             # stt: Fortschritt, den der Worker meldet
        self.stats = {}              # stt: Segmente, Sprecher, Sprache, Dauer, Rechenzeit
        for key in self.FIELDS:
            if key in values:
                setattr(self, key, values[key])
        self.stop = threading.Event()
        self.deleted = False
        self.lock = threading.Lock()
        self._save_lock = threading.Lock()
        self.states = bytearray()
        self.heights = ""
        self.run_started = 0.0
        self.run_done = 0
        self.run_audio = 0.0

    @property
    def dir(self):
        return JOBS_DIR / self.id

    @property
    def title(self):
        """Name ohne Endung des hochgeladenen Dokuments, für MP3-Tag und Dateiname.
        Nicht Path.stem: Aus dem Namen eines Textes wie "Kapitel 1. Anfang" würde sonst "Kapitel 1"."""
        if self.kind == "stt":
            return _MEDIA_SUFFIX.sub("", self.name)
        return re.sub(r"(?i)\.(?:docx|txt)$", "", self.name)

    def file_name(self, extension, fallback="audio"):
        stem = " ".join(re.sub(r'[\x00-\x1f/\\:*?"<>|]+', " ", self.title).split()).rstrip(". ")
        return f"{stem or fallback}.{extension}"

    @property
    def mp3_name(self):
        return self.file_name("mp3")

    def save(self):
        if not self.dir.exists():
            return
        data = json.dumps({k: getattr(self, k) for k in self.FIELDS}, ensure_ascii=False)
        # Mehrere Abschnitte schreiben gleichzeitig ihre Warnungen. Ein gemeinsamer Name für die Zwischendatei
        # ließ dabei einen Schreiber die Datei des anderen wegräumen (FileNotFoundError, der ganze Auftrag fiel aus).
        with self._save_lock:
            temp = self.dir / f"job.json.{os.getpid()}.{threading.get_ident()}.tmp"
            try:
                temp.write_text(data, encoding="utf-8")
                temp.replace(self.dir / "job.json")
            finally:
                temp.unlink(missing_ok=True)

    def set(self, status, detail=""):
        self.status, self.detail = status, detail
        self.save()

    def public(self):
        data = {k: getattr(self, k) for k in ("id", "kind", "name", "status", "detail", "error", "total", "done",
                                              "audio_sec", "factor", "warnings")}
        if self.kind == "stt":
            data.update(percent=self.percent, stats=self.stats, options=self.options)
            return data
        data["download_name"] = self.mp3_name
        if self.status in ACTIVE and self.states:
            with self.lock:
                data["states"] = self.states.decode("ascii")
            data["heights"] = self.heights
        if self.status == "running" and self.run_done:
            data["eta"] = (self.total - self.done) * (time.time() - self.run_started) / self.run_done
        return data


JOBS: dict[str, Job] = {}
QUEUE: "queue.Queue[Job]" = queue.Queue()
PENDING, ACTIVE_CHUNK, DONE_CHUNK, WARN_CHUNK = b"0123"


def load_voice(name):
    wav_path, text_path = VOICES / f"{name}.wav", VOICES / f"{name}.txt"
    if not (wav_path.is_file() and text_path.is_file()):
        raise BackendError(f"Die Stimme {name} fehlt. Lege {name}.wav und {name}.txt in voices/ ab.")
    return {"audio_path": str(wav_path.resolve()), "text": text_path.read_text("utf-8").strip()}


def list_voices():
    return sorted(p.stem for p in VOICES.glob("*.wav") if p.with_suffix(".txt").is_file())


def ensure_default_voice():
    """Legt beim ersten Start die Standardstimme en0 an (Referenzclip aus dem Drama-3-README)."""
    if list_voices():
        return
    try:
        with urllib.request.urlopen(VOICE_URL, timeout=60) as response:
            audio = response.read()
    except (OSError, http.client.HTTPException) as exc:
        print(f"Standardstimme nicht geladen ({exc}). Lege name.wav und name.txt in {VOICES} ab.", flush=True)
        return
    (VOICES / "en0.txt").write_text(VOICE_TEXT + "\n", encoding="utf-8")
    (VOICES / "en0.wav").write_bytes(audio)


def call_backend(payload, ctx):
    delay, last = 2, ""
    for _ in range(5):
        if ctx.stop.is_set():
            raise Cancelled
        try:
            raw = speech_request(payload, REQUEST_TIMEOUT_SEC)
            backend.answered = time.time()
            return raw
        except urllib.error.HTTPError as exc:
            body = exc.read()[:400].decode("utf-8", "replace")
            if 400 <= exc.code < 500 and exc.code not in (408, 429):
                raise BackendRejected(f"Das Sprachmodell lehnt die Anfrage ab (HTTP {exc.code}): {body}") from exc
            last = f"HTTP {exc.code}: {body}"
        except _NET_ERRORS as exc:
            last = str(exc)
        ctx.stop.wait(delay)
        delay = min(delay * 2, 20)
    raise BackendError(f"Das Sprachmodell antwortet nicht mehr: {last}")


def render_chunk(text, references, dest, ctx, sampling=SAMPLING, max_frames=MAX_FRAMES, seed=None):
    """Einen Abschnitt synthetisieren, prüfen, bei Bedarf neu ziehen und nach dest schreiben.
    Ohne sauberen Take bleibt der beste, sonst 500 ms Stille. Liefert (angenommen, Grund, Versuche, Sekunden)."""
    estimate = estimate_seconds(text)
    payload = {"input": text, "references": references,
               "max_new_tokens": min(max_frames, math.ceil(estimate * 2.5 * FRAMES_PER_SEC) + 40),
               **sampling}
    best, best_score, reason = None, math.inf, "unlesbar"
    accepted, draws = False, 0
    for draw in range(MAX_DRAWS):
        if seed is not None:
            payload["seed"] = seed + draw
        raw = call_backend(payload, ctx)
        draws += 1
        temp = dest.with_name(f"{dest.stem}.take{draw}.wav")
        take = normalize_take(raw, temp)
        if take is None:
            reason = "unlesbar"
            continue
        seconds, mean_db = take
        reason = judge_take(seconds, mean_db, estimate)
        if reason is None:
            temp.replace(dest)
            accepted = True
            break
        if reason != "still":
            score = abs(math.log(seconds / estimate))
            if score < best_score:
                best, best_score = temp, score
    if not accepted:
        if best is not None:
            best.replace(dest)
        else:
            write_silence(dest, 500)
    for leftover in dest.parent.glob(f"{dest.stem}.take*.wav"):
        leftover.unlink(missing_ok=True)
    return accepted, reason, draws, wav_seconds(dest)


def synthesize_chunk(job, index, chunk, voice):
    if job.stop.is_set():
        return
    final = job.dir / "chunks" / f"{index:06d}.wav"
    with job.lock:
        job.states[index] = ACTIVE_CHUNK
    accepted, reason, _, seconds = render_chunk(chunk["t"], [voice], final, job)
    with job.lock:
        job.done += 1
        job.run_done += 1
        job.audio_sec += seconds
        job.run_audio += seconds
        job.states[index] = DONE_CHUNK if accepted else WARN_CHUNK
        if not accepted:
            job.warnings.append({"i": index, "text": chunk["t"][:240], "why": reason})
    if not accepted:
        job.save()


def load_chunks(job):
    path = job.dir / "chunks.json"
    if path.exists():
        return json.loads(path.read_text("utf-8"))
    chunks = parse_document(job.dir / job.source)
    if not chunks:
        raise ValueError("Das Dokument enthält keinen vorlesbaren Text.")
    path.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    return chunks


def prepare_progress(job, chunks):
    (job.dir / "chunks").mkdir(exist_ok=True)
    flagged = {w["i"] for w in job.warnings}
    states = bytearray([PENDING]) * len(chunks)
    done, audio = 0, 0.0
    for index in range(len(chunks)):
        path = job.dir / "chunks" / f"{index:06d}.wav"
        if path.exists():
            states[index] = WARN_CHUNK if index in flagged else DONE_CHUNK
            done += 1
            audio += wav_seconds(path)
    sizes = [_size(c["t"]) for c in chunks]
    longest = max(sizes)
    job.heights = "".join(str(max(1, round(9 * s / longest))) for s in sizes)
    job.total, job.done, job.audio_sec, job.states = len(chunks), done, audio, states
    job.run_done, job.run_audio = 0, 0.0
    return [i for i in range(len(chunks)) if states[i] == PENDING]


# ---------------------------------------------------------------- Transkription (Whisper)
_stt_proc = None             # laufender Worker-Prozess, für Abbruch und Beenden
STT_ACTIVE = threading.Event()   # gesetzt, solange ein Transkriptions-Auftrag läuft


def list_stt_models():
    """Installierte CTranslate2-Modelle, das voreingestellte zuerst."""
    try:
        names = sorted(p.name for p in (STT_MODELS / "faster-whisper").iterdir() if (p / "model.bin").is_file())
    except OSError:
        return []
    return sorted(names, key=lambda name: name != STT_MODEL)


def stt_problem():
    """Grund, warum hier nicht transkribiert werden kann. Leer, wenn alles da ist."""
    if not ENABLE_STT:
        return "abgeschaltet (enable_stt = 0)"
    if not STT_WORKER.is_file():
        return f"{STT_WORKER} fehlt"
    if shutil.which(STT_PYTHON) is None:
        return f"Python der Whisper-Umgebung nicht gefunden: {STT_PYTHON}"
    if not list_stt_models():
        return f"keine Modelle unter {STT_MODELS / 'faster-whisper'}"
    return ""


def stt_command(job):
    options = job.options
    command = [STT_PYTHON, "-u", str(STT_WORKER), str(job.dir / job.source), "--out-dir", str(job.dir),
               "--name", "transcript", "--model", options.get("model") or STT_MODEL]
    if options.get("language"):
        command += ["--language", options["language"]]
    if not options.get("diarize", True):
        command.append("--no-diarize")
    return command


def stt_environment():
    env = dict(os.environ, WHISPER_MODELS_DIR=str(STT_MODELS), PYTHONUNBUFFERED="1")
    python = shutil.which(STT_PYTHON)
    if python:                   # wie eine aktivierte Umgebung: deren bin/ vorn im PATH
        env["PATH"] = f"{Path(python).parent}:{env.get('PATH', '')}"
        prefix = Path(python).parent.parent
        if (prefix / "conda-meta").is_dir():
            env["CONDA_PREFIX"], env["CONDA_DEFAULT_ENV"] = str(prefix), prefix.name
    env.setdefault("WHISPER_FFMPEG", FFMPEG)
    return env


def kill_group(proc, grace=10):
    """Beendet einen mit start_new_session gestarteten Prozess samt Kindern (ffmpeg)."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(grace)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(10)


def stop_stt_worker(grace=10):
    proc = _stt_proc
    if proc is not None:
        kill_group(proc, grace)


def free_gpu_for_stt(job):
    """Vor dem Whisper-Start. Lädt das Sprachmodell gerade (etwa für eine API-Anfrage), wird das abgewartet,
    sonst bemisst Whisper seine Batchgröße an VRAM, den das Backend gleich belegt. Ein geladenes TTS-Backend
    bleibt für den nächsten Vorlese-Auftrag stehen, solange Whisper daneben Platz hat. Ist zu wenig frei,
    wird es beendet, außer eine API-Anfrage arbeitet gerade damit; der nächste Vorlese-Auftrag startet es
    wieder."""
    if backend.starting:
        job.set("preparing", "Wartet, bis das Sprachmodell geladen ist.")
        while backend.starting:
            if job.stop.wait(3):
                raise Cancelled
    if STT_MIN_FREE_GIB <= 0:
        return
    with backend.lock:  # Prüfung und Stopp atomar, wie bei /api/backend/stop
        if backend.busy or not backend._running():
            return
        info = gpu_info(0)
        if info is None or info["free_gib"] >= STT_MIN_FREE_GIB:
            return
        job.set("preparing", "Das Sprachmodell wird entladen, damit Whisper Platz hat.")
        backend.stop()


def _read_stt_output(job, proc, result):
    """Der Worker meldet auf stdout JSON-Zeilen: {"pct", "step"}, am Ende {"done", "stats"} oder {"error"}."""
    for line in proc.stdout:
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if not isinstance(message, dict):
            continue
        if "pct" in message:
            try:
                job.percent = max(0, min(100, int(message["pct"])))
            except (TypeError, ValueError):
                pass
            job.detail = str(message.get("step", ""))[:200]
        if message.get("done") or "error" in message:
            result.update(message)


def run_stt_job(job):
    global _stt_proc
    job.stop.clear()
    job.error = ""
    job.percent, job.stats = 0, {}
    job.set("preparing")
    proc = reader = None
    STT_ACTIVE.set()             # ab hier startet das TTS-Backend nicht mehr, siehe Backend._wait_for_gpu
    try:
        problem = stt_problem()
        if problem:
            raise RuntimeError(f"Transkription ist hier nicht eingerichtet: {problem}.")
        if not (job.dir / job.source).is_file():
            raise RuntimeError("Die hochgeladene Datei ist nicht mehr vorhanden.")
        free_gpu_for_stt(job)
        if job.stop.is_set():
            raise Cancelled
        result = {}
        with STT_LOG.open("ab") as log:
            log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')}  {job.id}  {job.name}\n".encode("utf-8"))
            log.flush()
            try:
                proc = subprocess.Popen(stt_command(job), env=stt_environment(), stdout=subprocess.PIPE,
                                        stderr=log, stdin=subprocess.DEVNULL, start_new_session=True,
                                        cwd=STT_WORKER.parent)
            except OSError as exc:
                raise RuntimeError(f"Der Whisper-Prozess lässt sich nicht starten ({exc}).") from exc
        _stt_proc = proc
        job.set("running", "Whisper wird gestartet.")
        reader = threading.Thread(target=_read_stt_output, args=(job, proc, result), daemon=True)
        reader.start()
        while proc.poll() is None:
            if job.stop.wait(0.5):
                raise Cancelled
        reader.join(10)
        if proc.returncode != 0 or not result.get("done"):
            raise RuntimeError(result.get("error") or f"Der Whisper-Prozess endete mit Code {proc.returncode}. "
                               "Ende von data/stt.log:\n" + _log_tail(path=STT_LOG))
        if any(not (job.dir / f"transcript.{name}").is_file() for name in STT_FORMATS):
            raise RuntimeError("Der Whisper-Prozess hat kein vollständiges Transkript geschrieben.")
        job.stats = dict(result.get("stats") or {})
        if result.get("warning"):
            job.stats["warning"] = str(result["warning"])
        if not STT_KEEP_SOURCE:
            (job.dir / job.source).unlink(missing_ok=True)
        job.percent = 100
        job.finished = time.time()
        job.set("done")
    except Cancelled:
        job.set("cancelled")
    except Exception as exc:  # Meldung landet in der Oberfläche
        job.error = str(exc) or exc.__class__.__name__
        job.finished = time.time()
        job.set("failed")
    finally:
        if proc is not None:
            kill_group(proc)
        if reader is not None:
            reader.join(5)
        _stt_proc = None
        STT_ACTIVE.clear()
        for leftover in job.dir.glob("*.16k.wav*"):
            leftover.unlink(missing_ok=True)
        if job.deleted:
            shutil.rmtree(job.dir, ignore_errors=True)


def run_job(job):
    if job.kind == "stt":
        run_stt_job(job)
        return
    job.stop.clear()
    job.error = ""
    job.set("preparing")
    backend.acquire()
    try:
        chunks = load_chunks(job)
        todo = prepare_progress(job, chunks)
        voice = load_voice(job.voice)
        if todo:
            backend.ensure_ready(job)
            job.run_started = time.time()
            job.set("running")
            failure = None
            with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
                futures = [pool.submit(synthesize_chunk, job, i, chunks[i], voice) for i in todo]
                for future in as_completed(futures):
                    try:
                        future.result()
                    except Cancelled:
                        pass
                    except Exception as exc:  # erster harter Fehler stoppt den Auftrag
                        failure = failure or exc
                        job.stop.set()
            elapsed = time.time() - job.run_started
            if failure:
                raise failure
            if job.stop.is_set():
                raise Cancelled
        job.set("encoding")
        encode_mp3(job, chunks)
        shutil.rmtree(job.dir / "chunks", ignore_errors=True)
        for leftover in [*job.dir.glob("gap_*.wav"), job.dir / "concat.txt"]:
            leftover.unlink(missing_ok=True)
        if todo and job.run_audio:
            job.factor = job.run_audio / elapsed
        job.finished = time.time()
        job.set("done")
    except Cancelled:
        job.set("cancelled")
    except Exception as exc:  # Meldung landet in der Oberfläche
        job.error = str(exc) or exc.__class__.__name__
        job.finished = time.time()
        job.set("failed")
    finally:
        backend.release()
        if job.deleted:
            shutil.rmtree(job.dir, ignore_errors=True)


def worker():
    while True:
        job = QUEUE.get()
        if job.deleted or job.status != "queued":
            continue
        run_job(job)


def expire_jobs():
    limit = time.time() - KEEP_DAYS * 86400
    for job in list(JOBS.values()):
        if job.status not in ACTIVE and (job.finished or job.created) < limit:
            JOBS.pop(job.id, None)
            shutil.rmtree(job.dir, ignore_errors=True)


def housekeeping():
    last_expiry = 0.0
    while True:
        time.sleep(5)
        with backend.lock:  # zwischen Prüfung und Stopp darf keine Anfrage rutschen, wie bei /api/backend/stop
            if IDLE_STOP_SEC > 0 and backend.busy == 0 and backend._running() \
                    and time.time() - backend.last_used > IDLE_STOP_SEC:
                backend.stop()
        if time.time() - last_expiry > 3600:
            last_expiry = time.time()
            expire_jobs()


def load_jobs():
    for path in JOBS_DIR.glob("*/job.json"):
        try:
            job = Job(**json.loads(path.read_text("utf-8")))
        except (ValueError, TypeError, OSError):
            continue
        JOBS[job.id] = job
    for job in sorted(JOBS.values(), key=lambda j: j.created):
        if job.status in ACTIVE:
            job.status = "queued"
            QUEUE.put(job)


# ---------------------------------------------------------------- API (/v1/audio/speech)
class ApiContext:
    """Steht bei API-Anfragen für den Job: dieselbe Schnittstelle (stop, set), aber nichts wird gespeichert."""

    def __init__(self):
        self.stop = threading.Event()
        self.status, self.detail = "", ""

    def set(self, status, detail=""):
        self.status, self.detail = status, detail


class ApiError(Exception):
    """Abgelehnte API-Anfrage, wird mit code beantwortet."""

    def __init__(self, message, code=400):
        super().__init__(message)
        self.code = code


# Feldnamen und Typen wie CreateSpeechRequest in sglang_omni/serve/protocol.py (SGLang-Omni 0.2.0)
_FIELD_TYPES = {"input": str, "voice": str, "speaker": str, "response_format": str, "references": list,
                "stream": bool, "speed": float, "sample_rate": float, "temperature": float, "top_p": float,
                "top_k": int, "max_new_tokens": int, "seed": int}
_TYPE_NAMES = {str: "ein Text", list: "eine Liste", bool: "true oder false", float: "eine Zahl",
               int: "eine ganze Zahl"}
_REFERENCE_FIELDS = {"data", "media_type", "text"}
_REFERENCE_PATHS = {"audio_path", "ref_audio", "audio"}   # Pfade und URLs, die das Backend selbst liest oder lädt
_DATA_URL = re.compile(r"data:(audio/[^;,]+);base64,", re.I)


def _typed(value, kind):
    if kind is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if kind is int:
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, kind)


def inline_references(entries):
    """Prüft Inline-Stimmproben (SpeechReference). Erlaubt ist nur Audio als base64 in data, ein Präfix
    data:audio/…;base64, wird abgestreift. Ein ausdrücklich gesetzter media_type gilt vor dem Typ aus dem Präfix."""
    if len(entries) > 3:
        raise ApiError("Höchstens 3 Stimmproben in references.")
    checked = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ApiError("Jeder Eintrag in references muss ein Objekt sein.")
        given = {key for key, value in entry.items() if value is not None}
        if given & _REFERENCE_PATHS:
            raise ApiError(f"references: {', '.join(sorted(given & _REFERENCE_PATHS))} ist nicht erlaubt, "
                           "Stimmproben nur als base64 in data.")
        if given - _REFERENCE_FIELDS:
            raise ApiError(f"references: {', '.join(sorted(given - _REFERENCE_FIELDS))} wird nicht unterstützt.")
        data, media_type, text = entry.get("data"), entry.get("media_type"), entry.get("text")
        if not all(isinstance(value, (str, type(None))) for value in (data, media_type, text)):
            raise ApiError("references: data, media_type und text müssen Texte sein.")
        data = data or ""
        prefix = _DATA_URL.match(data)
        if prefix:
            data = data[prefix.end():]
        elif ":" in data:  # kommt in base64 nicht vor: eine URL oder eine Data-URL mit anderem Typ
            raise ApiError("references: data muss Audio als base64 sein, keine URL. "
                           "Als Data-URL geht nur data:audio/…;base64,")
        if not data:
            raise ApiError("references: data fehlt, erwartet wird Audio als base64.")
        media_type = media_type or (prefix.group(1).lower() if prefix else "audio/wav")
        if not media_type.startswith("audio/"):
            raise ApiError("references: media_type muss mit audio/ beginnen.")
        if not (text or "").strip():
            raise ApiError("references: text fehlt, erwartet wird der Wortlaut der Stimmprobe.")
        if len(data.rstrip("=")) * 3 // 4 > MAX_REFERENCE_BYTES:
            raise ApiError(f"references: Eine Stimmprobe ist größer als {MAX_REFERENCE_BYTES // 2**20} MB.")
        try:
            base64.b64decode(data, validate=True)
        except ValueError:
            raise ApiError("references: data lässt sich nicht als base64 dekodieren "
                           "(ohne Zeilenumbrüche, etwa mit base64 -w0).") from None
        checked.append({"data": data, "media_type": media_type, "text": text})
    return checked


def speech_spec(body):
    """Prüft eine Anfrage an /v1/audio/speech. null gilt wie im Protokoll als nicht gesetzt, unbekannte Felder
    wie model werden ignoriert. Berechtigung und Stimme prüft speech() danach."""
    if not isinstance(body, dict):
        raise ApiError("Erwartet wird ein JSON-Objekt.")
    for key, kind in _FIELD_TYPES.items():
        if body.get(key) is not None and not _typed(body[key], kind):
            raise ApiError(f"{key} muss {_TYPE_NAMES[kind]} sein.")
    text = body.get("input")
    if text is None:
        raise ApiError("input fehlt.")
    if len(text) > API_MAX_CHARS:
        raise ApiError(f"Der Text ist länger als {API_MAX_CHARS} Zeichen.")
    if body.get("response_format") not in (None, "wav"):
        raise ApiError("response_format: Es gibt nur wav.")
    if body.get("stream"):
        raise ApiError("stream wird nicht unterstützt.")
    if body.get("speed") not in (None, 1):
        raise ApiError("speed muss 1 sein.")
    if body.get("sample_rate") not in (None, SAMPLE_RATE):
        raise ApiError(f"sample_rate muss {SAMPLE_RATE} sein.")
    if body.get("max_new_tokens") is not None and body["max_new_tokens"] < 1:
        raise ApiError("max_new_tokens muss mindestens 1 sein.")
    for key in ("ref_audio", "ref_text"):
        if body.get(key) is not None:
            raise ApiError(f"{key} wird nicht unterstützt, Stimmproben bitte als references mit data (base64).")
    voice = body.get("voice") or body.get("speaker") or "default"   # speaker: zweiter Name wie im Protokoll
    references = body.get("references") or []
    if references and voice != "default":
        raise ApiError("Entweder voice oder references, nicht beides.")
    references = inline_references(references)
    chunks = text_chunks(text)
    if not chunks:
        raise ApiError("Im Text steht nichts, was sich vorlesen lässt.")
    sampling = {key: body[key] for key in ("temperature", "top_p", "top_k") if body.get(key) is not None}
    return {"chunks": chunks, "voice": voice, "references": references, "sampling": {**SAMPLING, **sampling},
            "max_frames": min(MAX_FRAMES, body.get("max_new_tokens") or MAX_FRAMES), "seed": body.get("seed")}


def voice_reference(name):
    """Stimme aus voices/ als Referenz fürs Backend, "default" ist die erste wie in der Weboberfläche."""
    voices = list_voices()
    if not voices:
        raise ApiError("Keine Stimme vorhanden. Lege name.wav und name.txt in voices/ ab.", 409)
    if name == "default":
        name = voices[0]
    if name not in voices:
        raise ApiError(f"Die Stimme {name} gibt es nicht.")
    try:
        return load_voice(name)
    except BackendError as exc:  # inzwischen gelöscht
        raise ApiError(str(exc)) from exc


def join_wavs(folder, chunks):
    """Die WAVs der Abschnitte mit ihren Pausen aus make_chunks aneinander, nach dem letzten keine Pause."""
    out = io.BytesIO()
    with wave.open(out, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        for index, chunk in enumerate(chunks):
            with wave.open(str(folder / f"{index:06d}.wav"), "rb") as part:
                handle.writeframes(part.readframes(part.getnframes()))
            if index < len(chunks) - 1:
                handle.writeframes(b"\0\0" * (SAMPLE_RATE * chunk["g"] // 1000))
    return out.getvalue()


# ---------------------------------------------------------------- Web
app = Flask(__name__, template_folder=str(BASE / "templates"))
# Obergrenze je Anfrage: max_upload_mb für Dokumente, Text und die API, die sonst bis zu 4 GB JSON in den
# Speicher läse. Nur Aufnahmen dürfen größer sein, das erlaubt create_stt_job() für sich. waitress braucht
# die größere Grenze, siehe main().
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
MAX_BODY_BYTES = max(MAX_UPLOAD_MB, STT_MAX_UPLOAD_MB if ENABLE_STT else 0) * 1024 * 1024
app.config["MAX_FORM_MEMORY_SIZE"] = MAX_UPLOAD_MB * 1024 * 1024   # eingegebener Text, Flask erlaubt sonst 500 kB
app.config["TEMPLATES_AUTO_RELOAD"] = True               # Änderungen am Template ohne Neustart


def _problem(message, code, **extra):
    return jsonify(error=message, **extra), code


def authorized():
    """Für Inline-Stimmproben und Backend-Stopp: Anfrage von localhost (trust_localhost) oder passendes Bearer-Token."""
    if TRUST_LOCALHOST:
        try:
            address = ipaddress.ip_address(request.remote_addr or "")
        except ValueError:
            address = None
        if address is not None and (getattr(address, "ipv4_mapped", None) or address).is_loopback:
            return True
    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    return bool(API_TOKEN) and scheme.lower() == "bearer" \
        and secrets.compare_digest(token.strip().encode(), API_TOKEN.encode())


@app.errorhandler(413)
def _too_large(_):
    limit = STT_MAX_UPLOAD_MB if request.path.startswith("/api/stt") else MAX_UPLOAD_MB
    return _problem(f"Die Datei oder der Text ist größer als {limit} MB.", 413)


def _page(start_mode=""):
    """index.html zeigt, was hier eingerichtet ist: Text und Dokument (tts), Aufnahme (stt)."""
    problem = stt_problem()
    if problem and not ENABLE_TTS:
        return (f"Transkription ist hier nicht eingerichtet: {problem}.", 503,
                {"Content-Type": "text/plain; charset=utf-8"})
    page = render_template("index.html", title=TITLE, max_upload_mb=MAX_UPLOAD_MB, keep_days=KEEP_DAYS,
                           tts=bool(ENABLE_TTS), stt=not problem, stt_note=problem if ENABLE_STT else "",
                           start_mode=start_mode, stt_models=list_stt_models(), stt_default_model=STT_MODEL,
                           stt_max_upload_mb=STT_MAX_UPLOAD_MB, stt_extensions=sorted(MEDIA_EXTENSIONS),
                           stt_keep_source=bool(STT_KEEP_SOURCE))
    return page, 200, {"Cache-Control": "no-store"}


@app.get("/")
def index():
    return _page()


@app.get("/stt")
def stt_index():
    """Dieselbe Seite mit vorgewählter Eingabe „Aufnahme", als Lesezeichen für die Transkription."""
    if stt_problem():
        abort(404)
    return _page("media")


@app.get("/api/state")
def state():
    """Ohne Parameter die Vorlese-Aufträge (wie bisher), ?kind=stt die Transkriptionen, ?kind=all beide."""
    kind = request.args.get("kind", "tts")
    jobs = sorted((j for j in list(JOBS.values()) if kind in ("all", j.kind)),
                  key=lambda j: j.created, reverse=True)
    info = gpu_info() or {}
    return jsonify(jobs=[j.public() for j in jobs], voices=list_voices(),
                   backend={"state": backend.state(), **info})


@app.post("/api/jobs")
def create_job():
    """Neuer Auftrag aus einer hochgeladenen Datei (Feld file) oder aus eingegebenem Text (Feld text)."""
    if not ENABLE_TTS:
        return _problem("Vorlesen ist auf diesem Rechner abgeschaltet (enable_tts = 0).", 403)
    if (request.content_length or 0) > MAX_UPLOAD_MB * 1024 * 1024:
        return _too_large(None)
    upload = request.files.get("file")
    text = request.form.get("text", "")
    if upload is not None and upload.filename:
        name = Path(upload.filename.replace("\\", "/")).name
        extension = Path(name).suffix.lower()
        if extension not in (".docx", ".txt"):
            return _problem(f"{name}: Nur .docx und .txt lassen sich vorlesen.", 415)
    elif text.strip():
        name = text_name(text)
        if not name:
            return _problem("Im Text steht nichts, was sich vorlesen lässt.", 400)
        upload, extension = None, ".txt"
    else:
        return _problem("Es kam weder ein Text noch eine Datei an.", 400)
    voices = list_voices()
    if not voices:
        return _problem("Keine Stimme vorhanden. Lege name.wav und name.txt in voices/ ab.", 409)
    voice = request.form.get("voice") or voices[0]
    if voice not in voices:
        return _problem(f"Die Stimme {voice} gibt es nicht.", 400)
    job = Job(id=f"{int(time.time() * 1000):x}-{secrets.token_hex(3)}", name=name,
              source=f"source{extension}", voice=voice, created=time.time())
    job.dir.mkdir(parents=True)
    if upload is None:
        (job.dir / job.source).write_text(text, encoding="utf-8")
    else:
        upload.save(job.dir / job.source)
    job.save()
    JOBS[job.id] = job
    QUEUE.put(job)
    return jsonify(job.public()), 201


@app.post("/api/stt/jobs")
def create_stt_job():
    """Neuer Transkriptions-Auftrag: Feld file (Audio oder Video), dazu model, language, diarize."""
    problem = stt_problem()
    if problem:
        return _problem(f"Transkription ist hier nicht eingerichtet: {problem}.", 503)
    request.max_content_length = STT_MAX_UPLOAD_MB * 1024 * 1024  # nur hier über max_upload_mb hinaus
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return _problem("Es kam keine Datei an.", 400)
    name = Path(upload.filename.replace("\\", "/")).name
    extension = Path(name).suffix.lower()
    if extension not in MEDIA_EXTENSIONS:
        return _problem(f"{name}: Dieser Dateityp lässt sich nicht transkribieren.", 415)
    models = list_stt_models()
    model = request.form.get("model") or models[0]
    if model not in models:
        return _problem(f"Das Modell {model} ist nicht installiert.", 400)
    language = request.form.get("language", "").strip().lower()
    if language and not re.fullmatch(r"[a-z]{2,3}", language):
        return _problem(f"Unbekanntes Sprachkürzel: {language}", 400)
    diarize = request.form.get("diarize", "1").strip().lower() not in _FALSE
    job = Job(id=f"{int(time.time() * 1000):x}-{secrets.token_hex(3)}", kind="stt", name=name,
              source=f"source{extension}", created=time.time(),
              options={"model": model, "language": language, "diarize": diarize})
    job.dir.mkdir(parents=True)
    upload.save(job.dir / job.source)
    job.save()
    JOBS[job.id] = job
    QUEUE.put(job)
    return jsonify(job.public()), 201


def _job_or_404(job_id):
    job = JOBS.get(job_id)
    if job is None:
        abort(404)
    return job


@app.post("/api/jobs/<job_id>/cancel")
def cancel_job(job_id):
    job = _job_or_404(job_id)
    if job.status in ACTIVE:
        job.stop.set()
        if job.status == "queued":
            job.set("cancelled")
    return jsonify(job.public())


@app.post("/api/jobs/<job_id>/retry")
def retry_job(job_id):
    job = _job_or_404(job_id)
    if job.status in ("failed", "cancelled"):
        job.stop.clear()
        job.error = ""
        job.set("queued")
        QUEUE.put(job)
    return jsonify(job.public())


@app.delete("/api/jobs/<job_id>")
def delete_job(job_id):
    job = _job_or_404(job_id)
    JOBS.pop(job_id, None)
    if job.status == "queued":
        job.status = "cancelled"
    if job.status in ACTIVE:
        job.deleted = True
        job.stop.set()
    else:
        shutil.rmtree(job.dir, ignore_errors=True)
    return "", 204


@app.get("/files/<job_id>")
def download(job_id):
    job = _job_or_404(job_id)
    path = job.dir / "output.mp3"
    if job.status != "done" or not path.is_file():
        abort(404)
    return send_file(path, mimetype="audio/mpeg", as_attachment="dl" in request.args,
                     download_name=job.mp3_name, conditional=True, max_age=0)


@app.get("/files/<job_id>/<fmt>")
def download_transcript(job_id, fmt):
    """Transkript als txt, srt oder json; mit ?dl als Download."""
    job = _job_or_404(job_id)
    path = job.dir / f"transcript.{fmt}"
    if job.kind != "stt" or fmt not in STT_FORMATS or job.status != "done" or not path.is_file():
        abort(404)
    return send_file(path, mimetype=STT_FORMATS[fmt], as_attachment="dl" in request.args,
                     download_name=job.file_name(fmt, "transkript"), conditional=True, max_age=0)


@app.get("/health")
def health():
    """Läuft der Webdienst? Das Modell lädt erst mit der ersten Anfrage."""
    return jsonify(status="healthy", backend=backend.state())


@app.get("/v1/audio/voices")
def api_voices():
    if not ENABLE_TTS:
        return _problem("Vorlesen ist auf diesem Rechner abgeschaltet (enable_tts = 0).", 403)
    return jsonify(voices=list_voices())


@app.post("/v1/audio/speech")
def speech():
    """Kurzer Text, ein WAV. Felder wie CreateSpeechRequest in SGLang-Omni, Qualitätskontrolle wie bei Aufträgen.
    Antwortet erst mit dem fertigen WAV, die erste Anfrage nach Leerlauf wartet, bis das Modell geladen ist."""
    if not ENABLE_TTS:
        return _problem("Vorlesen ist auf diesem Rechner abgeschaltet (enable_tts = 0).", 403)
    try:
        spec = speech_spec(request.get_json(force=True, silent=True))
        if spec["references"] and not authorized():
            raise ApiError("Inline-Stimmproben nur von localhost oder mit Token (Authorization: Bearer …).", 403)
        references = spec["references"] or [voice_reference(spec["voice"])]
    except ApiError as exc:
        if exc.code == 403:
            print(f"API: Inline-Stimmprobe von {request.remote_addr} ohne Berechtigung abgelehnt", flush=True)
        return _problem(str(exc), exc.code)
    ctx = ApiContext()
    with tempfile.TemporaryDirectory(dir=DATA, prefix="api-") as temp:
        folder = Path(temp)
        backend.acquire()  # vor ensure_ready, sonst kann der Leerlauf-Stopp dazwischenfunken
        try:
            backend.ensure_ready(ctx, API_GPU_WAIT_SEC)
            takes = [render_chunk(chunk["t"], references, folder / f"{index:06d}.wav", ctx,
                                  spec["sampling"], spec["max_frames"], spec["seed"])
                     for index, chunk in enumerate(spec["chunks"])]
        except Cancelled:
            return _problem(f"{TITLE} wird beendet.", 503)
        except BackendRejected as exc:
            print(f"API: {exc}", flush=True)
            return _problem(str(exc), 400)
        except BackendError as exc:
            print(f"API: {exc}", flush=True)
            return _problem(str(exc), 503)
        finally:
            backend.release()
        audio = join_wavs(folder, spec["chunks"])
    reasons = []
    for chunk, (accepted, reason, _, _) in zip(spec["chunks"], takes):
        if not accepted:
            reasons.append(reason)
            print(f"API: kein sauberer Take ({reason}): {chunk['t'][:80]}", flush=True)
    headers = {"Content-Type": "audio/wav", "X-Audilekt-Chunks": str(len(takes)),
               "X-Audilekt-Draws": str(sum(draws for _, _, draws, _ in takes))}
    if reasons:
        headers["X-Audilekt-Warning"] = ", ".join(dict.fromkeys(reasons))
    return audio, 200, headers


@app.post("/api/backend/stop")
def stop_backend():
    """Sprachmodell beenden und den VRAM freigeben, etwa bevor ein Client ein LLM startet."""
    if not authorized():
        print(f"API: Backend-Stopp von {request.remote_addr} ohne Berechtigung abgelehnt", flush=True)
        return _problem("Backend-Stopp nur von localhost oder mit Token (Authorization: Bearer …).", 403)
    with backend.lock:  # Prüfung und Stopp atomar, damit keine Anfrage dazwischenrutscht
        busy, running = backend.busy, backend._running()
        if running and not busy:
            backend.stop()
    if busy:
        return _problem("Das Sprachmodell arbeitet gerade an einem Auftrag oder einer API-Anfrage.", 409, busy=busy)
    if running:
        info = gpu_info(0)
        return jsonify(stopped=True, free_gib=round(info["free_gib"], 1) if info else None)
    return jsonify(stopped=False, state="extern" if port_open() else "off")


def shutdown(*_):
    """Strg+C und SIGTERM: Backend beenden und ohne Traceback raus. Offene Aufträge laufen beim nächsten Start weiter."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    print(f"\n{TITLE} wird beendet.", flush=True)
    stop_stt_worker(grace=5)
    backend.stop(grace=10)
    os._exit(0)


def main():
    if not (ENABLE_TTS or ENABLE_STT):
        sys.exit("enable_tts und enable_stt sind beide 0: Es gibt nichts zu tun.")
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    for leftover in DATA.glob("api-*"):  # Zwischendateien von API-Anfragen, falls der Dienst hart beendet wurde
        shutil.rmtree(leftover, ignore_errors=True)
    if ENABLE_TTS:
        VOICES.mkdir(parents=True, exist_ok=True)
        ensure_default_voice()
    if ENABLE_STT and "TMPDIR" not in os.environ:
        # waitress und Werkzeug puffern große Uploads in Temp-Dateien. Die gehören auf die Datenplatte:
        # /tmp ist oft ein tmpfs, dort läge eine 2-GB-Aufnahme im RAM.
        (DATA / "tmp").mkdir(exist_ok=True)
        tempfile.tempdir = str(DATA / "tmp")
    load_jobs()
    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=housekeeping, daemon=True).start()
    atexit.register(backend.stop)
    atexit.register(stop_stt_worker)
    print(f"{TITLE}: http://{HOST}:{PORT}  Modell: {MODEL_PATH if ENABLE_TTS else 'aus'}", flush=True)
    if ENABLE_STT:
        problem = stt_problem()
        print("Transkription: " + (f"aus, {problem}" if problem else
                                   f"{', '.join(list_stt_models())}  Python: {STT_PYTHON}"), flush=True)
    try:
        from waitress import serve
    except ImportError:
        app.run(HOST, PORT, threaded=True)
        return
    # waitress nimmt sonst höchstens 1 GiB je Request an. Die engere Grenze je Endpunkt setzt Flask durch.
    serve(app, host=HOST, port=PORT, threads=HTTP_THREADS, max_request_body_size=MAX_BODY_BYTES + 1024 * 1024)


if __name__ == "__main__":
    main()
