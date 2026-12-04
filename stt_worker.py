#!/usr/bin/env python3
"""
stt_worker.py: transkribiert genau eine Audio- oder Videodatei und beendet sich.

tts_webui.py startet dieses Skript je Auftrag als eigenen Prozess, mit dem Python der
Whisper-Umgebung (stt_python in config.toml). Es läuft auch allein:

    python stt_worker.py aufnahme.mp3 --out-dir ergebnis --language de

Der Kern stammt aus webui.py: GPU-Auswahl per UUID, faster-whisper, pyannote, TXT/SRT/JSON.
Unterschiede:
  - Fortschritt als JSON-Zeilen auf stdout ({"pct": 42, "step": "..."}), alles andere auf stderr.
  - Batchgröße nach FREIEM statt gesamtem VRAM: ein geladenes TTS-Backend darf stehen bleiben.
  - Der OOM-Fallback umschließt auch das Iterieren der Segmente. faster-whisper rechnet erst dort;
    ein Fallback nur um den transcribe()-Aufruf sieht einen OOM im Batch-Lauf nicht.
  - Whisper wird vor der Sprechererkennung entladen.
  - Mit dem Prozess endet die VRAM-Belegung; Entladen und Modellwechsel gibt es nicht mehr.
  - SRT-Zeitstempel werden auf Millisekunden gerundet statt abgeschnitten (3,8 s war 00:00:03,799).

Modelle werden NICHT aus dem Netz geladen, siehe download_models.py.
faster-whisper erwartet CTranslate2-Modelle in models/faster-whisper/<size>/,
pyannote in models/hf/<repo-name>/config.yaml.

Env-Overrides:
  WHISPER_MODELS_DIR    Modellordner (Default: models/ neben diesem Skript)
  WHISPER_GPU_UUID      GPU-UUID erzwingen (siehe: nvidia-smi -L)
  WHISPER_COMPUTE_TYPE  float16 | int8_float16 | bfloat16 | float32
  WHISPER_BATCH_SIZE    0 = Batching aus, sonst z. B. 8
  WHISPER_FFMPEG        ffmpeg-Binary (Default: ffmpeg aus dem PATH)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path

# ── Warnings-Rauschen abschalten (muss VOR torch/pyannote/speechbrain) ──
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*TensorFloat-32.*")
warnings.filterwarnings("ignore", message=".*degrees of freedom.*")
warnings.filterwarnings("ignore", message=".*torchaudio.*")
warnings.filterwarnings("ignore", message=".*list_audio_backends.*")

# ── Offline-Modus & lokale Model-Pfade VOR allen ML-Imports setzen ──────
ROOT = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("WHISPER_MODELS_DIR") or ROOT / "models").expanduser().resolve()
FW_DIR = MODELS_DIR / "faster-whisper"   # CTranslate2-Modelle
HF_DIR = MODELS_DIR / "hf"

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "torch"))
# Fragmentierung klein halten, wenn Whisper und pyannote nacheinander im VRAM liegen.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

FFMPEG = os.environ.get("WHISPER_FFMPEG") or "ffmpeg"
MIN_COMPUTE_CAP = 7.0   # Turing+; alles darunter (Maxwell/Pascal) fliegt raus
GIB = 1024 ** 3

# Schwere Module erst nach der GPU-Auswahl laden, siehe load_ml().
torch = WhisperModel = BatchedInferencePipeline = DiarizationPipeline = None
_protocol = None


# ── Protokoll zum Elternprozess ─────────────────────────────────────────

def claim_stdout():
    """stdout gehört dem Protokoll. Was Bibliotheken dorthin schreiben, landet auf stderr (im Log)."""
    global _protocol
    _protocol = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr


def emit(**message):
    out = _protocol or sys.stdout
    out.write(json.dumps(message, ensure_ascii=False) + "\n")
    out.flush()


def progress(pct, step):
    emit(pct=int(pct), step=step)


def log(*parts):
    print(*parts, file=sys.stderr, flush=True)


# ── GPU-Auswahl: RTX sicher treffen, K2200 ausblenden ───────────────────
# Ein fixer Index 0 ist gefährlich: Welche Karte Index 0 bekommt, hängt von der
# PCI-Enumeration ab. Deshalb per nvidia-smi die Karte mit der höchsten Compute
# Capability suchen und deren UUID pinnen. UUIDs sind stabil.

def select_gpu():
    """Setzt CUDA_VISIBLE_DEVICES auf die UUID der leistungsfähigsten Karte."""
    forced = os.environ.get("WHISPER_GPU_UUID")
    if forced:
        os.environ["CUDA_VISIBLE_DEVICES"] = forced
        return ("(erzwungen)", forced, 0.0)

    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return None  # Aufrufer hat schon entschieden

    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=uuid,name,compute_cap",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15, check=True,
        ).stdout
    except Exception as exc:
        log(f"⚠  nvidia-smi nicht auswertbar ({exc}) — CUDA-Default wird benutzt.")
        return None

    cands = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        uuid, name, cap = parts[0], parts[1], parts[2]
        try:
            cap_f = float(cap)
        except ValueError:
            cap_f = 0.0
        cands.append((cap_f, uuid, name))

    if not cands:
        return None

    cands.sort(key=lambda c: c[0], reverse=True)
    for cap_f, uuid, name in cands:
        if cap_f < MIN_COMPUTE_CAP:
            log(f"⏭  Übersprungen: {name} (sm_{cap_f}) — zu alt für die offenen Kernelmodule.")
            continue
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        return (name, uuid, cap_f)

    log(f"⚠  Keine Karte mit Compute Capability ≥ {MIN_COMPUTE_CAP} gefunden — Fallback auf CPU.")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    return None


def load_ml(diarize):
    """Importreihenfolge wie in webui.py: torch, faster-whisper, pyannote, alles vor dem ersten Modell."""
    global torch, WhisperModel, BatchedInferencePipeline, DiarizationPipeline
    try:
        import torch as torch_module
        from faster_whisper import WhisperModel as whisper_model
    except ImportError as exc:
        raise RuntimeError(f"In dieser Python-Umgebung fehlt {exc.name or exc} ({sys.executable}). stt_python in "
                           "config.toml muss auf das Python der Whisper-Umgebung zeigen.") from exc
    try:
        from faster_whisper import BatchedInferencePipeline as batched_pipeline
    except ImportError:          # faster-whisper < 1.1
        batched_pipeline = None
    diarization_pipeline = None
    if diarize:
        try:
            from pyannote.audio import Pipeline as diarization_pipeline
        except Exception as exc:     # dann gibt es das Transkript ohne Sprecher, mit Hinweis
            log(f"⚠  pyannote.audio lässt sich nicht laden ({exc}).")
    torch, WhisperModel, BatchedInferencePipeline = torch_module, whisper_model, batched_pipeline
    DiarizationPipeline = diarization_pipeline


def probe_device():
    """(device, name, freier VRAM in GiB, gesamter VRAM in GiB, capability) der gepinnten Karte."""
    if not torch.cuda.is_available():
        return "cpu", "CPU", 0.0, 0.0, (0, 0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    return ("cuda", torch.cuda.get_device_name(0), free_b / GIB, total_b / GIB,
            torch.cuda.get_device_capability(0))


def default_batch_size(device, free_gib):
    """Stufen aus webui.py, aber am freien statt am gesamten VRAM gemessen.
    Faustregel: large-v3 fp16 ≈ 3,1 GB + ca. 0,4 GB je Batch-Slot, pyannote danach ca. 2 GB."""
    if device != "cuda" or BatchedInferencePipeline is None:
        return 0
    for limit, size in ((80, 32), (40, 24), (24, 16), (14, 8), (10, 4)):
        if free_gib >= limit:
            return size
    return 0


def free_vram(reason=""):
    """Gibt den CUDA-Cache frei."""
    if torch is None or not torch.cuda.is_available():
        return
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    if reason:
        free_b, total_b = torch.cuda.mem_get_info()
        log(f"🧹 VRAM nach {reason}: {free_b / GIB:.1f} / {total_b / GIB:.1f} GB frei")


# ── Modelle ─────────────────────────────────────────────────────────────

def load_whisper(model_name, device, compute_type, batch_size):
    """
    Lädt ein CTranslate2-konvertiertes Whisper-Modell aus models/faster-whisper/<name>/.
    Die Verzeichnisstruktur muss model.bin, config.json, tokenizer.json etc. enthalten,
    so wie der Huggingface-Snapshot `Systran/faster-whisper-large-v3` es ausliefert.

    Rückgabe: (model, batched_or_None)
    """
    model_path = FW_DIR / model_name
    if not model_path.exists():
        raise FileNotFoundError(
            f"faster-whisper-Modell nicht gefunden: {model_path}\n"
            f"Holen mit: huggingface-cli download Systran/faster-whisper-{model_name} "
            f"--local-dir {model_path}"
        )
    log(f"📥 Lade faster-whisper '{model_name}' aus {model_path} ...")
    model = WhisperModel(
        str(model_path),
        device=device,
        compute_type=compute_type,
        device_index=0,          # nach dem UUID-Pinning ist das die RTX
        num_workers=1,
    )
    batched = None
    if batch_size > 0 and BatchedInferencePipeline is not None:
        try:
            batched = BatchedInferencePipeline(model=model)
        except Exception as exc:
            log(f"⚠  Batched Inference nicht verfügbar ({exc}) — sequenzieller Modus.")
    free_vram(f"Laden von {model_name}")
    return model, batched


def find_diarization_config():
    # Bevorzugt community-1 (pyannote.audio 4.x), Fallback auf 3.1
    for name in ("speaker-diarization-community-1", "speaker-diarization-3.1"):
        cfg = HF_DIR / name / "config.yaml"
        if cfg.exists():
            return cfg
    return None


# ── Helpers ─────────────────────────────────────────────────────────────

def clock(seconds):
    """Position in der Aufnahme für die Statuszeile: 2:05 oder 1:02:05."""
    h, rest = divmod(int(seconds), 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def format_timestamp(seconds):
    # Auf ganze Millisekunden runden. Abschneiden machte aus 3.8 s (Float 3.7999...) ein 00:00:03,799.
    ms = max(0, round(float(seconds) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def preprocess_audio(source, wav_path):
    """Extrahiert 16 kHz Mono-WAV mit ffmpeg — Whisper und pyannote brauchen beide das."""
    if wav_path.exists() and wav_path.stat().st_mtime > source.stat().st_mtime:
        return wav_path
    # Erst als .part schreiben: Ein abgebrochener Lauf hinterlässt sonst ein halbes WAV,
    # das der nächste Versuch für vollständig hielte.
    part = wav_path.with_name(wav_path.name + ".part")
    result = subprocess.run(
        [FFMPEG, "-hide_banner", "-nostdin", "-y", "-i", str(source),
         "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
         "-f", "wav", str(part)],
        capture_output=True,
    )
    if result.returncode != 0:
        part.unlink(missing_ok=True)
        raise RuntimeError("ffmpeg konnte die Datei nicht dekodieren:\n"
                           + result.stderr.decode("utf-8", "replace")[-600:].strip())
    part.replace(wav_path)
    return wav_path


def load_audio_for_diarization(wav_path):
    """
    Liefert pyannote das {'waveform', 'sample_rate'}-Dict direkt — umgeht
    torchcodec.
    """
    import soundfile as sf
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(data.T).contiguous()
    return {"waveform": waveform, "sample_rate": sr}


def _extract_annotation(result):
    """pyannote.audio 3.x/4.x kompatibel."""
    if hasattr(result, "speaker_diarization"):
        return result.speaker_diarization
    if hasattr(result, "itertracks"):
        return result
    if isinstance(result, tuple) and hasattr(result[0], "itertracks"):
        return result[0]
    raise RuntimeError(f"Unbekannter Diarization-Output-Typ: {type(result).__name__}")


def assign_speakers(segments, diarization):
    """
    Ordnet jedem Whisper-Segment einen Sprecher zu basierend auf maximalem
    Zeit-Overlap mit den Diarization-Turns. Mit Fallback auf zeitlich
    nächsten Turn und Relabeling SPEAKER_00 → Sprecher_1 in Erstauftrittsreihenfolge.
    """
    turns = [(t.start, t.end, spk)
             for t, _, spk in diarization.itertracks(yield_label=True)]

    if not turns:
        for seg in segments:
            seg["speaker"] = "Sprecher_?"
        return segments

    for seg in segments:
        s, e = float(seg["start"]), float(seg["end"])
        best_spk, best_overlap = None, 0.0

        for t_start, t_end, spk in turns:
            overlap = max(0.0, min(e, t_end) - max(s, t_start))
            if overlap > best_overlap:
                best_overlap = overlap
                best_spk = spk

        if best_spk is None:
            mid = (s + e) / 2
            best_spk = min(turns, key=lambda t: min(abs(t[0] - mid), abs(t[1] - mid)))[2]

        seg["speaker"] = best_spk

    mapping = {}
    for seg in segments:
        orig = seg["speaker"]
        if orig not in mapping:
            mapping[orig] = f"Sprecher_{len(mapping) + 1}"
        seg["speaker"] = mapping[orig]

    return segments


def generate_txt(segments):
    out = []
    prev_spk = None
    for seg in segments:
        spk = seg.get("speaker", "")
        text = seg["text"].strip()
        if spk and spk != prev_spk:
            out.append(f"\n[{spk}]")
            prev_spk = spk
        out.append(text)
    return "\n".join(out).lstrip()


def generate_srt(segments):
    lines = []
    for i, seg in enumerate(segments, 1):
        spk = seg.get("speaker", "")
        prefix = f"[{spk}] " if spk else ""
        lines.append(str(i))
        lines.append(f"{format_timestamp(seg['start'])} --> {format_timestamp(seg['end'])}")
        lines.append(f"{prefix}{seg['text'].strip()}")
        lines.append("")
    return "\n".join(lines)


def generate_json(segments, info=None):
    return json.dumps({
        "language": (info or {}).get("language", "unknown"),
        "segments": [
            {
                "start": seg["start"],
                "end": seg["end"],
                "speaker": seg.get("speaker", ""),
                "text": seg["text"].strip(),
            }
            for seg in segments
        ],
    }, ensure_ascii=False, indent=2)


# ── Pipeline ────────────────────────────────────────────────────────────

def collect_segments(segments_iter, total_dur, lo, hi):
    """faster-whisper streamt Segmente als Generator: Hier läuft die eigentliche Inferenz."""
    segments = []
    last_emit, last_pct = 0.0, -1
    for seg in segments_iter:
        segments.append({"start": seg.start, "end": seg.end, "text": seg.text})
        # Progress drosseln: bei langen Aufnahmen sonst tausende Zeilen.
        if total_dur > 0:
            pct = lo + int((hi - lo) * min(seg.end / total_dur, 1.0))
            now = time.time()
            if pct != last_pct and (now - last_emit) >= 0.4:
                progress(pct, f"Transkription läuft: {clock(seg.end)} von {clock(total_dur)}.")
                last_emit, last_pct = now, pct
    return segments


def transcribe(wav_path, model, batched, batch_size, language, lo, hi):
    """Liefert (segments, info, benutzte Batchgröße). Scheitert der Batch-Lauf (CUDA OOM), folgt ein
    sequenzieller Lauf von vorn."""
    kwargs = dict(
        language=language,        # None = auto-detect
        beam_size=5,
        vad_filter=True,          # schneidet Stille raus → schneller
        vad_parameters={"min_silence_duration_ms": 500},
        # word_timestamps=True,   # aktivieren falls Wort-genau gebraucht
    )
    runs = []
    if batched is not None:
        runs.append((f"Batch {batch_size}", batch_size,
                     lambda kw: batched.transcribe(str(wav_path), batch_size=batch_size, **kw)))
    runs.append(("sequenziell", 0, lambda kw: model.transcribe(str(wav_path), **kw)))

    for index, (label, used, run) in enumerate(runs):
        try:
            try:
                segments_iter, info = run(kwargs)
            except TypeError:
                # Ältere/neuere Signaturen akzeptieren vad_parameters nicht
                segments_iter, info = run({k: v for k, v in kwargs.items() if k != "vad_parameters"})
            return collect_segments(segments_iter, info.duration or 0.0, lo, hi), info, used
        except RuntimeError as exc:   # deckt auch CUDA OOM ab
            if index == len(runs) - 1:
                raise
            log(f"⚠  {label} fehlgeschlagen ({exc}) — sequenzieller Fallback.")
            free_vram("OOM-Fallback")
            progress(lo, "Zu wenig Grafikspeicher für den Batch-Lauf, die Transkription beginnt ohne Batching neu.")
    raise AssertionError("unerreichbar")


def diarize_audio(wav_path, device):
    if DiarizationPipeline is None:
        raise RuntimeError("pyannote.audio lässt sich in dieser Umgebung nicht laden")
    log("📥 Lade Diarization-Pipeline (offline) ...")
    config = find_diarization_config()
    if config:
        pipeline = DiarizationPipeline.from_pretrained(str(config))
    else:
        token = os.environ.get("HF_TOKEN")
        try:
            pipeline = DiarizationPipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=token)
        except TypeError:        # pyannote.audio 3.x kennt nur use_auth_token
            pipeline = DiarizationPipeline.from_pretrained("pyannote/speaker-diarization-3.1",
                                                           use_auth_token=token)
    pipeline.to(torch.device(device))
    return _extract_annotation(pipeline(load_audio_for_diarization(wav_path)))


def run(args):
    t0 = time.time()
    source = Path(args.source).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Datei nicht gefunden: {source}")
    out_dir = Path(args.out_dir).resolve() if args.out_dir else source.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or source.stem
    diarize = not args.no_diarize
    language = args.language or None
    hi = 60 if diarize else 90     # ohne Sprechererkennung gehört der Balken bis 90 % der Transkription

    # ── 1) Audio preprocess (0 → 10 %) ──
    progress(3, "Aufnahme wird dekodiert.")
    wav_path = preprocess_audio(source, out_dir / f"{name}.16k.wav")

    # ── 2) Whisper laden (10 → 20 %) ──
    progress(10, f"Whisper {args.model} wird geladen.")
    selected = select_gpu()
    load_ml(diarize)
    device, gpu_name, free_gib, total_gib, capability = probe_device()
    compute_type = os.environ.get("WHISPER_COMPUTE_TYPE") or ("float16" if device == "cuda" else "int8")
    try:
        batch_size = int(os.environ["WHISPER_BATCH_SIZE"])
    except (KeyError, ValueError):
        batch_size = default_batch_size(device, free_gib)
    if selected:
        log(f"🎯 Gewählte GPU: {selected[0]}  UUID: {selected[1]}")
    log(f"🔧 Device: {device} ({gpu_name}), {free_gib:.1f} / {total_gib:.1f} GB frei, "
        f"compute_type={compute_type}, batch_size={batch_size or 'aus'}")
    if device == "cuda" and capability[0] >= 12:
        # sm_120 braucht CTranslate2 ≥ 4.6 und Torch ≥ 2.7 (cu128). Ältere Wheels
        # laden zwar, werfen aber beim ersten Kernel "no kernel image is available".
        log(f"   sm_{capability[0]}{capability[1]} erkannt — CTranslate2 ≥ 4.6 und "
            f"Torch ≥ 2.7/cu128 erforderlich (Torch: {torch.__version__}).")
    model, batched = load_whisper(args.model, device, compute_type, batch_size)

    # ── 3) Transkription (20 → 60 %, ohne Sprechererkennung bis 90 %) ──
    progress(20, "Transkription läuft.")
    segments, info, batch_used = transcribe(wav_path, model, batched, batch_size, language, 20, hi)
    detected_lang = info.language or "unknown"
    duration = info.duration or (segments[-1]["end"] if segments else 0.0)
    log(f"Transkription fertig: {len(segments)} Segmente, Sprache: {detected_lang}")

    # ── 4) Diarization (60 → 90 %) ──
    warning = ""
    if diarize and segments:
        # Whisper wird nicht mehr gebraucht: raus aus dem VRAM, bevor pyannote kommt.
        model = batched = None
        gc.collect()
        free_vram("Entladen von Whisper")
        progress(62, "Sprecher werden erkannt.")
        try:
            segments = assign_speakers(segments, diarize_audio(wav_path, device))
            free_vram("Diarization")
        except Exception as exc:
            log("\n=== DIARIZATION ERROR ===")
            traceback.print_exc()
            log("=========================\n")
            for seg in segments:
                seg.setdefault("speaker", "")
            warning = f"Sprechererkennung fehlgeschlagen: {str(exc)[:200]}"
    else:
        for seg in segments:
            seg["speaker"] = ""

    # ── 5) Outputs schreiben (90 → 100 %) ──
    progress(92, "Transkript wird geschrieben.")
    (out_dir / f"{name}.txt").write_text(generate_txt(segments), encoding="utf-8")
    (out_dir / f"{name}.srt").write_text(generate_srt(segments), encoding="utf-8")
    (out_dir / f"{name}.json").write_text(generate_json(segments, {"language": detected_lang}), encoding="utf-8")
    wav_path.unlink(missing_ok=True)

    elapsed = time.time() - t0
    progress(100, "Fertig.")
    speakers = {s.get("speaker", "") for s in segments} - {""}
    stats = {"segments": len(segments), "speakers": len(speakers), "language": detected_lang,
             "duration": round(float(duration), 1), "elapsed": round(elapsed, 1),
             "device": gpu_name, "batch_size": batch_used}
    return stats, warning


def main():
    parser = argparse.ArgumentParser(description="Transkribiert eine Audio- oder Videodatei (TXT, SRT, JSON).")
    parser.add_argument("source", help="Audio- oder Videodatei")
    parser.add_argument("--out-dir", help="Zielordner (Default: Ordner der Quelldatei)")
    parser.add_argument("--name", help="Basisname der Ausgabedateien (Default: Name der Quelldatei)")
    parser.add_argument("--model", default="large-v3", help="Ordnername unter models/faster-whisper/")
    parser.add_argument("--language", default="", help="z. B. de, en; leer = automatisch erkennen")
    parser.add_argument("--no-diarize", action="store_true", help="keine Sprechererkennung")
    args = parser.parse_args()
    claim_stdout()
    try:
        stats, warning = run(args)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        traceback.print_exc()
        emit(error=(str(exc) or exc.__class__.__name__)[:2000])
        return 1
    emit(done=True, stats=stats, **({"warning": warning} if warning else {}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
