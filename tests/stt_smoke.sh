#!/usr/bin/env bash
# stt_smoke.sh: Rauchtest für Transkription und ihr Zusammenspiel mit der Speech-API. Ohne GPU, ohne Netz,
# ohne Whisper und ohne sgl-omni: tests/fake_stt_worker.py steht für stt_worker.py, tests/fake_backend.py
# für ein geladenes Drama 3.
#
#   tests/stt_smoke.sh
#
# Python wie bei api_smoke.sh. Ports: STT_PORT (8093, Backend aus), STT_PORT2 (8094, Backend geladen),
# FAKE_PORT (8013), DEAD_PORT (8014, dort lauscht nichts).
set -uo pipefail
cd "$(dirname "$0")/.."

STT_PORT=${STT_PORT:-8093}
STT_PORT2=${STT_PORT2:-8094}
FAKE_PORT=${FAKE_PORT:-8013}
DEAD_PORT=${DEAD_PORT:-8014}
PY=${PYTHON:-$(conda run -n audilekt python -c 'import sys; print(sys.executable)' 2>/dev/null | tail -n 1)}
if [ -z "$PY" ] || ! "$PY" -c 'import flask' 2>/dev/null; then
    echo "Kein Python mit Flask gefunden. Setze PYTHON=/pfad/zu/envs/audilekt/bin/python"
    exit 1
fi
for port in "$STT_PORT" "$STT_PORT2" "$FAKE_PORT" "$DEAD_PORT"; do
    if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
        echo "Port $port ist belegt, andere Ports über STT_PORT, STT_PORT2, FAKE_PORT und DEAD_PORT."
        exit 1
    fi
done
for var in $(compgen -e); do
    case "$var" in TTS_FFMPEG) ;; TTS_*) unset "$var" ;; esac
done

TMP=$(mktemp -d)
PIDS=()
cleanup() {
    for pid in ${PIDS[@]+"${PIDS[@]}"}; do kill "$pid" 2>/dev/null; done
    wait 2>/dev/null
    rm -rf "$TMP"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

CURL=(curl -s --noproxy '*' --max-time 120)
FAILED=0
ok()     { echo "ok      $1"; }
fail()   { echo "FEHLER  $1"; FAILED=$((FAILED + 1)); }
expect() { if [ "$2" = "$3" ]; then ok "$1"; else fail "$1: erwartet '$2', bekommen '$3'"; fi; }
json()   { "$PY" -c 'import json, sys; d = json.load(open(sys.argv[1], encoding="utf-8")); print(eval(sys.argv[2]))' \
               "$1" "$2" 2>/dev/null; }

wait_for() {
    for _ in $(seq 100); do
        "${CURL[@]}" -f -o /dev/null "$1" && return 0
        sleep 0.2
    done
    echo "Keine Antwort von $1"
    tail -n 20 "$TMP"/*.log
    exit 1
}

# start_audilekt PORT NAME [VAR=WERT …]: Instanz mit Fake-Whisper, eigenem Datenordner und Log
start_audilekt() {
    local port=$1 name=$2
    shift 2
    env TTS_CONFIG="$TMP/config.toml" TTS_HOST=127.0.0.1 TTS_PORT="$port" TTS_DATA_DIR="$TMP/$name" \
        TTS_VOICES_DIR="$TMP/voices" TTS_STT_PYTHON="$PY" TTS_STT_WORKER="$PWD/tests/fake_stt_worker.py" \
        TTS_STT_MODELS_DIR="$TMP/models" FAKE_STT_SLEEP=6 "$@" "$PY" tts_webui.py > "$TMP/$name.log" 2>&1 &
    PIDS+=($!)
}

# stt_job PORT DATEI: legt einen Transkriptions-Auftrag an, Status in CODE, Job-ID in JOB
stt_job() {
    CODE=$("${CURL[@]}" -o "$TMP/job.json" -w '%{http_code}' -F "file=@$2" "http://127.0.0.1:$1/api/stt/jobs")
    JOB=$(json "$TMP/job.json" 'd["id"]')
}

# job_status PORT ID
job_status() {
    "${CURL[@]}" "http://127.0.0.1:$1/api/state?kind=stt" > "$TMP/state.json"
    json "$TMP/state.json" "next(j['status'] for j in d['jobs'] if j['id'] == '$2')"
}

# speech PORT: ein Satz mit der Teststimme, Status in CODE, Antwort in $TMP/out, Dauer in SECONDS_TAKEN
speech() {
    local start=$SECONDS
    CODE=$("${CURL[@]}" -o "$TMP/out" -w '%{http_code}' -H 'Content-Type: application/json' \
        -d '{"input": "Guten Morgen, das ist ein Test.", "voice": "test"}' "http://127.0.0.1:$1/v1/audio/speech")
    SECONDS_TAKEN=$((SECONDS - start))
}

# ---------------------------------------------------------------- Aufbau
FF=${TTS_FFMPEG:-ffmpeg}
mkdir -p "$TMP/voices" "$TMP/models/faster-whisper/large-v3" "$TMP/drama"
: > "$TMP/models/faster-whisper/large-v3/model.bin"
: > "$TMP/config.toml"
"$FF" -hide_banner -loglevel error -f lavfi -i "sine=frequency=330:duration=3" -ac 1 -ar 44100 \
    "$TMP/voices/test.wav" || exit 1
echo "Das ist die Stimme für den Test." > "$TMP/voices/test.txt"
"$FF" -hide_banner -loglevel error -f lavfi -i "sine=frequency=220:duration=2" -ac 1 "$TMP/aufnahme.wav" || exit 1

"$PY" tests/fake_backend.py --port "$FAKE_PORT" --log "$TMP/payloads.jsonl" > "$TMP/fake.log" 2>&1 &
PIDS+=($!)
# A: Backend aus, Autostart an. min_free_gib unerreichbar, damit hier nie ein echtes sgl-omni startet.
start_audilekt "$STT_PORT" a TTS_AUTOSTART=1 TTS_MODEL="$TMP/drama" \
    TTS_BACKEND_URL="http://127.0.0.1:$DEAD_PORT" TTS_API_GPU_WAIT_SEC=3 TTS_MIN_FREE_GIB=100000
# B: Backend geladen (Fake), kein Autostart
start_audilekt "$STT_PORT2" b TTS_AUTOSTART=0 TTS_BACKEND_URL="http://127.0.0.1:$FAKE_PORT"
wait_for "http://127.0.0.1:$FAKE_PORT/health"
wait_for "http://127.0.0.1:$STT_PORT/health"
wait_for "http://127.0.0.1:$STT_PORT2/health"
echo "audilekt-Transkription gegen Fake-Whisper, Python: $PY"
echo

# ---------------------------------------------------------------- 1 Seite
expect "1  Startseite" 200 "$("${CURL[@]}" -o /dev/null -w '%{http_code}' "http://127.0.0.1:$STT_PORT/")"
expect "1  /stt" 200 "$("${CURL[@]}" -o /dev/null -w '%{http_code}' "http://127.0.0.1:$STT_PORT/stt")"

# ---------------------------------------------------------------- 2 Backend aus: API wartet, bis die Transkription fertig ist
stt_job "$STT_PORT" "$TMP/aufnahme.wav"
expect "2  Transkription angelegt" 201 "$CODE"
sleep 1.5
expect "2  Transkription läuft" running "$(job_status "$STT_PORT" "$JOB")"
speech "$STT_PORT"
expect "2  API während der Transkription: 503" 503 "$CODE"
expect "2  API nennt die Transkription als Grund" True "$(json "$TMP/out" '"Transkription" in d["error"]')"
expect "2  API hat api_gpu_wait_sec gewartet" True "$([ "$SECONDS_TAKEN" -ge 2 ] && echo True || echo False)"
for _ in $(seq 40); do
    [ "$(job_status "$STT_PORT" "$JOB")" = done ] && break
    sleep 0.5
done
expect "2  Transkription fertig" done "$(job_status "$STT_PORT" "$JOB")"
for fmt in txt srt json; do
    expect "2  Transkript als $fmt" 200 \
        "$("${CURL[@]}" -o /dev/null -w '%{http_code}' "http://127.0.0.1:$STT_PORT/files/$JOB/$fmt")"
done
speech "$STT_PORT"
expect "2  API danach: Start wird wieder versucht" False "$(json "$TMP/out" '"Transkription" in d["error"]')"

# ---------------------------------------------------------------- 3 Backend geladen: API läuft neben der Transkription weiter
stt_job "$STT_PORT2" "$TMP/aufnahme.wav"
sleep 1.5
expect "3  Transkription läuft" running "$(job_status "$STT_PORT2" "$JOB")"
speech "$STT_PORT2"
expect "3  API während der Transkription: 200" 200 "$CODE"

# ---------------------------------------------------------------- 4 Grenzen je Endpunkt
head -c 62000000 /dev/zero > "$TMP/gross.wav"
stt_job "$STT_PORT2" "$TMP/gross.wav"
expect "4  Aufnahme mit 62 MB angenommen" 201 "$CODE"
"$PY" -c 'import json, sys; json.dump({"input": "a" * 60_000_000, "voice": "test"}, open(sys.argv[1], "w"))' \
    "$TMP/gross.json"
expect "4  60 MB JSON an die API: 413" 413 "$("${CURL[@]}" -o /dev/null -w '%{http_code}' \
    -H 'Content-Type: application/json' --data-binary @"$TMP/gross.json" "http://127.0.0.1:$STT_PORT2/v1/audio/speech")"
head -c 60000000 /dev/zero > "$TMP/gross.txt"
expect "4  Dokument mit 60 MB: 413" 413 "$("${CURL[@]}" -o /dev/null -w '%{http_code}' \
    -F "file=@$TMP/gross.txt" "http://127.0.0.1:$STT_PORT2/api/jobs")"

echo
if [ "$FAILED" -gt 0 ]; then
    echo "$FAILED Prüfung(en) fehlgeschlagen. Ende der Logs:"
    tail -n 15 "$TMP"/a.log "$TMP"/b.log
    exit 1
fi
echo "Alle Prüfungen bestanden."
