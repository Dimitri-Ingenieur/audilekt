#!/usr/bin/env bash
# api_smoke.sh: Rauchtest der Speech-API, audilekt gegen ein Fake-Backend. Ohne GPU, ohne Netz, ohne sgl-omni.
#
#   tests/api_smoke.sh
#
# Python kommt aus der Conda-Umgebung audilekt, sonst PYTHON=/pfad/zu/python setzen. Ports lassen sich über
# API_PORT (8091), API_PORT2 (8092, zweite Instanz mit Token) und FAKE_PORT (8011) ändern. Daten, Stimmen und
# Konfiguration liegen in einem Temp-Ordner, data/ und voices/ des Projekts bleiben unberührt.
set -uo pipefail
cd "$(dirname "$0")/.."

API_PORT=${API_PORT:-8091}
API_PORT2=${API_PORT2:-8092}
FAKE_PORT=${FAKE_PORT:-8011}
PY=${PYTHON:-$(conda run -n audilekt python -c 'import sys; print(sys.executable)' 2>/dev/null | tail -n 1)}
if [ -z "$PY" ] || ! "$PY" -c 'import flask' 2>/dev/null; then
    echo "Kein Python mit Flask gefunden. Setze PYTHON=/pfad/zu/envs/audilekt/bin/python"
    exit 1
fi
for port in "$API_PORT" "$API_PORT2" "$FAKE_PORT"; do
    if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
        echo "Port $port ist belegt, andere Ports über API_PORT, API_PORT2 und FAKE_PORT."
        exit 1
    fi
done
# TTS_*-Variablen aus der Shell würden die Testinstanzen verstellen, nur den ffmpeg-Pfad behalten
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

# json DATEI AUSDRUCK: Python-Ausdruck über d, das JSON aus DATEI
json() {
    "$PY" -c 'import json, sys; d = json.load(open(sys.argv[1], encoding="utf-8")); print(eval(sys.argv[2]))' \
        "$1" "$2" 2>/dev/null
}

# wavinfo DATEI: Rate, Kanäle, Bytes je Sample, Sekunden
wavinfo() {
    "$PY" -c 'import sys, wave
w = wave.open(sys.argv[1])
print(w.getframerate(), w.getnchannels(), w.getsampwidth(), round(w.getnframes() / w.getframerate(), 3))' \
        "$1" 2>/dev/null || echo "kein WAV"
}

# speech PORT JSON [curl-Optionen]: Status in CODE, Antwort in $TMP/out, Header in $TMP/headers.
# Merkt sich in MARK, wie viele Payloads das Fake-Backend vorher hatte, für check_payload und check_duration.
speech() {
    local port=$1 json=$2
    shift 2
    MARK=$(wc -l < "$TMP/payloads.jsonl")
    printf '%s' "$json" > "$TMP/request.json"
    CODE=$("${CURL[@]}" -o "$TMP/out" -D "$TMP/headers" -w '%{http_code}' -H 'Content-Type: application/json' \
        --data-binary @"$TMP/request.json" "$@" "http://127.0.0.1:$port/v1/audio/speech")
}
header() { grep -i "^$1:" "$TMP/headers" | head -n 1 | cut -d ' ' -f 2- | tr -d '\r'; }

# check_payload BESCHREIBUNG AUSDRUCK: Python-Ausdruck über p, die Payloads seit MARK ohne „Ready."-Proben,
# und b64, die Teststimme als base64
check_payload() {
    local result
    result=$("$PY" - "$TMP/payloads.jsonl" "$MARK" "$2" "$TMP/voices/test.wav" <<'EOF'
import base64, json, math, sys
lines = open(sys.argv[1], encoding="utf-8").read().splitlines()[int(sys.argv[2]):]
p = [r for r in map(json.loads, lines) if r.get("input") != "Ready."]
b64 = base64.b64encode(open(sys.argv[4], "rb").read()).decode()
try:
    good = eval("(" + sys.argv[3] + ")")
except Exception:
    good = False
print("ja" if good else "nein, Payloads: " + json.dumps(p, ensure_ascii=False)[:400])
EOF
)
    if [ "$result" = "ja" ]; then ok "$1"; else fail "$1 ($result)"; fi
}

# check_duration BESCHREIBUNG PAUSEN_MS: Dauer von $TMP/out ≈ Abschnitte seit MARK (Zeichen / 14,5 s) + Pausen
check_duration() {
    local result
    result=$("$PY" - "$TMP/payloads.jsonl" "$MARK" "$2" "$TMP/out" <<'EOF'
import json, sys, wave
lines = open(sys.argv[1], encoding="utf-8").read().splitlines()[int(sys.argv[2]):]
p = [r for r in map(json.loads, lines) if r.get("input") != "Ready."]
expected = sum(len(r["input"]) for r in p) / 14.5 + int(sys.argv[3]) / 1000
with wave.open(sys.argv[4]) as w:
    actual = w.getnframes() / w.getframerate()
print("ja" if abs(actual - expected) <= 0.05 + 0.01 * expected else f"nein, {actual:.3f} s statt {expected:.3f} s")
EOF
)
    if [ "$result" = "ja" ]; then ok "$1"; else fail "$1 ($result)"; fi
}

wait_for() {
    for _ in $(seq 100); do
        "${CURL[@]}" -f -o /dev/null "$1" && return 0
        sleep 0.2
    done
    echo "Keine Antwort von $1"
    tail -n 20 "$TMP"/*.log
    exit 1
}

# start_audilekt PORT NAME [VAR=WERT …]: Instanz mit eigenem Datenordner $TMP/NAME, Log in $TMP/NAME.log
start_audilekt() {
    local port=$1 name=$2
    shift 2
    env TTS_CONFIG="$TMP/config.toml" TTS_HOST=127.0.0.1 TTS_PORT="$port" TTS_AUTOSTART=0 \
        TTS_BACKEND_URL="http://127.0.0.1:$FAKE_PORT" TTS_DATA_DIR="$TMP/$name" TTS_VOICES_DIR="$TMP/voices" \
        "$@" "$PY" tts_webui.py > "$TMP/$name.log" 2>&1 &
    PIDS+=($!)
}

# ---------------------------------------------------------------- Aufbau
mkdir -p "$TMP/voices"
"${TTS_FFMPEG:-ffmpeg}" -hide_banner -loglevel error -f lavfi -i "sine=frequency=330:duration=3" \
    -ac 1 -ar 44100 "$TMP/voices/test.wav" || exit 1
REF_TEXT="Das ist die Stimme für den Test."
echo "$REF_TEXT" > "$TMP/voices/test.txt"
: > "$TMP/config.toml"      # leer: Defaults aus dem Code, lokale Anpassungen verfälschen den Test nicht
: > "$TMP/payloads.jsonl"
MARK=0

"$PY" tests/fake_backend.py --port "$FAKE_PORT" --log "$TMP/payloads.jsonl" > "$TMP/fake.log" 2>&1 &
PIDS+=($!)
start_audilekt "$API_PORT" data
start_audilekt "$API_PORT2" data2 TTS_TRUST_LOCALHOST=0 TTS_API_TOKEN=geheim
wait_for "http://127.0.0.1:$FAKE_PORT/health"
wait_for "http://127.0.0.1:$API_PORT/health"
wait_for "http://127.0.0.1:$API_PORT2/health"
echo "audilekt-API gegen Fake-Backend, Python: $PY"
echo

# ---------------------------------------------------------------- Prüfungen
expect "0  config.toml ohne unbekannte Schlüssel" "" "$("$PY" -B -c 'import tts_webui' 2>&1 | grep 'unbekannter')"

CODE=$("${CURL[@]}" -o "$TMP/out" -w '%{http_code}' "http://127.0.0.1:$API_PORT/health")
expect "1  /health: Status" 200 "$CODE"
expect "1  /health: healthy" healthy "$(json "$TMP/out" 'd["status"]')"
CODE=$("${CURL[@]}" -o "$TMP/out" -w '%{http_code}' "http://127.0.0.1:$API_PORT/v1/audio/voices")
expect "1  /v1/audio/voices: Status" 200 "$CODE"
expect "1  /v1/audio/voices: Teststimme" True "$(json "$TMP/out" '"test" in d["voices"]')"

speech "$API_PORT" '{"model": "drama-3", "input": "Test zwei: Diese Stimme kommt aus dem Ordner voices.", "voice": "test"}'
expect "2  voice: Status" 200 "$CODE"
expect "2  voice: Content-Type" audio/wav "$(header Content-Type)"
read -r rate channels width _ < <(wavinfo "$TMP/out")
expect "2  voice: 44100 Hz, mono, 16 bit" "44100 1 2" "$rate $channels $width"
check_duration "2  voice: Dauer passt zum Text" 0
check_payload "2  voice: audio_path der Stimme und max_new_tokens im Payload" \
    'len(p) == 1 and p[0]["references"][0]["audio_path"].endswith("/voices/test.wav")
     and p[0]["max_new_tokens"] == math.ceil(len(p[0]["input"]) / 14.5 * 2.5 * 21.5) + 40'

B64=$(base64 -w0 "$TMP/voices/test.wav")
speech "$API_PORT" "{\"input\": \"Test drei: Eine Stimmprobe direkt in der Anfrage.\",
    \"references\": [{\"data\": \"$B64\", \"media_type\": \"audio/wav\", \"text\": \"$REF_TEXT\"}]}"
expect "3  references: Status" 200 "$CODE"
check_payload "3  references: data im Payload, kein audio_path" \
    'len(p) == 1 and p[0]["references"] == [{"data": b64, "media_type": "audio/wav", "text": "Das ist die Stimme für den Test."}]'
speech "$API_PORT" "{\"input\": \"Test drei b: Stimmprobe als Data-URL.\",
    \"references\": [{\"data\": \"data:audio/x-wav;base64,$B64\", \"text\": \"$REF_TEXT\"}]}"
expect "3b Data-URL: Status" 200 "$CODE"
check_payload "3b Data-URL: Präfix abgestreift, media_type aus dem Präfix" \
    'p[0]["references"][0]["data"] == b64 and p[0]["references"][0]["media_type"] == "audio/x-wav"'
speech "$API_PORT" "{\"input\": \"Test drei c: Data-URL und media_type.\",
    \"references\": [{\"data\": \"data:audio/x-wav;base64,$B64\", \"media_type\": \"audio/wav\", \"text\": \"$REF_TEXT\"}]}"
check_payload "3c Data-URL: ausdrücklicher media_type gilt" 'p[0]["references"][0]["media_type"] == "audio/wav"'
speech "$API_PORT" "{\"input\": \"Test drei d: Felder mit null wie bei pydantic.\", \"voice\": null,
    \"references\": [{\"data\": \"$B64\", \"text\": \"$REF_TEXT\", \"audio_path\": null, \"ref_audio\": null}]}"
expect "3d references mit audio_path: null: Status" 200 "$CODE"
speech "$API_PORT" '{"input": "Test drei e: Die Stimme heißt hier speaker.", "speaker": "test"}'
expect "3e speaker statt voice: Status" 200 "$CODE"
speech "$API_PORT" '{"input": "Test drei f: Beide gesetzt.", "voice": "test", "speaker": "gibtsnicht"}'
expect "3f voice gilt vor speaker: Status" 200 "$CODE"
speech "$API_PORT" '{"input": "Test drei g: Unbekannter speaker.", "speaker": "gibtsnicht"}'
expect "3g unbekannter speaker: 400" 400 "$CODE"
speech "$API_PORT" '{"input": "Test drei h: Die Standardstimme.", "voice": "default"}'
expect "3h voice default: Status" 200 "$CODE"
check_payload "3h voice default: erste Stimme" 'p[0]["references"][0]["audio_path"].endswith("/voices/test.wav")'

bad() {  # bad BESCHREIBUNG JSON
    speech "$API_PORT" "$2"
    expect "4  400 bei $1" 400 "$CODE"
}
bad "audio_path in references" '{"input": "Hallo.", "references": [{"audio_path": "/etc/passwd", "text": "Hallo."}]}'
expect "4  Fehler als JSON-Objekt mit error" True "$(json "$TMP/out" 'isinstance(d["error"], str)')"
bad "ref_audio in references" '{"input": "Hallo.", "references": [{"ref_audio": "https://example.com/a.wav", "text": "x"}]}'
bad "URL in data" '{"input": "Hallo.", "references": [{"data": "https://example.com/a.wav", "text": "x"}]}'
bad "Data-URL ohne audio/" "{\"input\": \"Hallo.\", \"references\": [{\"data\": \"data:text/plain;base64,$B64\", \"text\": \"x\"}]}"
bad "kaputtem base64" '{"input": "Hallo.", "references": [{"data": "@@@@", "text": "x"}]}'
bad "media_type text/plain" "{\"input\": \"Hallo.\", \"references\": [{\"data\": \"$B64\", \"media_type\": \"text/plain\", \"text\": \"x\"}]}"
bad "leerem text der Stimmprobe" "{\"input\": \"Hallo.\", \"references\": [{\"data\": \"$B64\", \"text\": \" \"}]}"
REF="{\"data\": \"$B64\", \"text\": \"x\"}"
bad "4 Stimmproben" "{\"input\": \"Hallo.\", \"references\": [$REF, $REF, $REF, $REF]}"
bad "voice und references" "{\"input\": \"Hallo.\", \"voice\": \"test\", \"references\": [$REF]}"
bad "ref_audio/ref_text" '{"input": "Hallo.", "ref_audio": "/etc/passwd", "ref_text": "x"}'
bad 'response_format "mp3"' '{"input": "Hallo.", "response_format": "mp3"}'
bad "stream: true" '{"input": "Hallo.", "stream": true}'
bad "speed 1.5" '{"input": "Hallo.", "speed": 1.5}'
bad "sample_rate 22050" '{"input": "Hallo.", "sample_rate": 22050}'
bad "seed als Text" '{"input": "Hallo.", "seed": "1"}'
bad "leerem Text" '{"input": ""}'
bad "Text ohne Vorlesbares" '{"input": " ... "}'
bad "fehlendem input" '{"voice": "test"}'
bad "unbekannter Stimme" '{"input": "Hallo.", "voice": "gibtsnicht"}'
bad "Text über api_max_chars" "{\"input\": \"$(printf 'a%.0s' $(seq 3001))\"}"
bad "ungültigem JSON" '{"input": "Hallo."'
speech "$API_PORT" '{"input": "Test vier: Erlaubte Werte.", "sample_rate": 44100, "speed": 1, "stream": false, "response_format": "wav"}'
expect "4  sample_rate 44100, speed 1, stream false: 200" 200 "$CODE"
check_payload "4  sample_rate, speed, stream nicht ans Backend" 'not {"sample_rate", "speed", "stream", "response_format"} & set(p[0])'

TEXT5="Test fünf beginnt hier. Das ist der erste Absatz mit mehreren Sätzen, damit er länger als ein Abschnitt wird. \
Jeder Abschnitt darf höchstens zweihundertachtzig Bytes lang sein. Deshalb teilt audilekt diesen Absatz an einer \
Satzgrenze. Danach folgt eine kurze Pause. Am Ende des Absatzes kommt eine längere Pause.\\n\\nDer zweite Absatz ist kurz."
speech "$API_PORT" "{\"input\": \"$TEXT5\", \"voice\": \"test\"}"
expect "5  lange Eingabe: Status" 200 "$CODE"
CHUNKS=$(header X-Audilekt-Chunks)
if [ "${CHUNKS:-0}" -ge 2 ]; then ok "5  X-Audilekt-Chunks: $CHUNKS"; else fail "5  X-Audilekt-Chunks ≥ 2, bekommen '$CHUNKS'"; fi
check_duration "5  Dauer = Abschnitte + Pausen (Satz 250 ms, Absatz 650 ms, am Ende keine)" $(( (CHUNKS - 2) * 250 + 650 ))

speech "$API_PORT" '{"input": "Test sechs SILENTONCE: Beim ersten Mal kommt nur Stille.", "voice": "test", "seed": 42}'
expect "6  SILENTONCE: Status" 200 "$CODE"
expect "6  SILENTONCE: X-Audilekt-Draws" 2 "$(header X-Audilekt-Draws)"
expect "6  SILENTONCE: keine Warnung" "" "$(header X-Audilekt-Warning)"
check_payload "6  seed, beim Neuversuch seed + 1" '[r.get("seed") for r in p] == [42, 43]'

speech "$API_PORT" '{"input": "Test sieben ALWAYSLONG: Dieser Abschnitt wird immer zu lang.", "voice": "test"}'
expect "7  ALWAYSLONG: Status" 200 "$CODE"
expect "7  ALWAYSLONG: X-Audilekt-Warning" "zu lang" "$(header X-Audilekt-Warning)"
expect "7  ALWAYSLONG: X-Audilekt-Draws" 3 "$(header X-Audilekt-Draws)"

speech "$API_PORT" '{"input": "Test acht: Aufwärmen.", "voice": "test"}'
expect "8  Aufwärm-Anfrage" 200 "$CODE"
"${CURL[@]}" -o "$TMP/stats1" "http://127.0.0.1:$FAKE_PORT/stats"
parallel=()
for i in $(seq 16); do
    "${CURL[@]}" -o "$TMP/parallel$i.wav" -w '%{http_code}\n' -H 'Content-Type: application/json' \
        --data-binary "{\"input\": \"Test acht, Satz $i: Viele Anfragen zugleich.\", \"voice\": \"test\"}" \
        "http://127.0.0.1:$API_PORT/v1/audio/speech" > "$TMP/parallel$i.code" &
    parallel+=($!)
done
wait "${parallel[@]}"
expect "8  16 parallele Anfragen: alle 200" "16 200" "$(sort "$TMP"/parallel*.code | uniq -c | awk '{printf "%s%s %s", sep, $1, $2; sep=", "}')"
"${CURL[@]}" -o "$TMP/stats2" "http://127.0.0.1:$FAKE_PORT/stats"
expect "8  keine weitere Ready.-Probe" "$(json "$TMP/stats1" 'd["probes"]')" "$(json "$TMP/stats2" 'd["probes"]')"

INLINE="{\"input\": \"Test neun: Inline auf der Instanz mit Token.\", \"references\": [{\"data\": \"$B64\", \"text\": \"$REF_TEXT\"}]}"
speech "$API_PORT2" "$INLINE"
expect "9  ohne trust_localhost: inline ohne Token 403" 403 "$CODE"
speech "$API_PORT2" "$INLINE" -H "Authorization: Bearer falsch"
expect "9  ohne trust_localhost: inline mit falschem Token 403" 403 "$CODE"
speech "$API_PORT2" "$INLINE" -H "Authorization: Bearer geheim"
expect "9  ohne trust_localhost: inline mit Token 200" 200 "$CODE"
speech "$API_PORT2" '{"input": "Test neun: Stimme ohne Token.", "voice": "test"}'
expect "9  ohne trust_localhost: voice ohne Token 200" 200 "$CODE"
CODE=$("${CURL[@]}" -o "$TMP/out" -w '%{http_code}' -X POST "http://127.0.0.1:$API_PORT2/api/backend/stop")
expect "9  ohne trust_localhost: Backend-Stopp ohne Token 403" 403 "$CODE"
CODE=$("${CURL[@]}" -o "$TMP/out" -w '%{http_code}' -X POST -H "Authorization: Bearer geheim" \
    "http://127.0.0.1:$API_PORT2/api/backend/stop")
expect "9  ohne trust_localhost: Backend-Stopp mit Token 200" 200 "$CODE"

"${CURL[@]}" -o "$TMP/slow.wav" -w '%{http_code}' -H 'Content-Type: application/json' \
    --data-binary '{"input": "Test zehn SLOW: Diese Anfrage dauert.", "voice": "test"}' \
    "http://127.0.0.1:$API_PORT/v1/audio/speech" > "$TMP/slow.code" &
slow=$!
sleep 1.5
CODE=$("${CURL[@]}" -o "$TMP/out" -w '%{http_code}' -X POST "http://127.0.0.1:$API_PORT/api/backend/stop")
expect "10 Backend-Stopp während SLOW: 409" 409 "$CODE"
expect "10 Backend-Stopp während SLOW: busy" 1 "$(json "$TMP/out" 'd["busy"]')"
wait "$slow"
expect "10 SLOW-Anfrage selbst: 200" 200 "$(cat "$TMP/slow.code")"
CODE=$("${CURL[@]}" -o "$TMP/out" -w '%{http_code}' -X POST "http://127.0.0.1:$API_PORT/api/backend/stop")
expect "10 Backend-Stopp danach: 200" 200 "$CODE"
expect "10 Backend-Stopp danach: stopped false, state extern" "False extern" \
    "$(json "$TMP/out" 'd["stopped"]') $(json "$TMP/out" 'd["state"]')"

MARK=$(wc -l < "$TMP/payloads.jsonl")
"${CURL[@]}" -o "$TMP/job.json" --form-string "text=$(printf 'Test elf\n\nDas ist ein Auftrag über die Weboberfläche. Er hat zwei Absätze.')" \
    "http://127.0.0.1:$API_PORT/api/jobs"
JOB=$(json "$TMP/job.json" 'd["id"]')
STATUS=""
for _ in $(seq 150); do
    "${CURL[@]}" -o "$TMP/state.json" "http://127.0.0.1:$API_PORT/api/state"
    STATUS=$(json "$TMP/state.json" "next(j['status'] for j in d['jobs'] if j['id'] == '$JOB')")
    case "$STATUS" in done|failed|cancelled) break ;; esac
    sleep 0.2
done
expect "11 Auftrag: Status done" done "$STATUS"
CODE=$("${CURL[@]}" -o "$TMP/job.mp3" -w '%{http_code} %{content_type}' "http://127.0.0.1:$API_PORT/files/$JOB")
expect "11 Auftrag: /files liefert MP3" "200 audio/mpeg" "$CODE"
expect "11 Auftrag: MP3 mit ID3-Tag" ID3 "$(head -c 3 "$TMP/job.mp3")"
check_payload "11 Auftrag: Payload wie bisher, genau input, references, max_new_tokens" \
    'len(p) == 2 and all(sorted(r) == ["input", "max_new_tokens", "references"]
     and sorted(r["references"][0]) == ["audio_path", "text"] for r in p)'

speech "$API_PORT" '{"input": "Test zwölf REJECT: Das Backend lehnt ab.", "voice": "test"}'
expect "12 Backend lehnt ab: 400" 400 "$CODE"
expect "12 Backend lehnt ab: Meldung des Backends" True "$(json "$TMP/out" '"longer than 60.0 s" in d["error"]')"

speech "$API_PORT" '{"input": "Test dreizehn: Eigene Werte.", "voice": "test", "temperature": 0.7, "top_p": 0.8,
    "top_k": 20, "max_new_tokens": 100000}'
expect "13 Sampling: Status" 200 "$CODE"
check_payload "13 temperature, top_p, top_k kommen an, max_new_tokens nicht erhöht" \
    'p[0]["temperature"] == 0.7 and p[0]["top_p"] == 0.8 and p[0]["top_k"] == 20
     and p[0]["max_new_tokens"] == math.ceil(len(p[0]["input"]) / 14.5 * 2.5 * 21.5) + 40'
speech "$API_PORT" '{"input": "Test dreizehn b: Weniger Tokens.", "voice": "test", "max_new_tokens": 50}'
check_payload "13 max_new_tokens senkt den Deckel" 'p[0]["max_new_tokens"] == 50'

expect "14 Log: keine Zeile für erfolgreiche Anfragen" 0 "$(grep -c 'Test zwei\|Test acht' "$TMP/data.log")"
expect "14 Log: Warnung zu ALWAYSLONG" 1 "$(grep -c 'kein sauberer Take (zu lang)' "$TMP/data.log")"
expect "14 Log: Ablehnung durch das Backend" 1 "$(grep -c 'lehnt die Anfrage ab' "$TMP/data.log")"

echo
if [ "$FAILED" -eq 0 ]; then
    echo "Alle Prüfungen bestanden."
else
    echo "$FAILED Prüfung(en) fehlgeschlagen. Ende der Logs:"
    for log in "$TMP"/*.log; do echo "--- $log"; tail -n 15 "$log"; done
    exit 1
fi
