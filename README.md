# Audilekt

Web-Dienst fürs Heimnetz: Text eingeben oder DOCX/TXT hochladen, MP3 zurückbekommen. Die Sprachsynthese läuft lokal auf der eigenen GPU, die Oberfläche ist auch fürs Smartphone gemacht.

**Built with Fish Audio.** Audilekt basiert auf [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) und wird über [SGLang-Omni](https://github.com/sgl-project/sglang-omni) ausgeführt.

## Funktionen

- Text direkt eingeben oder DOCX und TXT hochladen, mehrere Dateien nacheinander abarbeiten
- Text in Abschnitte teilen und parallel synthetisieren
- Stille und Endlosschleifen je Abschnitt erkennen, neu erzeugen und unsichere Stellen anzeigen
- Nach Abbruch oder Neustart beim letzten fertigen Abschnitt weitermachen
- Das Modell beim ersten Auftrag laden und nach Leerlauf wieder aus dem Grafikspeicher nehmen
- Mehrere Stimmen über kurze Referenzclips
- HTTP-API für andere Programme: ein Satz rein, ein WAV raus, im Dialekt von SGLang-Omni

## Voraussetzungen

- Linux x86_64 mit NVIDIA-GPU und mindestens 48 GB VRAM. Die Voreinstellungen sind auf 96 GB ausgelegt, entwickelt wurde auf einer RTX PRO 6000 Blackwell.
- NVIDIA-Treiber für CUDA 13
- Conda
- `ffmpeg` mit `libmp3lame`
- Rund 42 GB Speicherplatz für das Modell und 12 GB für die Python-Umgebung

## Installation

```bash
git clone https://github.com/Dimitri-Ingenieur/audilekt.git
cd audilekt

conda create -n audilekt python=3.12 -y
conda activate audilekt
pip install --no-deps -r requirements.txt

hf download fishaudio/drama-3 --local-dir ./drama-3

cp config.example.toml config.toml   # Einstellungen anpassen, v. a. die Whisper-Pfade
python tts_webui.py
```

Die Seite läuft danach unter `http://<server-ip>:8090`.

`--no-deps` ist Pflicht. Die Datei ist vollständig gepinnt, und `descript-audiotools` verlangt ein `protobuf`, das mit SGLang kollidiert. Ohne das Flag bricht pip ab.

### Modell

Drama 3 gehört nicht zu diesem Repository und muss von Hugging Face geladen werden (41,5 GB). Der Ordner gehört ins Projektverzeichnis, dort sucht `tts_webui.py` auch nach `codec.pth`:

```text
audilekt/
├── tts_webui.py        Web-Dienst
├── templates/          Weboberfläche
├── config.example.toml Vorlage für die Einstellungen
├── config.toml         eigene Einstellungen (nicht im Repository)
├── requirements.txt    Python-Pakete
├── tests/              Rauchtests mit Fake-Backend und Fake-Whisper, Unit-Tests
├── drama-3/            Modell von Hugging Face (nicht im Repository)
├── voices/             Referenzclips (nicht im Repository)
└── data/               Aufträge und MP3s (nicht im Repository)
```

Liegt das Modell woanders, trägst du den Pfad in `config.toml` unter `model` ein.

## Bedienung

Mit dem Schalter oben wählst du die Eingabe: **Text** zum Eintippen oder Einfügen, **Dokument** für DOCX- oder TXT-Dateien. Dokumente lassen sich auch auf die Seite ziehen, mehrere auf einmal. Der Auftrag startet erst mit **Audio erstellen**, im Textfeld auch mit Strg+Enter. Bei eingegebenem Text wird die erste Zeile zum Titel der MP3.

Beim ersten Auftrag lädt das Sprachmodell einige Minuten, nach 10 Minuten Leerlauf wird es wieder beendet. Sind weniger als 85 GB VRAM frei, wartet der Auftrag, bis die GPU frei ist.

Fertige MP3s lassen sich direkt abspielen und herunterladen. Sie bleiben 30 Tage gespeichert.

## Text und Abschnitte

Aus Text und Dokumenten werden Abschnitte von höchstens `chunk_bytes` UTF-8-Bytes, getrennt an Satzgrenzen. Ein Satz wird nur zerteilt, wenn er allein nicht hineinpasst. Deutsche Abkürzungen wie "Nr.", "Abb.", "Vgl." oder "z. B." beenden dabei keinen Satz, und Ordnungszahlen wie "Am 1. Januar" oder "im 3. Quartal" bleiben stehen. Aus DOCX kommen Überschriften (auch `Überschrift 1` und der Gliederungsumriss), Tabellen mit `read_tables`; ausgeblendeter Text wird übersprungen.

Vor dem Vorlesen ersetzt `speak_abbreviations` gängige Abkürzungen und Zeichen durch Wörter: "Nr. 5" wird zu "Nummer 5", "z. B." zu "zum Beispiel", "50 %" zu "50 Prozent" und "3,50 €" zu "3,50 Euro". Ersetzt wird nur, was eindeutig ist: "Mio." bleibt stehen, weil "1 Mio." sonst zu "1 Millionen" würde. Abschalten mit `speak_abbreviations = false` oder `TTS_SPEAK_ABBREVIATIONS=0`.

## Stimmen

Fest eingebaute Stimmen gibt es lokal nicht, jede Stimme ist ein kurzer Referenzclip. Beim ersten Start lädt das Skript die Stimme `en0`, den Referenzclip aus dem Drama-3-README. Für eine weitere Stimme legst du zwei Dateien gleichen Namens in `voices/`:

```bash
ffmpeg -i aufnahme.m4a -ac 1 voices/anna.wav
echo "The exact words spoken in the clip." > voices/anna.txt
```

- Der Clip sollte in der Sprache des Textes sein, sonst dürfte sein Akzent mitkommen.
- 10 bis 30 Sekunden, ein Sprecher, keine Musik, höchstens 60 Sekunden.
- Die `.txt` enthält den exakten Wortlaut in UTF-8.
- Ab zwei Stimmen erscheint auf der Seite eine Auswahl, ohne Neustart.
- Fremde Stimmen nur mit Einwilligung der Person, das verlangt die Lizenz des Modells.

## API

Für andere Programme gibt es eine synchrone HTTP-API: Ein kurzer Text, typischerweise ein Satz, wird zu einem WAV mit 44,1 kHz, mono, 16 bit. Sie spricht den Dialekt von SGLang-Omni (`POST /v1/audio/speech`), die Feldnamen sind dieselben. Es gelten dieselben Stimmen, dieselbe Qualitätskontrolle und derselbe Lebenszyklus des Modells wie bei Aufträgen über die Seite.

| Endpunkt | Zweck |
|---|---|
| `POST /v1/audio/speech` | Text zu WAV |
| `GET /v1/audio/voices` | Stimmen aus `voices/`, als `{"voices": [...]}` |
| `GET /health` | `{"status": "healthy", "backend": "off"}`, statt `off` auch `starting` oder `ready` |
| `POST /api/backend/stop` | Modell beenden und VRAM freigeben, nur mit Berechtigung |

Felder von `POST /v1/audio/speech`:

- `input` (Pflicht): der Text, höchstens `api_max_chars` Zeichen. Er wird wie ein Dokument an Leerzeilen und Satzgrenzen in Abschnitte geteilt.
- `voice`, gleichbedeutend `speaker`: eine Stimme aus `voices/`. Ohne Angabe oder mit `"default"` gilt die erste.
- `references`: statt `voice` bis zu drei Inline-Stimmproben `{"data": "<base64>", "media_type": "audio/wav", "text": "<Wortlaut>"}` mit je höchstens 10 MB. `data` darf mit `data:audio/…;base64,` beginnen. Pfade und URLs sind nicht erlaubt. Nur mit Berechtigung, siehe [Sicherheit](#sicherheit).
- `temperature`, `top_p`, `top_k`: ersetzen für diese Anfrage die Werte aus `config.toml`.
- `max_new_tokens`: senkt die Längengrenze je Abschnitt, erhöht sie aber nie.
- `seed`: geht ans Modell, Neuversuche bekommen `seed + 1`, `seed + 2`. Drama 3 unter SGLang-Omni 0.2.0 lehnt `seed` ab, die Anfrage endet dann mit 400 und der Meldung des Modells.
- `response_format` gibt es nur als `"wav"`. `stream: true`, `speed` ungleich 1 und `sample_rate` ungleich 44100 lehnt die API ab, andere Felder wie `model` ignoriert sie.

Jeder Abschnitt wird wie bei Aufträgen auf Stille und falsche Länge geprüft und bis zu `max_draws`-mal erzeugt. Die Abschnitte werden mit ihren Pausen aneinandergefügt, nach dem letzten ohne Pause und ohne Lautheitsnormalisierung. Dazu kommen drei Header:

- `X-Audilekt-Chunks`: Anzahl der Abschnitte
- `X-Audilekt-Draws`: Summe der Versuche
- `X-Audilekt-Warning`: nur wenn ein Abschnitt keinen sauberen Take hatte, etwa `zu lang` oder `still, zu kurz`

Fehler kommen als `{"error": "…"}`: 400 bei einer ungültigen Anfrage oder wenn das Modell sie ablehnt, 403 ohne Berechtigung, 409 ohne Stimme in `voices/`, 413 bei mehr als `max_upload_mb`, 503 wenn das Modell nicht startet, nicht antwortet oder nach `api_gpu_wait_sec` noch nicht starten darf (VRAM belegt oder eine Transkription läuft).

Ein Satz mit einer Stimme aus `voices/`, die Header landen auf dem Bildschirm:

```bash
curl -sS http://localhost:8090/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "Guten Morgen, das ist ein Test.", "voice": "en0"}' -o satz.wav -D -
```

Mit einer Inline-Stimmprobe aus `probe.wav` und `probe.txt`:

```bash
jq -n --rawfile data <(base64 -w0 probe.wav) --arg text "$(cat probe.txt)" \
  '{input: "Guten Morgen, das ist ein Test.", references: [{data: $data, media_type: "audio/wav", text: $text}]}' |
  curl -sS http://localhost:8090/v1/audio/speech -H 'Content-Type: application/json' --data-binary @- -o satz.wav
```

Das Modell beenden, etwa bevor ein anderes Programm die GPU braucht:

```bash
curl -sS -X POST http://localhost:8090/api/backend/stop
```

Die Antwort ist `{"stopped": true, "free_gib": 94.2}`. Läuft gerade ein Auftrag oder eine API-Anfrage, kommt 409 mit der Anzahl in `busy`. Von einem anderen Rechner aus braucht es den Token: `-H "Authorization: Bearer $TOKEN"`.

Hinweise für Clients:

- Die erste Anfrage nach Leerlauf lädt das Modell und blockiert so lange, das dauert einige Minuten. Den Client-Timeout mindestens auf `start_timeout_sec` setzen (1200 s).
- Parallele Anfragen deutlich unter `http_threads` (32) halten, jede laufende Anfrage belegt einen Thread des Webservers.
- Während einer Transkription startet das Modell nicht, Whisper hat seinen Platz im VRAM schon bemessen. Ist es bereits geladen, laufen API-Anfragen weiter.
- Derselbe Request funktioniert auch direkt gegen `sgl-omni serve`, dort aber ohne Qualitätskontrolle, Stimmenordner und Lebenszyklus. Stimmen gibt es dort also nur als `references`, und `sample_rate` kennt SGLang-Omni 0.2.0 nicht.

`tests/api_smoke.sh` prüft die API ohne GPU gegen ein Fake-Backend, auf den Ports 8091, 8092 und 8011. `tests/stt_smoke.sh` prüft die Transkription und ihr Zusammenspiel mit der API gegen ein Fake-Whisper, auf den Ports 8093, 8094, 8013 und 8014.

## Konfiguration

Alle Einstellungen stehen kommentiert in `config.example.toml`. Kopiere sie nach `config.toml` und passe sie dort an (`cp config.example.toml config.toml`), diese Datei bleibt lokal. Ohne `config.toml` gelten die eingebauten Defaults. Jeder Wert lässt sich per Umgebungsvariable überschreiben, der Name ist der Schlüssel in Großbuchstaben mit Präfix `TTS_`:

```bash
TTS_CONCURRENCY=64 TTS_PORT=9000 python tts_webui.py
```

Mit `concurrency` steuerst du die GPU-Last, die Seite zeigt dazu Auslastung und Tempo gegenüber Echtzeit. Bei weniger als 96 GB VRAM müssen `engine_mem` und `min_free_gib` angepasst werden.

## Als Dienst starten

`~/.config/systemd/user/audilekt.service`, Pfade anpassen:

```ini
[Service]
WorkingDirectory=/pfad/zu/audilekt
ExecStart=/pfad/zu/miniconda3/envs/audilekt/bin/python tts_webui.py
Restart=on-failure

[Install]
WantedBy=default.target
```

```bash
systemctl --user daemon-reload
systemctl --user enable --now audilekt
loginctl enable-linger "$USER"
```

## Tests

Die API prüft `tests/api_smoke.sh` ohne GPU gegen ein Fake-Backend. Die Unit-Tests für Textaufbereitung, DOCX-Lesen und die Auftragsdatei brauchen nur Flask:

```bash
python -m unittest discover -s tests -v
```

## Fehlersuche

- **Modell startet nicht:** `tail -50 data/backend.log`, die Seite zeigt nur das Ende.
- **`pip check` meldet Konflikte** bei `protobuf`, `grpcio-*` und `decord`: Das ist erwartet und betrifft Drama 3 nicht.
- **`untested GPU sm_120` im Log:** Auf Blackwell normal, SGLang-Omni nutzt dort Rückfallpfade.

## Sicherheit

Es gibt keinen Login, und der Dienst lauscht auf allen Netzwerkschnittstellen. Betreibe ihn nur in einem vertrauenswürdigen Netz.

Das gilt auch für die API: Anfragen mit `voice` sind wie die Seite für jeden im Netz offen. Inline-Stimmproben (`references`) und `POST /api/backend/stop` brauchen eine Berechtigung, sonst wäre Audilekt im ganzen Netz ein offener Dienst zum Stimmenklonen. Berechtigt ist eine Anfrage von localhost, solange `trust_localhost = true` gilt, oder eine mit `Authorization: Bearer <api_token>`, wenn `api_token` gesetzt ist. Der Token geht unverschlüsselt über HTTP.

Hinter einem Reverse-Proxy auf demselben Rechner kommt jede Anfrage von localhost und wäre damit berechtigt. Setze dort `trust_localhost = false` und gib berechtigten Clients einen `api_token`.

## Lizenzen

Der Code dieses Projekts steht unter der [MIT-Lizenz](LICENSE). Sie gilt nicht für das Modell und nicht für die installierten Python-Pakete.

Drama 3 steht unter der [Fish Audio Community License v1.0](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE). Maßgeblich ist der Lizenztext, kurz zusammengefasst:

- Forschung und nicht-kommerzielle Nutzung sind frei, kommerzielle Nutzung nur unter 500.000 US-Dollar Jahresumsatz.
- Die Lizenz deckt keinen „Hosted Service" ab. Audilekt Dritten als Sprachdienst zugänglich zu machen, braucht daher in der Regel eine eigene Vereinbarung mit Fish Audio.
- Die Stimme einer identifizierbaren Person darf nur mit deren Einwilligung nachgeahmt werden.
- Erzeugte Audiodaten dürfen nicht zum Training von Sprachgenerierungsmodellen verwendet werden.
