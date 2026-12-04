"""Unit-Tests für Textaufbereitung, DOCX-Lesen und die Speech-API-Prüfung.

Ohne GPU, ohne Backend, ohne Netz: getestet werden die reinen Funktionen, die aus einem Dokument die
Abschnitte machen. Flask muss installiert sein, weil das Modul beim Import die Weboberfläche aufbaut.

    python -m unittest discover -s tests -v
"""
import io
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import tts_webui as tts
except ModuleNotFoundError as exc:  # Flask fehlt in dieser Umgebung
    raise unittest.SkipTest(f"Flask fehlt: {exc}") from None

W = tts.W
BODY = ('<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:body>{}</w:body></w:document>')


def paragraph(text, style=None, runs=None):
    props = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    if runs is None:
        runs = f'<w:r><w:t xml:space="preserve">{text}</w:t></w:r>'
    return f"<w:p>{props}{runs}</w:p>"


def docx_bytes(body):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml", BODY.format(body))
    return buffer.getvalue()


class TempMixin:
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, name, data):
        path = self.tmp / name
        path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
        return path


class SentenceTests(unittest.TestCase):
    def test_german_abbreviations_do_not_end_a_sentence(self):
        for text in ("Die Nr. 5 ist rot.",
                     "Siehe Abb. 3 für Details.",
                     "Die Mio. Euro fehlen.",
                     "Vgl. Kap. 2 ist die Quelle.",
                     "Es sind ca. 5 km bis dorthin.",
                     "Sie ist z. B. Ärztin.",
                     "Er kam i. d. R. zu spät.",
                     "Das ist u. a. bekannt.",
                     "Der Hrsg. hat es gekürzt.",
                     "Bis usw. und so fort."):
            with self.subTest(text=text):
                self.assertEqual(tts.sentences(text), [text])

    def test_ordinal_numbers_and_dates(self):
        cases = {"Am 1. Januar 2026 beginnt es.": 1,
                 "Im 3. Quartal sinkt die Zahl.": 1,
                 "Die 2. Auflage fehlt.": 1,
                 "Das Ergebnis: 3. Platz.": 1,
                 "Die Zahlen 1. 2. 3. stehen da.": 1}
        for text, count in cases.items():
            with self.subTest(text=text):
                self.assertEqual(len(tts.sentences(text)), count)

    def test_ordinal_still_ends_a_sentence(self):
        self.assertEqual(tts.sentences("Es waren 3. Dann kam Ruhe."), ["Es waren 3.", "Dann kam Ruhe."])
        self.assertEqual(tts.sentences("Vgl. Kap. 2. Dort steht es."), ["Vgl. Kap. 2.", "Dort steht es."])

    def test_plain_prose_splits(self):
        self.assertEqual(len(tts.sentences("Erster Satz. Zweiter Satz! Dritter Satz?")), 3)
        self.assertEqual(len(tts.sentences("Ende. Anfang.")), 2)

    def test_single_letters_and_words_ending_in_a_letter(self):
        for text in ("Das ist er.", "Es ist in.", "Ich war da.", "Wir sind alt."):
            with self.subTest(text=text):
                self.assertEqual(tts.sentences(text + " Danach kam nichts."),
                                 [text, "Danach kam nichts."])

    def test_german_quotes_and_quoted_sentences(self):
        self.assertEqual(tts.sentences('Er sagte: „Das ist gut.“ Danach ging er.'),
                         ["Er sagte: „Das ist gut.“", "Danach ging er."])
        self.assertEqual(tts.sentences('"Das ist gut." sagte er. Dann ging er.'),
                         ['"Das ist gut." sagte er.', "Dann ging er."])

    def test_lowercase_continuation_and_ellipsis(self):
        self.assertEqual(tts.sentences("Das ist gut. und so weiter geht es."),
                         ["Das ist gut. und so weiter geht es."])
        self.assertEqual(tts.sentences("Warte... Was ist das?"), ["Warte...", "Was ist das?"])

    def test_trailing_text_without_punctuation_is_kept(self):
        self.assertEqual(tts.sentences("Erster Satz. Zweiter ohne Punkt"), ["Erster Satz.", "Zweiter ohne Punkt"])


class SplitLongTests(unittest.TestCase):
    def test_short_text_is_returned_unchanged(self):
        self.assertEqual(tts._split_long("kurz", 100), ["kurz"])

    def test_separators_are_preferred(self):
        text = "Erster Teil; zweiter Teil; dritter Teil"
        pieces = tts._split_long(text, 30)
        self.assertEqual(" ".join(pieces), text)
        self.assertTrue(all(tts._size(piece) <= 30 for piece in pieces))

    def test_hard_cut_is_lossless_for_multibyte_characters(self):
        for text in ("€" * 40, "ä" * 97, "🙂" * 33, "Straße" * 40):
            for limit in (10, 21, 40):
                with self.subTest(text=text[:6], limit=limit):
                    pieces = tts._split_long(text, limit)
                    self.assertEqual("".join(pieces), text)
                    self.assertTrue(all(tts._size(piece) <= limit for piece in pieces))

    def test_no_piece_loses_characters(self):
        text = "Supercalifragilisticexpialidocious" * 12
        self.assertEqual("".join(tts._split_long(text, 50)), text)


class CleanTests(unittest.TestCase):
    def test_ligatures_and_invisible_characters(self):
        self.assertEqual(tts.clean("ﬁnal \u00ad\u200b\u00a0Text"), "final Text")

    def test_citations_and_brackets(self):
        self.assertEqual(tts.clean("Text [12] mehr [3, 4]"), "Text mehr")
        self.assertEqual(tts.clean("Text [Hinweis]"), "Text (Hinweis)")

    def test_urls_become_their_host(self):
        self.assertEqual(tts.clean("Siehe https://example.com/pfad?x=1 hier"), "Siehe example.com hier")

    def test_control_characters_and_model_tags(self):
        self.assertEqual(tts.clean("a\x07b <|endoftext|> c"), "a b c")

    def test_abbreviations_are_spoken(self):
        self.assertEqual(tts.clean("Die Nr. 5 ist rot."), "Die Nummer 5 ist rot.")
        self.assertEqual(tts.clean("Siehe Abb. 3."), "Siehe Abbildung 3.")
        self.assertEqual(tts.clean("Sie ist z. B. Ärztin."), "Sie ist zum Beispiel Ärztin.")
        self.assertEqual(tts.clean("Sie ist z.B. Ärztin."), "Sie ist zum Beispiel Ärztin.")
        self.assertEqual(tts.clean("Er kam i. d. R. zu spät."), "Er kam in der Regel zu spät.")

    def test_abbreviation_at_sentence_start_is_capitalised(self):
        self.assertEqual(tts.clean("ca. 5 km sind es."), "Circa 5 km sind es.")
        self.assertEqual(tts.clean("Vgl. Kap. 2."), "Vergleiche Kap. 2.")

    def test_symbols_are_spoken(self):
        self.assertEqual(tts.clean("Die Rate liegt bei 50 %."), "Die Rate liegt bei 50 Prozent.")
        self.assertEqual(tts.clean("Das kostet 3,50 €."), "Das kostet 3,50 Euro.")
        self.assertEqual(tts.clean("Es kostet € 3,50."), "Es kostet Euro 3,50.")

    def test_words_that_only_look_like_abbreviations_are_untouched(self):
        self.assertEqual(tts.clean("Die Formularseite ist fertig."), "Die Formularseite ist fertig.")

    def test_expansion_can_be_switched_off(self):
        with mock.patch.object(tts, "SPEAK_ABBREVIATIONS", 0):
            self.assertEqual(tts.clean("Die Nr. 5 kostet 3,50 €."), "Die Nr. 5 kostet 3,50 €.")


class ChunkTests(unittest.TestCase):
    def test_paragraph_gap_and_final_period(self):
        self.assertEqual(tts.make_chunks([("Ein Satz", "p")]), [{"t": "Ein Satz.", "g": 650}])

    def test_heading_gap(self):
        self.assertEqual(tts.make_chunks([("Titel", "h")]), [{"t": "Titel.", "g": 900}])

    def test_sentences_are_packed_until_the_byte_limit(self):
        self.assertEqual(tts.make_chunks([("Erster Satz. Zweiter Satz.", "p")]),
                         [{"t": "Erster Satz. Zweiter Satz.", "g": 650}])

    def test_gaps_inside_a_paragraph_use_the_sentence_gap(self):
        with mock.patch.object(tts, "CHUNK_BYTES", 40):
            chunks = tts.make_chunks([("Erster Satz hier. Zweiter Satz hier. Dritter Satz hier.", "p")])
        self.assertGreater(len(chunks), 1)
        self.assertEqual([chunk["g"] for chunk in chunks[:-1]], [250] * (len(chunks) - 1))
        self.assertEqual(chunks[-1]["g"], 650)

    def test_long_sentences_are_split_below_the_limit(self):
        text = "wort " * 200
        chunks = tts.make_chunks([(text.strip(), "p")])
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(tts._size(chunk["t"]) <= tts.CHUNK_BYTES for chunk in chunks))

    def test_clean_chunks_drops_empty_paragraphs(self):
        chunks = tts.clean_chunks([("", "p"), ("  ", "p"), ("Text", "p")])
        self.assertEqual([chunk["t"] for chunk in chunks], ["Text."])

    def test_text_chunks_separates_paragraphs_at_blank_lines(self):
        chunks = tts.text_chunks("Erster Absatz.\r\n\r\nZweiter Absatz.")
        self.assertEqual([chunk["t"] for chunk in chunks], ["Erster Absatz.", "Zweiter Absatz."])


class TextNameTests(unittest.TestCase):
    def test_first_readable_line(self):
        self.assertEqual(tts.text_name("\n\n  Erste Zeile\nZweite Zeile"), "Erste Zeile")

    def test_long_line_is_cut_at_a_word_boundary(self):
        name = tts.text_name("Ein sehr langer Titel " * 5)
        self.assertTrue(name.endswith(" …"))
        self.assertLessEqual(len(name), 62)

    def test_text_without_words_has_no_name(self):
        self.assertEqual(tts.text_name(" ... --- "), "")


class DocxTests(TempMixin, unittest.TestCase):
    def read(self, body):
        return tts.docx_paragraphs(self.write("test.docx", docx_bytes(body)))

    def test_german_and_english_heading_styles(self):
        body = (paragraph("Kapitel 1", style="berschrift1")
                + paragraph("Kapitel 2", style="Überschrift 1")
                + paragraph("Kapitel 3", style="Heading2")
                + paragraph("Kapitel 4", style="Titel")
                + paragraph("Fließtext", style="Normal"))
        self.assertEqual(self.read(body), [("Kapitel 1", "h"), ("Kapitel 2", "h"), ("Kapitel 3", "h"),
                                          ("Kapitel 4", "h"), ("Fließtext", "p")])

    def test_outline_level_marks_a_heading(self):
        body = ('<w:p><w:pPr><w:outlineLvl w:val="1"/></w:pPr>'
                '<w:r><w:t>Gliederung</w:t></w:r></w:p>')
        self.assertEqual(self.read(body), [("Gliederung", "h")])

    def test_hidden_runs_are_skipped_unless_switched_off(self):
        body = ('<w:p><w:r><w:t>Sichtbar </w:t></w:r>'
                '<w:r><w:rPr><w:vanish/></w:rPr><w:t>geheim</w:t></w:r>'
                '<w:r><w:rPr><w:vanish w:val="0"/></w:rPr><w:t> wieder</w:t></w:r></w:p>')
        self.assertEqual(self.read(body)[0][0].strip(), "Sichtbar  wieder")

    def test_hyperlink_and_tab_are_read(self):
        body = ('<w:p><w:r><w:t>Vor </w:t></w:r><w:r><w:tab/></w:r>'
                '<w:hyperlink><w:r><w:t>Link</w:t></w:r></w:hyperlink></w:p>')
        self.assertIn("Link", self.read(body)[0][0])

    def test_table_rows_are_read_as_lines(self):
        body = ('<w:tbl><w:tr>'
                '<w:tc><w:p><w:r><w:t>A</w:t></w:r></w:p></w:tc>'
                '<w:tc><w:p><w:r><w:t>B</w:t></w:r></w:p></w:tc>'
                '</w:tr></w:tbl>')
        self.assertEqual(self.read(body), [("A, B", "p")])

    def test_doctype_and_broken_archives_are_rejected(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("word/document.xml", '<!DOCTYPE x><w:document xmlns:w="%s"/>' % W[1:-1])
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            tts.docx_paragraphs(self.write("doctype.docx", buffer.getvalue()))
        with self.assertRaises((ValueError, zipfile.BadZipFile)):
            tts.docx_paragraphs(self.write("kaputt.docx", b"kein zip"))

    def test_parse_document_wraps_broken_docx(self):
        with self.assertRaisesRegex(ValueError, "DOCX"):
            tts.parse_document(self.write("kaputt2.docx", b"kein zip"))


class TxtTests(TempMixin, unittest.TestCase):
    def test_hyphenated_line_break_is_joined(self):
        path = self.write("text.txt", "Ein zusam-\nmenhängender Satz.")
        self.assertEqual(tts.parse_document(path)[0]["t"], "Ein zusammenhängender Satz.")

    def test_blank_lines_make_paragraphs(self):
        path = self.write("text.txt", "Erster Absatz.\n\nZweiter Absatz.")
        self.assertEqual([chunk["t"] for chunk in tts.parse_document(path)], ["Erster Absatz.", "Zweiter Absatz."])

    def test_wrapped_lines_stay_one_paragraph(self):
        lines = ["Ein umbrochener Absatz, der über mehrere Zeilen",
                 "läuft und deshalb zusammenbleibt, weil alle",
                 "Zeilen ähnlich lang sind und kein Absatz",
                 "beginnt, bis eine Leerzeile kommt, die hier",
                 "bewusst fehlt, damit der Test den Umbruch",
                 "erkennt und alles als einen Absatz liest."]
        path = self.write("umbruch.txt", "\n".join(lines))
        self.assertEqual(len(tts.parse_document(path)), 1)

    def test_short_first_line_becomes_a_heading(self):
        text = ("Die Überschrift\n"
                "Ein langer erster Absatz, der deutlich mehr Zeichen hat als die Zeile davor.\n\n"
                "Der zweite Absatz.")
        chunks = tts.parse_document(self.write("kopf.txt", text))
        self.assertEqual(chunks[0], {"t": "Die Überschrift.", "g": 900})

    def test_cp1252_and_utf16_are_decoded(self):
        self.assertEqual(tts._decode("Grüße".encode("cp1252")), "Grüße")
        self.assertEqual(tts._decode("Grüße".encode("utf-16")), "Grüße")
        self.assertEqual(tts._decode(b"\xef\xbb\xbfGr\xc3\xbc\xc3\x9fe"), "Grüße")


class SpeechSpecTests(unittest.TestCase):
    def test_minimal_request(self):
        spec = tts.speech_spec({"input": "Guten Tag."})
        self.assertEqual([chunk["t"] for chunk in spec["chunks"]], ["Guten Tag."])
        self.assertEqual(spec["voice"], "default")

    def test_input_is_required_and_limited(self):
        with self.assertRaisesRegex(tts.ApiError, "input fehlt"):
            tts.speech_spec({})
        with mock.patch.object(tts, "API_MAX_CHARS", 5):
            with self.assertRaisesRegex(tts.ApiError, "länger"):
                tts.speech_spec({"input": "zu lang"})

    def test_types_and_unsupported_values_are_rejected(self):
        bad = ({"input": "Hi.", "speed": True}, {"input": "Hi.", "top_k": 1.5},
               {"input": "Hi.", "stream": True}, {"input": "Hi.", "response_format": "mp3"},
               {"input": "Hi.", "speed": 1.5}, {"input": "Hi.", "sample_rate": 22050},
               {"input": "Hi.", "ref_audio": "x"}, {"input": "Hi.", "max_new_tokens": 0})
        for body in bad:
            with self.subTest(body=body), self.assertRaises(tts.ApiError):
                tts.speech_spec(body)

    def test_voice_and_references_are_exclusive(self):
        reference = {"data": "AAAA", "text": "Hallo."}
        with self.assertRaisesRegex(tts.ApiError, "Entweder voice oder references"):
            tts.speech_spec({"input": "Hi.", "voice": "test", "references": [reference]})

    def test_inline_reference_is_checked(self):
        reference = tts.inline_references([{"data": "data:audio/wav;base64,AAAA", "text": "Hallo."}])
        self.assertEqual(reference, [{"data": "AAAA", "media_type": "audio/wav", "text": "Hallo."}])
        for entry, message in (({"data": "/etc/passwd", "text": "x"}, "base64"),
                               ({"audio_path": "/tmp/a.wav", "text": "x"}, "nicht erlaubt"),
                               ({"data": "@@@@", "text": "x"}, "base64"),
                               ({"data": "AAAA", "text": " "}, "text fehlt")):
            with self.subTest(message=message), self.assertRaisesRegex(tts.ApiError, message):
                tts.inline_references([entry])

    def test_sampling_and_max_tokens_are_carried(self):
        spec = tts.speech_spec({"input": "Hi.", "temperature": 0.5, "max_new_tokens": 60})
        self.assertEqual(spec["sampling"]["temperature"], 0.5)
        self.assertEqual(spec["max_frames"], 60)


class AudioTests(TempMixin, unittest.TestCase):
    def test_judge_take(self):
        self.assertEqual(tts.judge_take(0.1, -20, 2.0), "still")
        self.assertEqual(tts.judge_take(2.0, -60, 2.0), "still")
        self.assertEqual(tts.judge_take(0.3, -20, 2.0), "zu kurz")
        self.assertEqual(tts.judge_take(8.0, -20, 2.0), "zu lang")
        self.assertIsNone(tts.judge_take(2.0, -20, 2.0))

    def test_write_silence_and_join_wavs(self):
        import wave

        folder = self.tmp / "chunks"
        folder.mkdir()
        chunks = [{"t": "a", "g": 250}, {"t": "b", "g": 650}, {"t": "c", "g": 900}]
        for index in range(3):
            tts.write_silence(folder / f"{index:06d}.wav", 100)
        audio = tts.join_wavs(folder, chunks)
        with wave.open(io.BytesIO(audio)) as handle:
            self.assertEqual((handle.getframerate(), handle.getnchannels(), handle.getsampwidth()),
                             (tts.SAMPLE_RATE, 1, 2))
            self.assertEqual(handle.getnframes(), 3 * tts.SAMPLE_RATE * 100 // 1000
                             + tts.SAMPLE_RATE * 250 // 1000 + tts.SAMPLE_RATE * 650 // 1000)

    def test_estimate_seconds_has_a_floor(self):
        self.assertEqual(tts.estimate_seconds(""), 0.8)
        self.assertGreater(tts.estimate_seconds("x" * 145), 9.9)


class SettingTests(TempMixin, unittest.TestCase):
    def test_impossible_settings_stop_the_start(self):
        for name, value in (("TTS_CHUNK_BYTES", "0"), ("TTS_CONCURRENCY", "0"), ("TTS_MAX_DRAWS", "0"),
                            ("TTS_CPS", "0"), ("TTS_HTTP_THREADS", "0")):
            with self.subTest(name=name):
                result = subprocess.run([sys.executable, "-c", "import tts_webui"], cwd=ROOT, text=True,
                                        capture_output=True, env={**os.environ, name: value})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(name, result.stderr)


class CleanDocumentTests(TempMixin, unittest.TestCase):
    def test_document_chunks_keep_german_sentences_whole(self):
        path = self.write("vortrag.txt",
                          "Die Nr. 5 ist rot. Am 1. Januar 2026 beginnt es. Siehe Abb. 3 für Details.")
        with mock.patch.object(tts, "CHUNK_BYTES", 34):
            texts = [chunk["t"] for chunk in tts.parse_document(path)]
        self.assertEqual(texts, ["Die Nummer 5 ist rot.", "Am 1. Januar 2026 beginnt es.",
                                 "Siehe Abbildung 3 für Details."])


if __name__ == "__main__":
    unittest.main()
