"""Unit-Tests für die Auftragsdatei, das Fortsetzen und das Aufräumen.

Ohne GPU und ohne Backend: geprüft wird der Zustand in data/jobs/, nicht die Synthese.
"""
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import tts_webui as tts
except ModuleNotFoundError as exc:  # Flask fehlt in dieser Umgebung
    raise unittest.SkipTest(f"Flask fehlt: {exc}") from None


class JobTestCase(unittest.TestCase):
    """Jeder Test bekommt ein eigenes data/-Verzeichnis; JOBS und QUEUE werden zurückgesetzt."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.data = Path(self._tmp.name)
        self._patch = mock.patch.multiple(tts, JOBS_DIR=self.data / "jobs", JOBS={})
        self._patch.start()
        tts.JOBS_DIR.mkdir(parents=True, exist_ok=True)
        self.saved_queue = tts.queue.Queue()
        self.queue_patch = mock.patch.object(tts, "QUEUE", self.saved_queue)
        self.queue_patch.start()

    def tearDown(self):
        self.queue_patch.stop()
        self._patch.stop()
        self._tmp.cleanup()

    def make_job(self, **values):
        self._jobs = getattr(self, "_jobs", 0) + 1
        created = values.pop("created", time.time())
        job = tts.Job(id=values.pop("id", f"job{self._jobs}"), name=values.pop("name", "Text"),
                      source="source.txt", voice="test", created=created, **values)
        job.dir.mkdir(parents=True, exist_ok=True)
        return job


class SaveTests(JobTestCase):
    def test_save_writes_the_fields_as_json(self):
        job = self.make_job()
        job.total, job.done, job.status = 3, 1, "running"
        job.save()
        saved = json.loads((job.dir / "job.json").read_text(encoding="utf-8"))
        self.assertEqual((saved["id"], saved["total"], saved["done"], saved["status"]), ("job1", 3, 1, "running"))
        self.assertEqual(set(saved), set(tts.Job.FIELDS))

    def test_save_leaves_no_temporary_file(self):
        job = self.make_job()
        job.save()
        self.assertEqual([p.name for p in job.dir.iterdir()], ["job.json"])

    def test_save_is_safe_while_several_chunks_write_at_once(self):
        job = self.make_job()
        job.save()
        errors = []

        def writer(number):
            for _ in range(80):
                job.done = number
                try:
                    job.save()
                except Exception as exc:  # genau dieser Fehler ließ früher den ganzen Auftrag ausfallen
                    errors.append(exc)

        threads = [threading.Thread(target=writer, args=(number,)) for number in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertIsInstance(json.loads((job.dir / "job.json").read_text(encoding="utf-8")), dict)
        self.assertEqual([p.name for p in job.dir.iterdir()], ["job.json"])

    def test_save_without_directory_does_nothing(self):
        job = tts.Job(id="weg", name="Text", source="source.txt", voice="test", created=time.time())
        job.save()
        self.assertFalse(job.dir.exists())


class TitleTests(JobTestCase):
    def test_title_keeps_a_dot_inside_the_name(self):
        self.assertEqual(self.make_job(name="Kapitel 1. Anfang.docx").title, "Kapitel 1. Anfang")
        self.assertEqual(self.make_job(name="notiz.txt").title, "notiz")

    def test_download_name_is_sanitised(self):
        job = self.make_job(name='a/b\\c:d*e?f"g<h>i|j.txt')
        self.assertEqual(job.mp3_name, "a b c d e f g h i j.mp3")
        self.assertEqual(self.make_job(name="...txt").mp3_name, "audio.mp3")


class ProgressTests(JobTestCase):
    def test_finished_chunks_are_counted_and_skipped(self):
        job = self.make_job()
        chunks = [{"t": "eins", "g": 650}, {"t": "zwei", "g": 250}, {"t": "drei", "g": 650}]
        (job.dir / "chunks").mkdir()
        tts.write_silence(job.dir / "chunks" / "000000.wav", 100)
        tts.write_silence(job.dir / "chunks" / "000001.wav", 200)
        todo = tts.prepare_progress(job, chunks)
        self.assertEqual(todo, [2])
        self.assertEqual((job.total, job.done), (3, 2))
        self.assertAlmostEqual(job.audio_sec, 0.3, places=3)
        self.assertEqual(job.states, bytearray(b"220"))
        self.assertEqual(len(job.heights), 3)

    def test_warned_chunks_keep_their_flag(self):
        job = self.make_job(warnings=[{"i": 0, "text": "unsicher", "why": "still"}])
        (job.dir / "chunks").mkdir()
        tts.write_silence(job.dir / "chunks" / "000000.wav", 50)
        tts.prepare_progress(job, [{"t": "a", "g": 650}])
        self.assertEqual(job.states, bytearray(b"3"))

    def test_run_counters_start_at_zero(self):
        job = self.make_job()
        job.run_done, job.run_audio = 5, 9.0
        tts.prepare_progress(job, [{"t": "a", "g": 650}])
        self.assertEqual((job.run_done, job.run_audio), (0, 0.0))

    def test_pending_states_without_files(self):
        job = self.make_job()
        self.assertEqual(tts.prepare_progress(job, [{"t": "a", "g": 650}]), [0])
        self.assertEqual(job.states, bytearray(b"0"))


class LoadJobsTests(JobTestCase):
    def test_stored_jobs_are_loaded_and_running_ones_requeued(self):
        running = self.make_job(id="laeuft", status="running")
        running.save()
        done = self.make_job(id="fertig", status="done")
        done.save()
        tts.load_jobs()
        self.assertEqual(set(tts.JOBS), {"laeuft", "fertig"})
        self.assertEqual(tts.JOBS["laeuft"].status, "queued")
        self.assertEqual(tts.QUEUE.get_nowait().id, "laeuft")
        self.assertTrue(tts.QUEUE.empty())

    def test_broken_job_file_is_ignored(self):
        broken = self.make_job(id="kaputt")
        (broken.dir / "job.json").write_text("kein json", encoding="utf-8")
        tts.load_jobs()
        self.assertEqual(tts.JOBS, {})


class ExpireTests(JobTestCase):
    def test_old_finished_jobs_are_removed(self):
        old = self.make_job(id="alt", status="done", finished=time.time() - 40 * 86400)
        young = self.make_job(id="neu", status="done", finished=time.time())
        active = self.make_job(id="laeuft", status="running", created=time.time() - 40 * 86400)
        tts.JOBS.update({job.id: job for job in (old, young, active)})
        tts.expire_jobs()
        self.assertEqual(set(tts.JOBS), {"neu", "laeuft"})
        self.assertFalse(old.dir.exists())
        self.assertTrue(young.dir.exists())


if __name__ == "__main__":
    unittest.main()
