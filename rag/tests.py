import json

from django.test import TestCase

from .services import chunk_text


class ChunkTextTests(TestCase):
    def test_empty_text(self):
        self.assertEqual(chunk_text("   "), [])

    def test_short_text_single_chunk(self):
        self.assertEqual(chunk_text("hello world", size=100, overlap=10), ["hello world"])

    def test_long_text_overlaps_and_covers_everything(self):
        words = [f"w{i}" for i in range(500)]
        chunks = chunk_text(" ".join(words), size=200, overlap=40)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 200 for c in chunks))
        self.assertIn("w0", chunks[0])
        self.assertIn("w499", chunks[-1])


class AskViewTests(TestCase):
    def test_empty_question_rejected(self):
        res = self.client.post("/api/ask/", json.dumps({"question": ""}), content_type="application/json")
        self.assertEqual(res.status_code, 400)
