import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import cheap_ai


class CheapAITest(unittest.TestCase):
    def test_text_round_trips_through_png_payload(self):
        text = "Summarize this code:\n" + "def f(x): return x + 1\n" * 40

        encoded = cheap_ai.encode(text)

        self.assertEqual(cheap_ai.decode(encoded.png), text)
        self.assertIn("zlib", encoded.instructions.lower())

    def test_compare_usage_reads_actual_api_token_fields(self):
        report = cheap_ai.compare_usage(
            {"usage": {"input_tokens": 100, "output_tokens": 20}},
            {"usage": {"prompt_tokens": 70, "completion_tokens": 10}},
        )

        self.assertEqual(
            report,
            {"raw": 120, "encoded": 80, "saved": 40, "saved_percent": 33.33},
        )

    def test_cli_encodes_and_decodes_files(self):
        text = "Explain \u2603:\n" + "print('cheap')\n" * 20

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source = tmp / "prompt.txt"
            png = tmp / "prompt.png"
            decoded = tmp / "decoded.txt"
            source.write_text(text, encoding="utf-8")

            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cheap_ai.main(["encode", str(source), str(png)]), 0)
            self.assertEqual(cheap_ai.main(["decode", str(png), str(decoded)]), 0)

            self.assertEqual(decoded.read_text(encoding="utf-8"), text)

    def test_browser_demo_exposes_the_prompt_packing_ui(self):
        html = Path("demo.html").read_text(encoding="utf-8")

        for text in (
            '<textarea id="prompt"',
            '<button id="pack"',
            '<canvas id="preview"',
            '<pre id="instructions"',
        ):
            self.assertIn(text, html)

    def test_readme_demo_files_support_cli_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            png = tmp / "prompt.png"
            restored = tmp / "restored.txt"

            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cheap_ai.main(["encode", "prompt.txt", str(png)]), 0)
            self.assertEqual(cheap_ai.main(["decode", str(png), str(restored)]), 0)

            self.assertEqual(restored.read_text(encoding="utf-8"), Path("prompt.txt").read_text(encoding="utf-8"))

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                self.assertEqual(cheap_ai.main(["compare", "raw.json", "encoded.json"]), 0)
            self.assertIn("Tokens saved: 45 (30.0%)", stdout.getvalue())

    def test_compare_json_output_is_still_available(self):
        stdout = io.StringIO()

        with contextlib.redirect_stdout(stdout):
            self.assertEqual(cheap_ai.main(["compare", "--json", "raw.json", "encoded.json"]), 0)

        self.assertIn('"saved": 45', stdout.getvalue())

    def test_compare_copilot_reads_real_cli_stats(self):
        raw = """Total usage est:        1 Premium request
Breakdown by AI model:
 gpt-4.1                 120 in, 30 out, 0 cached (Est. 1 Premium request)
"""
        encoded = """Total usage est:        1 Premium request
Breakdown by AI model:
 gpt-4.1                 80 in, 25 out, 0 cached (Est. 1 Premium request)
"""

        self.assertEqual(
            cheap_ai.compare_copilot_usage(raw, encoded),
            {
                "raw": 150,
                "encoded": 105,
                "saved": 45,
                "saved_percent": 30.0,
                "raw_input": 120,
                "raw_output": 30,
                "encoded_input": 80,
                "encoded_output": 25,
            },
        )

    def test_compare_copilot_cli_prints_saved_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            raw = tmp / "raw.txt"
            encoded = tmp / "encoded.txt"
            raw.write_text(" gpt-4.1                 55.3k in, 3 out, 0 cached\n", encoding="utf-8")
            encoded.write_text(" gpt-4.1                 55.1k in, 4 out, 0 cached\n", encoding="utf-8")
            stdout = io.StringIO()

            with contextlib.redirect_stdout(stdout):
                self.assertEqual(cheap_ai.main(["compare-copilot", str(raw), str(encoded)]), 0)

            self.assertIn("Tokens saved: 199", stdout.getvalue())

    def test_cli_reports_missing_input_without_traceback(self):
        stderr = io.StringIO()

        with contextlib.redirect_stderr(stderr):
            code = cheap_ai.main(["encode", "missing.txt", "prompt.png"])

        self.assertEqual(code, 1)
        self.assertIn("missing.txt: file not found", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
