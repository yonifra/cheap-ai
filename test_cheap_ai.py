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
            self.assertIn('"saved"', stdout.getvalue())

    def test_cli_reports_missing_input_without_traceback(self):
        stderr = io.StringIO()

        with contextlib.redirect_stderr(stderr):
            code = cheap_ai.main(["encode", "missing.txt", "prompt.png"])

        self.assertEqual(code, 1)
        self.assertIn("missing.txt: file not found", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
