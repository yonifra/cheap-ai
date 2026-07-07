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


if __name__ == "__main__":
    unittest.main()
