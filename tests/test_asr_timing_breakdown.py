import unittest
from unittest.mock import patch

from models.asr import SpeechRecognizer


class AsrTimingBreakdownTests(unittest.TestCase):
    def make_recognizer(self):
        recognizer = SpeechRecognizer.__new__(SpeechRecognizer)
        recognizer.asr_model_initialization_seconds = 1.25
        recognizer._active_asr_timings = None
        recognizer._last_srota_attempt = {"model": "stale"}
        return recognizer

    def test_transcribe_exposes_components_and_rejected_srota_probe(self):
        recognizer = self.make_recognizer()

        def run_impl(_audio, _language_hint, _context):
            recognizer._active_asr_timings["language_detection_seconds"] = 0.12
            recognizer._active_asr_timings["srota_probe_seconds"] = 2.5
            recognizer._active_asr_timings["srota_model_initialization_seconds"] = 0.3
            recognizer._active_asr_timings["srota_inference_seconds"] = 2.0
            recognizer._active_asr_timings["indic_inference_seconds"] = 0.4
            recognizer._last_srota_attempt = {
                "model": "qwen-test",
                "inference_seconds": 2.0,
            }
            return {"transcript": "हिंदी", "asr_model": "indicconformer"}

        with patch.object(recognizer, "_transcribe_impl", side_effect=run_impl):
            result = recognizer.transcribe([0.1, 0.2])

        timings = result["asr_timing_breakdown"]
        self.assertEqual(timings["language_detection_seconds"], 0.12)
        self.assertEqual(timings["srota_model_initialization_seconds"], 0.3)
        self.assertEqual(timings["srota_inference_seconds"], 2.0)
        self.assertEqual(timings["indic_inference_seconds"], 0.4)
        self.assertEqual(timings["whisper_model_initialization_seconds"], 1.25)
        self.assertIn("total_seconds", timings)
        self.assertEqual(result["asr_srota_probe"]["model"], "qwen-test")

    def test_transcribe_does_not_report_a_stale_probe_on_next_request(self):
        recognizer = self.make_recognizer()
        with patch.object(
            recognizer,
            "_transcribe_impl",
            return_value={"transcript": "hello", "asr_model": "whisper"},
        ):
            result = recognizer.transcribe([0.1, 0.2])

        self.assertNotIn("asr_srota_probe", result)


if __name__ == "__main__":
    unittest.main()
