import unittest
from pathlib import Path


class FinalAppPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.app = (root / "app.py").read_text(encoding="utf-8")

    def test_transcript_correction_controls_are_not_in_final_ui(self):
        self.assertNotIn("Review and correct transcript", self.app)
        self.assertNotIn("Apply correction and rerun", self.app)
        self.assertNotIn("speechmind_prepared", self.app)
        self.assertIn('st.subheader("Transcript (original speech)")', self.app)

    def test_complete_json_export_remains_available(self):
        self.assertIn("Download complete analysis (JSON)", self.app)
        self.assertIn('file_name="speechmind-analysis.json"', self.app)
        self.assertIn('"conversation_insights": insights', self.app)

    def test_app_uses_single_pass_pipeline_entrypoint_with_explicit_modes(self):
        self.assertIn("result = pipeline.run(", self.app)
        self.assertIn("include_emotion=not fast_case_mode", self.app)
        self.assertIn("include_translation=not fast_case_mode", self.app)
        self.assertNotIn("pipeline.prepare(tmp_path)", self.app)
        self.assertIn("Transcription only (fast)", self.app)
        self.assertIn("Full speech analysis", self.app)

    def test_core_speech_analysis_is_primary_and_support_review_is_opt_in(self):
        self.assertIn('page_title="SpeechMind | Speech Analysis"', self.app)
        self.assertIn('st.subheader("2. Speech analysis")', self.app)
        self.assertIn('st.markdown("#### Emotion signals")', self.app)
        self.assertIn('"Also run optional customer-support conversation review"', self.app)
        self.assertIn('value=False', self.app)
        self.assertIn("if support_review_enabled:", self.app)
        self.assertLess(
            self.app.index("if support_review_enabled:"),
            self.app.index("insights = analyze_conversation("),
        )
        self.assertNotIn('st.subheader("2. Call review")', self.app)

    def test_analysis_errors_show_plain_language_without_stack_trace(self):
        self.assertIn("Speech analysis could not be completed.", self.app)
        self.assertIn('with st.expander("Technical error details"):', self.app)
        self.assertNotIn("st.exception(error)", self.app)


if __name__ == "__main__":
    unittest.main()
