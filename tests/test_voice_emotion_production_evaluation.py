import unittest

from scripts.evaluate_voice_emotion_production import (
    classification_summary,
    percentile,
)


class VoiceEmotionProductionEvaluationTests(unittest.TestCase):
    def test_production_uncertain_decisions_are_reported_as_abstentions(self):
        result = classification_summary(
            ["joy", "sadness", "anger"],
            ["joy", "uncertain", "fear"],
            ["anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral"],
        )
        self.assertEqual(result["labelled_samples"], 3)
        self.assertEqual(result["covered_samples"], 2)
        self.assertAlmostEqual(result["coverage"], 2 / 3)
        self.assertEqual(result["abstentions_by_gold_class"]["sadness"], 1)
        self.assertEqual(result["per_class_with_abstentions_as_misses"]["anger"]["recall"], 0.0)

    def test_percentiles_are_deterministic_for_small_samples(self):
        self.assertEqual(percentile([3.0, 1.0, 2.0], 0.5), 2.0)
        self.assertEqual(percentile([3.0, 1.0, 2.0], 0.95), 3.0)
        self.assertIsNone(percentile([], 0.95))


if __name__ == "__main__":
    unittest.main()
