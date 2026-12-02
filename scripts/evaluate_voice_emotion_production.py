"""Evaluate the saved voice checkpoint with current production preprocessing.

This evaluation runs the production VoiceEmotionRecognizer over the selected
manifest split, passing the original normalized voice waveform produced by
prepare_audio_paths. It does not retrain or modify any checkpoint.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_MANIFEST = PROJECT_ROOT / "training_outputs/wavlm_multicorpus/manifest_with_splits.csv"
DEFAULT_AUDIO_ROOTS = {
    "crema_d": PROJECT_ROOT / "data/crema_d/AudioWAV",
    "ravdess": PROJECT_ROOT / "data/ravdess/Audio_Speech_Actors_01-24_16k",
}
VOICE_AMBIGUITY_MARGIN = 0.05


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(round((len(ordered) - 1) * q))))
    return round(ordered[index], 4)


def classification_summary(
    gold: list[str], predictions: list[str], class_order: list[str]
) -> dict:
    """Report selective scores and misses from production uncertainty abstains."""
    observed = sorted(set(gold))
    covered_indices = [
        index for index, prediction in enumerate(predictions)
        if prediction in class_order
    ]
    covered_gold = [gold[index] for index in covered_indices]
    covered_predictions = [predictions[index] for index in covered_indices]
    covered_labels = sorted(set(covered_gold) | set(covered_predictions))
    matrix = confusion_matrix(
        covered_gold, covered_predictions, labels=class_order
    ).tolist() if covered_indices else []

    per_class = {}
    all_f1 = []
    covered_f1 = []
    for label in observed:
        support = sum(value == label for value in gold)
        tp = sum(t == label and p == label for t, p in zip(gold, predictions))
        fp = sum(t != label and p == label for t, p in zip(gold, predictions))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / support if support else 0.0
        score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": score,
        }
        all_f1.append(score)
        covered_support = sum(value == label for value in covered_gold)
        covered_recall = tp / covered_support if covered_support else 0.0
        covered_score = (
            2 * precision * covered_recall / (precision + covered_recall)
            if precision + covered_recall else 0.0
        )
        if label in covered_labels:
            covered_f1.append(covered_score)

    total = len(gold)
    return {
        "labelled_samples": total,
        "covered_samples": len(covered_indices),
        "abstained_samples": total - len(covered_indices),
        "coverage": len(covered_indices) / total if total else None,
        "accuracy_on_covered_samples": (
            accuracy_score(covered_gold, covered_predictions)
            if covered_indices else None
        ),
        "macro_f1_on_covered_samples": statistics.mean(covered_f1) if covered_f1 else None,
        "macro_f1_with_abstentions_as_misses": statistics.mean(all_f1) if all_f1 else None,
        "labels_in_gold": observed,
        "class_order": class_order,
        "per_class_with_abstentions_as_misses": per_class,
        "confusion_matrix_on_covered_samples": {
            "labels": class_order,
            "matrix": matrix,
        },
        "abstentions_by_gold_class": {
            label: sum(
                truth == label and prediction not in class_order
                for truth, prediction in zip(gold, predictions)
            )
            for label in observed
        },
    }


def resolve_manifest_audio(row: dict[str, str], audio_roots: dict[str, Path]) -> Path:
    dataset = row["dataset"].strip().lower()
    root = audio_roots.get(dataset)
    if root is None:
        raise ValueError(f"No audio root configured for dataset {dataset!r}.")
    return root / Path(row["path"]).name


def run_evaluation(
    manifest_path: Path,
    audio_roots: dict[str, Path],
    output_dir: Path,
    split: str = "test",
    datasets: set[str] | None = None,
    limit: int = 0,
    seed: int = 42,
) -> dict:
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = [
        row for row in rows
        if row.get("split", "").strip().lower() == split.lower()
        and (datasets is None or row.get("dataset", "").strip().lower() in datasets)
    ]
    if limit < 0:
        raise ValueError("limit must be zero (all rows) or a positive number.")
    if limit and len(selected) > limit:
        random.Random(seed).shuffle(selected)
        selected = selected[:limit]
    if not selected:
        raise ValueError(f"No rows found for split={split!r} and datasets={datasets}.")

    missing = []
    available = []
    for row in selected:
        audio_path = resolve_manifest_audio(row, audio_roots)
        if audio_path.is_file():
            available.append((row, audio_path))
        else:
            missing.append(str(audio_path))
    if not available:
        raise FileNotFoundError("No manifest audio files are present under the configured roots.")

    from models.voice_emotion import VoiceEmotionRecognizer
    from utils.audio_utils import prepare_audio_paths

    initialization_started = time.perf_counter()
    recognizer = VoiceEmotionRecognizer()
    initialization_seconds = time.perf_counter() - initialization_started
    class_order = list(recognizer.model_metadata.get("class_order") or [])
    if not class_order:
        class_order = sorted(recognizer.model_metadata.get("labels") or [])

    prediction_rows = []
    preprocessing_times = []
    inference_times = []
    total_started = time.perf_counter()
    for index, (row, audio_path) in enumerate(available, start=1):
        sample_started = time.perf_counter()
        run_error = ""
        try:
            prep_started = time.perf_counter()
            voice_audio, _asr_audio, quality = prepare_audio_paths(str(audio_path))
            preprocessing_seconds = time.perf_counter() - prep_started
            inference_started = time.perf_counter()
            result = recognizer.predict(voice_audio)
            inference_seconds = time.perf_counter() - inference_started
            raw_label = str(result.get("emotion") or "unavailable")
            margin = result.get("top_two_margin")
            try:
                is_ambiguous = margin is not None and float(margin) < VOICE_AMBIGUITY_MARGIN
            except (TypeError, ValueError):
                is_ambiguous = False
            production_label = "uncertain" if is_ambiguous else raw_label
            preprocessing_times.append(preprocessing_seconds)
            inference_times.append(inference_seconds)
        except Exception as error:
            preprocessing_seconds = inference_seconds = None
            quality = {}
            result = {}
            raw_label = production_label = "unavailable"
            margin = None
            run_error = f"{type(error).__name__}: {error}"
        prediction_rows.append({
            "audio_path": str(audio_path),
            "dataset": row.get("dataset", ""),
            "speaker_id": row.get("speaker_id", ""),
            "gold_emotion": row.get("label", ""),
            "raw_classifier_emotion": raw_label,
            "production_voice_emotion": production_label,
            "top_two_margin": margin,
            "inference_windows": result.get("inference_windows"),
            "audio_duration_seconds": (quality or {}).get("duration_seconds"),
            "run_ok": not bool(run_error),
            "run_error": run_error,
            "preprocessing_seconds": preprocessing_seconds,
            "inference_seconds": inference_seconds,
            "sample_total_seconds": time.perf_counter() - sample_started,
        })
        if index == 1 or index % 50 == 0 or index == len(available):
            print(f"[VoiceEval] {index}/{len(available)} completed")

    successful = [row for row in prediction_rows if row["run_ok"]]
    gold = [row["gold_emotion"] for row in prediction_rows]
    raw_predictions = [row["raw_classifier_emotion"] for row in prediction_rows]
    production_predictions = [row["production_voice_emotion"] for row in prediction_rows]
    observed = sorted(set(gold))
    summary = {
        "benchmark": "Voice emotion with production inference preprocessing",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest_path.resolve()),
        "split": split,
        "datasets": sorted({row["dataset"] for row, _ in available}),
        "selected_samples": len(selected),
        "audio_present_samples": len(available),
        "missing_audio_samples": len(missing),
        "missing_audio_examples": missing[:20],
        "unique_speakers": len({(row["dataset"], row["speaker_id"]) for row, _ in available}),
        "checkpoint": recognizer.model_source,
        "checkpoint_preprocessing_metadata": recognizer.model_metadata.get("preprocessing"),
        "inference_preprocessing": (
            "prepare_audio_paths voice waveform: mono 16 kHz, peak-normalized original; "
            "no ASR DC-offset correction"
        ),
        "class_order": class_order,
        "raw_classifier": classification_summary(gold, raw_predictions, class_order),
        "production_voice_decisions": classification_summary(
            gold, production_predictions, class_order
        ),
        "uncertainty": {
            "margin_threshold": VOICE_AMBIGUITY_MARGIN,
            "threshold_is_calibrated": False,
            "note": "Production marks top-two margins below this heuristic threshold uncertain.",
        },
        "run_failures": len(prediction_rows) - len(successful),
        "latency": {
            "model_initialization_seconds": round(initialization_seconds, 3),
            "median_preprocessing_seconds": percentile(preprocessing_times, 0.5),
            "p95_preprocessing_seconds": percentile(preprocessing_times, 0.95),
            "median_inference_seconds": percentile(inference_times, 0.5),
            "p95_inference_seconds": percentile(inference_times, 0.95),
            "median_sample_total_seconds": percentile(
                [row["sample_total_seconds"] for row in successful], 0.5
            ),
            "p95_sample_total_seconds": percentile(
                [row["sample_total_seconds"] for row in successful], 0.95
            ),
            "evaluation_elapsed_seconds": round(time.perf_counter() - total_started, 3),
        },
        "limitation": (
            "Scores describe only the available dataset and split. The historical cached-feature "
            "metrics used a different preprocessing path and are not directly comparable."
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=True, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=True, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--audio-root", action="append", default=[],
                        help="Override dataset=path mapping, e.g. crema_d=data/crema_d/AudioWAV")
    parser.add_argument("--split", default="test")
    parser.add_argument("--dataset", action="append", default=[],
                        help="Restrict to one or more dataset IDs; default evaluates all manifest rows.")
    parser.add_argument("--limit", type=int, default=0,
                        help="Maximum rows; zero evaluates all selected rows.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New output directory; existing reports are never overwritten implicitly.")
    args = parser.parse_args()

    roots = dict(DEFAULT_AUDIO_ROOTS)
    for item in args.audio_root:
        if "=" not in item:
            parser.error("--audio-root must use dataset=path format.")
        dataset, path = item.split("=", 1)
        roots[dataset.strip().lower()] = Path(path)
    run_evaluation(
        manifest_path=args.manifest,
        audio_roots=roots,
        output_dir=args.output_dir,
        split=args.split,
        datasets={value.strip().lower() for value in args.dataset} or None,
        limit=args.limit,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
