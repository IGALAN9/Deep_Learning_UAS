"""Perhitungan metrik kehadiran dan kontrak respons API tanpa memuat checkpoint."""

import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "ground_truth_evaluation", ROOT / "scripts/evaluate_ground_truth.py"
)
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


def prediction_payload():
    detections = []
    for class_id, name in enumerate(("pothole", "cracks")):
        detections.append({
            "class_id": class_id,
            "class_name": name,
            "source_model": name,
            "source_class_id": 0,
            "confidence": 0.9,
            "bbox": {"x1": 10.0, "y1": 12.0, "x2": 50.0, "y2": 60.0},
            "bbox_normalized": {"x1": 0.1, "y1": 0.15, "x2": 0.5, "y2": 0.75},
        })
    return {
        "filename": "road.jpg", "width": 100, "height": 80,
        "detected": True, "count": 2,
        "confidence_threshold": 0.25, "iou_threshold": 0.7,
        "processing_time_ms": 12.5,
        "counts": {"pothole": 1, "cracks": 1},
        "models_used": ["pothole", "cracks"],
        "max_detections_per_model": 300, "detections": detections,
    }


class GroundTruthEvaluationTests(unittest.TestCase):
    def validate(self, payload):
        row = {"width_px": "100", "height_px": "80", "file_name": "road.jpg"}
        return evaluation.validate_prediction(payload, row, 0.25, 0.7, 300)

    def test_known_confusions_use_two_independent_labels_per_image(self):
        cases = [
            (1, 0, 1, 0, "pothole_only"),
            (0, 1, 1, 0, "crack_only"),
            (1, 1, 0, 1, "pothole_and_crack"),
            (0, 0, 0, 1, "no_damage"),
        ]
        records = [dict(zip(
            ("gt_pothole", "gt_cracks", "pred_pothole", "pred_cracks", "expected_category"), case
        )) for case in cases]
        metrics = evaluation.score_presence(records)
        self.assertEqual(metrics["images"], 4)
        self.assertEqual(metrics["binary_decisions"], 8)
        self.assertEqual(metrics["exact_matches"], 1)
        self.assertEqual(metrics["exact_match_accuracy"], 0.25)
        for name in ("pothole", "cracks"):
            values = metrics["per_class"][name]
            self.assertEqual({key: values[key] for key in ("tn", "fp", "fn", "tp")},
                             {"tn": 1, "fp": 1, "fn": 1, "tp": 1})
            self.assertEqual(values["support"], 2)
            self.assertEqual(values["negative_support"], 2)
            for key in ("precision", "recall", "f1", "accuracy"):
                self.assertEqual(values[key], 0.5)
        for key in ("precision", "recall", "f1", "accuracy"):
            self.assertEqual(metrics["micro"][key], 0.5)
            self.assertEqual(metrics["macro"][key], 0.5)
        self.assertEqual(metrics["no_damage"]["images"], 1)
        self.assertEqual(metrics["no_damage"]["images_with_any_false_positive"], 1)
        self.assertEqual(metrics["no_damage"]["image_false_positive_rate"], 1.0)
        self.assertEqual(metrics["by_category"]["pothole_only"]["exact_matches"], 1)
        self.assertEqual(metrics["by_category"]["pothole_and_crack"]["exact_matches"], 0)

    def test_negative_only_and_perfect_sets_handle_zero_denominators(self):
        negative = {"gt_pothole": 0, "gt_cracks": 0, "pred_pothole": 0,
                    "pred_cracks": 0, "expected_category": "no_damage"}
        metrics = evaluation.score_presence([negative])
        self.assertEqual(metrics["exact_match_accuracy"], 1.0)
        self.assertEqual(metrics["zero_division"], 0)
        self.assertEqual(metrics["no_damage"]["image_false_positive_rate"], 0.0)
        for values in metrics["per_class"].values():
            self.assertEqual(values["accuracy"], 1.0)
            self.assertEqual(values["precision"], 0)
            self.assertEqual(values["recall"], 0)
            self.assertEqual(values["f1"], 0)
        perfect = dict(negative, gt_pothole=1, gt_cracks=1, pred_pothole=1,
                       pred_cracks=1, expected_category="pothole_and_crack")
        metrics = evaluation.score_presence([negative, perfect])
        self.assertEqual(metrics["exact_match_accuracy"], 1.0)
        self.assertEqual(metrics["micro"]["f1"], 1.0)

    def test_combined_crack_id_is_one_while_source_id_is_zero(self):
        self.assertEqual(self.validate(prediction_payload()), (1, 1))
        payload = prediction_payload()
        payload["detections"] = payload["detections"][1:]
        payload["count"] = 1
        payload["counts"] = {"pothole": 0, "cracks": 1}
        self.assertEqual(self.validate(payload), (0, 1))

    def test_empty_successful_response_is_a_negative_prediction(self):
        payload = prediction_payload()
        payload.update(detected=False, count=0, counts={"pothole": 0, "cracks": 0}, detections=[])
        self.assertEqual(self.validate(payload), (0, 0))

    def test_malformed_or_inconsistent_predictions_are_not_scored(self):
        variants = []
        payload = prediction_payload()
        payload["width"] = 101
        variants.append(("wrong_dimensions", payload))
        payload = prediction_payload()
        payload["count"] = 0
        variants.append(("wrong_total", payload))
        payload = prediction_payload()
        payload["counts"]["cracks"] = 0
        variants.append(("wrong_class_count", payload))
        payload = prediction_payload()
        payload["detections"][1]["class_id"] = 0
        variants.append(("local_id_used_as_global", payload))
        payload = prediction_payload()
        payload["detections"][0]["bbox"]["x2"] = 101.0
        variants.append(("box_outside_image", payload))
        payload = prediction_payload()
        payload["detections"][0]["confidence"] = float("nan")
        variants.append(("non_finite_confidence", payload))
        payload = prediction_payload()
        payload["confidence_threshold"] = 0.6
        variants.append(("different_threshold", payload))
        variants.append(("error_payload", {"detail": "Prediksi gabungan gagal"}))
        for name, payload in variants:
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.validate(payload)


if __name__ == "__main__":
    unittest.main()
