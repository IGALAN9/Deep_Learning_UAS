"""Evaluasi kehadiran pothole/cracks lewat API gabungan, tanpa mengubah ground truth."""

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import mimetypes
from pathlib import Path
import statistics
import sys
from time import perf_counter

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/ground truth- deep learning"
METADATA = ROOT / "data/ground_truth_evaluation/metadata.csv"
CATEGORY_LABELS = {"pothole_only": (1, 0), "crack_only": (0, 1),
                   "pothole_and_crack": (1, 1), "no_damage": (0, 0)}
PRED_FIELDS = ["image_id", "file_name", "expected_category", "label_status",
               "gt_pothole", "gt_cracks", "pred_pothole", "pred_cracks",
               "exact_match", "predicted_pothole_count", "predicted_cracks_count",
               "server_processing_time_ms", "client_elapsed_ms"]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def binary_metrics(tp, fp, fn, tn):
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, support=tp + fn,
                negative_support=tn + fp, precision=ratio(tp, tp + fp),
                recall=ratio(tp, tp + fn), f1=ratio(2 * tp, 2 * tp + fp + fn),
                accuracy=ratio(tp + tn, tp + fp + fn + tn))


def score_presence(records):
    """Satu gambar menyumbang dua label biner; tidak menghitung lokasi bbox atau mAP."""
    per_class = {}
    for name in ("pothole", "cracks"):
        tp = fp = fn = tn = 0
        for record in records:
            truth, predicted = record[f"gt_{name}"], record[f"pred_{name}"]
            if truth not in (0, 1) or predicted not in (0, 1):
                raise ValueError("Label evaluasi harus biner 0/1")
            tp += int(truth == 1 and predicted == 1)
            fp += int(truth == 0 and predicted == 1)
            fn += int(truth == 1 and predicted == 0)
            tn += int(truth == 0 and predicted == 0)
        per_class[name] = binary_metrics(tp, fp, fn, tn)
    exact = sum(all(row[f"gt_{c}"] == row[f"pred_{c}"] for c in per_class) for row in records)
    micro = binary_metrics(*(sum(value[name] for value in per_class.values()) for name in ("tp", "fp", "fn", "tn")))
    macro = {name: statistics.mean(value[name] for value in per_class.values())
             for name in ("precision", "recall", "f1", "accuracy")}
    categories = {}
    for category in CATEGORY_LABELS:
        group = [row for row in records if row["expected_category"] == category]
        correct = sum(all(row[f"gt_{c}"] == row[f"pred_{c}"] for c in per_class) for row in group)
        categories[category] = dict(images=len(group), exact_matches=correct,
                                    exact_match_accuracy=ratio(correct, len(group)) if group else None)
    negatives = [row for row in records if row["gt_pothole"] == row["gt_cracks"] == 0]
    false_alarms = sum(row["pred_pothole"] or row["pred_cracks"] for row in negatives)
    return dict(images=len(records), binary_decisions=2 * len(records), exact_matches=exact,
                exact_match_accuracy=ratio(exact, len(records)) if records else None,
                per_class=per_class, micro=micro, macro=macro, by_category=categories,
                no_damage=dict(images=len(negatives), images_with_any_false_positive=false_alarms,
                               image_false_positive_rate=ratio(false_alarms, len(negatives)) if negatives else None),
                zero_division=0,
                object_detection_metrics=dict(status="not_computed", reason="Evaluator ini hanya mengukur kehadiran kelas; IoU objek dan mAP memerlukan evaluator bbox serta anotasi terverifikasi."))


def load_cases(metadata, source, allow_provisional):
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"image_id", "image_path", "file_name", "label_status", "expected_category",
                "pothole_present", "cracks_present", "file_sha256", "width_px", "height_px"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("Metadata kosong atau kolom wajib tidak lengkap")
    cases, skipped, ids, paths = [], [], set(), set()
    for row in rows:
        image_id = row["image_id"]
        if not image_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in image_id):
            raise ValueError(f"image_id tidak aman: {image_id!r}")
        path = (source / row["image_path"]).resolve()
        if image_id in ids or path in paths:
            raise ValueError(f"image_id/path duplikat: {image_id}")
        ids.add(image_id)
        paths.add(path)
        if not path.is_relative_to(source):
            raise ValueError(f"Path gambar keluar folder sumber: {image_id}")
        status = row["label_status"]
        if status != "verified" and not (allow_provisional and status == "provisional"):
            skipped.append(dict(image_id=image_id, reason=f"label_status={status}; belum memenuhi mode evaluasi"))
            continue
        if row["pothole_present"] not in {"0", "1"} or row["cracks_present"] not in {"0", "1"}:
            raise ValueError(f"Label kosong/tidak biner: {image_id}")
        truth = (int(row["pothole_present"]), int(row["cracks_present"]))
        if CATEGORY_LABELS.get(row["expected_category"]) != truth:
            raise ValueError(f"Kategori dan label kehadiran tidak sesuai: {image_id}")
        if path.name != row["file_name"] or not path.is_file():
            raise ValueError(f"Nama/path gambar tidak ditemukan atau berubah: {image_id}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["file_sha256"]:
            raise ValueError(f"Isi gambar berubah sejak metadata dibuat: {image_id}")
        with Image.open(path) as opened:
            size = ImageOps.exif_transpose(opened).size
        if size != (int(row["width_px"]), int(row["height_px"])):
            raise ValueError(f"Dimensi gambar berbeda dari metadata: {image_id}")
        row["_path"] = path
        cases.append(row)
    if not cases:
        raise ValueError("Tidak ada label verified yang bisa dievaluasi. Untuk pemeriksaan awal label folder gunakan --allow-provisional; hasilnya berstatus awal, bukan GT final.")
    return cases, skipped, len(rows)


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_prediction(payload, row, confidence, iou, max_det):
    """Validasi respons API agar error/mapping salah tidak berubah menjadi true negative."""
    if not isinstance(payload, dict):
        raise ValueError("Respons API bukan object JSON")
    for field in ("filename", "width", "height", "count", "counts", "detections", "processing_time_ms",
                  "models_used", "confidence_threshold", "iou_threshold", "max_detections_per_model", "detected"):
        if field not in payload:
            raise ValueError(f"Respons kehilangan field {field}")
    if payload["filename"] != row["file_name"]:
        raise ValueError("Nama file respons berbeda dari gambar permintaan")
    if (payload["width"], payload["height"]) != (int(row["width_px"]), int(row["height_px"])):
        raise ValueError("Dimensi respons tidak sesuai metadata/EXIF")
    if set(payload["models_used"]) != {"pothole", "cracks"}:
        raise ValueError("Respons harus memakai kedua detektor")
    if not all(finite_number(payload[field]) for field in ("confidence_threshold", "iou_threshold")):
        raise ValueError("Threshold respons bukan angka valid")
    if not math.isclose(payload["confidence_threshold"], confidence) or not math.isclose(payload["iou_threshold"], iou):
        raise ValueError("Threshold respons berbeda dari permintaan")
    if payload["max_detections_per_model"] != max_det:
        raise ValueError("max_det respons berbeda dari permintaan")
    detections = payload["detections"]
    if not isinstance(detections, list):
        raise ValueError("detections bukan list")
    counts = {"pothole": 0, "cracks": 0}
    for detection in detections:
        class_id = detection.get("class_id")
        if type(class_id) is not int or class_id not in {0, 1}:
            raise ValueError("class_id gabungan tidak dikenal")
        name = "pothole" if class_id == 0 else "cracks"
        if detection.get("class_name") != name or detection.get("source_model") != name or detection.get("source_class_id") != 0:
            raise ValueError("Pemetaan kelas/sumber model respons tidak sesuai")
        score = detection.get("confidence")
        if not finite_number(score) or not confidence - 1e-6 <= score <= 1:
            raise ValueError("Confidence deteksi tidak valid")
        box = detection.get("bbox", {})
        coordinates = [box.get(key) for key in ("x1", "y1", "x2", "y2")]
        if not all(finite_number(value) for value in coordinates):
            raise ValueError("Koordinat bbox tidak valid")
        x1, y1, x2, y2 = coordinates
        if not (0 <= x1 < x2 <= payload["width"] and 0 <= y1 < y2 <= payload["height"]):
            raise ValueError("BBox keluar batas/luas nol")
        counts[name] += 1
    if payload["count"] != len(detections) or payload["counts"] != counts or payload["detected"] != bool(detections):
        raise ValueError("Jumlah deteksi respons tidak konsisten")
    if any(count > max_det for count in counts.values()):
        raise ValueError("Jumlah deteksi melebihi max_det per model")
    if not finite_number(payload["processing_time_ms"]) or payload["processing_time_ms"] < 0:
        raise ValueError("Waktu proses API tidak valid")
    return int(counts["pothole"] > 0), int(counts["cracks"] > 0)


@contextmanager
def api_client(api_url, timeout):
    if api_url:
        import httpx
        with httpx.Client(base_url=api_url.rstrip("/"), timeout=timeout, trust_env=False) as client:
            yield client
    else:
        sys.path.insert(0, str(ROOT))
        from fastapi import HTTPException, Response, UploadFile
        from fastapi.encoders import jsonable_encoder
        import api

        class LocalResponse:
            def __init__(self, value, status_code=200):
                self.value = jsonable_encoder(value)
                self.status_code = status_code

            def json(self):
                return self.value

            def raise_for_status(self):
                if self.status_code >= 400:
                    raise RuntimeError(f"API HTTP {self.status_code}: {self.value}")

        class LocalClient:
            def get(self, endpoint):
                try:
                    if endpoint == "/health/combined":
                        response = Response(status_code=200)
                        value = api.combined_health(response)
                        return LocalResponse(value, response.status_code)
                    if endpoint == "/models":
                        return LocalResponse(api.combined_model_info())
                    return LocalResponse({"detail": "Unknown local route"}, 404)
                except HTTPException as error:
                    return LocalResponse({"detail": error.detail}, error.status_code)

            def post(self, endpoint, params, files):
                if endpoint != "/predict/combined":
                    return LocalResponse({"detail": "Unknown local route"}, 404)
                filename, stream, _ = files["file"]
                try:
                    value = api.predict_combined(
                        UploadFile(filename=filename, file=stream),
                        confidence=params["confidence"], iou=params["iou"], max_det=params["max_det"],
                    )
                    return LocalResponse(value)
                except HTTPException as error:
                    return LocalResponse({"detail": error.detail}, error.status_code)

        try:
            print("Memuat model pothole lokal...", flush=True)
            api._load_model()
            print("Memuat model crack lokal...", flush=True)
            api._load_crack_model()
            yield LocalClient()
        finally:
            api.app_state.clear()


def annotate_prediction(path, payload, output):
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    draw = ImageDraw.Draw(image)
    for detection in payload["detections"]:
        box = detection["bbox"]
        xy = [box[name] for name in ("x1", "y1", "x2", "y2")]
        color = "red" if detection["class_id"] == 0 else "blue"
        draw.rectangle(xy, outline=color, width=max(2, image.width // 400))
        draw.text((xy[0], max(0, xy[1] - 12)), f"{detection['class_name']} {detection['confidence']:.2f}", fill=color)
    image.save(output, quality=90)


def report_markdown(summary):
    metrics = summary["metrics"]
    accuracy = metrics["exact_match_accuracy"]
    lines = ["# Evaluasi kehadiran crack dan pothole", "",
             f"Status: **{summary['evaluation_status']}**. Selesai penuh: {summary['complete']}.",
             f"Dinilai: {metrics['images']} dari {summary['selected_images']} gambar terpilih; "
             f"dilewati: {summary['skipped_images']}; error: {summary['failed_images']}.", "",
             f"Confidence={summary['parameters']['confidence']}; IoU inferensi={summary['parameters']['iou']}. "
             "IoU ini pengaturan inferensi, bukan hasil pencocokan bbox ground truth.", "",
             f"Exact match kedua kelas: {metrics['exact_matches']}/{metrics['images']} "
             + (f"({accuracy:.2%})." if accuracy is not None else "(belum tersedia)."), "",
             "| Kelas | TP | FP | FN | TN | Accuracy | Precision | Recall | F1 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, values in metrics["per_class"].items():
        lines.append(f"| {name} | {values['tp']} | {values['fp']} | {values['fn']} | {values['tn']} | "
                     f"{values['accuracy']:.2%} | {values['precision']:.2%} | {values['recall']:.2%} | {values['f1']:.2%} |")
    lines += ["", "| Kategori awal | Jumlah foto | Kedua label benar | Exact match |",
              "| --- | ---: | ---: | ---: |"]
    for category, values in metrics["by_category"].items():
        accuracy = values["exact_match_accuracy"]
        display = f"{accuracy:.2%}" if accuracy is not None else "Belum tersedia"
        lines.append(f"| {category} | {values['images']} | {values['exact_matches']} | {display} |")
    negatives = metrics["no_damage"]
    lines += ["", f"Foto tanpa kedua kelas yang mendapat deteksi keliru: "
              f"{negatives['images_with_any_false_positive']}/{negatives['images']}."]
    if summary.get("timing"):
        lines += ["", "| Pengukuran waktu | Rata-rata (ms/foto) | Minimum (ms) | Maksimum (ms) |",
                  "| --- | ---: | ---: | ---: |"]
        for field, values in summary["timing"].items():
            lines.append(f"| {field} | {values['mean_ms']:.2f} | {values['min_ms']:.2f} | {values['max_ms']:.2f} |")
    lines += ["", "Setiap kelas memiliki confusion matrix biner sendiri. Exact match benar hanya jika kedua label sesuai.",
              "Pembagian metrik dengan penyebut nol menghasilkan 0; kelompok gambar kosong dilaporkan null.", "",
              "Hasil ini mengukur ada/tidaknya kelas pada gambar. **Bukan mAP atau ketepatan lokasi bbox.**",
              "Label provisional berasal dari kategori awal dan perlu review sebelum dianggap ground truth final.",
              "File error tidak dihitung sebagai prediksi negatif; metrik parsial hanya memakai respons yang valid.", "",
              "Gambar pada folder annotated_predictions adalah prediksi model, bukan anotasi ground truth.",
              "Waktu server berasal dari processing_time_ms API. Mode local_api_functions memanggil handler API "
              "secara langsung tanpa server HTTP; client_elapsed_ms di mode ini mencakup pemanggilan fungsi "
              "dan serialisasi lokal, bukan overhead koneksi HTTP. Mode http mengirim request ke API yang berjalan.", ""]
    return "\n".join(lines)


def run_evaluation(args):
    source, metadata = args.source.resolve(), args.metadata.resolve()
    cases, skipped, total = load_cases(metadata, source, args.allow_provisional)
    output = args.output.resolve() if args.output else ROOT / "data/ground_truth_results" / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    if output == source or output.is_relative_to(source) or output == metadata.parent or output.is_relative_to(metadata.parent):
        raise ValueError("Output prediksi harus terpisah dari gambar dan metadata ground truth")
    output.mkdir(parents=True, exist_ok=False)
    raw_dir = output / "raw_predictions"
    raw_dir.mkdir()
    if not args.no_images:
        (output / "annotated_predictions").mkdir()
    records, errors, api_info = [], [], {}
    params = dict(confidence=args.confidence, iou=args.iou, max_det=args.max_det)
    try:
        with api_client(args.api_url, args.timeout) as client:
            for endpoint in ("/health/combined", "/models"):
                response = client.get(endpoint)
                response.raise_for_status()
                api_info[endpoint] = response.json()
            if not api_info["/health/combined"].get("combined_ready"):
                raise ValueError("Kedua model API belum siap")
            for index, row in enumerate(cases, 1):
                try:
                    started = perf_counter()
                    with row["_path"].open("rb") as stream:
                        response = client.post("/predict/combined", params=params,
                                               files={"file": (row["file_name"], stream, mimetypes.guess_type(row["file_name"])[0] or "application/octet-stream")})
                    elapsed = (perf_counter() - started) * 1000
                    response.raise_for_status()
                    payload = response.json()
                    write_json(raw_dir / f"{row['image_id']}.json", payload)
                    predicted = validate_prediction(payload, row, args.confidence, args.iou, args.max_det)
                    record = {name: row[name] for name in ("image_id", "file_name", "expected_category", "label_status")}
                    record.update(gt_pothole=int(row["pothole_present"]), gt_cracks=int(row["cracks_present"]),
                                  pred_pothole=predicted[0], pred_cracks=predicted[1],
                                  exact_match=int(predicted == (int(row["pothole_present"]), int(row["cracks_present"]))),
                                  predicted_pothole_count=payload["counts"]["pothole"], predicted_cracks_count=payload["counts"]["cracks"],
                                  server_processing_time_ms=payload["processing_time_ms"], client_elapsed_ms=round(elapsed, 3))
                    if not args.no_images:
                        annotate_prediction(row["_path"], payload, output / "annotated_predictions" / f"{row['image_id']}.jpg")
                    records.append(record)
                    print(f"[{index}/{len(cases)}] {row['image_id']} exact_match={record['exact_match']}", flush=True)
                except Exception as error:
                    errors.append(dict(image_id=row["image_id"], error=f"{type(error).__name__}: {error}"))
                    print(f"[{index}/{len(cases)}] {row['image_id']} ERROR: {error}", flush=True)
    except Exception as error:
        errors.append(dict(image_id="__startup__", error=f"{type(error).__name__}: {error}"))
    metrics = score_presence(records)
    complete = len(records) == len(cases) and not errors
    provisional = sum(row["label_status"] == "provisional" for row in cases)
    summary = dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
                   evaluation_status="preliminary_provisional_labels" if provisional else "verified_image_presence_labels",
                   complete=complete, transport="http" if args.api_url else "local_api_functions",
                   api_url=args.api_url, metadata_path=str(metadata),
                   metadata_sha256=hashlib.sha256(metadata.read_bytes()).hexdigest(),
                   total_metadata_images=total, selected_images=len(cases), skipped_images=len(skipped),
                   successful_images=len(records), failed_images=len(cases) - len(records),
                   selected_label_status_counts=dict(Counter(row["label_status"] for row in cases)),
                   parameters=params, api_identity=api_info, metrics=metrics,
                   timing={field: dict(mean_ms=statistics.mean(values), min_ms=min(values), max_ms=max(values))
                           for field in ("server_processing_time_ms", "client_elapsed_ms")
                           if (values := [record[field] for record in records])},
                   errors=errors)
    write_csv(output / "predictions.csv", records, PRED_FIELDS)
    write_csv(output / "skipped.csv", skipped, ["image_id", "reason"])
    write_csv(output / "errors.csv", errors, ["image_id", "error"])
    write_json(output / "metrics.json", summary)
    (output / "report.md").write_text(report_markdown(summary), encoding="utf-8")
    print(f"Hasil: {output}", flush=True)
    print(f"Exact match: {metrics['exact_matches']}/{metrics['images']}; complete={complete}", flush=True)
    return 0 if complete else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--metadata", type=Path, default=METADATA)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--api-url", help="Gunakan API HTTP yang sudah berjalan; jika kosong, muat model lokal dan panggil handler API langsung tanpa server/port/socket")
    parser.add_argument("--allow-provisional", action="store_true", help="Sertakan label sementara untuk pemeriksaan awal, bukan evaluasi GT final")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--no-images", action="store_true", help="Jangan simpan visualisasi prediksi")
    args = parser.parse_args()
    if not (0.01 <= args.confidence <= 1 and 0.01 <= args.iou <= 1 and 1 <= args.max_det <= 300 and args.timeout > 0):
        parser.error("confidence/iou harus 0.01..1; max-det 1..300; timeout > 0")
    try:
        return run_evaluation(args)
    except (OSError, ValueError, ImportError) as error:
        print(f"Evaluasi tidak dijalankan: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
