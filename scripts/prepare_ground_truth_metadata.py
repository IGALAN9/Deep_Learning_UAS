"""Buat metadata awal set uji eksternal; tidak menjalankan detektor atau membuat GT bbox."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import posixpath
import re
from urllib.parse import urlparse
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data/ground truth- deep learning"
DEFAULT_OUTPUT = ROOT / "data/ground_truth_evaluation"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
RID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
CATEGORIES = {
    "pothole": "pothole_only", "pothole only": "pothole_only",
    "crack": "crack_only", "crack only": "crack_only",
    "pothole and crack": "pothole_and_crack", "no both": "no_damage",
}
PRESENCE = {"pothole_only": (1, 0), "crack_only": (0, 1),
            "pothole_and_crack": (1, 1), "no_damage": (0, 0)}
METADATA_FIELDS = [
    "image_id", "file_name", "image_path", "source_category", "folder_category",
    "expected_category", "pothole_present", "cracks_present", "label_status",
    "label_basis", "pothole_count", "cracks_count", "bbox_status", "reviewer",
    "reviewed_at", "source_url", "source_post_group", "source_reference",
    "width_px", "height_px", "image_format", "file_bytes", "exif_orientation",
    "file_sha256", "pixel_sha256", "duplicate_of", "api_compatible", "notes",
]
BBOX_FIELDS = ["image_id", "object_id", "class_id", "class_name", "x_min", "y_min",
               "x_max", "y_max", "annotation_status", "annotator", "notes"]
ISSUE_FIELDS = ["image_id", "issue", "detail"]


def key(value):
    return " ".join(str(value).strip().casefold().split())


def natural_key(value):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(value).casefold())]


def read_source_workbook(path):
    """Baca nilai + hyperlink XLSX, tanpa Excel dan tanpa mengubah file sumber."""
    with zipfile.ZipFile(path) as archive:
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            strings = ["".join(item.itertext()) for item in ET.fromstring(
                archive.read("xl/sharedStrings.xml")).findall("s:si", NS)]
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        relations = {r.get("Id"): r.get("Target") for r in ET.fromstring(
            archive.read("xl/_rels/workbook.xml.rels"))}
        result = {}
        for sheet in workbook.findall("s:sheets/s:sheet", NS):
            target = relations[sheet.get(RID)]
            sheet_path = target.lstrip("/") if target.startswith("/") else posixpath.normpath("xl/" + target)
            document = ET.fromstring(archive.read(sheet_path))
            rel_path = posixpath.join(posixpath.dirname(sheet_path), "_rels", posixpath.basename(sheet_path) + ".rels")
            links = {}
            if rel_path in archive.namelist():
                link_relations = {r.get("Id"): r.get("Target") for r in ET.fromstring(archive.read(rel_path))}
                links = {h.get("ref"): link_relations.get(h.get(RID), "")
                         for h in document.findall("s:hyperlinks/s:hyperlink", NS)}
            for row in document.findall("s:sheetData/s:row", NS):
                values = {}
                for cell in row.findall("s:c", NS):
                    reference = cell.get("r")
                    raw = cell.findtext("s:v", default="", namespaces=NS)
                    if cell.get("t") == "s":
                        raw = strings[int(raw)] if raw else ""
                    elif cell.get("t") == "inlineStr":
                        raw = "".join(cell.find("s:is", NS).itertext())
                    if not raw and reference in links:
                        raw = links[reference]
                    values[re.sub(r"\d+", "", reference)] = raw.strip()
                if not values.get("B") or key(values.get("B")) == "nama file":
                    continue
                stem = key(Path(values["B"]).stem)
                if stem in result:
                    raise ValueError(f"Nama file sumber tidak unik: {values['B']}")
                result[stem] = {
                    "source_category": CATEGORIES.get(key(values.get("A", "")), ""),
                    "source_url": values.get("C", ""),
                    "source_reference": f"{path.name}#{sheet.get('name')}!B{row.get('r')}",
                }
        return result


def post_group(url):
    parsed = urlparse(url)
    match = re.search(r"/status/(\d+)", parsed.path)
    if parsed.hostname in {"x.com", "www.x.com", "twitter.com", "www.twitter.com"} and match:
        return "x_status_" + match.group(1)
    return url


def inspect_image(path):
    raw = path.read_bytes()
    with Image.open(path) as opened:
        image_format = opened.format
        orientation = opened.getexif().get(274, 1)
        frames = getattr(opened, "n_frames", 1)
        opened.load()
        image = ImageOps.exif_transpose(opened).convert("RGB")
        width, height = image.size
        pixel_hash = hashlib.sha256(f"{width}x{height}:".encode() + image.tobytes()).hexdigest()
    return dict(width_px=width, height_px=height, image_format=image_format,
                file_bytes=len(raw), exif_orientation=orientation,
                file_sha256=hashlib.sha256(raw).hexdigest(), pixel_sha256=pixel_hash,
                api_compatible=int(image_format in {"JPEG", "PNG", "WEBP"}
                                   and len(raw) <= 10 * 1024 * 1024
                                   and width * height <= 16_000_000 and frames == 1))


def collect_metadata(source, pending_review=()):
    references = read_source_workbook(source / "Pothole.xlsx")
    pending = {key(Path(name).stem) for name in pending_review}
    rows, issues, used_sources = [], [], set()
    for index, path in enumerate(sorted((p for p in source.rglob("*") if p.is_file()
                                       and p.suffix.lower() in IMAGE_EXTENSIONS), key=lambda p: natural_key(p.relative_to(source))), 1):
        row = dict.fromkeys(METADATA_FIELDS, "")
        row.update(image_id=f"GT{index:03d}", file_name=path.name,
                   image_path=path.relative_to(source).as_posix(),
                   folder_category=CATEGORIES.get(key(path.parent.name), ""),
                   label_status="provisional", bbox_status="not_annotated")
        stem = key(path.stem)
        reference = references.get(stem, {})
        row.update(reference)
        if reference:
            used_sources.add(stem)
        row["source_post_group"] = post_group(row["source_url"])
        row["label_basis"] = "source_workbook_and_folder"
        conflict = bool(row["source_category"] and row["folder_category"]
                        and row["source_category"] != row["folder_category"])
        if conflict:
            issues.append(dict(image_id=row["image_id"], issue="category_conflict",
                               detail=f"workbook={row['source_category']}; folder={row['folder_category']}"))
        if not reference:
            issues.append(dict(image_id=row["image_id"], issue="source_row_missing", detail=row["image_path"]))
            row["label_basis"] = "folder_only"
        category = row["source_category"] or row["folder_category"]
        if stem in pending:
            issues.append(dict(image_id=row["image_id"], issue="category_confirmation_pending",
                               detail=row["image_path"]))
        if conflict or stem in pending or category not in PRESENCE:
            row.update(label_status="needs_review", notes="Kategori perlu dikonfirmasi; label kehadiran dikosongkan.")
        else:
            row.update(expected_category=category, pothole_present=PRESENCE[category][0],
                       cracks_present=PRESENCE[category][1])
        try:
            row.update(inspect_image(path))
            if not row["api_compatible"]:
                issues.append(dict(image_id=row["image_id"], issue="api_incompatible", detail=row["image_path"]))
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            row.update(label_status="needs_review", api_compatible=0)
            issues.append(dict(image_id=row["image_id"], issue="image_read_error", detail=str(error)))
        rows.append(row)
    first_pixel = {}
    urls = defaultdict(list)
    for row in rows:
        pixel = row["pixel_sha256"]
        if pixel and pixel in first_pixel:
            row["duplicate_of"] = first_pixel[pixel]
            issues.append(dict(image_id=row["image_id"], issue="exact_pixel_duplicate", detail=row["duplicate_of"]))
        elif pixel:
            first_pixel[pixel] = row["image_id"]
        if row["source_url"]:
            urls[row["source_url"]].append(row["image_id"])
    for url, ids in urls.items():
        if len(ids) > 1:
            for image_id in ids:
                issues.append(dict(image_id=image_id, issue="repeated_source_url",
                                   detail=f"{','.join(ids)}; {url}; periksa asal foto, bukan bukti duplikat piksel"))
    for stem in sorted(set(references) - used_sources):
        issues.append(dict(image_id="", issue="source_image_missing", detail=stem))
    return rows, issues


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prepare_metadata(source, output, pending_review=()):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or output.is_relative_to(source):
        raise ValueError("Output harus terpisah dari folder gambar sumber.")
    if output.exists():
        raise FileExistsError("Folder output sudah ada. Gunakan --output baru agar hasil review tidak tertimpa.")
    rows, issues = collect_metadata(source, pending_review)
    if not rows:
        raise ValueError("Tidak ada gambar sumber.")
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_directory": str(source), "source_workbook": "Pothole.xlsx",
        "source_workbook_sha256": hashlib.sha256((source / "Pothole.xlsx").read_bytes()).hexdigest(),
        "images": len(rows), "source_category_counts": dict(Counter(r["source_category"] or "unknown" for r in rows)),
        "folder_category_counts": dict(Counter(r["folder_category"] or "unknown" for r in rows)),
        "expected_category_counts": dict(Counter(r["expected_category"] or "needs_review" for r in rows)),
        "label_status_counts": dict(Counter(r["label_status"] for r in rows)),
        "images_with_source_url": sum(bool(r["source_url"]) for r in rows),
        "source_post_groups": len({r["source_post_group"] for r in rows if r["source_post_group"]}),
        "api_compatible_images": sum(r["api_compatible"] == 1 for r in rows),
        "exact_pixel_duplicate_images": sum(bool(r["duplicate_of"]) for r in rows),
        "issue_counts": dict(Counter(r["issue"] for r in issues)),
        "class_mapping": {"0": "pothole", "1": "cracks"},
        "bbox_coordinate_system": "xyxy pixels, after EXIF transpose, same as combined API",
        "bbox_annotations_created": 0, "reviewed_ground_truth_images": 0,
        "training_overlap_status": "not_checked",
        "source_pages_checked_online": False,
    }
    output.mkdir(parents=True)
    write_csv(output / "metadata.csv", rows, METADATA_FIELDS)
    write_csv(output / "bbox_annotations.csv", [], BBOX_FIELDS)
    write_csv(output / "issues.csv", issues, ISSUE_FIELDS)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "README.md").write_text(GUIDE, encoding="utf-8")
    return summary


GUIDE = """# Metadata pengujian eksternal crack dan pothole

Metadata ini dibuat dari gambar lokal dan Pothole.xlsx. File sumber tidak diubah.
Label awal berasal dari kategori workbook/folder, belum merupakan ground truth terverifikasi.
Prediksi model tidak digunakan untuk menentukan label. Belum ada evaluasi model yang dijalankan.

## File dan cara mengisi

- `metadata.csv`: satu baris per gambar. Bisa dibuka di Excel; encoding UTF-8 BOM.
- `bbox_annotations.csv`: satu baris per objek setelah dianotasi; saat dibuat hanya berisi header.
- `issues.csv`: hal yang perlu diperiksa, termasuk konflik kategori dan URL berulang.
- `summary.json`: jumlah gambar, status, dan informasi reproduksi metadata saat pembuatan.

`image_path` relatif terhadap folder gambar sumber, bukan terhadap folder metadata.
Jangan mengubah `image_id` setelah dipakai untuk bbox. ID tetap untuk paket ini; pembuatan ulang
dari inventaris gambar yang berubah dapat menghasilkan ID berbeda. Gambar asli dipertahankan.

## Verifikasi label kehadiran

Periksa isi setiap gambar secara visual sebelum menjadikannya ground truth:

| expected_category | pothole_present | cracks_present |
| --- | --- | --- |
| pothole_only | 1 | 0 |
| crack_only | 0 | 1 |
| pothole_and_crack | 1 | 1 |
| no_damage | 0 | 0 |

`no_damage` hanya berarti tidak ada objek dari dua kelas target yang terlihat pada gambar.
Nilai kosong berarti belum diputuskan; jangan diubah otomatis menjadi 0.
`source_category` dan `folder_category` menyimpan kategori asal; ubah `expected_category`
dan kedua label kehadiran jika hasil review berbeda. Isi `reviewer`, `reviewed_at` (ISO 8601),
lalu ubah `label_status` dari `provisional`/`needs_review` menjadi `verified`.
Gunakan `excluded` jika gambar tidak layak atau label tidak bisa dipastikan; tulis alasan di `notes`.
Gambar meragukan dapat tetap `needs_review`. Jangan menganggap seluruh foto dalam satu
folder pasti hanya memuat kelas tersebut. Batas objek dan kebijakan retakan bercabang perlu
konsisten: satu pothole terpisah satu bbox; satu jaringan retakan tersambung satu bbox.
Pisahkan jaringan retakan yang berjauhan; jangan memberi bbox pada sambungan/tambalan tanpa retakan.

## Verifikasi bounding box

Pemetaan kelas mengikuti API gabungan: `0=pothole`, `1=cracks`.
Jangan memakai `0=cracks` dari detektor crack tunggal dalam file gabungan.
Isi x_min, y_min, x_max, y_max dalam piksel sesudah koreksi orientasi EXIF,
dengan 0 <= x_min < x_max <= width_px dan 0 <= y_min < y_max <= height_px.
Satu baris per objek, object_id unik dalam satu gambar. Sesudah diperiksa, isi
annotation_status=verified dan annotator. Angka koordinat tidak boleh dikarang dari kategori.

Isi pothole_count dan cracks_count sesuai bbox terverifikasi. Untuk foto negatif
yang sudah diperiksa, keduanya 0, tidak ada baris objek, bbox_status=verified_empty.
Untuk foto positif, bbox_status=verified sesudah seluruh objek target selesai ditandai.
Saat ini semua jumlah objek kosong dan bbox_status=not_annotated, termasuk foto negatif.
Tidak ada file label YOLO kosong yang dibuat otomatis; foto belum dianotasi bukan foto negatif.

## Pengujian setelah review

Label kehadiran yang verified dapat dipakai untuk menguji ada/tidaknya tiap kelas,
confusion matrix per kelas, dan exact match kedua label. Evaluasi lokasi dengan IoU,
precision/recall objek, serta mAP memerlukan bbox terverifikasi. Jangan menyebut akurasi
kehadiran sebagai mAP. Gunakan hanya gambar yang memenuhi kebutuhan evaluasi terkait.
Simpan prediksi di file terpisah agar ground truth tidak tertimpa.

Tetapkan confidence dan pengaturan inferensi sebelum evaluasi final; jika memakai set ini
untuk memilih threshold, hasilnya perlu dibedakan dari pengujian akhir yang independen.
Foto dalam source_post_group yang sama berasal dari satu posting dan mungkin berkaitan.
URL berulang perlu dicek; URL sama tidak membuktikan piksel gambar identik.
Hash hanya memeriksa duplikat piksel persis dalam set ini; belum memeriksa kemiripan,
crop/kompresi ulang atau tumpang tindih dengan dataset train/valid/test lama.
URL disalin dari workbook, halaman sumber belum dicek secara daring. Lisensi, lokasi,
tanggal pengambilan, dan kondisi pencahayaan tidak diasumsikan atau diisi otomatis.

## Pembuatan ulang

Dari root repository:

```powershell
.\\.venv\\Scripts\\python.exe scripts/prepare_ground_truth_metadata.py --output data/ground_truth_evaluation_baru
```

Gunakan folder output baru. Script menolak menimpa output yang sudah ada agar hasil
review manual tidak hilang. `summary.json` adalah snapshot saat pembuatan; sesudah
review manual jumlah status di CSV menjadi acuan terbaru.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pending-review", action="append", default=[], help="Nama/stem gambar yang labelnya harus dikosongkan dulu")
    args = parser.parse_args()
    print(json.dumps(prepare_metadata(args.source, args.output, args.pending_review), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
