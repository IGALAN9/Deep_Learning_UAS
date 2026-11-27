"""Metadata awal tidak menyamakan label folder atau prediksi dengan GT terverifikasi."""

from collections import Counter
import csv
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "ground_truth_metadata", ROOT / "scripts/prepare_ground_truth_metadata.py"
)
metadata = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(metadata)


def make_workbook(path, records):
    """Minimal XLSX input for the reader, without Excel or third-party writers."""
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    relationships = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    workbook = ET.Element(f"{{{main}}}workbook")
    sheets = ET.SubElement(workbook, f"{{{main}}}sheets")
    ET.SubElement(sheets, f"{{{main}}}sheet", {
        "name": "Sources", "sheetId": "1", f"{{{relationships}}}id": "rId1"
    })
    document = ET.Element(f"{{{main}}}worksheet")
    data = ET.SubElement(document, f"{{{main}}}sheetData")
    for index, values in enumerate(
        [("Jenis kerusakan", "nama file", "URL"), *records], 1
    ):
        row = ET.SubElement(data, f"{{{main}}}row", {"r": str(index)})
        for column, value in zip("ABC", values):
            cell = ET.SubElement(row, f"{{{main}}}c", {
                "r": f"{column}{index}", "t": "inlineStr"
            })
            text = ET.SubElement(ET.SubElement(cell, f"{{{main}}}is"), f"{{{main}}}t")
            text.text = value
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("xl/workbook.xml", ET.tostring(workbook))
        archive.writestr("xl/_rels/workbook.xml.rels", (
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
            '</Relationships>'
        ))
        archive.writestr("xl/worksheets/sheet1.xml", ET.tostring(document))


def make_fixture(source):
    source.mkdir()
    for folder in ("pothole only", "crack only", "no both"):
        (source / folder).mkdir()
    # Different encodings of the same pixels should still be detected as duplicates.
    image = Image.new("RGB", (12, 8), (40, 90, 130))
    image.save(source / "pothole only/one.png", compress_level=0)
    image.save(source / "crack only/two.png", compress_level=9)
    Image.new("RGB", (10, 9), (0, 0, 0)).save(source / "no both/conflict.png")
    Image.new("RGB", (8, 8), (255, 255, 255)).save(source / "crack only/orphan.png")
    shared_url = "https://x.com/example/status/123/photo/1"
    make_workbook(source / "Pothole.xlsx", [
        ("pothole", "one", shared_url),
        ("crack", "two", shared_url),
        ("pothole", "conflict", "https://example.com/conflict"),
        ("no both", "missing", "https://example.com/missing"),
    ])


def snapshot(directory):
    return {
        path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in directory.rglob("*") if path.is_file()
    }


class GroundTruthMetadataTests(unittest.TestCase):
    @unittest.skipUnless((metadata.DEFAULT_SOURCE / "Pothole.xlsx").is_file(), "Local external test images unavailable")
    def test_current_sixty_images_have_sources_but_no_fabricated_ground_truth(self):
        references = metadata.read_source_workbook(metadata.DEFAULT_SOURCE / "Pothole.xlsx")
        self.assertEqual(len(references), 60)
        rows, issues = metadata.collect_metadata(metadata.DEFAULT_SOURCE, ["no both 5.jpg"])
        self.assertEqual(len(rows), 60)
        self.assertEqual(len({row["image_id"] for row in rows}), 60)
        self.assertTrue(all(row["source_url"] for row in rows))
        self.assertTrue(all(row["label_status"] in {"provisional", "needs_review"} for row in rows))
        self.assertTrue(all(row["bbox_status"] == "not_annotated" for row in rows))
        self.assertTrue(all(row["pothole_count"] == row["cracks_count"] == "" for row in rows))
        self.assertTrue(all(row["reviewer"] == row["reviewed_at"] == "" for row in rows))
        self.assertEqual(Counter(row["source_category"] for row in rows), {
            "pothole_only": 20, "crack_only": 20,
            "pothole_and_crack": 10, "no_damage": 10,
        })
        pending = next(row for row in rows if row["file_name"] == "no both 5.jpg")
        self.assertEqual(pending["label_status"], "needs_review")
        self.assertEqual((pending["expected_category"], pending["pothole_present"], pending["cracks_present"]), ("", "", ""))
        for row in rows:
            self.assertNotEqual(row["label_status"], "verified")
            self.assertEqual((row["pothole_count"], row["cracks_count"]), ("", ""))
            self.assertEqual(row["bbox_status"], "not_annotated")
            self.assertEqual((row["reviewer"], row["reviewed_at"]), ("", ""))
        self.assertEqual(sum(issue["issue"] == "exact_pixel_duplicate" for issue in issues), 0)

    def test_conflicts_missing_sources_and_duplicate_pixels_remain_visible(self):
        with tempfile.TemporaryDirectory(prefix="ground_truth_metadata_") as tmp:
            source = Path(tmp) / "source"
            make_fixture(source)
            rows, issues = metadata.collect_metadata(source)
            by_name = {row["file_name"]: row for row in rows}
            conflict = by_name["conflict.png"]
            self.assertEqual(conflict["label_status"], "needs_review")
            self.assertEqual((conflict["expected_category"], conflict["pothole_present"], conflict["cracks_present"]), ("", "", ""))
            self.assertEqual(by_name["orphan.png"]["label_basis"], "folder_only")
            counts = Counter(issue["issue"] for issue in issues)
            self.assertEqual(counts, {
                "category_conflict": 1, "source_row_missing": 1,
                "source_image_missing": 1, "exact_pixel_duplicate": 1,
                "repeated_source_url": 2,
            })
            one, two = by_name["one.png"], by_name["two.png"]
            self.assertNotEqual(one["file_sha256"], two["file_sha256"])
            self.assertEqual(one["pixel_sha256"], two["pixel_sha256"])
            self.assertEqual(one["source_post_group"], "x_status_123")
            self.assertEqual(two["source_post_group"], "x_status_123")
            self.assertEqual(sum(bool(row["duplicate_of"]) for row in rows), 1)

    def test_dimensions_follow_exif_orientation_and_checksum_uses_original_bytes(self):
        with tempfile.TemporaryDirectory(prefix="ground_truth_exif_") as tmp:
            path = Path(tmp) / "rotated.jpg"
            image = Image.new("RGB", (12, 8), (30, 50, 70))
            exif = Image.Exif()
            exif[274] = 6
            image.save(path, exif=exif)
            original_bytes = path.read_bytes()
            result = metadata.inspect_image(path)
            self.assertEqual((result["width_px"], result["height_px"]), (8, 12))
            self.assertEqual(result["exif_orientation"], 6)
            self.assertEqual(result["file_sha256"], hashlib.sha256(original_bytes).hexdigest())
            self.assertEqual(result["api_compatible"], 1)
            self.assertEqual(path.read_bytes(), original_bytes)

    def test_export_preserves_sources_and_refuses_to_overwrite_review(self):
        with tempfile.TemporaryDirectory(prefix="ground_truth_export_") as tmp:
            source, output = Path(tmp) / "source", Path(tmp) / "output"
            make_fixture(source)
            before = snapshot(source)
            result = metadata.prepare_metadata(source, output)
            self.assertEqual(snapshot(source), before)
            self.assertEqual(result["images"], 4)
            self.assertEqual(result["bbox_annotations_created"], 0)
            self.assertEqual(result["reviewed_ground_truth_images"], 0)
            with (output / "bbox_annotations.csv").open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(list(csv.DictReader(stream)), [])
            with (output / "metadata.csv").open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 4)
            reviewed_file = output / "metadata.csv"
            reviewed_file.write_text("manual review must survive\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                metadata.prepare_metadata(source, output)
            self.assertEqual(reviewed_file.read_text(encoding="utf-8"), "manual review must survive\n")
            with self.assertRaises(ValueError):
                metadata.prepare_metadata(source, source / "nested-output")
            self.assertEqual(snapshot(source), before)


if __name__ == "__main__":
    unittest.main()
