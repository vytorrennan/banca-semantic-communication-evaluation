"""COCO recipe on a tiny local archive: groups, licenses, labels, provenance."""

import io
import json
import zipfile

from PIL import Image

from sembench import data


def test_coco_recipe_records_license_labels_and_groups(tmp_path):
    out = tmp_path / "coco"
    out.mkdir()
    buf = io.BytesIO()
    Image.new("RGB", (8, 6), (10, 20, 30)).save(buf, "JPEG")
    with zipfile.ZipFile(out / "coco-val2017.zip", "w") as z:
        for i in (7, 3):
            z.writestr(f"val2017/{i:012d}.jpg", buf.getvalue())
    instances = {
        "licenses": [{"id": 1, "name": "Attribution License", "url": "http://cc/by"}],
        "categories": [{"id": 5, "name": "dog"}],
        "images": [
            {"id": i, "file_name": f"{i:012d}.jpg", "license": 1, "flickr_url": f"http://f/{i}"}
            for i in (7, 3)
        ],
        "annotations": [{"image_id": 7, "category_id": 5}],
    }
    captions = {"annotations": [{"image_id": 7, "caption": " A dog. "}]}
    with zipfile.ZipFile(out / "coco-annotations2017.zip", "w") as z:
        z.writestr("annotations/instances_val2017.json", json.dumps(instances))
        z.writestr("annotations/captions_val2017.json", json.dumps(captions))
    manifest = data.fetch("coco", out, limit=10)
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert [r["group"] for r in rows] == ["coco-image-3", "coco-image-7"]
    dog = rows[1]
    assert dog["labels"] == ["dog"] and dog["captions"] == ["A dog."]
    assert dog["license"] == "Attribution License" and dog["provenance"] == "real"
    samples = data.read_manifest(manifest)
    assert samples[0].value.shape == (6, 8, 3)
    provenance = json.loads((out / "provenance.json").read_text())
    assert len(provenance["additional_archive_sha256"]) == 1


def test_coco_scale_keeps_aspect_ratio_and_records_the_transformation(tmp_path):
    import hashlib

    import pytest

    out = tmp_path / "coco"
    out.mkdir()
    buf = io.BytesIO()
    Image.new("L", (640, 426), 90).save(buf, "JPEG")  # grayscale, like some COCO photos
    with zipfile.ZipFile(out / "coco-val2017.zip", "w") as z:
        z.writestr("val2017/000000000001.jpg", buf.getvalue())
    instances = {
        "licenses": [{"id": 1, "name": "Attribution License", "url": "http://cc/by"}],
        "categories": [],
        "images": [{"id": 1, "file_name": "000000000001.jpg", "license": 1}],
        "annotations": [],
    }
    with zipfile.ZipFile(out / "coco-annotations2017.zip", "w") as z:
        z.writestr("annotations/instances_val2017.json", json.dumps(instances))
        z.writestr("annotations/captions_val2017.json", json.dumps({"annotations": []}))
    manifest = data.fetch("coco", out, limit=10, scale=0.5)
    (row,) = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert row["path"].endswith(".png")
    assert "320x213" in row["transformation"] and "aspect ratio kept" in row["transformation"]
    assert row["source_sha256"] == hashlib.sha256(buf.getvalue()).hexdigest()
    (sample,) = data.read_manifest(manifest)
    assert sample.value.shape == (213, 320, 3)
    assert json.loads((out / "provenance.json").read_text())["scale"] == 0.5
    with pytest.raises(ValueError, match="coco"):
        data.fetch("sms", tmp_path / "sms", scale=0.5)
