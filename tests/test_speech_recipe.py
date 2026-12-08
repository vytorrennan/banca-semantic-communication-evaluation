"""Speech Commands recipes on tiny local archives, and keeping used groups out of the final."""

import io
import json
import tarfile
import zipfile

import numpy as np
import pytest
import soundfile as sf

from sembench import cli, data


def wav(level):
    buffer = io.BytesIO()
    sf.write(buffer, np.full(160, level, dtype=np.int16), 16000, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def rows_of(manifest):
    return [json.loads(line) for line in manifest.read_text().splitlines()]


def test_cli_recipe_list_matches_data_module():
    assert cli.RECIPES == data.RECIPES


def test_mini_recipe_keeps_clips_that_share_a_file_name(tmp_path):
    out = tmp_path / "speech"
    out.mkdir()
    with zipfile.ZipFile(out / "speech.zip", "w") as z:
        # One speaker and take number under two words: the same bare file name.
        z.writestr("mini_speech_commands/yes/aaaa1111_nohash_0.wav", wav(1))
        z.writestr("mini_speech_commands/no/aaaa1111_nohash_0.wav", wav(2))
    rows = rows_of(data.fetch("speech", out, limit=10))
    assert len({r["path"] for r in rows}) == 2
    # Every recorded hash still matches its file, so nothing was overwritten.
    assert len(data.read_manifest(out / "manifest.jsonl", load=False)) == 2


@pytest.mark.parametrize("prefix", ["", "./"])
def test_full_release_recipe_keeps_only_the_mini_words(tmp_path, prefix):
    out = tmp_path / "v2"
    out.mkdir()
    archive = out / "speech_commands_v0.02.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, content in [
            ("yes/aaaa1111_nohash_0.wav", wav(1)),
            ("no/aaaa1111_nohash_0.wav", wav(2)),
            ("go/bbbb2222_nohash_0.wav", wav(3)),
            ("cat/bbbb2222_nohash_0.wav", wav(4)),
            ("_background_noise_/white_noise.wav", wav(5)),
            ("validation_list.txt", b"yes/aaaa1111_nohash_0.wav\n"),
        ]:
            info = tarfile.TarInfo(prefix + name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    manifest = data.fetch("speech-v2", out, limit=100)
    rows = rows_of(manifest)
    assert sorted(r["label"] for r in rows) == ["go", "no", "yes"]
    assert {r["group"] for r in rows} == {"speaker-aaaa1111", "speaker-bbbb2222"}
    assert len({r["path"] for r in rows}) == 3 and len({r["id"] for r in rows}) == 3
    assert len(data.read_manifest(manifest, load=False)) == 3
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["archive_sha256"] == data.filehash(archive)
    assert data.fetch("speech-v2", out, limit=100).read_text() == manifest.read_text()


def speaker_manifest(path, speakers):
    path.write_text(
        "".join(
            json.dumps(
                {"id": f"s{i}", "modality": "text", "group": f"speaker-{i:03d}", "value": f"v{i}"}
            )
            + "\n"
            for i in range(speakers)
        )
    )
    return path


def groups_in(path):
    return {json.loads(line)["group"] for line in open(path)}


def test_used_groups_never_reach_the_final(tmp_path):
    manifest = speaker_manifest(tmp_path / "m.jsonl", 100)
    used = {f"speaker-{i:03d}" for i in range(60)} | {"speaker-not-in-this-release"}
    listed = tmp_path / "used.txt"
    listed.write_text("\n".join(sorted(used)) + "\n")
    paths = data.split_manifest(
        manifest, tmp_path / "s", fractions=(0.4, 0.15, 0.15, 0.3), used_groups=listed
    )
    final = groups_in(paths["final"])
    assert len(final) == 30 and not final & used
    others = set().union(*(groups_in(paths[k]) for k in ("train", "calibration", "development")))
    assert len(others) == 70 and others >= used - {"speaker-not-in-this-release"}
    record = json.loads((tmp_path / "s" / "split_audit.json").read_text())["excluded_from_final"]
    assert record == {
        "file_sha256": data.filehash(listed),
        "listed": 61,
        "present_in_manifest": 60,
        "fresh_groups": 40,
    }


def test_used_groups_refuse_an_impossible_or_mistyped_list(tmp_path):
    manifest = speaker_manifest(tmp_path / "m.jsonl", 100)
    listed = tmp_path / "used.txt"
    listed.write_text("\n".join(f"speaker-{i:03d}" for i in range(90)))
    with pytest.raises(ValueError, match="never used"):
        data.split_manifest(manifest, tmp_path / "a", used_groups=listed)
    # Bare hashes instead of group names would exclude nothing; refuse instead.
    listed.write_text("\n".join(f"{i:03d}" for i in range(10)))
    with pytest.raises(ValueError, match="exactly"):
        data.split_manifest(manifest, tmp_path / "b", used_groups=listed)


def test_split_without_used_groups_is_unchanged(tmp_path):
    manifest = speaker_manifest(tmp_path / "m.jsonl", 100)
    paths = data.split_manifest(manifest, tmp_path / "s")
    assert {k: len(groups_in(p)) for k, p in paths.items()} == {
        "train": 50,
        "calibration": 15,
        "development": 15,
        "final": 20,
    }
    assert json.loads((tmp_path / "s" / "split_audit.json").read_text())[
        "excluded_from_final"
    ] is None


def clip_manifest(path, speakers, clips, tag=""):
    path.write_text(
        "".join(
            json.dumps(
                {
                    "id": f"s{i}-c{c}",
                    "modality": "text",
                    "group": f"speaker-{i:03d}",
                    "value": f"v{i}-{c}{tag}",
                }
            )
            + "\n"
            for i in range(speakers)
            for c in range(clips)
        )
    )
    return path


def records(path):
    return [json.loads(line) for line in open(path)]


def test_one_per_group_thins_every_split_but_training(tmp_path):
    manifest = clip_manifest(tmp_path / "m.jsonl", 100, 3)
    listed = tmp_path / "used.txt"
    listed.write_text("\n".join(f"speaker-{i:03d}" for i in range(60)))
    paths = data.split_manifest(
        manifest,
        tmp_path / "s",
        fractions=(0.4, 0.15, 0.15, 0.3),
        used_groups=listed,
        one_per_group=True,
    )
    train = records(paths["train"])
    assert len(train) == 3 * len({r["group"] for r in train})
    for split in ("calibration", "development", "final"):
        rows = records(paths[split])
        assert len(rows) == len({r["group"] for r in rows}) > 0
    assert len(records(paths["final"])) == 30
    audit = json.loads((tmp_path / "s" / "split_audit.json").read_text())["one_per_group"]
    assert audit["splits"] == ["calibration", "development", "final"]
    assert audit["dropped"]["final"] == 60
    # The choice depends on record ids only: changing the content keeps the same clips.
    other = clip_manifest(tmp_path / "o.jsonl", 100, 3, tag="-changed")
    again = data.split_manifest(
        other,
        tmp_path / "o",
        fractions=(0.4, 0.15, 0.15, 0.3),
        used_groups=listed,
        one_per_group=True,
    )
    for split in ("calibration", "development", "final"):
        assert [r["id"] for r in records(paths[split])] == [
            r["id"] for r in records(again[split])
        ]


def test_one_per_group_is_off_by_default(tmp_path):
    manifest = clip_manifest(tmp_path / "m.jsonl", 40, 2)
    paths = data.split_manifest(manifest, tmp_path / "s")
    assert sum(len(records(p)) for p in paths.values()) == 80
    assert json.loads((tmp_path / "s" / "split_audit.json").read_text())["one_per_group"] is None
