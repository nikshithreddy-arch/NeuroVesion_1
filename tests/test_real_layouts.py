"""Stimulus-image and BDF lookup for real-world THINGS-EEG2 folder layouts (no real data needed)."""

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from src.data.event_parser import StimuliResolver, is_annex_stub

ROOT = Path(__file__).resolve().parents[1]
ANNEX_TEXT = "../../.git/annex/objects/Xy/Zw/MD5E-s1234--abcd.jpg/MD5E-s1234--abcd.jpg"


def stimuli_tsv(root: Path) -> Path:
    rows = [
        ("stim-train00001", "stimuli/training_images/stim-train00001.jpg", 'concept "00001_aardvark"; original filename "aardvark_01b.jpg".'),
        ("stim-train00002", "stimuli/training_images/stim-train00002.jpg", 'concept "00002_abacus"; original filename "abacus_01b.jpg".'),
        ("stim-test001", "stimuli/test_images/stim-test001.jpg", 'concept "00001_aircraft_carrier"; original filename "aircraft_carrier_06s.jpg".'),
    ]
    root.mkdir(parents=True, exist_ok=True)
    p = root / "stimuli.tsv"
    pd.DataFrame(rows, columns=["stimulus_id", "filename", "description"]).to_csv(p, sep="\t", index=False)
    return p


def img(path: Path, color=(200, 10, 10)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color).save(path)
    return path


def test_training_images_full_layout_via_config(tmp_path):
    s = tmp_path / "stimuli"
    tsv = stimuli_tsv(s)
    img(s / "training_images_full" / "00001_aardvark" / "aardvark_01b.jpg")
    img(s / "training_images_full" / "00002_abacus" / "abacus_01b.jpg")
    img(s / "test_images" / "00001_aircraft_carrier" / "aircraft_carrier_06s.jpg")
    r = StimuliResolver(tsv, s, None, training_images_dir=s / "training_images_full", search_recursively=False)
    for sid in ("stim-train00001", "stim-train00002", "stim-test001"):
        path, ok = r.get_image_path(sid)
        assert ok, sid
    assert r.load_pil_image("stim-train00001").size == (8, 8)


def test_training_images_full_is_found_even_without_config(tmp_path):
    s = tmp_path / "stimuli"
    tsv = stimuli_tsv(s)
    img(s / "training_images_full" / "00001_aardvark" / "aardvark_01b.jpg")
    r = StimuliResolver(tsv, s, None, search_recursively=False)
    assert r.get_image_path("stim-train00001")[1]


def test_unusual_layout_falls_back_to_filename_search_and_prefers_the_right_split(tmp_path):
    s = tmp_path / "stimuli"
    tsv = stimuli_tsv(s)
    img(s / "images" / "flat" / "aardvark_01b.jpg")
    # same file name in a train and a test folder: the test id must get the test copy
    img(s / "weird_train_dump" / "aircraft_carrier_06s.jpg", (0, 0, 0))
    test_copy = img(s / "weird_test_dump" / "aircraft_carrier_06s.jpg", (255, 255, 255))
    r = StimuliResolver(tsv, s, None)
    assert r.get_image_path("stim-train00001")[1]
    assert r.get_image_path("stim-test001") == (test_copy, True)
    assert r.get_image_path("stim-train00002")[1] is False                 # genuinely missing


def test_git_annex_placeholders_are_not_images(tmp_path):
    s = tmp_path / "stimuli"
    tsv = stimuli_tsv(s)
    stub = s / "training_images_full" / "00001_aardvark" / "aardvark_01b.jpg"
    stub.parent.mkdir(parents=True)
    stub.write_text(ANNEX_TEXT)
    assert is_annex_stub(stub)
    assert not is_annex_stub(img(tmp_path / "real.jpg"))
    r = StimuliResolver(tsv, s, None)
    assert r.get_image_path("stim-train00001")[1] is False
    with pytest.raises(FileNotFoundError, match="git-annex placeholder"):
        r.load_pil_image("stim-train00001")


def test_unknown_id_contract_unchanged(tmp_path):
    s = tmp_path / "stimuli"
    r = StimuliResolver(stimuli_tsv(s), s, None)
    assert r.get_image_path("stim-train99999") == (None, False)


def _load_build_epochs():
    pytest.importorskip("mne")
    spec = importlib.util.spec_from_file_location("build_epochs", ROOT / "scripts" / "build_epochs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_find_bdf_prefers_bids_then_sourcedata_and_rejects_placeholders(tmp_path):
    be = _load_build_epochs()
    eeg = tmp_path / "sub-01" / "ses-01" / "eeg"
    src = tmp_path / "sourcedata" / "sub-01" / "ses-01" / "eeg"
    eeg.mkdir(parents=True); src.mkdir(parents=True)
    ev = eeg / "sub-01_ses-01_task-test_events.tsv"; ev.write_text("onset\n")
    name = "sub-01_ses-01_task-test_eeg.bdf"

    path, why = be.find_bdf(ev, tmp_path, "sub-01", "ses-01")
    assert path is None and "missing" in why
    (eeg / name).write_text(ANNEX_TEXT)                                    # placeholder next to events
    (src / name).write_bytes(b"\0" * 5000)                                 # real file in sourcedata
    path, why = be.find_bdf(ev, tmp_path, "sub-01", "ses-01")
    assert path == src / name
    (eeg / name).write_bytes(b"\0" * 5000)                                 # real file in the BIDS folder wins
    assert be.find_bdf(ev, tmp_path, "sub-01", "ses-01")[0] == eeg / name
