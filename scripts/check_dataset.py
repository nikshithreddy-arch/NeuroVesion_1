"""
Read-only check of a local THINGS-EEG2 copy against the config. Never writes to the dataset.

    python scripts/check_dataset.py --config configs/phase1_repro.yaml
    python scripts/check_dataset.py --config configs/phase1_repro.yaml --report dataset_report.txt

Checks, for every subject/session the config would process:
  * which folders hold EEG ( <bids_root>/<sub>/<ses>/eeg  and  <bids_root>/sourcedata/<sub>/<ses>/eeg )
  * per events.tsv: is there a matching real BDF, or a git-annex placeholder / nothing
  * BDF header of one recording: sampling rate, number of EEG channels, the 63 expected names
  * events.tsv columns the parser needs; trial counts per run
  * stimuli.tsv parsing, the image folders present, and how many train / test images resolve
Ends with READY / NOT READY and the exact problems.
"""

from __future__ import annotations

import argparse
import io
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.data.channels import EXPECTED_63_CHANNELS  # noqa: E402
from src.data.event_parser import IMAGE_SUFFIXES, StimuliResolver, is_annex_stub  # noqa: E402
from src.utils.config import load_config  # noqa: E402

NEEDED_EVENT_COLS = {"onset", "sample", "duration", "trial_type", "tot_img_number", "img_category", "category_name"}


def mb(p: Path) -> str:
    return f"{p.stat().st_size / 2**20:,.1f} MB"


def classify(p: Path, min_bytes: int = 1001) -> str:
    """min_bytes: real BDF recordings are far larger than 1 kB; anything smaller is a placeholder."""
    if not p.exists():
        return "missing"
    if is_annex_stub(p) or p.stat().st_size < min_bytes:
        return "annex-placeholder"
    return "real"


def check(cfg, problems: list, warnings: list) -> None:
    d, prep = cfg["dataset"], cfg["preprocessing"]
    root = Path(d["bids_root"])
    print(f"bids_root: {root}  (exists: {root.is_dir()})")
    if not root.is_dir():
        problems.append(f"dataset.bids_root does not exist: {root}")
        return
    print("top level:", sorted(p.name for p in root.iterdir())[:30])
    if (root / ".git").exists() or (root / ".datalad").exists():
        print("  (this is a git-annex / DataLad dataset: files must be fetched with `datalad get` / `git annex get`)")

    subjects = d.get("subjects") or [d["subject"]]
    fixed = d.get("sessions") or ([d["session"]] if d.get("session") else None)
    sample_bdf = None
    for sub in subjects:
        sessions = fixed or sorted(p.name for p in (root / sub).glob("ses-*") if p.is_dir())
        print(f"\n== {sub}: sessions found under {root / sub}: {sessions or 'NONE'}")
        if not sessions:
            problems.append(f"No ses-* folders under {root / sub} (is bids_root one level too high/low?)")
        for ses in sessions:
            for label, eeg_dir in (("bids", root / sub / ses / "eeg"), ("sourcedata", root / "sourcedata" / sub / ses / "eeg")):
                if not eeg_dir.is_dir():
                    print(f"  [{label}] {eeg_dir}: not present")
                    continue
                files = sorted(eeg_dir.iterdir())
                kinds = Counter(f.suffix.lower() for f in files)
                print(f"  [{label}] {eeg_dir}: {len(files)} files {dict(kinds)}")
                for f in files:
                    if f.suffix.lower() == ".bdf":
                        c = classify(f)
                        print(f"      {f.name:55s} {c:18s} {mb(f) if f.exists() else ''}")
                        if c == "real" and sample_bdf is None:
                            sample_bdf = f
            eeg_dir = root / sub / ses / "eeg"
            for split in ("train", "test"):
                events = sorted(eeg_dir.glob(f"{sub}_{ses}_task-{split}*_events.tsv")) if eeg_dir.is_dir() else []
                if not events:
                    problems.append(f"{sub}/{ses}: no task-{split} events.tsv in {eeg_dir}")
                    continue
                for ev in events:
                    name = ev.name.replace("_events.tsv", "_eeg.bdf")
                    status = {lbl: classify(p) for lbl, p in (("bids", ev.with_name(name)), ("sourcedata", root / "sourcedata" / sub / ses / "eeg" / name))}
                    try:
                        df = pd.read_csv(ev, sep="\t")
                        missing_cols = NEEDED_EVENT_COLS - set(df.columns)
                        n_img = int(((df["trial_type"] == "image") & df["tot_img_number"].notna()).sum()) if not missing_cols else -1
                    except Exception as exc:  # noqa: BLE001
                        missing_cols, n_img = {f"unreadable: {exc}"}, -1
                    print(f"    {ev.name:50s} image trials={n_img:5d}  bdf: {status}")
                    if missing_cols:
                        problems.append(f"{ev.name}: missing columns {sorted(missing_cols)}")
                    if "real" not in status.values():
                        problems.append(f"{sub}/{ses} {ev.name}: no real BDF ({status})")

    if sample_bdf is not None:
        print(f"\n== BDF header: {sample_bdf.name}")
        try:
            import mne

            raw = mne.io.read_raw_bdf(sample_bdf, preload=False, verbose="error")
            eeg = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True)]
            low = {c.lower() for c in eeg}
            missing = [c for c in EXPECTED_63_CHANNELS if c.lower() not in low]
            print(f"  sfreq={raw.info['sfreq']}  total channels={len(raw.ch_names)}  EEG={len(eeg)}  "
                  f"duration={raw.n_times / raw.info['sfreq'] / 60:.1f} min")
            print(f"  non-EEG channels: {[c for c in raw.ch_names if c not in eeg]}")
            if abs(raw.info["sfreq"] - float(prep["original_sfreq"])) > 1e-6:
                problems.append(f"BDF sfreq {raw.info['sfreq']} != preprocessing.original_sfreq {prep['original_sfreq']}")
            if missing:
                problems.append(f"Expected EEG channels missing from BDF: {missing}")
            extra = [c for c in eeg if c.lower() not in {x.lower() for x in EXPECTED_63_CHANNELS}]
            if extra:
                problems.append(f"Unexpected EEG-typed channels (canonicalize_channels will reject them): {extra}")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"Could not read {sample_bdf}: {exc}")
    else:
        problems.append("No real BDF file found anywhere (all missing or git-annex placeholders).")

    # ---- stimuli ---------------------------------------------------------------------
    print("\n== Stimuli")
    tsv, sdir = Path(d["stimuli_tsv"]), Path(d["stimuli_dir"])
    print(f"stimuli_tsv: {tsv} (exists: {tsv.exists()})   stimuli_dir: {sdir} (exists: {sdir.is_dir()})")
    if sdir.is_dir():
        for sub_dir in sorted(p for p in sdir.iterdir()):
            if sub_dir.is_dir():
                imgs = [f for f in sub_dir.rglob("*") if f.suffix.lower() in IMAGE_SUFFIXES]
                stubs = sum(1 for f in imgs[:200] if is_annex_stub(f))
                kids = sorted(p.name for p in sub_dir.iterdir())[:3]
                print(f"  {sub_dir.name}/: {len(imgs)} images (placeholders in first 200: {stubs}); first entries: {kids}")
            else:
                print(f"  {sub_dir.name} ({mb(sub_dir)}, {classify(sub_dir, min_bytes=1)})")
    for key in ("training_images_dir", "test_images_dir", "training_zip"):
        if d.get(key):
            p = Path(d[key])
            print(f"  config {key}: {p} -> {'exists' if p.exists() else 'NOT FOUND'}")
    if not tsv.exists():
        problems.append(f"stimuli.tsv not found: {tsv}")
        return
    r = StimuliResolver(tsv, sdir, d.get("training_zip"), training_images_dir=d.get("training_images_dir"),
                        test_images_dir=d.get("test_images_dir"))
    df = r.df_stimuli
    print(f"  stimuli.tsv: {len(df)} rows, columns {list(df.columns)}")
    print(df.head(3).to_string(index=False))
    unparsed = df["orig_filename"].isna().sum()
    if unparsed:
        problems.append(f"{unparsed} stimuli.tsv rows have no parsable concept/original filename in 'description'.")

    zip_names = set()
    z = r._get_zip()
    if z is not None:
        zip_names = set(z.namelist())
    for split in ("train", "test"):
        ids = [i for i in df["stimulus_id"].astype(str) if i.startswith(f"stim-{split}")]
        found, in_zip, examples = 0, 0, []
        where = Counter()
        for sid in ids:
            path, ok = r.get_image_path(sid)
            if ok:
                found += 1
                try:
                    where[str(sdir / path.relative_to(sdir).parts[0])] += 1
                except ValueError:
                    where[str(path.parent)] += 1
            elif f"training_images/{r.stim_id_to_concept.get(sid)}/{r.stim_id_to_orig_filename.get(sid)}" in zip_names:
                in_zip += 1
            elif len(examples) < 3:
                examples.append(f"{sid} -> {r.stim_id_to_concept.get(sid)}/{r.stim_id_to_orig_filename.get(sid)}")
        total = found + in_zip
        print(f"  {split}: {len(ids)} ids | on disk {found} | in zip {in_zip} | MISSING {len(ids) - total}")
        for w, n in where.most_common(3):
            print(f"      {n} found under {w}")
        if examples:
            print(f"      missing examples: {examples}")
        if len(ids) - total:
            problems.append(f"{len(ids) - total} / {len(ids)} {split} images cannot be found")
    try:
        sid = next(i for i in df["stimulus_id"].astype(str) if r.get_image_path(i)[1])
        img = r.load_pil_image(sid)
        print(f"  sample image {sid}: {img.size} {img.mode} - loads OK")
    except StopIteration:
        pass
    except Exception as exc:  # noqa: BLE001
        problems.append(f"Images resolve but do not open: {exc}")
    r.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1_repro.yaml")
    ap.add_argument("--report", help="Also write the full output to this text file.")
    a = ap.parse_args()
    cfg = load_config(a.config)
    problems, warnings = [], []
    buf = io.StringIO()

    class Tee(io.TextIOBase):
        def write(self, s):
            sys.__stdout__.write(s); buf.write(s); return len(s)

    with redirect_stdout(Tee()):
        print(f"config: {a.config}")
        check(cfg, problems, warnings)
        print("\n" + "=" * 70)
        if problems:
            print(f"NOT READY - {len(problems)} problem(s):")
            for p in problems:
                print(f"  - {p}")
        else:
            print("READY: EEG recordings and stimulus images resolve for every configured session.")
    if a.report:
        Path(a.report).write_text(buf.getvalue(), encoding="utf-8")
        print(f"(report written to {a.report})")


if __name__ == "__main__":
    main()
