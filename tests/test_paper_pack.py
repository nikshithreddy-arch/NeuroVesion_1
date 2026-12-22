"""Rounding helper, Phase 4/5A paper tables, rosters, audit and the post hoc robustness analysis."""

from __future__ import annotations

import csv
import itertools
import shutil
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import audit_paper_numbers as audit  # noqa: E402
import generate_paper_tables as gen  # noqa: E402
import generate_phase45_docs as docs  # noqa: E402
import paper_rounding as pr  # noqa: E402
import paper_tables_phase45 as t45  # noqa: E402
import phase4_robustness as rob  # noqa: E402


# ------------------------------------------------------------------------------------------------ rounding
@pytest.mark.parametrize("value, dp, want", [
    ("16.825", 2, "16.83"), ("2.675", 2, "2.68"), ("0.4125", 3, "0.413"), ("-11.345", 2, "-11.35"),
    ("-0.001", 2, "0.00"), ("7", 2, "7.00"), ("1.0049999", 2, "1.00")])
def test_rounds_the_stored_decimal_half_up(value, dp, want):
    assert pr.rnd(value, dp) == want


def test_scaling_stays_exact_and_floats_are_refused():
    assert pr.rnd(pr.pct("0.16825"), 2) == "16.83"
    assert pr.rnd("0.5", 1, plus=True) == "+0.5" and pr.rnd("-0.5", 1, plus=True) == "-0.5"
    for bad in (16.825, True, None):
        with pytest.raises(TypeError):
            pr.rnd(bad, 2)
    for bad in ("nan", "inf"):
        with pytest.raises(ValueError):
            pr.dec(bad)


def test_mean_and_sample_sd():
    xs = ["2", "4", "4", "4", "5", "5", "7", "9"]
    assert pr.mean(xs) == Decimal(5) and pr.rnd(pr.sample_sd(xs), 6) == "2.138090"
    assert pr.mean(["0.1", "0.2", "0.3"]) == Decimal("0.2")


# -------------------------------------------------------------------------------------------- generated files
def test_phase3_table_is_unchanged_by_the_new_rounding():
    tex = gen.PAPER.read_text(encoding="utf-8")
    assert gen.render(tex, gen.compute_stats()) == tex


def test_phase45_tables_match_the_csvs():
    want = t45.render()
    assert {p.name for p in t45.OUT.glob("*.tex")} == {p.name for p in want}
    for path, text in want.items():
        assert path.read_text(encoding="utf-8") == text, path.name


def test_every_figure_caption_has_its_pdf():
    for p in t45.OUT.glob("fig_*.tex"):
        assert (ROOT / "paper/figures" / f"{p.stem}.pdf").is_file()


def test_rosters_and_notes_match_the_records():
    if not (docs.ARCHIVE.is_dir() and docs.P4_ZIPS.is_dir() and docs.P5_ZIPS.is_dir()):
        pytest.skip("the local archives (Phase 3 provenance, result zips) are not next to the repo")
    for path, text in docs.render().items():
        assert path.read_text(encoding="utf-8") == text, path.name


def test_a_stated_account_that_contradicts_the_records_is_rejected(monkeypatch):
    if not docs.P4_ZIPS.is_dir():
        pytest.skip("the result zips are not next to the repo")
    assert "sub-10" not in docs.account_traces(4)
    monkeypatch.setitem(docs.ACCOUNTS[4], "sub-03", "somebodyelse")
    with pytest.raises(SystemExit, match="sub-03"):
        docs.account_traces(4)


# ---------------------------------------------------------------------------------------------------- audit
def test_audit_accepts_the_committed_tables():
    n, bad = audit.audit_phase45()
    assert bad == [] and n == 323


@pytest.mark.parametrize("name, old, new", [
    ("table_phase4_primary.tex", r"\best{27.55}{3.93}", r"\best{27.56}{3.93}"),
    ("table_phase4_secondary.tex", r"\best{24.90}", r"\ms{24.90}"),
    ("table_phase4_paired_tests.tex", "0.023", "0.032"),
    ("table_phase4_paired_tests.tex", "& Descriptive & $-3.30$", "& Confirmatory & $-3.30$"),
    ("table_phase4_per_subject_r1.tex", "43.50", "45.30"),
    ("table_phase5_contrasts.tex", "[+20.10, +27.05]", "[+20.10, +27.50]"),
    ("table_phase5_per_subject_r1.tex", "sub-10", "sub-11"),
    ("table_phase5_contrasts.tex", "Single training seed (42).", ""),
    ("fig_phase5_per_subject.tex", "patch-mean target", "target"),
    ("table_phase5_primary.tex", "four visual targets", "four equivalent visual targets"),
])
def test_audit_catches_a_changed_cell_or_caption(tmp_path, monkeypatch, name, old, new):
    shutil.copytree(audit.TABLES45, tmp_path / "tables")
    f = tmp_path / "tables" / name
    text = f.read_text(encoding="utf-8")
    assert old in text
    f.write_text(text.replace(old, new, 1), encoding="utf-8")
    monkeypatch.setattr(audit, "TABLES45", tmp_path / "tables")
    assert any(name in b for b in audit.audit_phase45()[1])


# ------------------------------------------------------------------------------------------------ robustness
@pytest.fixture(scope="module")
def outputs():
    return rob.outputs()


def test_robustness_files_are_current_and_labelled(outputs):
    assert {p.name for p in rob.OUT.iterdir()} == set(outputs)
    for name, text in outputs.items():
        assert (rob.OUT / name).read_text(encoding="utf-8") == text, name
        assert "posthoc_secondary" in name and rob.LABEL in text.splitlines()[0]
    assert all(rob.LABEL in ln for ln in outputs["robustness_posthoc_secondary.md"].splitlines() if ln.startswith("#"))


def _deltas():
    value = {(r["subject"], r["config_id"]): r["sig_avg_r1"] for r in rob.read(rob.P4_MASTER)}
    return {c: [float(Decimal(value[s, c]) - Decimal(value[s, "C0"])) for s in rob.SUBJECTS] for c in rob.CONFIGS[1:]}


def test_exact_tests_against_a_direct_enumeration(outputs):
    """Written out independently of the aggregator functions: itertools over all 1,024 sign patterns."""
    from scipy.stats import rankdata

    text = outputs["robustness_tests_posthoc_secondary.csv"].splitlines()[1:]
    got = {r["contrast"][:2]: r for r in csv.DictReader(text)}
    assert len(got) == 7

    def exact(weights, observed):
        null = [abs(sum(s * w for s, w in zip(signs, weights))) for signs in itertools.product((1, -1), repeat=len(weights))]
        return sum(x >= abs(observed) - 1e-9 for x in null) / len(null)

    for c, d in _deltas().items():
        ranks = rankdata([abs(x) for x in d])
        nz = [x for x in d if x]
        r0 = rankdata([abs(x) for x in nz])
        sign = lambda x: (x > 0) - (x < 0)
        assert float(got[c]["p_sign_flip"]) == exact([abs(x) for x in d], sum(d))
        assert float(got[c]["p_wilcoxon_pratt"]) == exact([r for r, x in zip(ranks, d) if x],
                                                          sum(r * sign(x) for r, x in zip(ranks, d)))
        assert float(got[c]["p_wilcoxon_zero_drop"]) == exact(list(r0), sum(r * sign(x) for r, x in zip(r0, nz)))
        assert int(got[c]["n_zero"]) == 10 - len(nz) and got[c]["sign_patterns"] == "1024"


def test_holm_covers_the_seven_contrasts(outputs):
    rows = list(csv.DictReader(outputs["robustness_tests_posthoc_secondary.csv"].splitlines()[1:]))
    for key in rob.TESTS:
        running = 0.0
        for rank, r in enumerate(sorted(rows, key=lambda r: float(r[key]))):
            running = max(running, min(1.0, (7 - rank) * float(r[key])))
            assert float(r[f"{key}_holm"]) == pytest.approx(running, abs=1e-12)


def test_bca_close_to_scipy_and_nan_is_fatal(monkeypatch):
    import numpy as np
    from scipy.stats import bootstrap

    for d in _deltas().values():
        ref = bootstrap((np.array(d),), np.mean, n_resamples=20000, method="BCa",
                        random_state=np.random.default_rng(1)).confidence_interval
        assert rob.bca_ci(d) == pytest.approx((ref.low, ref.high), abs=0.3)
    monkeypatch.setattr(rob, "bca_ci", lambda d: (float("nan"), float("nan")))
    with pytest.raises(SystemExit, match="BCa"):
        rob.outputs()


# ------------------------------------------------------------------------------------------------ frozen paths
def test_frozen_code_and_summaries_equal_the_results_tags():
    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)

    if git("rev-parse", "--verify", "--quiet", "phase5-results^{commit}").returncode:
        pytest.skip("tag phase5-results is not in this clone")
    frozen = ["src", "configs", "kaggle", "docs/PHASE4_PLAN.md", "docs/PHASE5_PLAN.md", "results/phase3_final",
              "results/phase4/summary", "results/phase5/summary", "results/phase4/pilot", "results/phase5/pilot",
              *(f"results/phase{p}/sub-{i:02d}" for p in (4, 5) for i in range(1, 11) if (p, i) != (4, 1)),
              *(f"scripts/{n}.py" for n in ("run_phase4", "run_phase5", "aggregate_phase4", "aggregate_phase5",
                                            "phase4_prepare_subject", "phase4_hash_raw", "phase5_build_cache",
                                            "build_epochs", "run_ablation", "evaluate"))]
    # Phase 5B's own new files are not frozen by phase5-results (docs/PHASE5B_PLAN.md, section 1); everything else is.
    phase5b_own = ["configs/phase5b", "kaggle/neurovision_phase5b.ipynb", "kaggle/neurovision_phase5b_cache.ipynb"]
    assert git("diff", "--name-only", "phase5-results", "--", *frozen,
               *(f":(exclude){p}" for p in phase5b_own)).stdout == ""
