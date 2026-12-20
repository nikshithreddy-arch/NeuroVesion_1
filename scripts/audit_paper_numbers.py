#!/usr/bin/env python3
"""Audit every result number in the paper (and docs/project_notes.md) against the committed result CSVs.

Read-only: it never writes to the repo. Exit code 0 = no mismatches, 1 = mismatches found.

Checks
  1. (optional) Archived test_metrics.json files (in --archive zips) reproduce master_runs.csv and
     phase3_repeat_curve.csv under the finalize_phase3_archive.py mapping.
  2. Every cell of Table IV / Table V (\\ms{}{} / \\best{}{}) equals mean ± sample SD (ddof=1) from
     master_runs.csv (2 dp for %, 3 dp for MRR), and the bold marks are the best mean per column.
  3. Every "a \\pm b" pair and every 2-/3-decimal number in the prose of the Abstract, Section VI,
     Section VII and the Conclusion equals a value derived from the CSVs (per-config means/SDs, repeat-
     curve means/SDs, R@1 differences vs C0, signal-vs-embedding gaps, chance levels).
  4. The qualitative claims made in Sections VI-VIII still hold.
  5. The Table IV / Table V copies and the repeat-scaling bullets in docs/project_notes.md.
  6. (informational) The curves drawn in paper/figures/fig_repeat_scaling.pdf equal the CSV means.
  7. If any table cell mismatches: whether another test_metrics field / seed subset / config reproduces
     it, and which files under --search roots contain the mismatched values.
  8. Phase 4 and Phase 5A tables in paper/tables/: every cell against results/phase4/summary/ and
     results/phase5/summary/ (means, SDs, differences and wins recomputed from per_subject_*.csv), the bold
     marks, and the agreed caption wording.

Expected values are rounded by scripts/paper_rounding.py: Decimal(csv_string), then ROUND_HALF_UP.

Usage
  python3 scripts/audit_paper_numbers.py [--archive ../1.local_archive] [--search ROOT ...]
"""
import argparse, csv, io, itertools, json, re, sys, zipfile, zlib, statistics as st
from decimal import Decimal
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

from paper_rounding import dec, mean, rnd, sample_sd  # noqa: E402

VARS = {"C0": "C0_conformer_anchor", "A1": "A1_eegnet", "A3": "A3_gnn_conformer", "B1": "B1_clip_only",
        "B2": "B2_dino_only", "C2": "C2_mlp_head", "D2": "D2_mvnn_fixed_005", "D3": "D3_no_mvnn"}
SEEDS = [42, 123, 2026]
KS = [1, 2, 5, 10, 20, 40]
T4COLS, T5COLS = ["R@1", "R@5", "R@10", "MRR"], ["Emb-Avg", "k=1", "All-Trials"]
FIELD = {"R@1": "sig_avg_r1", "R@5": "sig_avg_r5", "R@10": "sig_avg_r10", "MRR": "sig_avg_mrr",
         "Emb-Avg": "emb_avg_e2i_r1", "k=1": "one_repeat_k1_r1", "All-Trials": "all_trials_e2i_r1"}
DP = lambda col: 3 if col == "MRR" else 2
CHANCE = {"R@1": dec(100) / 200, "R@5": dec(500) / 200, "R@10": dec(1000) / 200}  # uniform chance over 200 images


# ----------------------------------------------------------------------------------------- data
def load_csvs():
    runs, curve = {}, {}
    for r in csv.DictReader(open(REPO / "results/phase3_final/master_runs.csv")):
        if r["status"] == "succeeded":
            runs[r["run_name"]] = r
    for r in csv.DictReader(open(REPO / "results/phase3_final/phase3_repeat_curve.csv")):
        curve[(r["run_name"], int(r["k_repeats"]))] = dec(r["recall_at_1"])
    assert len(runs) == 24, f"expected 24 succeeded runs, got {len(runs)}"
    return runs, curve


def stats(runs, curve):
    """(cfg, col) -> (mean, sd) and (cfg, k) -> (mean, sd), sample SD (ddof=1), all in Decimal."""
    s = {}
    for cfg, v in VARS.items():
        for col, f in FIELD.items():
            xs = [runs[f"{v}_s{seed}"][f] for seed in SEEDS]
            s[(cfg, col)] = (mean(xs), sample_sd(xs))
    c = {}
    for cfg, v in VARS.items():
        for k in KS:
            xs = [curve[(f"{v}_s{seed}", k)] for seed in SEEDS]
            c[(cfg, k)] = (mean(xs), sample_sd(xs))
    return s, c


def finalize(tm):  # exact finalize_phase3_archive.py mapping
    sa, k1, m = tm["signal_averaged"]["all_repeats"], tm["signal_averaged"]["curve"]["1"], tm["metrics"]
    return {"sig_avg_r1": round(sa["recall@1"] * 100, 4), "sig_avg_r5": round(sa["recall@5"] * 100, 4),
            "sig_avg_r10": round(sa["recall@10"] * 100, 4), "sig_avg_mrr": round(sa["mrr"], 6),
            "emb_avg_e2i_r1": round(m["e2i_recall@1"] * 100, 4),
            "one_repeat_k1_r1": round(k1["recall@1"] * 100, 4),
            "all_trials_e2i_r1": round(m["trial_e2i_recall@1"] * 100, 4),
            "best_val_mrr": round(tm["best_val_score"], 6), "best_epoch": tm["best_epoch"]}


def load_archive(arch):
    raw = {}
    for z in sorted(Path(arch).glob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            for n in zf.namelist():
                if n.endswith("/test_metrics.json"):
                    name = n.split("/")[-2]
                    if name in raw:
                        raise SystemExit(f"duplicate test_metrics for {name} in {z.name}")
                    raw[name] = json.loads(zf.read(n))
    return raw


# ---------------------------------------------------------------------------------------- paper
def read(p):
    return (REPO / p).read_text(encoding="utf-8")


def parse_tables(tex):
    cell = r"\\(ms|best)\{([\d.]+)\}\{([\d.]+)\}"
    out = {}
    t4 = tex[tex.index(r"\label{tab:phase3_primary}"):tex.index(r"\label{tab:phase3_secondary}")]
    t5 = tex[tex.index(r"\label{tab:phase3_secondary}"):]
    t5 = t5[:t5.index(r"\end{tabular}")]
    for block, cols in ((t4, T4COLS), (t5, T5COLS)):
        for m in re.finditer(r"^(C0|A1|A3|B1|B2|C2|D2|D3):[^&\n]*&(.*)\\\\", block, re.M):
            cells = re.findall(cell, m.group(2))
            assert len(cells) == len(cols), m.group(0)
            for col, (kind, a, b) in zip(cols, cells):
                out[(m.group(1), col)] = (a, b, kind == "best")
    assert len(out) == 56, f"parsed {len(out)} table cells, expected 56"
    return out


def prose(tex):
    """Drop table/figure environments and macro definitions; keep running text and section titles."""
    tex = re.sub(r"\\begin\{(table\*?|figure\*?)\}.*?\\end\{\1\}", " ", tex, flags=re.S)
    return re.sub(r"\\providecommand.*", " ", tex)


def paper_prose():
    intro = read("paper/NeuroVision_Section_I_Introduction.tex")
    return {"Abstract": intro[:intro.index(r"\end{abstract}")],
            "VI": prose(read("paper/NeuroVision_Section_VI_Results.tex")),
            "VII": prose(read("paper/NeuroVision_Section_VII_Discussion.tex")),
            "Conclusion": prose(read("paper/NeuroVision_Section_IX_Conclusion.tex"))}


# --------------------------------------------------------------------------------- allowed sets
def allowed_values(s, c):
    """Every number the prose may legitimately cite, as formatted strings."""
    pairs, singles = set(), set()
    for (cfg, col), (m, sd) in s.items():
        d = DP(col)
        pairs.add((rnd(m, d), rnd(sd, d)))
        singles |= {rnd(m, d), rnd(sd, d)}
    for (cfg, k), (m, sd) in c.items():
        pairs.add((rnd(m, 2), rnd(sd, 2)))
        singles |= {rnd(m, 2), rnd(sd, 2)}
    for cfg in VARS:
        for col in FIELD:
            dlt = s[(cfg, col)][0] - s[("C0", col)][0]
            singles.add(rnd(abs(dlt), DP(col)))
        singles.add(rnd(abs(s[(cfg, "R@1")][0] - s[(cfg, "Emb-Avg")][0]), 2))
    singles |= {rnd(v, 2) for v in CHANCE.values()}
    return pairs, singles


CONST_CTX = re.compile(r"(lambda|tau|epsilon|\bp)\s*=\s*\$?$")  # hyper-parameters, not results


def check_prose(texts, pairs, singles, label_prefix=""):
    bad, n = [], 0
    for sec, t in texts.items():
        for m in re.finditer(r"(\d+\.\d+)\s*(?:\\pm|±)\s*(\d+\.\d+)", t):
            n += 1
            if (m.group(1), m.group(2)) not in pairs:
                bad.append(f"{label_prefix}{sec}: '{m.group(1)} ± {m.group(2)}' is not a CSV mean±SD pair")
        for m in re.finditer(r"(?<![\d.,])(\d+\.\d{2,3})(?![\d])", t):
            if CONST_CTX.search(t[max(0, m.start() - 12):m.start()]):
                continue
            n += 1
            if m.group(1) not in singles:
                ctx = t[max(0, m.start() - 40):m.end() + 10].replace("\n", " ")
                bad.append(f"{label_prefix}{sec}: '{m.group(1)}' not derivable from CSVs  [...{ctx}...]")
    return bad, n


# --------------------------------------------------------------------------------------- claims
def claims(s, c):
    M = lambda cfg, col: s[(cfg, col)][0]
    SD = lambda cfg, col: s[(cfg, col)][1]
    best = lambda col: max(VARS, key=lambda v: M(v, col))
    ovl = lambda a, b, col: abs(M(a, col) - M(b, col)) <= SD(a, col) + SD(b, col)
    covl = lambda a, b, k: abs(c[(a, k)][0] - c[(b, k)][0]) <= c[(a, k)][1] + c[(b, k)][1]
    r1 = sorted(VARS, key=lambda v: M(v, "R@1"))
    others = [v for v in VARS if v not in ("A1", "D3", "C2")]
    return [
        ("VI-A", "C0 has the highest mean R@1", best("R@1") == "C0"),
        ("VI-A", "D2 attains the highest mean R@5, R@10 and MRR",
         all(best(col) == "D2" for col in ("R@5", "R@10", "MRR"))),
        ("VI-A/Abstract/VII", "D2 matches C0 on R@1 (1-SD intervals overlap)", ovl("C0", "D2", "R@1")),
        ("VI-A", "Mean R@1 spans >10 pp, from C2 (min) to C0 (max)",
         r1[0] == "C2" and r1[-1] == "C0" and M("C0", "R@1") - M("C2", "R@1") > 10),
        ("VI-B", "C0 outperforms A3 and A1 on R@1", M("C0", "R@1") > M("A3", "R@1") > M("A1", "R@1")),
        ("VI-B/VII", "A3 has the largest primary R@1 SD", max(VARS, key=lambda v: SD(v, "R@1")) == "A3"),
        ("VI-B", "A1 trails both C0 and A3 across all metrics (Tables IV and V)",
         all(M("A1", col) < min(M("C0", col), M("A3", col)) for col in FIELD)),
        ("VI-B", "B1 and B2 nearly identical mean R@1 (|diff| < 1 pp) with lower R@1 SD for B2",
         abs(M("B1", "R@1") - M("B2", "R@1")) < 1 and SD("B2", "R@1") < SD("B1", "R@1")),
        ("VI-B", "C0 beats both B1 and B2 on R@1", M("C0", "R@1") > max(M("B1", "R@1"), M("B2", "R@1"))),
        ("VI-B/VII", "C2 is the largest degradation (lowest R@1)", r1[0] == "C2"),
        ("VI-B", "D2 overlaps C0 across all metrics (1-SD intervals, all 7 metrics)",
         all(ovl("C0", "D2", col) for col in FIELD)),
        ("VI-C/Abstract/VII", "Signal averaging beats embedding averaging in all 8 configs",
         all(M(v, "R@1") > M(v, "Emb-Avg") for v in VARS)),
        ("VI-C", "A3 has the highest mean all-trials R@1", best("All-Trials") == "A3"),
        ("VI-C", "A3 all-trials overlaps D2 and C0 within one SD",
         ovl("A3", "D2", "All-Trials") and ovl("A3", "C0", "All-Trials")),
        ("VI-C", "A3 trails both C0 and D2 under all-repeats signal averaging",
         M("A3", "R@1") < min(M("C0", "R@1"), M("D2", "R@1"))),
        ("VI-C", "C0 repeat curve is monotonic in k", all(c[("C0", a)][0] < c[("C0", b)][0] for a, b in zip(KS, KS[1:]))),
        ("VI-C", "C0 k=40 approaches but stays below the all-repeats R@1", c[("C0", 40)][0] < M("C0", "R@1")),
        ("VI-C", "C0 and D2 curves overlap at every k (1-SD)", all(covl("C0", "D2", k) for k in KS)),
        ("VI-C", "A3, B1, B2 form the middle tier at k=40 (between {A1,D3,C2} and {C0,D2})",
         max(c[(v, 40)][0] for v in ("A1", "D3", "C2")) < min(c[(v, 40)][0] for v in ("A3", "B1", "B2"))
         and max(c[(v, 40)][0] for v in ("A3", "B1", "B2")) < min(c[(v, 40)][0] for v in ("C0", "D2"))),
        ("VI-C", "A1, D3, C2 are already below all other configs at k<=5",
         all(max(c[(v, k)][0] for v in ("A1", "D3", "C2")) < min(c[(v, k)][0] for v in others) for k in (2, 5))),
        ("VI-C/Abstract/Concl.", "C0 k=40/k=1 ratio rounds to 5.0x", rnd(c[("C0", 40)][0] / c[("C0", 1)][0], 1) == "5.0"),
        ("Abstract/VI-A", "C0 R@1 ~53x chance", rnd(M("C0", "R@1") / CHANCE["R@1"], 0) == "53"),
        ("VII", "A3 R@1 SD ~3.6x C0's", rnd(SD("A3", "R@1") / SD("C0", "R@1"), 1) == "3.6"),
        ("VII", "Transformer encoders (C0, A3) outperform EEGNet (A1) on R@1", min(M("C0", "R@1"), M("A3", "R@1")) > M("A1", "R@1")),
        ("VII", "Single-trial R@1 near 5% (best k=1 and all-trials means round to 5%)",
         round(max(M(v, "k=1") for v in VARS)) == 5 and round(max(M(v, "All-Trials") for v in VARS)) == 5),
    ]


# ------------------------------------------------------------------------------------ figure 2
FIG_COLOURS = {"0.1215686275 0.4666666667 0.7058823529": "C0", "1 0.4980392157 0.0549019608": "A3",
               "0.1725490196 0.6274509804 0.1725490196": "A1", "0.5803921569 0.4039215686 0.7411764706": "B2",
               "0.5490196078 0.337254902 0.2941176471": "B1", "0.0901960784 0.7450980392 0.8117647059": "D2",
               "0.8392156863 0.1529411765 0.1568627451": "D3", "0.4980392157 0.4980392157 0.4980392157": "C2"}


def figure_curves(pdf_path, ymax=30.0):
    pdf = Path(pdf_path).read_bytes()
    s = None
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", pdf, re.S):
        try:
            t = zlib.decompress(m.group(1)).decode("latin1")
        except zlib.error:
            continue
        if " re W n" in t:
            s = t
            break
    if s is None:
        return {}
    rects = {float(a): (float(b), float(h)) for a, b, _, h in re.findall(r"q ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) re W n", s)}
    pos = [(m.start(), m.group(1)) for m in re.finditer(r"(?<![\d.])((?:[\d.]+ ){2}[\d.]+) RG", s)]
    found = {}
    for i, (a, colr) in enumerate(pos):
        if colr not in FIG_COLOURS:
            continue
        seg = s[a:pos[i + 1][0] if i + 1 < len(pos) else len(s)]
        for path in re.findall(r"(?:[\d.]+ [\d.]+ [ml]\s*\n){6}", seg):
            pts = re.findall(r"([\d.]+) ([\d.]+) [ml]", path)
            if pts[0][1] == pts[1][1]:
                continue
            left = max(k for k in rects if k <= float(pts[0][0]))
            y0, h = rects[left]
            found.setdefault((FIG_COLOURS[colr], "a" if left < 100 else "b"),
                             [(float(y) - y0) / h * ymax for _, y in pts])
    return found


# --------------------------------------------------------------------------- Phase 4 and Phase 5A tables
TABLES45 = REPO / "paper/tables"
COLS45 = {"primary": ["sig_avg_r1", "sig_avg_r5", "sig_avg_r10", "sig_avg_mrr"],
          "secondary": ["emb_avg_e2i_r1", "one_repeat_k1_r1", "all_trials_e2i_r1"]}
CFG45 = {4: ["C0", "A1", "A3", "B1", "B2", "C2", "D2", "D3"], 5: ["C0", "B1", "V1", "V2"]}
T_975_DF9 = dec("2.2621571627409915")  # t quantile for the 95% CI at 9 degrees of freedom
SINGLE_SEED = "Single training seed (42)."
V2V1 = ("pre-registered block-11 patch-mean target vs final embedding; it bundles depth, pooling and the "
        r"\texttt{ln\_post} + projection step")
ROLES4 = [r"\texttt{C2}, \texttt{D3} and \texttt{A1} are confirmatory", "are descriptive",
          r"\texttt{B1}, \texttt{B2} and \texttt{D2}", r"for \texttt{A3} there is no evidence of a difference"]
CAPTION_RULES = {  # file -> phrases its caption must contain (all files: single seed stated, no equivalence wording)
    "table_phase4_primary.tex": [], "table_phase4_secondary.tex": [], "table_phase4_per_subject_r1.tex": [],
    "table_phase4_paired_tests.tex": ROLES4, "fig_phase4_paired.tex": ROLES4,
    "fig_phase4_repeat_curve.tex": ["crossover", "descriptive and was not tested"],
    "table_phase5_primary.tex": [], "table_phase5_secondary.tex": [],
    "table_phase5_contrasts.tex": [V2V1, "are bundled changes", "For V1$-$B1 there is no evidence of a difference"],
    "table_phase5_per_subject_r1.tex": [V2V1, "are bundled changes"],
    "fig_phase5_per_subject.tex": [V2V1, "are bundled changes"],
    "fig_phase5_repeat_curve.tex": ["crossover", "descriptive and was not tested"],
    "fig_phase5_best_val_mrr.tex": ["Descriptive."]}


def csv_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def body_rows(tex):
    """First cell -> the other cells, for every row between \\midrule and \\bottomrule. Math markup is stripped."""
    out = {}
    for ln in tex[tex.index(r"\midrule"):tex.index(r"\bottomrule")].splitlines():
        if ln.rstrip().endswith(r"\\"):
            key, *cells = [x.strip().replace("$", "") for x in ln.rstrip()[:-2].split(" & ")]
            if key in out:
                raise SystemExit(f"duplicate table row {key}")
            out[key] = cells
    return out


def sgn(x, places=2):
    return rnd(x, places, plus=True)


def p_cell(p):
    return "<0.001" if dec(p) < dec("0.001") else rnd(p, 3)


def test_row(ds, r):
    """Cells of one paired comparison: recomputed from the per-subject differences where possible, p from the CSV."""
    n, m, sd = len(ds), mean(ds), sample_sd(ds)
    se = sd / Decimal(n).sqrt()
    return [sgn(m), f"[{sgn(m - T_975_DF9 * se)}, {sgn(m + T_975_DF9 * se)}]", sgn(m / se), p_cell(r["p"]),
            p_cell(r["p_holm"]), sgn(m / sd), f"{sum(d > 0 for d in ds)}/{n}"]


def audit_phase45():
    """(number of cells checked, problems)."""
    bad, n = [], 0

    def compare(name, row, got, want):
        nonlocal n
        n += len(want)
        if len(got) != len(want):
            bad.append(f"{name} {row}: {len(got)} cells, expected {len(want)}")
        bad.extend(f"{name} {row} cell {i + 1}: paper '{g}', CSV '{w}'"
                   for i, (g, w) in enumerate(zip(got, want)) if g != w)

    have = {p.name for p in TABLES45.glob("*.tex")}
    if have != set(CAPTION_RULES):
        bad.append(f"paper/tables: unexpected or missing files {sorted(have ^ set(CAPTION_RULES))}")
    tex = {name: (TABLES45 / name).read_text(encoding="utf-8") for name in sorted(have)}
    if have != set(CAPTION_RULES):
        return n, bad

    for phase, cfgs in CFG45.items():
        base = REPO / f"results/phase{phase}/summary"
        per = {m: csv_rows(base / f"per_subject_{m}.csv") for cols in COLS45.values() for m in cols}
        r1 = per["sig_avg_r1"]
        if any([r["subject"] for r in rows] != [f"sub-{i:02d}" for i in range(1, 11)] for rows in per.values()):
            bad.append(f"phase {phase}: per-subject CSVs do not hold sub-01 to sub-10")
        # means and SDs
        for kind, cols in COLS45.items():
            name = f"table_phase{phase}_{kind}.tex"
            rows = {k[:2]: v for k, v in body_rows(tex[name]).items()}
            if sorted(rows) != sorted(cfgs):
                bad.append(f"{name}: rows {sorted(rows)}")
                continue
            top = {m: max(cfgs, key=lambda c: mean(r[c] for r in per[m])) for m in cols}
            for c in cfgs:
                want = []
                for m in cols:
                    d = 3 if m.endswith("mrr") else 2
                    xs = [r[c] for r in per[m]]
                    want.append(("\\best" if top[m] == c else "\\ms") + "{%s}{%s}" % (rnd(mean(xs), d), rnd(sample_sd(xs), d)))
                compare(name, c, rows[c], want)
        # per subject
        name = f"table_phase{phase}_per_subject_r1.tex"
        pairs = [] if phase == 4 else [("V2", "V1"), ("V1", "B1"), ("V2", "C0")]
        rows = body_rows(tex[name])
        if list(rows) != [r["subject"] for r in r1]:
            bad.append(f"{name}: rows {list(rows)}")
        else:
            for r in r1:
                compare(name, r["subject"], rows[r["subject"]],
                        [rnd(r[c], 2) for c in cfgs] + [sgn(dec(r[a]) - dec(r[b])) for a, b in pairs])
        # paired comparisons
        if phase == 4:
            name, tests = "table_phase4_paired_tests.tex", {r["config_id"]: r for r in csv_rows(base / "paired_tests.csv")
                                                            if r["metric"] == "sig_avg_r1"}
            rows = {k[:2]: v for k, v in body_rows(tex[name]).items()}
            reading = {**dict.fromkeys(("C2", "D3", "A1"), "Confirmatory"),
                       **dict.fromkeys(("B1", "B2", "D2"), "Descriptive"), "A3": "No evidence of a difference"}
            if sorted(rows) != sorted(reading):
                bad.append(f"{name}: rows {sorted(rows)}")
            else:
                for c, role in reading.items():
                    compare(name, c, rows[c], [role, *test_row([dec(r[c]) - dec(r["C0"]) for r in r1], tests[c])])
        else:
            name = "table_phase5_contrasts.tex"
            tests = {r["contrast"]: r for r in csv_rows(base / "contrasts.csv") if r["metric"] == "sig_avg_r1"}
            robust = {r["contrast"]: r for r in csv_rows(base / "robustness.csv") if r["metric"] == "sig_avg_r1"}
            rows = body_rows(tex[name])
            if sorted(rows) != sorted(f"{a}-{b}" for a, b in pairs):
                bad.append(f"{name}: rows {sorted(rows)}")
            else:
                for a, b in pairs:
                    t, w = tests[f"{a} - {b}"], robust[f"{a} - {b}"]
                    compare(name, f"{a}-{b}", rows[f"{a}-{b}"], [
                        "Primary" if (a, b) == ("V2", "V1") else "Secondary",
                        *test_row([dec(r[a]) - dec(r[b]) for r in r1], t),
                        p_cell(w["p_sign_flip_holm"]), p_cell(w["p_wilcoxon_pratt_holm"]),
                        f"[{sgn(w['bca_ci_low'])}, {sgn(w['bca_ci_high'])}]"])
    # captions
    for name, phrases in CAPTION_RULES.items():
        cap = tex[name][tex[name].index(r"\caption{"):tex[name].index(r"\label{")]
        for phrase in [SINGLE_SEED, *phrases]:
            if phrase not in cap:
                bad.append(f"{name}: caption lacks '{phrase}'")
        if re.search(r"equivalen|identical|no difference|same performance", tex[name], re.I):
            bad.append(f"{name}: equivalence wording")
    return n, bad


# ---------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", default=str(REPO.parent / "1.local_archive"),
                    help="folder with phase3_overnight_*.zip / C0_s42_pilot_backup.zip (skipped if absent)")
    ap.add_argument("--search", nargs="*", default=None,
                    help="roots to search for mismatched table values (default: repo + archive)")
    args = ap.parse_args()

    problems = []
    runs, curve = load_csvs()
    s, c = stats(runs, curve)

    print("## 1. Archived test_metrics.json vs CSVs")
    raw = load_archive(args.archive) if Path(args.archive).is_dir() else {}
    if raw:
        fin = {n: finalize(tm) for n, tm in raw.items()}
        if set(fin) != set(runs):
            problems.append(f"archive runs {sorted(set(fin) ^ set(runs))} differ from master_runs.csv")
        d = [(n, f) for n in runs if n in fin for f in fin[n] if abs(float(runs[n][f]) - float(fin[n][f])) > 1e-9]
        dc = [(n, int(k)) for n, tm in raw.items() for k, v in tm["signal_averaged"]["curve"].items()
              if abs(float(curve[(n, int(k))]) - round(v["recall@1"] * 100, 4)) > 1e-9]
        print(f"  {len(raw)} runs; master_runs diffs: {len(d)}; repeat-curve diffs: {len(dc)}")
        problems += [f"master_runs.csv != test_metrics: {x}" for x in d] + [f"curve != test_metrics: {x}" for x in dc]
    else:
        print(f"  skipped (no archive at {args.archive})")
    k1_diff = [cfg for cfg in VARS if rnd(s[(cfg, "k=1")][0], 4) != rnd(c[(cfg, 1)][0], 4)]
    if k1_diff:
        problems.append(f"one_repeat_k1_r1 disagrees with curve k=1 for {k1_diff}")

    print("\n## 2. Tables IV and V")
    res_tex = read("paper/NeuroVision_Section_VI_Results.tex")
    table = parse_tables(res_tex)
    print("| Location | Paper | CSV | Match |\n|---|---|---|---|")
    mism = {}
    for (cfg, col), (a, b, bold) in table.items():
        m, sd = s[(cfg, col)]
        want = (rnd(m, DP(col)), rnd(sd, DP(col)))
        ok = (a, b) == want
        tbl = "IV" if col in T4COLS else "V"
        print(f"| Table {tbl} {cfg} {col} | {a} ± {b} | {want[0]} ± {want[1]} | {'yes' if ok else '**NO**'} |")
        if not ok:
            mism[(cfg, col)] = (a, b)
            problems.append(f"Table {tbl} {cfg} {col}: paper {a}±{b}, CSV {want[0]}±{want[1]}")
    for col in T4COLS + T5COLS:
        best = max(VARS, key=lambda v: s[(v, col)][0])
        bolded = [cfg for (cfg, cc), (_, _, b) in table.items() if cc == col and b]
        if bolded != [best]:
            problems.append(f"bold mark for {col}: paper {bolded}, CSV best {best}")
    print(f"  cells: {len(table)}, mismatched: {len(mism)}; bold marks checked for {len(T4COLS + T5COLS)} columns")

    print("\n## 3. Numbers in Abstract, VI, VII, Conclusion prose")
    pairs, singles = allowed_values(s, c)
    bad, n = check_prose(paper_prose(), pairs, singles)
    print(f"  numbers checked: {n}; not derivable from CSVs: {len(bad)}")
    for b in bad:
        print("   ", b)
    problems += bad

    print("\n## 4. Claims in Sections VI-VIII")
    for loc, text, ok in claims(s, c):
        print(f"  [{'OK' if ok else 'FAILS'}] ({loc}) {text}")
        if not ok:
            problems.append(f"claim fails: ({loc}) {text}")

    print("\n## 5. docs/project_notes.md")
    notes = read("docs/project_notes.md")
    n_cells = 0
    for title, cols in (("### Table IV", T4COLS), ("### Table V", T5COLS)):
        blk = notes[notes.index(title):]
        blk = blk[:blk.index("\n###", 1)]
        for m in re.finditer(r"^\| (C0|A1|A3|B1|B2|C2|D2|D3):[^|]*\|(.*)\|\s*$", blk, re.M):
            cells = [x.strip() for x in m.group(2).split("|")]
            for col, cell in zip(cols, cells):
                n_cells += 1
                mm = re.fullmatch(r"(\*\*)?([\d.]+) ± ([\d.]+)(\*\*)?", cell)
                m_, sd_ = s[(m.group(1), col)]
                want = (rnd(m_, DP(col)), rnd(sd_, DP(col)))
                best = max(VARS, key=lambda v: s[(v, col)][0]) == m.group(1)
                if not mm or (mm.group(2), mm.group(3)) != want or bool(mm.group(1)) != best:
                    problems.append(f"project_notes {title[4:]} {m.group(1)} {col}: '{cell}' vs CSV {want[0]} ± {want[1]}"
                                    f"{' (bold)' if best else ''}")
    sec23 = notes[notes.index("## 2."):notes.index("## 4.")]
    sec23 = re.sub(r"### Table (IV|V)\b.*?(?=\n###)", " ", sec23, flags=re.S)  # tables checked above
    bad_n, nn = check_prose({"notes §2-3": sec23}, pairs, singles, "project_notes ")
    print(f"  table cells checked: {n_cells}; other numbers checked: {nn}; problems: "
          f"{sum(p.startswith('project_notes') for p in problems)}")
    problems += bad_n
    for b in bad_n:
        print("   ", b)

    print("\n## 6. Fig. 2 (paper/figures/fig_repeat_scaling.pdf) vs repeat-curve CSV (informational)")
    curves = figure_curves(REPO / "paper/figures/fig_repeat_scaling.pdf")
    for (cfg, panel), ys in sorted(curves.items(), key=lambda x: (x[0][1], x[0][0])):
        dev = max(abs(y - float(c[(cfg, k)][0])) for y, k in zip(ys, KS))
        print(f"  panel {panel} {cfg}: max |plot - CSV| = {dev:.3f} pp")
        if dev > 0.01:
            problems.append(f"Fig. 2 panel {panel} {cfg} deviates from CSV by {dev:.3f} pp")
    print(f"  curves recovered: {len(curves)} of 9 (C2's grey line may not be recoverable)")

    print("\n## 8. Phase 4 and Phase 5A tables (paper/tables/) vs results/phase4|5/summary/")
    n45, bad45 = audit_phase45()
    print(f"  cells checked: {n45}; files with checked captions: {len(CAPTION_RULES)}; problems: {len(bad45)}")
    for b in bad45:
        print("   ", b)
    problems += bad45

    if mism:
        print("\n## 7. Provenance of mismatched table cells")
        if raw:
            flats = {}
            for n, tm in raw.items():
                stack, flat = [("", tm)], {}
                while stack:
                    pre, o = stack.pop()
                    if isinstance(o, dict):
                        stack += [(f"{pre}.{k}" if pre else k, v) for k, v in o.items()]
                    elif isinstance(o, (int, float)):
                        flat[pre] = float(o)
                flats[n] = flat
            hits = 0
            for (cfg, col), (a, b) in mism.items():
                found = []
                for oc, v in VARS.items():
                    names = [f"{v}_s{x}" for x in SEEDS]
                    for f in set.intersection(*(set(flats[nm]) for nm in names)):
                        for sc in (1, 100):
                            for r in (3, 2):
                                for sub in itertools.combinations(names, r):
                                    xs = [flats[nm][f] * sc for nm in sub]
                                    if f"{st.mean(xs):.2f}" == a and f"{st.stdev(xs):.2f}" == b:
                                        found.append(f"{oc}:{f}")
                hits += bool(found)
                if found:
                    print(f"  {cfg} {col}: reproduced by {found[:3]}")
            print(f"  cells reproducible from another field/seed subset/config: {hits} of {len(mism)}")
        num = lambda x: r"(?<![\d.])" + re.escape(x) + r"(?!\d)"
        pat = {k: re.compile(num(a) + r"[^\n]{0,40}?" + num(b)) for k, (a, b) in mism.items()}
        roots = [Path(p) for p in (args.search if args.search is not None else [REPO, args.archive])]
        txt = {".tex", ".md", ".txt", ".csv", ".json", ".py", ".yaml", ".yml", ".log", ".ipynb", ".bib", ".tsv", ""}

        def scan(label, data):
            t = data.decode("utf-8", "ignore")
            h = sum(1 for p in pat.values() if p.search(t))
            if h:
                print(f"  {h:2d}/{len(pat)} mismatched pairs in {label}")

        for root in roots:
            if not root.is_dir():
                continue
            for p in root.rglob("*"):
                if not p.is_file() or {".git", ".venv", "node_modules", "__pycache__"} & set(p.parts):
                    continue
                if p.suffix.lower() == ".zip" and p.stat().st_size < 200_000_000:
                    with zipfile.ZipFile(io.BytesIO(p.read_bytes())) as zf:
                        for i in zf.infolist():
                            if not i.is_dir() and Path(i.filename).suffix.lower() in txt and i.file_size < 30_000_000:
                                scan(f"{p}::{i.filename}", zf.read(i))
                elif p.suffix.lower() in txt and p.stat().st_size < 30_000_000:
                    scan(str(p), p.read_bytes())

    print(f"\n## RESULT: {len(problems)} mismatch(es)")
    for p in problems:
        print("  -", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
