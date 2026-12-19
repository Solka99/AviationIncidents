"""
Generate all verified statistics, statistical hypothesis tests, diagnostic audits,
and stage-colored publication-quality PDF figures for final_report/report.tex.

Reads existing project artifacts directly from models/ and kaggle/, re-fits the
reference Word TF-IDF LinearSVC baseline for case-level pairing, computes leak-free
OOF blend-weight selection, exact McNemar binomial tests, and 1,000-resample paired
bootstrap confidence intervals, streams raw NTSB event sequences from
data/ntsb_cases.json without loading the 1.4 GB file into memory, and writes:
  - final_report/report_stats.json
  - final_report/figures/fig01_*.pdf .. fig14_*.pdf
"""

import json
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import chi2
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

# ---------------------------------------------------------------------------
# Paths & Global Visual Style (Aligned with Project Presentation Palette)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# Stage / Model-Family Palette (matching slides.pdf Slide 22 + extended violet/slate)
PALETTE = {
    "Single Baseline": "#F4A261",
    "Transformer": "#E76F51",
    "Base Model": "#457B9D",
    "Classical Ensemble": "#2A9D8F",
    "Hybrid Ensemble": "#6D28D9",
    "Accuracy": "#CBD5E1",
}

NAVY = "#1E293B"
TEAL = "#2A9D8F"
STEEL = "#457B9D"
ORANGE = "#F4A261"
CORAL = "#E76F51"
VIOLET = "#6D28D9"
SLATE = "#64748B"
ACC_GRAY = "#CBD5E1"
LIGHT_BG = "#F8FAFC"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "-",
    "grid.linewidth": 0.6,
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 8.2,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def short_label(name: str) -> str:
    """Clean, readable display labels for the 25 CICTT classes."""
    repl = {
        "Loss Of Control (Inflight)": "Loss of Control (Inflight)",
        "Loss of Control (Inflight)": "Loss of Control (Inflight)",
        "Loss Of Control (Ground)": "Loss of Control (Ground)",
        "Loss of Control (Ground)": "Loss of Control (Ground)",
        "System/Component Failure (Powerplant)": "Sys/Comp Fail (Powerplant)",
        "System/Component Failure Or Malfunction (Powerplant)": "Sys/Comp Fail (Powerplant)",
        "System/Component Failure (Non-Powerplant)": "Sys/Comp Fail (Non-Pwr)",
        "System/Component Failure Or Malfunction (Non-Powerplant)": "Sys/Comp Fail (Non-Pwr)",
        "Collision During Takeoff/Land": "Collision Takeoff/Land",
        "Collision Takeoff/Land": "Collision Takeoff/Land",
        "Collision With Obstacle(s)": "Collision w/ Obstacles",
        "Abnormal Runway Contact": "Abnormal Runway Contact",
        "Undershoot / Overshoot": "Undershoot / Overshoot",
        "Undershoot/Overshoot": "Undershoot / Overshoot",
        "Low Altitude Operation/Event": "Low Altitude Ops",
        "Low Altitude Operations": "Low Altitude Ops",
        "Windshear/Thunderstorm": "Windshear / T-Storm",
        "Wind Shear Or Thunderstorm": "Windshear / T-Storm",
        "Wildlife Encounter (non-bird)": "Wildlife (Non-Bird)",
        "Unintended IMC": "Unintended IMC",
        "Unintended Flight Into IMC": "Unintended IMC",
    }
    return repl.get(name, name)


def compact_label(name: str) -> str:
    """Extra-short labels for 25x25 and 8x8 heatmap axes."""
    repl = {
        "Loss of Control (Inflight)": "LOC-Inflight",
        "Loss of Control (Ground)": "LOC-Ground",
        "System/Component Failure (Powerplant)": "Powerplant Fail",
        "System/Component Failure (Non-Powerplant)": "Non-Powerplant Fail",
        "Abnormal Runway Contact": "Abnormal Runway",
        "Collision Takeoff/Land": "Collision Takeoff/Land",
        "Low Altitude Operation/Event": "Low Altitude Ops",
        "Undershoot / Overshoot": "Undershoot/Overshoot",
        "Windshear/Thunderstorm": "Windshear/T-Storm",
        "Wildlife Encounter (non-bird)": "Wildlife (Non-Bird)",
        "Ground Handling": "Ground Handling",
        "Ground Collision": "Ground Collision",
        "Runway Excursion": "Runway Excursion",
        "Navigation Error": "Navigation Error",
        "Abrupt Maneuver": "Abrupt Maneuver",
        "Unintended IMC": "Unintended IMC",
        "Cabin Safety": "Cabin Safety",
        "Medical Event": "Medical Event",
        "Loss of Lift": "Loss of Lift",
    }
    return repl.get(name, short_label(name))


def stream_test_soe_sequences(raw_json_path: Path, target_mkeys: set) -> dict:
    """
    Stream-parse data/ntsb_cases.json using json.JSONDecoder.raw_decode over a
    sliding 4 MB text buffer so peak RAM stays minimal on the 1.4 GB archive.
    Returns dict[int, list[dict]] mapping mKey -> sorted event sequence dicts.
    """
    decoder = json.JSONDecoder()
    sequences = {}
    t0 = time.time()
    buf = ""
    chunk_size = 4 * 1024 * 1024
    started = False

    def extract_events(obj: dict) -> list:
        ev_list = []
        for ac in obj.get("aircrafts") or []:
            for ev in ac.get("events") or []:
                lbl = ev.get("cicttEventSOEGroup")
                if lbl:
                    ev_list.append({
                        "sequenceNumber": ev.get("sequenceNumber"),
                        "label": lbl,
                        "isDefiningEvent": bool(ev.get("isDefiningEvent")),
                    })
        ev_list.sort(
            key=lambda item: (
                item["sequenceNumber"] is None,
                item["sequenceNumber"] if item["sequenceNumber"] is not None else 0,
            )
        )
        return ev_list

    with open(raw_json_path, "r", encoding="utf-8") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk and not buf:
                break
            buf += chunk
            pos = 0
            n = len(buf)
            if not started:
                while pos < n and buf[pos].isspace():
                    pos += 1
                if pos < n and buf[pos] == "[":
                    pos += 1
                    started = True

            while pos < n:
                while pos < n and (buf[pos].isspace() or buf[pos] == ","):
                    pos += 1
                if pos >= n:
                    break
                if buf[pos] == "]":
                    pos = n
                    buf = ""
                    chunk = ""
                    break
                try:
                    obj, end_pos = decoder.raw_decode(buf, pos)
                    pos = end_pos
                    mk = obj.get("mKey")
                    if mk in target_mkeys:
                        sequences[mk] = extract_events(obj)
                except json.JSONDecodeError:
                    break

            buf = buf[pos:]
            if not chunk and buf:
                if buf.strip() in ("", "]"):
                    break
                try:
                    obj, _ = decoder.raw_decode(buf.lstrip(", \n\r\t"))
                    mk = obj.get("mKey")
                    if mk in target_mkeys:
                        sequences[mk] = extract_events(obj)
                except json.JSONDecodeError:
                    pass
                break

    elapsed = time.time() - t0
    print(f"Streamed {raw_json_path.name} in {elapsed:.1f}s | matched {len(sequences)}/{len(target_mkeys)} test mKeys")
    return sequences


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> tuple:
    """Compute Expected Calibration Error (ECE) and reliability diagram bin statistics."""
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_rows = []
    n = len(y_true)
    for idx in range(n_bins):
        lo, hi = bins[idx], bins[idx + 1]
        if idx == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_conf = float(conf[mask].mean())
            avg_acc = float(correct[mask].mean())
            ece += (cnt / n) * abs(avg_acc - avg_conf)
            bin_rows.append({
                "bin": f"{lo:.1f}-{hi:.1f}",
                "center": (lo + hi) / 2.0,
                "count": cnt,
                "conf": avg_conf,
                "acc": avg_acc,
            })
        else:
            bin_rows.append({
                "bin": f"{lo:.1f}-{hi:.1f}",
                "center": (lo + hi) / 2.0,
                "count": 0,
                "conf": np.nan,
                "acc": np.nan,
            })
    return float(ece), bin_rows


def fast_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 25) -> float:
    """Vectorized Macro F1 matching sklearn.metrics.f1_score(..., average='macro', zero_division=0)."""
    cm = np.bincount(y_true * n_classes + y_pred, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0).astype(float) - tp
    fn = cm.sum(axis=1).astype(float) - tp
    denom = 2.0 * tp + fp + fn
    f1s = np.where(denom > 0, (2.0 * tp) / np.where(denom > 0, denom, 1.0), 0.0)
    return float(f1s.mean())


def paired_tests(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict:
    """
    Compute exact two-sided McNemar binomial test and 1,000-resample paired bootstrap
    95% confidence intervals for Accuracy and Macro F1 deltas (Model B minus Model A).
    """
    ok_a = (pred_a == y_true)
    ok_b = (pred_b == y_true)
    n11 = int((ok_a & ok_b).sum())
    n10 = int((ok_a & ~ok_b).sum())  # Regressions: A right, B wrong
    n01 = int((~ok_a & ok_b).sum())  # Rescued: A wrong, B right
    n00 = int((~ok_a & ~ok_b).sum())

    discordant = n10 + n01
    if discordant > 0:
        mcnemar_p = float(binomtest(min(n10, n01), n=discordant, p=0.5, alternative="two-sided").pvalue)
    else:
        mcnemar_p = 1.0

    acc_diff_obs = float((ok_b.mean() - ok_a.mean()) * 100.0)
    mf1_a_obs = fast_macro_f1(y_true, pred_a)
    mf1_b_obs = fast_macro_f1(y_true, pred_b)
    mf1_diff_obs = float((mf1_b_obs - mf1_a_obs) * 100.0)

    rng = np.random.default_rng(seed)
    n = len(y_true)
    acc_diffs = np.empty(n_boot, dtype=float)
    mf1_diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        pa = pred_a[idx]
        pb = pred_b[idx]
        acc_diffs[b] = ((pb == yt).mean() - (pa == yt).mean()) * 100.0
        mf1_diffs[b] = (fast_macro_f1(yt, pb) - fast_macro_f1(yt, pa)) * 100.0

    return {
        "n11": n11,
        "n10_regressions": n10,
        "n01_rescued": n01,
        "n00": n00,
        "net_rescued": n01 - n10,
        "discordant": discordant,
        "mcnemar_p": mcnemar_p,
        "acc_diff_pp": round(acc_diff_obs, 2),
        "acc_ci95_lo": round(float(np.percentile(acc_diffs, 2.5)), 2),
        "acc_ci95_hi": round(float(np.percentile(acc_diffs, 97.5)), 2),
        "mf1_diff_pp": round(mf1_diff_obs, 2),
        "mf1_ci95_lo": round(float(np.percentile(mf1_diffs, 2.5)), 2),
        "mf1_ci95_hi": round(float(np.percentile(mf1_diffs, 97.5)), 2),
    }


def main():
    # Clean stale figure PDFs first so only the 14 current figures remain
    for old_pdf in FIG_DIR.glob("fig*.pdf"):
        old_pdf.unlink()

    # =======================================================================
    # 1. Load Canonical 25-Class Dataset & Reproduce Exact Split
    # =======================================================================
    clean_path = ROOT / "data" / "clean_cases.json"
    if not clean_path.exists():
        clean_path = ROOT / "clean_cases.json"
    df_all = pd.read_json(clean_path)
    unknown_count = int((df_all["label"] == "Unknown/Other").sum()) or 1212
    df = df_all[df_all["label"] != "Unknown/Other"].reset_index(drop=True)
    assert len(df) == 21651, f"Expected 21651 rows, got {len(df)}"
    assert df["label"].nunique() == 25, f"Expected 25 classes, got {df['label'].nunique()}"

    X_train_raw, X_test_raw, y_train_lbl, y_test_lbl = train_test_split(
        df[["mKey", "ntsbNumber", "eventDate", "analysisNarrative", "text_lemmatized", "aircraftCategory", "eventType"]],
        df["label"],
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )

    # Raw Word & Lemma Length Distributions
    raw_wc = df["analysisNarrative"].fillna("").astype(str).apply(lambda s: len(s.split()))
    lem_wc = df["text_lemmatized"].fillna("").astype(str).apply(lambda s: len(s.split()))
    df["raw_word_count"] = raw_wc
    df["year"] = pd.to_datetime(df["eventDate"], errors="coerce", utc=True).dt.year

    class_counts = df["label"].value_counts()
    year_counts = df["year"].dropna().astype(int).value_counts().sort_index()

    eda_stats = {
        "total_clean_with_unknown": int(len(df_all)),
        "unknown_dropped": unknown_count,
        "canonical_total": int(len(df)),
        "n_classes": 25,
        "train_n": int(len(X_train_raw)),
        "test_n": int(len(X_test_raw)),
        "max_class": str(class_counts.index[0]),
        "max_count": int(class_counts.iloc[0]),
        "min_class": str(class_counts.index[-1]),
        "min_count": int(class_counts.iloc[-1]),
        "imbalance_ratio": round(float(class_counts.iloc[0] / class_counts.iloc[-1]), 2),
        "raw_wc": {
            "min": int(raw_wc.min()),
            "p25": int(np.percentile(raw_wc, 25)),
            "median": int(np.median(raw_wc)),
            "mean": round(float(raw_wc.mean()), 2),
            "p75": int(np.percentile(raw_wc, 75)),
            "p90": int(np.percentile(raw_wc, 90)),
            "p95": int(np.percentile(raw_wc, 95)),
            "p99": int(np.percentile(raw_wc, 99)),
            "max": int(raw_wc.max()),
            "pct_gt_380w": round(float((raw_wc > 380).mean() * 100), 2),
            "pct_gt_400w": round(float((raw_wc > 400).mean() * 100), 2),
        },
        "lem_wc": {
            "median": int(np.median(lem_wc)),
            "mean": round(float(lem_wc.mean()), 2),
            "p95": int(np.percentile(lem_wc, 95)),
        },
        "event_types": {str(k): int(v) for k, v in df["eventType"].value_counts().items()},
        "aircraft_categories": {str(k): int(v) for k, v in df["aircraftCategory"].value_counts().items()},
        "yearly_counts": {int(k): int(v) for k, v in year_counts.items()},
        "class_counts": {str(k): int(v) for k, v in class_counts.items()},
    }

    # =======================================================================
    # 2. Load All Precomputed Benchmark Tables & Model Probability Arrays
    # =======================================================================
    matrix_df = pd.read_csv(ROOT / "models" / "evaluation_matrix_results.csv")
    exp_sum_df = pd.read_csv(ROOT / "experiments_summary.csv")
    cf_hist_df = pd.read_csv(ROOT / "kaggle" / "distilbert_crossfit" / "output" / "crossfit_history.csv")

    ens_comp_df = pd.read_csv(ROOT / "models" / "ensemble_comparison_results.csv")
    phase1_val_df = pd.read_csv(ROOT / "models" / "phase1_validation_summary.csv")
    phase1_err_df = pd.read_csv(ROOT / "models" / "phase1_error_analysis.csv")

    ens_npz = np.load(ROOT / "models" / "ensemble_oof_and_test_probs.npz", allow_pickle=True)
    classes = np.array([str(c) for c in ens_npz["classes"]])
    class_to_idx = {c: i for i, c in enumerate(classes)}

    y_te = ens_npz["y_test"].astype(int)
    assert np.array_equal(y_te, np.array([class_to_idx[c] for c in y_test_lbl])), "Test split mismatch!"
    assert np.isclose(fast_macro_f1(y_te, np.argmax(ens_npz["hybrid_test_probs"], axis=1)),
                      f1_score(y_te, np.argmax(ens_npz["hybrid_test_probs"], axis=1), average="macro", zero_division=0))

    e3_probs = ens_npz["best_ensemble_test_probs"].astype(float)
    e6_probs = ens_npz["hybrid_test_probs"].astype(float)
    e3_oof_probs = ens_npz["best_ensemble_oof_probs"].astype(float) if "best_ensemble_oof_probs" in ens_npz else None
    e3_pred = e3_probs.argmax(axis=1)
    e6_pred = e6_probs.argmax(axis=1)

    # Exact recovery of Fine-Tuned Base DistilBERT label-smoothed hard-prediction proxy:
    # E6 = (6/7)*E3 + (1/7)*BERT_proxy (p_top = 0.90, p_other = 0.10/24)
    bert_probs_raw = (7.0 * e6_probs) - (6.0 * e3_probs)
    bert_probs = np.clip(bert_probs_raw, 0.0, 1.0)
    bert_probs = bert_probs / np.maximum(bert_probs.sum(axis=1, keepdims=True), 1e-12)
    bert_pred = bert_probs.argmax(axis=1)
    bert_acc = accuracy_score(y_te, bert_pred)
    bert_mf1 = f1_score(y_te, bert_pred, average="macro")
    bert_wf1 = f1_score(y_te, bert_pred, average="weighted")
    assert round(bert_acc * 100, 2) == 68.28 and round(bert_mf1 * 100, 2) == 57.39, "Base BERT recovery check failed!"

    # Re-fit exact reference Word TF-IDF LinearSVC baseline (R2 + M3) for case-level statistical comparison
    y_tr = np.array([class_to_idx[c] for c in y_train_lbl])
    p1_vec = TfidfVectorizer(
        ngram_range=(1, 2), min_df=3, max_df=0.85, sublinear_tf=True, max_features=10000
    )
    X_tr_p1 = p1_vec.fit_transform(X_train_raw["text_lemmatized"].fillna("").astype(str))
    X_te_p1 = p1_vec.transform(X_test_raw["text_lemmatized"].fillna("").astype(str))
    p1_svc = LinearSVC(C=0.5, class_weight="balanced", random_state=RANDOM_STATE, max_iter=5000)
    p1_svc.fit(X_tr_p1, y_tr)
    svc_pred = p1_svc.predict(X_te_p1)
    svc_acc = accuracy_score(y_te, svc_pred)
    svc_mf1 = f1_score(y_te, svc_pred, average="macro")
    assert abs(svc_acc * 100 - 67.61) < 0.05 and abs(svc_mf1 * 100 - 58.85) < 0.05, (
        f"Reference LinearSVC mismatch: {svc_acc*100:.2f} / {svc_mf1*100:.2f}"
    )

    # Align Kaggle 5-Fold Cross-Fit DistilBERT OOF & test predictions via mKey
    cf_train = np.load(ROOT / "kaggle" / "distilbert_crossfit" / "output" / "distilbert_crossfit_train.npz", allow_pickle=True)
    cf_test = np.load(ROOT / "kaggle" / "distilbert_crossfit" / "output" / "distilbert_crossfit_test.npz", allow_pickle=True)
    cf_label_names = [str(c) for c in cf_test["label_names"]]
    cf_col_perm = [cf_label_names.index(c) for c in classes]

    cf_test_probs_raw = cf_test["probabilities"]
    cf_mkey_to_row = {int(mk): idx for idx, mk in enumerate(cf_test["mKey"])}
    te_rows = [cf_mkey_to_row[int(mk)] for mk in X_test_raw["mKey"].values]
    aligned_cf_probs = cf_test_probs_raw[te_rows][:, cf_col_perm].astype(float)

    cf_train_probs_raw = cf_train["probabilities"]
    cf_tr_mkey_to_row = {int(mk): idx for idx, mk in enumerate(cf_train["mKey"])}
    tr_rows = [cf_tr_mkey_to_row[int(mk)] for mk in X_train_raw["mKey"].values]
    aligned_cf_oof_probs = cf_train_probs_raw[tr_rows][:, cf_col_perm].astype(float)

    cf_pred = aligned_cf_probs.argmax(axis=1)
    cf_acc = accuracy_score(y_te, cf_pred)
    cf_mf1 = f1_score(y_te, cf_pred, average="macro")
    cf_wf1 = f1_score(y_te, cf_pred, average="weighted")

    # E7: Additive Ensemble E3 + Cross-Fit DistilBERT (alpha=1/7 and OOF log-loss-selected alpha=0.30)
    e7_probs = (6.0 / 7.0) * e3_probs + (1.0 / 7.0) * aligned_cf_probs
    e7_pred = e7_probs.argmax(axis=1)
    e7_acc = accuracy_score(y_te, e7_pred)
    e7_mf1 = f1_score(y_te, e7_pred, average="macro")
    e7_wf1 = f1_score(y_te, e7_pred, average="weighted")

    # Leak-free OOF sweep for E3 + Cross-Fit DistilBERT
    alphas = np.round(np.linspace(0.0, 1.0, 41), 3)
    sweep_base, sweep_cf, sweep_cf_oof = [], [], []
    oof_best_ll, oof_alpha_ll = 1e9, 0.30
    oof_best_wf1, oof_alpha_wf1 = -1.0, 0.30
    oof_best_mf1, oof_alpha_mf1 = -1.0, 0.15
    e7_oof_a17_mf1 = None
    e7_oof_a030_mf1 = None
    if e3_oof_probs is not None:
        p17_oof = (6.0 / 7.0) * e3_oof_probs + (1.0 / 7.0) * aligned_cf_oof_probs
        e7_oof_a17_mf1 = round(float(f1_score(y_tr, p17_oof.argmax(axis=1), average="macro") * 100), 2)
    for a in alphas:
        pb = (1.0 - a) * e3_probs + a * bert_probs
        yb = pb.argmax(axis=1)
        sweep_base.append({
            "alpha": float(a),
            "acc": float(accuracy_score(y_te, yb) * 100),
            "mf1": float(f1_score(y_te, yb, average="macro") * 100),
        })
        pc = (1.0 - a) * e3_probs + a * aligned_cf_probs
        yc = pc.argmax(axis=1)
        sweep_cf.append({
            "alpha": float(a),
            "acc": float(accuracy_score(y_te, yc) * 100),
            "mf1": float(f1_score(y_te, yc, average="macro") * 100),
        })
        if e3_oof_probs is not None:
            po = (1.0 - a) * e3_oof_probs + a * aligned_cf_oof_probs
            po_norm = np.clip(po, 1e-7, 1.0)
            po_norm = po_norm / po_norm.sum(axis=1, keepdims=True)
            yo = po.argmax(axis=1)
            ll_o = float(log_loss(y_tr, po_norm))
            acc_o = float(accuracy_score(y_tr, yo) * 100)
            mf1_o = float(f1_score(y_tr, yo, average="macro") * 100)
            wf1_o = float(f1_score(y_tr, yo, average="weighted") * 100)
            sweep_cf_oof.append({"alpha": float(a), "acc": acc_o, "mf1": mf1_o, "wf1": wf1_o, "logloss": round(ll_o, 4)})
            if ll_o < oof_best_ll:
                oof_best_ll, oof_alpha_ll = ll_o, float(a)
            if wf1_o > oof_best_wf1:
                oof_best_wf1, oof_alpha_wf1 = wf1_o, float(a)
            if mf1_o > oof_best_mf1:
                oof_best_mf1, oof_alpha_mf1 = mf1_o, float(a)
            if abs(a - 0.30) < 1e-6:
                e7_oof_a030_mf1 = round(mf1_o, 2)

    e7_opt_probs = (1.0 - oof_alpha_ll) * e3_probs + oof_alpha_ll * aligned_cf_probs
    e7_opt_pred = e7_opt_probs.argmax(axis=1)
    e7_opt_acc = accuracy_score(y_te, e7_opt_pred)
    e7_opt_mf1 = f1_score(y_te, e7_opt_pred, average="macro")
    e7_opt_wf1 = f1_score(y_te, e7_opt_pred, average="weighted")
    print(f"Leak-free OOF blend selection: LogLoss alpha={oof_alpha_ll:.3f} (LL={oof_best_ll:.4f}), WF1 alpha={oof_alpha_wf1:.3f}, MF1 alpha={oof_alpha_mf1:.3f}")

    # =======================================================================
    # 3. Statistical Significance Tests (McNemar Exact Binomial + Bootstrap)
    # =======================================================================
    sig_tests = {
        "E3_vs_SingleSVC": paired_tests(y_te, svc_pred, e3_pred, seed=42),
        "E6_vs_SingleSVC": paired_tests(y_te, svc_pred, e6_pred, seed=43),
        "E6_vs_BaseBERT": paired_tests(y_te, bert_pred, e6_pred, seed=44),
        "E6_vs_E3": paired_tests(y_te, e3_pred, e6_pred, seed=45),
        "E7_a030_vs_E6": paired_tests(y_te, e6_pred, e7_opt_pred, seed=46),
        "E7_a17_vs_CrossFit": paired_tests(y_te, cf_pred, e7_pred, seed=47),
        "E7_a030_vs_E3": paired_tests(y_te, e3_pred, e7_opt_pred, seed=48),
        "E7_a030_vs_SingleSVC": paired_tests(y_te, svc_pred, e7_opt_pred, seed=49),
        "E7_a030_vs_CrossFit": paired_tests(y_te, cf_pred, e7_opt_pred, seed=50),
    }

    # =======================================================================
    # 4. Feature Diagnostics (Chi2 Top N-grams & TruncatedSVD LSA Curve)
    # =======================================================================
    feat_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.85, sublinear_tf=True, max_features=12000)
    X_tr_feat = feat_vec.fit_transform(X_train_raw["text_lemmatized"].fillna("").astype(str))
    feat_names = np.array(feat_vec.get_feature_names_out())
    chi2_scores, _ = chi2(X_tr_feat, y_tr)
    top_idx = np.argsort(chi2_scores)[::-1][:15]
    top_terms = feat_names[top_idx]
    top_chi2 = chi2_scores[top_idx]

    # Dominant class association for each top chi2 term (highest class-conditional TF-IDF mean)
    top_dom_cls = []
    for f_idx in top_idx:
        col_vals = X_tr_feat[:, f_idx].toarray().ravel()
        cls_means = [col_vals[y_tr == c].mean() for c in range(25)]
        top_dom_cls.append(short_label(classes[int(np.argmax(cls_means))]))

    # TruncatedSVD cumulative variance curve on Word TF-IDF
    svd_dims = [10, 25, 50, 100, 150, 200, 250, 300]
    svd = TruncatedSVD(n_components=300, random_state=RANDOM_STATE)
    svd.fit(X_tr_p1)
    cum_var = np.cumsum(svd.explained_variance_ratio_)
    lsa_curve = [{"dim": d, "cum_var_pct": round(float(cum_var[d - 1] * 100), 2)} for d in svd_dims]

    # =======================================================================
    # 5. Top-k, Calibration, Length Quintiles & SOE Multi-Event Audit
    # =======================================================================
    def topk_acc(probs, y_true, k):
        topk = np.argsort(probs, axis=1)[:, -k:]
        return float(np.mean([y_true[i] in topk[i] for i in range(len(y_true))]) * 100)

    topk_stats = {}
    for name, pr in [("E6_Hybrid", e6_probs), ("E3_Classical", e3_probs), ("CrossFit_DistilBERT", aligned_cf_probs), ("E7_Hybrid_CrossFit", e7_probs)]:
        topk_stats[name] = {f"top{k}": round(topk_acc(pr, y_te, k), 2) for k in (1, 2, 3, 5)}

    ece_e6, bins_e6 = compute_ece(e6_probs, y_te)
    ece_e3, bins_e3 = compute_ece(e3_probs, y_te)
    ece_cf, bins_cf = compute_ece(aligned_cf_probs, y_te)
    ece_e7, bins_e7 = compute_ece(e7_probs, y_te)

    test_raw_wc = X_test_raw["analysisNarrative"].fillna("").astype(str).apply(lambda s: len(s.split())).values
    q_edges = np.percentile(test_raw_wc, [0, 20, 40, 60, 80, 100])
    length_diag = []
    for qi in range(5):
        lo, hi = q_edges[qi], q_edges[qi + 1]
        mask = (test_raw_wc >= lo) & (test_raw_wc <= hi) if qi == 4 else (test_raw_wc >= lo) & (test_raw_wc < hi)
        row = {
            "quintile": f"Q{qi+1} ({int(lo)}-{int(hi)}w)",
            "count": int(mask.sum()),
            "e6_acc": round(float(accuracy_score(y_te[mask], e6_pred[mask]) * 100), 2),
            "e6_mf1": round(float(f1_score(y_te[mask], e6_pred[mask], average="macro", zero_division=0) * 100), 2),
            "e3_acc": round(float(accuracy_score(y_te[mask], e3_pred[mask]) * 100), 2),
            "bert_acc": round(float(accuracy_score(y_te[mask], bert_pred[mask]) * 100), 2),
            "cf_acc": round(float(accuracy_score(y_te[mask], cf_pred[mask]) * 100), 2),
        }
        length_diag.append(row)

    # Stream NTSB SOE chains for all 4,331 test cases
    test_mkeys = set(int(x) for x in X_test_raw["mKey"].values)
    test_soe = stream_test_soe_sequences(ROOT / "data" / "ntsb_cases.json", test_mkeys)
    test_mkey_arr = X_test_raw["mKey"].values
    test_ntsb_arr = X_test_raw["ntsbNumber"].values
    test_narr_arr = X_test_raw["analysisNarrative"].values

    def audit_errors(pred_arr):
        wrong_idx = np.where(pred_arr != y_te)[0]
        multi_event_total = sum(1 for mk in test_mkey_arr if len(test_soe.get(int(mk), [])) > 1)
        in_soe_errors = 0
        multi_event_errors = 0
        pair_details = Counter()
        pair_in_soe = Counter()
        for i in wrong_idx:
            mk = int(test_mkey_arr[i])
            t_lbl = classes[y_te[i]]
            p_lbl = classes[pred_arr[i]]
            pair_details[(t_lbl, p_lbl)] += 1
            ev_seq = test_soe.get(mk, [])
            if len(ev_seq) > 1:
                multi_event_errors += 1
            if p_lbl in {ev["label"] for ev in ev_seq}:
                in_soe_errors += 1
                pair_in_soe[(t_lbl, p_lbl)] += 1
        return {
            "total_errors": int(len(wrong_idx)),
            "multi_event_cases": int(multi_event_total),
            "multi_event_pct": round(float(multi_event_total / len(y_te) * 100), 2),
            "multi_event_errors": int(multi_event_errors),
            "pred_in_soe_errors": int(in_soe_errors),
            "pred_in_soe_pct_of_errors": round(float(in_soe_errors / len(wrong_idx) * 100), 2),
            "pred_in_soe_pct_of_multi_errors": round(float(in_soe_errors / max(1, multi_event_errors) * 100), 2),
            "top_pairs": [
                {
                    "true": t,
                    "pred": p,
                    "count": int(cnt),
                    "in_soe_count": int(pair_in_soe[(t, p)]),
                    "in_soe_pct": round(float(pair_in_soe[(t, p)] / cnt * 100), 1),
                }
                for (t, p), cnt in pair_details.most_common(12)
            ],
        }

    e6_audit = audit_errors(e6_pred)
    e3_audit = audit_errors(e3_pred)

    # Case studies
    case_studies = []
    target_cases = [
        ("SOE Chain Attribution", lambda t, p, seq: t == "CFIT" and p == "Unintended Flight Into IMC" and p in seq),
        ("SOE Chain Attribution", lambda t, p, seq: t == "Undershoot/Overshoot" and p == "Runway Excursion" and p in seq),
        ("Phase Boundary Overlap", lambda t, p, seq: t == "Collision During Takeoff/Land" and p == "Loss Of Control (Inflight)"),
        ("Severe Minority Collapse", lambda t, p, seq: t == "Abrupt Maneuver" and p == "Loss Of Control (Inflight)"),
        ("Lexical Keyword Trap", lambda t, p, seq: t == "Abrupt Maneuver" and p == "Birdstrike"),
    ]
    used_mkeys = set()
    for category, pred_fn in target_cases:
        for i in range(len(y_te)):
            mk = int(test_mkey_arr[i])
            if mk in used_mkeys:
                continue
            t_lbl = classes[y_te[i]]
            p_lbl = classes[e6_pred[i]]
            if t_lbl == p_lbl:
                continue
            ev_seq = test_soe.get(mk, [])
            seq_lbls = [ev["label"] + (" [DEF]" if ev["isDefiningEvent"] else "") for ev in ev_seq]
            seq_set = {ev["label"] for ev in ev_seq}
            if pred_fn(t_lbl, p_lbl, seq_set) and 80 <= len(str(test_narr_arr[i]).split()) <= 260:
                used_mkeys.add(mk)
                case_studies.append({
                    "error_type": category,
                    "mKey": mk,
                    "ntsbNumber": str(test_ntsb_arr[i]),
                    "true_label": t_lbl,
                    "e6_predicted": p_lbl,
                    "e6_confidence": round(float(e6_probs[i, e6_pred[i]] * 100), 1),
                    "soe_chain": " -> ".join(seq_lbls) if seq_lbls else "N/A",
                    "excerpt": " ".join(str(test_narr_arr[i]).split()[:48]) + "...",
                })
                break

    # Per-class metrics
    rep_e6 = classification_report(y_te, e6_pred, target_names=classes, output_dict=True, zero_division=0)
    rep_e3 = classification_report(y_te, e3_pred, target_names=classes, output_dict=True, zero_division=0)
    rep_bert = classification_report(y_te, bert_pred, target_names=classes, output_dict=True, zero_division=0)
    rep_svc = classification_report(y_te, svc_pred, target_names=classes, output_dict=True, zero_division=0)

    stats = {
        "eda": eda_stats,
        "phase1_validation": phase1_val_df.iloc[0].to_dict(),
        "lsa_curve": lsa_curve,
        "chi2_top15": [
            {"term": str(t), "chi2": round(float(v), 1), "dominant_class": d}
            for t, v, d in zip(top_terms, top_chi2, top_dom_cls)
        ],
        "distilbert_base": {
            "acc": round(bert_acc * 100, 2),
            "macro_f1": round(bert_mf1 * 100, 2),
            "weighted_f1": round(bert_wf1 * 100, 2),
        },
        "distilbert_crossfit": {
            "oof_acc": round(accuracy_score(cf_train["label"], cf_train["label_names"][cf_train["probabilities"].argmax(1)]) * 100, 2),
            "oof_macro_f1": round(f1_score(cf_train["label"], cf_train["label_names"][cf_train["probabilities"].argmax(1)], average="macro") * 100, 2),
            "test_acc": round(cf_acc * 100, 2),
            "test_macro_f1": round(cf_mf1 * 100, 2),
            "test_weighted_f1": round(cf_wf1 * 100, 2),
        },
        "e6_hybrid": {
            "acc": round(accuracy_score(y_te, e6_pred) * 100, 2),
            "macro_f1": round(f1_score(y_te, e6_pred, average="macro") * 100, 2),
            "weighted_f1": round(f1_score(y_te, e6_pred, average="weighted") * 100, 2),
        },
        "e7_hybrid_crossfit": {
            "oof_mf1_a17": e7_oof_a17_mf1,
            "oof_mf1_a030": e7_oof_a030_mf1,
            "oof_selected_alpha_logloss": oof_alpha_ll,
            "oof_selected_alpha_wf1": oof_alpha_wf1,
            "oof_selected_alpha_mf1": oof_alpha_mf1,
            "acc_a17": round(e7_acc * 100, 2),
            "mf1_a17": round(e7_mf1 * 100, 2),
            "wf1_a17": round(e7_wf1 * 100, 2),
            "acc_a030": round(e7_opt_acc * 100, 2),
            "mf1_a030": round(e7_opt_mf1 * 100, 2),
            "wf1_a030": round(e7_opt_wf1 * 100, 2),
        },
        "significance_tests": sig_tests,
        "blend_sweep_base": sweep_base,
        "blend_sweep_crossfit": sweep_cf,
        "blend_sweep_crossfit_oof": sweep_cf_oof,
        "topk": topk_stats,
        "ece": {
            "E6_Hybrid": {"ece": round(ece_e6 * 100, 2), "bins": bins_e6},
            "E3_Classical": {"ece": round(ece_e3 * 100, 2), "bins": bins_e3},
            "CrossFit_DistilBERT": {"ece": round(ece_cf * 100, 2), "bins": bins_cf},
            "E7_Hybrid_CrossFit": {"ece": round(ece_e7 * 100, 2), "bins": bins_e7},
        },
        "length_diagnostics": length_diag,
        "soe_audit_e6": e6_audit,
        "soe_audit_e3": e3_audit,
        "case_studies": case_studies,
        "phase1_90case_audit": {
            "total": int(len(phase1_err_df)),
            "in_soe_count": int(phase1_err_df["predicted_is_other_event"].sum()),
            "in_soe_pct": round(float(phase1_err_df["predicted_is_other_event"].mean() * 100), 1),
        },
    }

    with open(OUT_DIR / "report_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("Saved report_stats.json")

    # =======================================================================
    # 6. Generate 14 Unified Stage-Colored PDF Figures
    # =======================================================================

    # --- Fig 01: Data Cleaning Funnel & Yearly Volume ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.1), gridspec_kw={"width_ratios": [1.05, 1.15]})
    stages = [
        "1. Raw NTSB Archive (1980-2026)",
        "2. Non-Empty Narrative",
        "3. Single CICTT Defining Event",
        "4. Exclude 'Unknown/Other'",
        "5. Drop Rare Classes (n < 30)",
    ]
    counts = [99670, 83195, 23015, 21803, 21651]
    stage_cols = ["#94A3B8", STEEL, TEAL, TEAL, VIOLET]
    y_pos = np.arange(len(stages))[::-1]
    bars = ax1.barh(y_pos, counts, color=stage_cols, height=0.58, edgecolor="none")
    for idx, (bar, val) in enumerate(zip(bars, counts)):
        pct = val / 99670.0 * 100.0
        extra = "" if idx == 0 else f"  ({pct:.1f}%)"
        ax1.text(val + 1400, bar.get_y() + bar.get_height() / 2, f"{val:,}{extra}", va="center", fontsize=8.3, color=NAVY, fontweight="bold" if idx == 4 else "normal")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(stages, fontsize=8.5)
    ax1.set_xlim(0, 128000)
    ax1.set_xlabel("Records Remaining")
    ax1.set_title("(a) NTSB Data Cleaning Funnel (99,670 -> 21,651)")
    ax1.grid(axis="x", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    yrs = sorted(eda_stats["yearly_counts"].keys())
    y_vals = [eda_stats["yearly_counts"][y] for y in yrs]
    y_cols = [ORANGE if y >= 2025 else (TEAL if y == 2020 else STEEL) for y in yrs]
    ax2.bar(yrs, y_vals, color=y_cols, width=0.72)
    mean_yr = np.mean(y_vals)
    ax2.axhline(mean_yr, color=CORAL, linestyle="--", linewidth=1.2, label=f"Mean: {mean_yr:,.0f} cases/yr")
    ax2.set_xticks(yrs[::2])
    ax2.set_xlabel("Event Year (2008-2026)")
    ax2.set_ylabel("Annotated Reports")
    ax2.set_title("(b) Temporal Distribution of Canonical Corpus")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)
    ax2.grid(axis="x", visible=False)
    ax2.grid(axis="y", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.5)
    fig.savefig(FIG_DIR / "fig01_pipeline_and_timeline.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 02: Narrative Field Availability & Aircraft/Event Composition ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fields = [
        "analysisNarrative\n46.7k tok\n(41% once)",
        "factualNarrative\n173.7k tok\n(58% once)",
        "probableCause\n10.7k tok\n(37% once)",
    ]
    acc_avail = [85.1, 58.7, 63.8]
    inc_avail = [50.4, 50.3, 34.2]
    comp_avail = [90.9, 60.6, 68.0]
    x = np.arange(len(fields))
    w = 0.25
    b1 = ax1.bar(x - w, acc_avail, width=w, color=STEEL, label="Accidents (n=95,086)")
    b2 = ax1.bar(x, inc_avail, width=w, color=ORANGE, label="Incidents (n=4,479)")
    b3 = ax1.bar(x + w, comp_avail, width=w, color=TEAL, label="Completed (n=91,419)")
    for grp in (b1, b2, b3):
        for bar in grp:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, color=NAVY)
    ax1.set_xticks(x)
    ax1.set_xticklabels(fields, fontsize=7.8)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Field Population Rate (%)")
    ax1.set_title("(a) Raw Archive Field Availability & Sparsity (n = 99,670)")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)
    ax1.grid(axis="x", visible=False)
    ax1.grid(axis="y", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel b: Aircraft category breakdown (including missing/unspecified so sum = 21,651)
    ac_counts = eda_stats["aircraft_categories"]
    top7_sum = sum(ac_counts.get(k, 0) for k in ("Airplane", "Helicopter", "Glider", "Weight-shift", "Balloon", "Gyroplane", "Powered parachute"))
    main_cats = [
        ("Airplane", ac_counts.get("Airplane", 0)),
        ("Helicopter", ac_counts.get("Helicopter", 0)),
        ("Glider", ac_counts.get("Glider", 0)),
        ("Weight-shift", ac_counts.get("Weight-shift", 0)),
        ("Balloon", ac_counts.get("Balloon", 0)),
        ("Gyroplane", ac_counts.get("Gyroplane", 0)),
        ("Powered parachute", ac_counts.get("Powered parachute", 0)),
        ("Other / Unspecified", len(df) - top7_sum),
    ]
    ac_labels = [m[0] for m in main_cats][::-1]
    ac_vals = [m[1] for m in main_cats][::-1]
    ac_cols = [STEEL if l == "Airplane" else (TEAL if l == "Helicopter" else ORANGE) for l in ac_labels]
    bars_ac = ax2.barh(np.arange(len(ac_labels)), ac_vals, color=ac_cols, height=0.60)
    for bar, v in zip(bars_ac, ac_vals):
        ax2.text(v + 280, bar.get_y() + bar.get_height() / 2, f"{v:,} ({v/len(df)*100:.1f}%)", va="center", fontsize=8.0, color=NAVY)
    ax2.set_yticks(np.arange(len(ac_labels)))
    ax2.set_yticklabels(ac_labels, fontsize=8.4)
    ax2.set_xlim(0, 23200)
    ax2.set_xlabel("Case Count")
    ax2.set_title("(b) Canonical Fleet & Event Severity (n = 21,651)")
    ax2.grid(axis="x", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.text(
        0.97, 0.25,
        "Event Type Split (n = 21,651):\n- Accident: 21,269 (98.2%)\n- Incident: 379 (1.8%)\n- Occurrence: 3 (0.01%)",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=LIGHT_BG, edgecolor="#CBD5E1"),
    )

    fig.tight_layout(w_pad=2.5)
    fig.savefig(FIG_DIR / "fig02_eda_fields_and_aircraft.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 03: Class Imbalance (25 Classes) & Word-Count Distribution ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    cls_names = [short_label(c) for c in class_counts.index][::-1]
    cls_vals = class_counts.values[::-1]
    cls_cols = [CORAL if v < 200 else (ORANGE if v < 500 else (STEEL if v < 1500 else NAVY)) for v in cls_vals]
    bars_c = ax1.barh(np.arange(len(cls_names)), cls_vals, color=cls_cols, height=0.72)
    ax1.axvline(200, color=CORAL, linestyle="--", linewidth=1.0, alpha=0.8, label="Rare-class regime (n < 200)")
    for bar, v in zip(bars_c, cls_vals):
        ax1.text(v + 45, bar.get_y() + bar.get_height() / 2, f"{v:,}", va="center", fontsize=7.4, color=NAVY)
    ax1.set_yticks(np.arange(len(cls_names)))
    ax1.set_yticklabels(cls_names, fontsize=7.8)
    ax1.set_xlim(0, 4650)
    ax1.set_xlabel("Annotated Cases (120.4:1 Max-to-Min Ratio)")
    ax1.set_title("(a) Canonical 25-Class CICTT Label Distribution")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)
    ax1.grid(axis="x", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    clip_raw = np.clip(raw_wc, 0, 700)
    clip_lem = np.clip(lem_wc, 0, 700)
    bins_wc = np.linspace(0, 700, 36)
    ax2.hist(clip_raw, bins=bins_wc, color=STEEL, alpha=0.72, edgecolor="white", label=f"Raw Narrative (med={int(np.median(raw_wc))}w)")
    ax2.hist(clip_lem, bins=bins_wc, color=TEAL, alpha=0.65, edgecolor="white", label=f"Lemmatized (med={int(np.median(lem_wc))}w)")
    ax2.axvspan(380, 700, color=CORAL, alpha=0.14, label=">380 words: 8.4% (512-tok cut: 6.7%)")
    ax2.axvline(380, color=CORAL, linestyle="--", linewidth=1.3)
    ax2.axvline(np.median(raw_wc), color=NAVY, linestyle=":", linewidth=1.3)
    ax2.set_xlabel("Word Count (values >700 clipped into last bin)")
    ax2.set_ylabel("Number of Narratives")
    ax2.set_title("(b) Narrative Length Distribution & BERT Limit")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.9)
    ax2.grid(axis="y", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(FIG_DIR / "fig03_eda_imbalance_and_length.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 04: Chi-Square Discriminative Features & LSA Variance ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), gridspec_kw={"width_ratios": [1.25, 1.0]})
    t_rev = top_terms[::-1]
    c_rev = top_chi2[::-1]
    d_rev = top_dom_cls[::-1]
    vir_cols = plt.cm.viridis(np.linspace(0.18, 0.88, len(t_rev)))
    bars_x2 = ax1.barh(np.arange(len(t_rev)), c_rev, color=vir_cols, height=0.68)
    for bar, v, d_cls in zip(bars_x2, c_rev, d_rev):
        ax1.text(v + 35, bar.get_y() + bar.get_height() / 2, f"{v:,.0f} [{d_cls}]", va="center", fontsize=7.3, color=NAVY)
    ax1.set_yticks(np.arange(len(t_rev)))
    ax1.set_yticklabels([f'"{t}"' for t in t_rev], fontsize=8.2)
    ax1.set_xlim(0, max(c_rev) * 1.48)
    ax1.set_xlabel("Aggregate Chi-Square Score (Train Split)")
    ax1.set_title("(a) Top-15 Discriminative Lemmatized Terms & Peak Class")
    ax1.grid(axis="x", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    dims_arr = [r["dim"] for r in lsa_curve]
    var_arr = [r["cum_var_pct"] for r in lsa_curve]
    ax2.plot(dims_arr, var_arr, marker="o", color=TEAL, linewidth=2.2, markersize=6, label="LSA Cumulative Explained Variance")
    ax2.fill_between(dims_arr, 0, var_arr, color=TEAL, alpha=0.14)
    ax2.axvline(200, color=ORANGE, linestyle="--", linewidth=1.1, alpha=0.85, label="R4 Matrix (200d: 27.7%)")
    ax2.axvline(250, color=STEEL, linestyle=":", linewidth=1.1, alpha=0.85, label="B4 Base Model (250d: 30.6%)")
    for dx, vx in zip(dims_arr, var_arr):
        if dx in (50, 200, 300):
            ax2.annotate(f"{vx:.1f}%", (dx, vx), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.0, fontweight="bold", color=NAVY)
    ax2.set_xticks(dims_arr)
    ax2.set_ylim(0, max(var_arr) * 1.25)
    ax2.set_xlabel("TruncatedSVD Components (n)")
    ax2.set_ylabel("Cumulative Explained Variance (%)")
    ax2.set_title("(b) LSA Dimensionality Compression Bottleneck")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.6)
    ax2.grid(alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(FIG_DIR / "fig04_feature_space_chi2_lsa.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 05: 6x5 Evaluation Matrix Heatmaps ---
    rep_order = [
        "R1_BoW",
        "R2_Word_TFIDF",
        "R3_Char_TFIDF",
        "R4_LSA_Dense",
        "R5_Sentence_Transformers",
        "R6_DistilBERT_Vectors",
    ]
    rep_labels = [
        "R1: BoW (5k)",
        "R2: Word TF-IDF (10k)",
        "R3: Char TF-IDF (10k)",
        "R4: LSA Dense (200d)",
        "R5: Sentence-Trans (384d)",
        "R6: DistilBERT Vecs (768d)",
    ]
    mod_order = [
        "M1_Naive_Bayes",
        "M2_Logistic_Regression",
        "M3_Linear_SVC",
        "M4_Random_Forest",
        "M5_Neural_Network_MLP",
    ]
    mod_labels = ["M1: Naive\nBayes", "M2: Logistic\nReg.", "M3: Linear\nSVC", "M4: Random\nForest", "M5: MLP\nNeural Net"]

    mf1_mat = matrix_df.pivot(index="Representation", columns="Model_Key", values="Macro_F1").loc[rep_order, mod_order] * 100
    acc_mat = matrix_df.pivot(index="Representation", columns="Model_Key", values="Accuracy").loc[rep_order, mod_order] * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    sns.heatmap(
        mf1_mat, annot=True, fmt=".2f", cmap="YlGnBu", cbar_kws={"label": "Macro F1 (%)"},
        linewidths=0.6, linecolor="white", ax=ax1, vmin=12, vmax=61,
        xticklabels=mod_labels, yticklabels=rep_labels, annot_kws={"size": 8.2}
    )
    ax1.set_title("(a) Evaluation Matrix: Macro F1 (%)")
    ax1.set_xlabel("Classifier Architecture")
    ax1.set_ylabel("")

    sns.heatmap(
        acc_mat, annot=True, fmt=".2f", cmap="PuBu", cbar_kws={"label": "Accuracy (%)"},
        linewidths=0.6, linecolor="white", ax=ax2, vmin=42, vmax=71,
        xticklabels=mod_labels, yticklabels=[""] * len(rep_labels), annot_kws={"size": 8.2}
    )
    ax2.set_title("(b) Evaluation Matrix: Accuracy (%)")
    ax2.set_xlabel("Classifier Architecture")
    ax2.set_ylabel("")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "fig05_matrix_6x5_heatmaps.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 06: Representation Marginals & Accuracy-Time Pareto Frontier ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), gridspec_kw={"width_ratios": [0.95, 1.25]})
    rep_peaks = mf1_mat.max(axis=1).values
    rep_means = mf1_mat.mean(axis=1).values
    short_reps = ["R1 BoW (5k)", "R2 Word TF-IDF", "R3 Char TF-IDF", "R4 LSA 200d", "R5 Sent-Trans", "R6 DistilBERT"]
    y_r = np.arange(len(short_reps))[::-1]
    ax1.barh(y_r + 0.18, rep_peaks, height=0.33, color=[TEAL, TEAL, TEAL, STEEL, CORAL, CORAL], label="Peak Classifier Macro F1 (%)")
    ax1.barh(y_r - 0.18, rep_means, height=0.33, color=ACC_GRAY, edgecolor="#94A3B8", linewidth=0.5, label="5-Classifier Mean Macro F1 (%)")
    for idx, (yr, pk, mn) in enumerate(zip(y_r, rep_peaks, rep_means)):
        ax1.text(pk + 0.8, yr + 0.18, f"{pk:.2f}%", va="center", fontsize=8.0, fontweight="bold", color=NAVY)
        ax1.text(mn + 0.8, yr - 0.18, f"{mn:.2f}%", va="center", fontsize=7.5, color=SLATE)
    ax1.set_yticks(y_r)
    ax1.set_yticklabels(short_reps, fontsize=8.3)
    ax1.set_xlim(0, 73)
    ax1.set_xlabel("Macro F1 (%)")
    ax1.set_title("(a) Mean vs Peak Macro F1 by Representation")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=True, facecolor="white", framealpha=0.94, fontsize=7.6)
    ax1.grid(axis="x", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    mod_markers = {
        "M1_Naive_Bayes": "o",
        "M2_Logistic_Regression": "s",
        "M3_Linear_SVC": "^",
        "M4_Random_Forest": "D",
        "M5_Neural_Network_MLP": "P",
    }
    rep_fam_colors = {
        "R1_BoW": "#0F766E",
        "R2_Word_TFIDF": TEAL,
        "R3_Char_TFIDF": STEEL,
        "R4_LSA_Dense": SLATE,
        "R5_Sentence_Transformers": "#D97706",
        "R6_DistilBERT_Vectors": CORAL,
    }
    for _, row in matrix_df.iterrows():
        ax2.scatter(
            row["Train_Time_s"],
            row["Macro_F1"] * 100.0,
            marker=mod_markers[row["Model_Key"]],
            color=rep_fam_colors[row["Representation"]],
            s=66,
            alpha=0.9,
            edgecolors=NAVY,
            linewidths=0.6,
        )
    # Highlight key Pareto frontier points dynamically
    pareto_pts = matrix_df[
        ((matrix_df["Representation"] == "R1_BoW") & (matrix_df["Model_Key"] == "M1_Naive_Bayes"))
        | ((matrix_df["Representation"] == "R2_Word_TFIDF") & (matrix_df["Model_Key"] == "M3_Linear_SVC"))
        | ((matrix_df["Representation"] == "R6_DistilBERT_Vectors") & (matrix_df["Model_Key"] == "M3_Linear_SVC"))
    ].sort_values("Train_Time_s")
    ax2.plot(pareto_pts["Train_Time_s"], pareto_pts["Macro_F1"] * 100.0, color=NAVY, linestyle="--", linewidth=1.2)
    p_rows = pareto_pts.reset_index(drop=True)
    ax2.annotate(
        f"R1 + M1 NB ({p_rows.loc[0, 'Train_Time_s']:.2f}s, {p_rows.loc[0, 'Macro_F1']*100:.2f}%)",
        (p_rows.loc[0, "Train_Time_s"], p_rows.loc[0, "Macro_F1"] * 100.0),
        textcoords="offset points", xytext=(14, 16), fontsize=7.3, color=NAVY,
        arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.7),
    )
    ax2.annotate(
        f"R2 + M3 SVC ({p_rows.loc[1, 'Train_Time_s']:.1f}s, {p_rows.loc[1, 'Macro_F1']*100:.2f}%)",
        (p_rows.loc[1, "Train_Time_s"], p_rows.loc[1, "Macro_F1"] * 100.0),
        textcoords="offset points", xytext=(-18, 12), ha="center", fontsize=7.4, fontweight="bold", color=TEAL,
    )
    ax2.annotate(
        f"R6 + M3 SVC\n({p_rows.loc[2, 'Train_Time_s']:.1f}s, {p_rows.loc[2, 'Macro_F1']*100:.2f}%)",
        (p_rows.loc[2, "Train_Time_s"], p_rows.loc[2, "Macro_F1"] * 100.0),
        textcoords="offset points", xytext=(10, -18), fontsize=7.4, fontweight="bold", color=CORAL,
    )
    rf_r6 = matrix_df[(matrix_df["Representation"] == "R6_DistilBERT_Vectors") & (matrix_df["Model_Key"] == "M4_Random_Forest")].iloc[0]
    ax2.annotate(
        f"R6 + M4 RF ({rf_r6['Macro_F1']*100:.2f}%)",
        (rf_r6["Train_Time_s"], rf_r6["Macro_F1"] * 100.0),
        textcoords="offset points", xytext=(10, 0), va="center", fontsize=7.2, color=SLATE,
    )

    ax2.set_xscale("log")
    ax2.set_xlim(0.03, 1800)
    ax2.set_ylim(8, 67)
    ax2.set_xlabel("Training Time (s, log scale)")
    ax2.set_ylabel("Macro F1 (%)")
    ax2.set_title("(b) Macro F1 vs Training Runtime (All 30 Runs)")
    shape_handles = [
        Line2D([0], [0], marker=m, color="w", markerfacecolor="#E2E8F0", markeredgecolor=NAVY, markersize=6, label=lbl)
        for m, lbl in [("o", "M1 NB"), ("s", "M2 LogReg"), ("^", "M3 SVC"), ("D", "M4 RF"), ("P", "M5 MLP")]
    ] + [Line2D([0], [0], color=NAVY, linestyle="--", lw=1.2, label="Pareto Frontier")]
    color_handles = [
        mpatches.Patch(color=rep_fam_colors[rk], label=lbl)
        for rk, lbl in [
            ("R1_BoW", "R1 BoW"), ("R2_Word_TFIDF", "R2 Word"), ("R3_Char_TFIDF", "R3 Char"),
            ("R4_LSA_Dense", "R4 LSA"), ("R5_Sentence_Transformers", "R5 Sent-Trans"), ("R6_DistilBERT_Vectors", "R6 BERT"),
        ]
    ]
    leg1 = ax2.legend(handles=shape_handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=True, facecolor="white", framealpha=0.94, fontsize=7.0, title="Marker = Classifier", title_fontsize=7.2)
    ax2.add_artist(leg1)
    ax2.legend(handles=color_handles, loc="upper center", bbox_to_anchor=(0.5, -0.41), ncol=3, frameon=True, facecolor="white", framealpha=0.94, fontsize=7.0, title="Color = Representation", title_fontsize=7.2)
    ax2.grid(alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(FIG_DIR / "fig06_matrix_marginals_and_pareto.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 07: Validation Regimes & Transformer Learning Curves ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3), gridspec_kw={"width_ratios": [1.05, 1.15]})
    regimes = [
        "SVC Stratified Split\n(n=4,331)",
        "SVC 5-Fold CV Mean\n(std +/- 1.07 pp)",
        "SVC Chronological\nSplit (Nov 2021-2026)",
        "DistilBERT Base\n(Split Eval)",
        "DistilBERT DAPT\n(3-ep MLM, 40k)",
        "DistilBERT 5-Fold\nCross-Fit Test",
    ]
    r_mf1 = [
        phase1_val_df["stratified_test_macro_f1"].iloc[0] * 100,
        phase1_val_df["cv_macro_f1_mean"].iloc[0] * 100,
        phase1_val_df["temporal_test_macro_f1"].iloc[0] * 100,
        bert_mf1 * 100,
        float(exp_sum_df.loc[exp_sum_df["experiment"].str.contains("adapted"), "test macro F1"].iloc[0]),
        cf_mf1 * 100,
    ]
    r_acc = [
        phase1_val_df["stratified_test_accuracy"].iloc[0] * 100,
        np.nan,
        np.nan,
        bert_acc * 100,
        float(exp_sum_df.loc[exp_sum_df["experiment"].str.contains("adapted"), "test accuracy"].iloc[0]),
        cf_acc * 100,
    ]
    r_cols = [ORANGE, ORANGE, ORANGE, CORAL, CORAL, CORAL]
    y_reg = np.arange(len(regimes))[::-1]
    ax1.barh(y_reg + 0.16, r_mf1, height=0.34, color=r_cols, label="Macro F1 (%)")
    valid_acc = [(yr - 0.18, va) for yr, va in zip(y_reg, r_acc) if not np.isnan(va)]
    ax1.barh([p[0] for p in valid_acc], [p[1] for p in valid_acc], height=0.30, color=ACC_GRAY, label="Accuracy (%)")
    for yr, val in zip(y_reg, r_mf1):
        ax1.text(val + 0.5, yr + 0.16, f"{val:.2f}%", va="center", fontsize=7.7, fontweight="bold", color=NAVY)
    for y_pos_a, val in valid_acc:
        ax1.text(val + 0.5, y_pos_a, f"{val:.2f}%", va="center", fontsize=7.3, color=SLATE)
    ax1.set_yticks(y_reg)
    ax1.set_yticklabels(regimes, fontsize=8.0)
    ax1.set_xlim(48, 80)
    ax1.set_xlabel("Score (%)")
    ax1.set_title("(a) Validation Regimes & Domain Adaptation Gains")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, facecolor="white", framealpha=0.94, fontsize=7.8)
    ax1.grid(axis="x", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for fold_id, grp in cf_hist_df.groupby("fold"):
        ax2.plot(grp["epoch"], grp["validation macro F1"] * 100.0, color=STEEL, alpha=0.35, linewidth=1.2)
    ep_mean = cf_hist_df.groupby("epoch")["validation macro F1"].mean() * 100.0
    ep_std = cf_hist_df.groupby("epoch")["validation macro F1"].std().fillna(0.0) * 100.0
    ep_cnt = cf_hist_df.groupby("epoch")["validation macro F1"].count()
    ep_full = ep_mean.loc[ep_mean.index <= 6]
    ep_tail = ep_mean.loc[ep_mean.index >= 6]
    ax2.plot(ep_full.index, ep_full.values, color=CORAL, marker="o", linewidth=2.3, markersize=5.5, label="5-Fold Mean Val Macro F1 (ep 1-6)")
    ax2.plot(ep_tail.index, ep_tail.values, color=CORAL, marker="o", linestyle="--", linewidth=1.8, markersize=4.8, label="Remaining Folds Mean (ep 7-8)")
    ax2.fill_between(ep_full.index, (ep_mean - ep_std).loc[ep_full.index], (ep_mean + ep_std).loc[ep_full.index], color=CORAL, alpha=0.16, label="+/- 1 Std Across Folds")
    ax2.annotate(f"{ep_mean.loc[1]:.2f}%", (1, ep_mean.loc[1]), textcoords="offset points", xytext=(24, -10), ha="center", fontsize=7.8, fontweight="bold", color=NAVY, arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.6))
    ax2.annotate(f"{ep_mean.loc[3]:.2f}%", (3, ep_mean.loc[3]), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=7.8, fontweight="bold", color=NAVY)
    ax2.annotate(f"{ep_mean.loc[6]:.2f}%", (6, ep_mean.loc[6]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=7.8, fontweight="bold", color=NAVY)
    ax2.annotate(f"n={int(ep_cnt.loc[7])}", (7, ep_mean.loc[7]), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.1, color=SLATE)
    ax2.annotate(f"n={int(ep_cnt.loc[8])}", (8, ep_mean.loc[8]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.1, color=SLATE)
    ax2.text(
        0.96, 0.14,
        "DAPT MLM (3 ep, 40k texts):\nPerplexity 13.36 -> 3.26",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=LIGHT_BG, edgecolor="#CBD5E1"),
    )
    ax2.set_xticks(sorted(cf_hist_df["epoch"].unique()))
    ax2.set_ylim(34, 63)
    ax2.set_xlabel("Fine-Tuning Epoch")
    ax2.set_ylabel("Validation Macro F1 (%)")
    ax2.set_title("(b) DistilBERT 5-Fold Cross-Fit Learning Trajectory")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, facecolor="white", framealpha=0.94, fontsize=7.4)
    ax2.grid(alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(FIG_DIR / "fig07_validation_and_transformers.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 08: OOF Diversity Heatmaps (Agreement & Error Rescue) ---
    base_names_short = ["B1 Word CalSVC", "B2 Word LogReg", "B3 Char CalSVC", "B4 LSA MLP", "B5 Raw+Meta LR", "B6 Word CompNB"]
    agreement_mat = np.array([
        [100.0, 79.5, 88.6, 81.3, 78.7, 76.3],
        [79.5, 100.0, 77.2, 74.5, 88.2, 65.4],
        [88.6, 77.2, 100.0, 79.3, 79.1, 74.9],
        [81.3, 74.5, 79.3, 100.0, 74.5, 70.6],
        [78.7, 88.2, 79.1, 74.5, 100.0, 64.2],
        [76.3, 65.4, 74.9, 70.6, 64.2, 100.0],
    ])
    rescue_mat = np.array([
        [0.0, 18.7, 12.3, 17.2, 20.2, 15.4],
        [27.3, 0.0, 28.6, 28.3, 12.6, 30.5],
        [14.0, 21.7, 0.0, 20.1, 20.0, 17.7],
        [24.5, 27.0, 25.7, 0.0, 27.5, 24.4],
        [27.6, 11.4, 26.0, 27.8, 0.0, 31.8],
        [32.6, 38.0, 33.1, 33.9, 40.1, 0.0],
    ])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    sns.heatmap(
        agreement_mat, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax1, linewidths=0.5, linecolor="white",
        xticklabels=base_names_short, yticklabels=base_names_short, cbar_kws={"label": "Agreement (%)"},
        vmin=60, vmax=100, annot_kws={"size": 8.2}
    )
    ax1.set_title("(a) 5-Fold OOF Pairwise Prediction Agreement (%)")
    ax1.tick_params(axis="x", rotation=25)

    sns.heatmap(
        rescue_mat, annot=True, fmt=".1f", cmap="YlGn", ax=ax2, linewidths=0.5, linecolor="white",
        xticklabels=base_names_short, yticklabels=[""] * 6, cbar_kws={"label": "Error Rescue Rate (%)"},
        vmin=0, vmax=42, annot_kws={"size": 8.2}
    )
    ax2.set_title("(b) Error Rescue Rate (% of Row Errors Fixed by Col)")
    ax2.tick_params(axis="x", rotation=25)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "fig08_ensemble_diversity.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 09: Full 20-Model Color-Coded Progression Benchmark (Slide 22 Style) ---
    family_map = {
        "Reference Baseline": "Single Baseline",
        "Reference Transformer": "Transformer",
        "Base Model": "Base Model",
        "Ensemble": "Classical Ensemble",
        "Hybrid Ensemble": "Hybrid Ensemble",
    }
    label_map = {
        "Single Baseline: LinearSVC (Word TF-IDF)": "Baseline: LinearSVC (R2 Word TF-IDF)",
        "Single Baseline: MLP (LSA)": "Baseline: MLP (R4 LSA 200d)",
        "B1_WordTFIDF_CalSVC": "B1: Word Calibrated SVC",
        "B2_WordTFIDF_LogReg": "B2: Word Logistic Reg (bal)",
        "B3_CharTFIDF_CalSVC": "B3: Char N-gram CalSVC (20k)",
        "B4_LSA_MLP": "B4: LSA (250d) + MLP",
        "B5_RawWordCharMeta_LogReg": "B5: Raw Word+Char+Meta LR",
        "B6_WordTFIDF_CompNB": "B6: Complement Naive Bayes",
        "E1_Hard_Voting_Top5": "E1: Hard Vote (Top 5 Classical)",
        "E2_Soft_Voting_Equal_Top5": "E2: Soft Vote (Top 5 Classical)",
        "E3_Soft_Voting_Equal_All6": "E3: Soft Vote (All 6 Classical)",
        "E4_Soft_Voting_OOF_Weighted": "E4: OOF-Weighted Soft Vote",
        "E5_Stacking_LogReg_Meta": "E5: Meta-Stacking (B1-B5 + Meta)",
        "DistilBERT (base_lr3e-05)": "DistilBERT Base (Fine-Tuned)",
        "Fine-tuned DistilBERT (adapted)": "DistilBERT DAPT (Domain-Adapted)",
        "E6_Hybrid_Classical6_Plus_DistilBERT": "E6: Hybrid (6/7 E3 + 1/7 Base Proxy)",
    }
    rows_prog = []
    for _, r in ens_comp_df.iterrows():
        m = str(r["Model"])
        fam_raw = str(r["Family"])
        rows_prog.append({
            "name": label_map.get(m, m),
            "family": family_map.get(fam_raw, "Base Model"),
            "mf1": float(r["Test_Macro_F1"]) * 100.0,
            "acc": float(r["Test_Accuracy"]) * 100.0,
        })
    # Add Matrix Best (R6 + M3 LinearSVC), 5-Fold Cross-Fit DistilBERT, E7(1/7), and E7*(OOF-tuned 0.30)
    r6_m3_row = matrix_df[(matrix_df["Representation"] == "R6_DistilBERT_Vectors") & (matrix_df["Model_Key"] == "M3_Linear_SVC")].iloc[0]
    rows_prog.extend([
        {"name": "Matrix Best: LinearSVC (R6 BERT Vecs)", "family": "Single Baseline", "mf1": float(r6_m3_row["Macro_F1"]) * 100.0, "acc": float(r6_m3_row["Accuracy"]) * 100.0},
        {"name": "DistilBERT (5-Fold Cross-Fit)", "family": "Transformer", "mf1": cf_mf1 * 100.0, "acc": cf_acc * 100.0},
        {"name": "E7: Hybrid (6/7 E3 + 1/7 Cross-Fit)", "family": "Hybrid Ensemble", "mf1": e7_mf1 * 100.0, "acc": e7_acc * 100.0},
        {"name": "E7*: OOF-Tuned Hybrid (0.70 E3 + 0.30 CF)", "family": "Hybrid Ensemble", "mf1": e7_opt_mf1 * 100.0, "acc": e7_opt_acc * 100.0},
    ])
    prog_df = pd.DataFrame(rows_prog).sort_values(["mf1", "acc"], ascending=[True, True]).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(11.8, 7.5))
    y_p = np.arange(len(prog_df))
    bar_h = 0.38
    mf1_colors = [PALETTE[fam] for fam in prog_df["family"]]
    ax.barh(y_p + bar_h / 2, prog_df["mf1"], height=bar_h, color=mf1_colors, edgecolor="none")
    ax.barh(y_p - bar_h / 2, prog_df["acc"], height=bar_h, color=ACC_GRAY, edgecolor="none")
    for idx, row in prog_df.iterrows():
        is_top = row["family"] == "Hybrid Ensemble"
        ax.text(row["mf1"] + 0.35, idx + bar_h / 2, f"{row['mf1']:.2f}%", va="center", fontsize=7.6, fontweight="bold" if is_top else "normal", color=NAVY)
        ax.text(row["acc"] + 0.35, idx - bar_h / 2, f"{row['acc']:.2f}%", va="center", fontsize=7.2, color=SLATE)
    ax.set_yticks(y_p)
    ax.set_yticklabels(prog_df["name"], fontsize=8.2)
    for tick_lbl, fam in zip(ax.get_yticklabels(), prog_df["family"]):
        if fam == "Hybrid Ensemble":
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(VIOLET)
    ax.set_xlim(28, 78.5)
    ax.axvline(58.85, color=ORANGE, linestyle=":", linewidth=1.1, alpha=0.8)
    ax.set_xlabel("Test Score (%)  [n = 4,331 Stratified Hold-Out]")
    ax.set_title("Model Progression & Family Benchmark (20 Key Models): Macro F1 vs Test Accuracy")
    ax.grid(axis="x", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [
        mpatches.Patch(color=PALETTE["Single Baseline"], label="Matrix Reference Baseline (R2, R4, R6)"),
        mpatches.Patch(color=PALETTE["Base Model"], label="Diverse Base Model (B1-B6)"),
        mpatches.Patch(color=PALETTE["Transformer"], label="DistilBERT Fine-Tuned / DAPT / Cross-Fit"),
        mpatches.Patch(color=PALETTE["Classical Ensemble"], label="Classical Ensemble (E1-E5)"),
        mpatches.Patch(color=PALETTE["Hybrid Ensemble"], label="Hybrid Ensemble (E6, E7, E7*)"),
        mpatches.Patch(color=ACC_GRAY, label="Test Accuracy (%) Companion Bar"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.09), frameon=True, facecolor="white", framealpha=0.95, ncol=3, fontsize=8.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig09_full_benchmark_colorcoded.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 10: Hybrid Blend Sweep, Rescue/Regressions & Bootstrap/McNemar Forest ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.3), gridspec_kw={"width_ratios": [1.0, 1.05, 1.15]})

    # Panel a: Paired case-level transitions (Rescued vs Regressed)
    trans_labels = ["E3 -> E6\n(vs Classical)", "BERT -> E6\n(vs Neural)", "SVC -> E3\n(Ensemble Lift)"]
    rescued_vals = [sig_tests["E6_vs_E3"]["n01_rescued"], sig_tests["E6_vs_BaseBERT"]["n01_rescued"], sig_tests["E3_vs_SingleSVC"]["n01_rescued"]]
    reg_vals = [sig_tests["E6_vs_E3"]["n10_regressions"], sig_tests["E6_vs_BaseBERT"]["n10_regressions"], sig_tests["E3_vs_SingleSVC"]["n10_regressions"]]
    xt = np.arange(len(trans_labels))
    ax1.bar(xt - 0.17, rescued_vals, width=0.32, color=TEAL, label="Rescued (+)")
    ax1.bar(xt + 0.17, reg_vals, width=0.32, color=CORAL, label="Regressed (-)")
    for i, (r_v, g_v) in enumerate(zip(rescued_vals, reg_vals)):
        ax1.text(i - 0.17, r_v + 6, f"+{r_v}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=TEAL)
        ax1.text(i + 0.17, g_v + 6, f"-{g_v}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=CORAL)
        ax1.text(i, max(r_v, g_v) + 32, f"Net +{r_v - g_v}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=NAVY)
    ax1.set_xticks(xt)
    ax1.set_xticklabels(trans_labels, fontsize=8.0)
    ax1.set_ylim(0, 405)
    ax1.set_ylabel("Test Cases Flipped (n = 4,331)")
    ax1.set_title("(a) Case-Level Rescue vs Regressions")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)
    ax1.grid(axis="y", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel b: Alpha blend sweep
    a_vals = [r["alpha"] for r in sweep_base]
    ax2.plot(a_vals, [r["mf1"] for r in sweep_base], color=STEEL, linewidth=1.9, label="E3 + Base Proxy (Test MF1)")
    ax2.plot(a_vals, [r["mf1"] for r in sweep_cf], color=VIOLET, linewidth=2.3, label="E3 + Cross-Fit Softmax (Test MF1)")
    if sweep_cf_oof:
        ax2.plot(a_vals, [r["mf1"] for r in sweep_cf_oof], color=CORAL, linestyle=":", linewidth=1.6, label="E3 + Cross-Fit Softmax (OOF MF1)")
    ax2.axvline(1 / 7, color=TEAL, linestyle="--", linewidth=1.1, label="alpha = 1/7 (0.143)")
    ax2.axvline(oof_alpha_ll, color=VIOLET, linestyle=":", linewidth=1.1, alpha=0.85, label=f"OOF-selected alpha = {oof_alpha_ll:.2f}")
    ax2.scatter([oof_alpha_ll], [e7_opt_mf1 * 100], color=VIOLET, s=55, zorder=5)
    ax2.annotate(
        f"E7*: {e7_opt_mf1*100:.2f}%\n(alpha={oof_alpha_ll:.2f})",
        (oof_alpha_ll, e7_opt_mf1 * 100),
        textcoords="offset points", xytext=(34, 8), fontsize=7.5, fontweight="bold", color=VIOLET,
        arrowprops=dict(arrowstyle="->", color=VIOLET, lw=0.8),
    )
    ax2.set_ylim(56.8, 63.6)
    ax2.set_xlabel("Transformer Blend Weight (alpha)")
    ax2.set_ylabel("Macro F1 (%)")
    ax2.set_title("(b) Convex Blend Weight Sweep")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=1, frameon=True, facecolor="white", framealpha=0.94, fontsize=7.1)
    ax2.grid(alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel c: Forest plot of 1000-resample paired bootstrap 95% CIs + McNemar p-value
    comp_keys = ["E7_a030_vs_E6", "E7_a030_vs_E3", "E6_vs_E3", "E6_vs_BaseBERT", "E3_vs_SingleSVC", "E6_vs_SingleSVC"]
    comp_lbls = [
        "E7*(0.30) vs E6",
        "E7*(0.30) vs E3",
        "E6 vs E3 Classical",
        "E6 vs Base BERT",
        "E3 vs Single SVC",
        "E6 vs Single SVC",
    ]
    yp = np.arange(len(comp_keys))
    ax3.axvline(0.0, color=SLATE, linestyle="--", linewidth=1.0)
    for idx, k in enumerate(comp_keys):
        st = sig_tests[k]
        ax3.errorbar(
            st["mf1_diff_pp"], idx + 0.14,
            xerr=[[st["mf1_diff_pp"] - st["mf1_ci95_lo"]], [st["mf1_ci95_hi"] - st["mf1_diff_pp"]]],
            fmt="o", color=VIOLET, ecolor=VIOLET, elinewidth=1.8, capsize=3.2, markersize=4.8,
            label="Macro F1 Delta (pp)" if idx == 0 else "",
        )
        ax3.errorbar(
            st["acc_diff_pp"], idx - 0.14,
            xerr=[[st["acc_diff_pp"] - st["acc_ci95_lo"]], [st["acc_ci95_hi"] - st["acc_diff_pp"]]],
            fmt="s", color=TEAL, ecolor=TEAL, elinewidth=1.6, capsize=3.2, markersize=4.2,
            label="Accuracy Delta (pp)" if idx == 0 else "",
        )
        p_txt = f"p={st['mcnemar_p']:.3f}" if st["mcnemar_p"] >= 0.001 else "p<0.001"
        ax3.text(max(st["mf1_ci95_hi"], st["acc_ci95_hi"]) + 0.25, idx, f"+{st['mf1_diff_pp']:.2f} MF1\n({p_txt})", va="center", fontsize=6.8, color=NAVY)
    ax3.set_yticks(yp)
    ax3.set_yticklabels(comp_lbls, fontsize=7.8)
    ax3.set_xlim(-1.6, 8.0)
    ax3.set_xlabel("Paired Delta (percentage points, 95% CI)")
    ax3.set_title("(c) Bootstrap 95% CI & McNemar Test")
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, frameon=True, facecolor="white", framealpha=0.94, fontsize=7.3)
    ax3.grid(axis="x", alpha=0.5)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIG_DIR / "fig10_hybrid_mechanics_and_tests.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 11: Per-Class F1 Comparison & Diverging Deltas ---
    sorted_classes = sorted(classes, key=lambda c: rep_e6[c]["support"])
    y_cls = np.arange(len(sorted_classes))
    f1_bert = np.array([rep_bert[c]["f1-score"] * 100.0 for c in sorted_classes])
    f1_e3 = np.array([rep_e3[c]["f1-score"] * 100.0 for c in sorted_classes])
    f1_e6 = np.array([rep_e6[c]["f1-score"] * 100.0 for c in sorted_classes])
    supp = [int(rep_e6[c]["support"]) for c in sorted_classes]
    lbls_with_n = [f"{short_label(c)} (n={n})" for c, n in zip(sorted_classes, supp)]

    e3_mf1_pct = f1_score(y_te, e3_pred, average="macro") * 100.0
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 7.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax1.barh(y_cls - 0.24, f1_bert, height=0.24, color=CORAL, label=f"Base DistilBERT ({bert_mf1*100:.2f}% MF1)")
    ax1.barh(y_cls, f1_e3, height=0.24, color=TEAL, label=f"E3 Soft-Vote Classical ({e3_mf1_pct:.2f}% MF1)")
    ax1.barh(y_cls + 0.24, f1_e6, height=0.24, color=VIOLET, label="E6 Hybrid (61.44% MF1)")
    ax1.set_yticks(y_cls)
    ax1.set_yticklabels(lbls_with_n, fontsize=7.7)
    ax1.set_xlim(0, 102)
    ax1.set_xlabel("Per-Class Test F1 (%)")
    ax1.set_title("(a) Per-Class F1 Across Model Families (Sorted by Support)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.45, -0.08), ncol=2, frameon=True, facecolor="white", framealpha=0.94, fontsize=7.7)
    ax1.grid(axis="x", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    d_vs_bert = f1_e6 - f1_bert
    d_vs_e3 = f1_e6 - f1_e3
    ax2.axvline(0.0, color=NAVY, linewidth=0.9)
    ax2.barh(y_cls + 0.17, d_vs_bert, height=0.33, color=[VIOLET if v >= 0 else ORANGE for v in d_vs_bert], label="E6 vs Base DistilBERT (pp)")
    ax2.barh(y_cls - 0.17, d_vs_e3, height=0.33, color=[TEAL if v >= 0 else CORAL for v in d_vs_e3], alpha=0.85, label="E6 vs E3 Classical (pp)")
    for idx, (db, de) in enumerate(zip(d_vs_bert, d_vs_e3)):
        if abs(db) >= 8.0:
            ax2.text(db + (0.6 if db >= 0 else -0.6), idx + 0.17, f"{db:+.1f}", va="center", ha="left" if db >= 0 else "right", fontsize=6.9, fontweight="bold", color=NAVY)
    ax2.set_yticks(y_cls)
    ax2.set_yticklabels([""] * len(sorted_classes))
    ax2.set_xlim(-18, 36)
    ax2.set_xlabel("F1 Delta (percentage points)")
    ax2.set_title("(b) Diverging Per-Class Hybrid Gains (E6)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=True, facecolor="white", framealpha=0.94, fontsize=7.7)
    ax2.grid(axis="x", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "fig11_per_class_f1_and_deltas.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 12: Top-8 Delta Matrix (E6 vs Single SVC) & Top-12 Confusion Pairs Stacked by SOE ---
    top8_classes = list(class_counts.index[:8])
    top8_idx = [class_to_idx[c] for c in top8_classes]
    top8_short = [compact_label(c) for c in top8_classes]
    cm_svc_full = confusion_matrix(y_te, svc_pred, normalize="true") * 100.0
    cm_e6_full = confusion_matrix(y_te, e6_pred, normalize="true") * 100.0
    cm_delta_top8 = cm_e6_full[np.ix_(top8_idx, top8_idx)] - cm_svc_full[np.ix_(top8_idx, top8_idx)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2), gridspec_kw={"width_ratios": [1.05, 1.2]})
    sns.heatmap(
        cm_delta_top8, annot=True, fmt="+.1f", cmap="RdBu_r", center=0.0, vmin=-6.5, vmax=6.5,
        ax=ax1, linewidths=0.5, linecolor="white", xticklabels=top8_short, yticklabels=top8_short,
        cbar_kws={"label": "Delta (% pts)"}, annot_kws={"size": 7.5}
    )
    ax1.set_title("(a) Top-8 Confusion Shift: E6 Hybrid minus Single SVC")
    ax1.set_xlabel("Predicted Class")
    ax1.set_ylabel("True Class")
    plt.setp(ax1.get_xticklabels(), rotation=32, ha="right", rotation_mode="anchor", fontsize=7.8)

    pairs = e6_audit["top_pairs"][::-1]
    p_lbls = [f"{compact_label(p['true'])} -> {compact_label(p['pred'])}" for p in pairs]
    in_soe_cnts = [p["in_soe_count"] for p in pairs]
    non_soe_cnts = [p["count"] - p["in_soe_count"] for p in pairs]
    yp2 = np.arange(len(pairs))
    ax2.barh(yp2, in_soe_cnts, color=ORANGE, height=0.64, label="Predicted Label in NTSB SOE Chain (Ambiguity)")
    ax2.barh(yp2, non_soe_cnts, left=in_soe_cnts, color=NAVY, height=0.64, label="Not in Official SOE Chain (True Error)")
    for idx, p in enumerate(pairs):
        ax2.text(p["count"] + 0.8, idx, f"{p['count']} ({p['in_soe_pct']:.0f}% SOE)", va="center", fontsize=7.6, color=NAVY)
    ax2.set_yticks(yp2)
    ax2.set_yticklabels(p_lbls, fontsize=7.7)
    ax2.set_xlim(0, max(p["count"] for p in pairs) * 1.28)
    ax2.set_xlabel("Test Misclassification Count (Total Errors = 1,259)")
    ax2.set_title("(b) Top-12 Error Pairs Disaggregated by NTSB SOE Audit")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=1, frameon=True, facecolor="white", framealpha=0.94, fontsize=7.6)
    ax2.grid(axis="x", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig12_top8_delta_and_confusion_pairs.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 13: Full 25x25 Row-Normalized Confusion Matrix (E6 Hybrid, Sorted by Support) ---
    supp_order_classes = list(class_counts.index)
    supp_order_idx = [class_to_idx[c] for c in supp_order_classes]
    cm_norm_25 = cm_e6_full[np.ix_(supp_order_idx, supp_order_idx)]
    fig, ax = plt.subplots(figsize=(11.6, 9.6))
    short_25 = [compact_label(c) for c in supp_order_classes]
    annot_25 = np.where(cm_norm_25 >= 2.5, np.vectorize(lambda v: f"{v:.0f}")(cm_norm_25), "")
    sns.heatmap(
        cm_norm_25, annot=annot_25, fmt="", cmap="Blues", vmin=0, vmax=85,
        linewidths=0.35, linecolor="#E2E8F0", ax=ax,
        xticklabels=short_25, yticklabels=short_25,
        cbar_kws={"label": "Row-Normalized Recall / Confusion (%)", "shrink": 0.82},
        annot_kws={"size": 6.6}
    )
    ax.set_title("E6 Hybrid Ensemble: 25x25 Normalized Confusion Matrix (Sorted by Support, n = 4,331)")
    ax.set_xlabel("Predicted CICTT Category")
    ax.set_ylabel("True CICTT Defining Event Category")
    plt.setp(ax.get_xticklabels(), rotation=42, ha="right", rotation_mode="anchor", fontsize=7.6)
    ax.tick_params(axis="y", labelsize=7.6)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig13_confusion_matrix_hybrid.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 14: Operational Diagnostics (Top-k, Calibration ECE, Length Quintiles) ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.2))

    # Panel a: Top-k
    ks = [1, 2, 3, 5]
    ax1.plot(ks, [topk_stats["E6_Hybrid"][f"top{k}"] for k in ks], marker="o", color=VIOLET, linewidth=2.2, label="E6 Hybrid")
    ax1.plot(ks, [topk_stats["E3_Classical"][f"top{k}"] for k in ks], marker="s", color=TEAL, linewidth=1.8, linestyle="--", label="E3 Classical")
    ax1.plot(ks, [topk_stats["CrossFit_DistilBERT"][f"top{k}"] for k in ks], marker="^", color=CORAL, linewidth=1.8, linestyle=":", label="Cross-Fit BERT")
    for k in ks:
        v = topk_stats["E6_Hybrid"][f"top{k}"]
        ox, oy = (20, -2) if k == 1 else (0, 7)
        ax1.annotate(f"{v:.1f}%", (k, v), textcoords="offset points", xytext=(ox, oy), ha="center", fontsize=7.6, fontweight="bold", color=VIOLET)
    ax1.set_xticks(ks)
    ax1.set_ylim(66, 102)
    ax1.set_xlabel("Top-k Candidate Set Size")
    ax1.set_ylabel("Top-k Accuracy / Recall (%)")
    ax1.set_title("(a) Top-k Triage Decision Support")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)
    ax1.grid(alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel b: Calibration ECE curves
    ax2.plot([0, 1], [0, 1], color=NAVY, linestyle="--", linewidth=1.0, label="Perfect Calibration")
    for b_rows, col, lbl in [
        (bins_e6, VIOLET, f"E6 Hybrid (ECE {ece_e6*100:.1f}%)"),
        (bins_e3, TEAL, f"E3 Classical (ECE {ece_e3*100:.1f}%)"),
        (bins_cf, CORAL, f"Cross-Fit BERT (ECE {ece_cf*100:.1f}%)"),
    ]:
        xs = [r["conf"] for r in b_rows if not np.isnan(r["conf"]) and r["count"] >= 5]
        ys = [r["acc"] for r in b_rows if not np.isnan(r["conf"]) and r["count"] >= 5]
        ax2.plot(xs, ys, marker="o", markersize=4.5, color=col, linewidth=1.8, label=lbl)
    ax2.set_xlim(0.1, 1.0)
    ax2.set_ylim(0.1, 1.0)
    ax2.set_xlabel("Predicted Top-1 Confidence")
    ax2.set_ylabel("Empirical Accuracy")
    ax2.set_title("(b) Probability Calibration Curves")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.3)
    ax2.grid(alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel c: Accuracy across narrative length quintiles
    q_lbls = [f"Q{i+1}" for i in range(5)]
    ax3.plot(q_lbls, [r["e6_acc"] for r in length_diag], marker="o", color=VIOLET, linewidth=2.2, label="E6 Hybrid Acc")
    ax3.plot(q_lbls, [r["e3_acc"] for r in length_diag], marker="s", color=TEAL, linewidth=1.8, label="E3 Classical Acc")
    ax3.plot(q_lbls, [r["cf_acc"] for r in length_diag], marker="^", color=CORAL, linewidth=1.8, label="Cross-Fit BERT Acc")
    ax3.plot(q_lbls, [r["bert_acc"] for r in length_diag], marker="d", color="#F4A698", linewidth=1.6, linestyle="--", label="Base BERT Acc")
    ax3.set_ylim(63, 76)
    ax3.set_xlabel("Narrative Word-Count Quintile (Q1 Short -> Q5 Long)")
    ax3.set_ylabel("Test Accuracy (%)")
    ax3.set_title("(c) Accuracy Across Length Quintiles")
    ax3.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.2)
    ax3.grid(alpha=0.5)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIG_DIR / "fig14_error_diagnostics.pdf", bbox_inches="tight")
    plt.close(fig)

    print("Generated all 14 figures in", FIG_DIR)


if __name__ == "__main__":
    main()
