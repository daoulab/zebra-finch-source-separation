# -*- coding: utf-8 -*-
"""
Batch real-mixture separation with learned active-set decision
and hybrid reconstruction rule:

- If predicted label is B1_only or B2_only:
    assign the ACTUAL observed mixture syllable directly to that bird output.
- If predicted label is B1_B2:
    reconstruct using best aligned candidate from each bird with NNLS.

This version also improves figure layout and spacing.
"""

import os
import argparse
import csv
import json
import random
import itertools
import numpy as np

try:
    np.complex
except AttributeError:
    np.complex = complex  # noqa

import librosa
import librosa.display
import matplotlib.pyplot as plt
import matplotlib as mpl
import soundfile as sf
from scipy.signal import fftconvolve
from scipy.optimize import nnls
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# =========================
# ======= PARAMETERS ======
# =========================
SR = 22050

# Segmentation
ONSET_HOP = 128
ONSET_BACKTRACK = True
MIN_SEG_LEN_S = 0.05
MIN_SAMPLES = int(MIN_SEG_LEN_S * SR)

# Pre/Post processing
TRIM_TOP_DB = 25
ENERGY_GATE_DB = -35
ALIGN_MAX_SHIFT_S = 0.07
ALIGN_MAX_SHIFT = int(ALIGN_MAX_SHIFT_S * SR)

# Feature extraction
N_MFCC = 20
MFCC_NFFT = 1024
MFCC_HOP = 256

# Candidate selection
TOPK_COARSE = 8
TOPK_FINAL_PER_BIRD = 4

# Reconstruction / acceptance
MIN_MSE_IMPROVE = 0.01
WEIGHT_THRESH = 1e-4

# Synthetic training size for decision model
N_TRAIN_TWO_BIRD = 1500
N_TRAIN_SINGLE_PER_BIRD = 400
SEED = 42

GAIN_MIN = 0.6
GAIN_MAX = 1.2
SHIFT_MIN_S = -0.04
SHIFT_MAX_S = 0.04

# Visualization
MEL_N_MELS = 96
MEL_NFFT = 1024
MEL_HOP = 256

# =========================
# ===== RUNTIME CONFIG ====
# =========================
def load_runtime_config():
    """
    Load local file paths from a JSON config file.

    This keeps machine-specific paths out of the code, so another user can
    run the same script by editing config.json only.
    """
    parser = argparse.ArgumentParser(
        description="Run syllable-based zebra finch source separation on real mixtures."
    )
    parser.add_argument(
        "--config",
        default="config.json",
        help="Path to a JSON configuration file. Default: config.json",
    )
    args = parser.parse_args()

    if not os.path.exists(args.config):
        raise FileNotFoundError(
            f"Config file not found: {args.config}. "
            "Copy config.example.json to config.json and edit the paths."
        )

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    required = ["iso_dirs", "mix_dir", "output_root"]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ValueError(f"Missing required config field(s): {missing}")

    if len(cfg["iso_dirs"]) != 2:
        raise ValueError("config['iso_dirs'] must contain exactly two bird folders.")

    return cfg

_runtime_config = load_runtime_config()

iso_dirs = _runtime_config["iso_dirs"]
mix_dir = _runtime_config["mix_dir"]
output_root = _runtime_config["output_root"]
os.makedirs(output_root, exist_ok=True)

summary_csv = os.path.join(output_root, "real_mixtures_summary.csv")
run_config_json = os.path.join(output_root, "batch_run_config.json")
decision_model_info_json = os.path.join(output_root, "decision_model_info.json")
batch_fig_dir = os.path.join(output_root, "figures")
os.makedirs(batch_fig_dir, exist_ok=True)

# =========================
# ===== STYLE / EXPORT ====
# =========================
mpl.rcParams.update({
    "figure.dpi": 180,
    "savefig.dpi": 600,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.1,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

def savefig_dual(fig, basepath_no_ext):
    fig.savefig(basepath_no_ext + ".pdf", bbox_inches="tight")
    fig.savefig(basepath_no_ext + ".png", bbox_inches="tight", dpi=600)
    plt.close(fig)

# =========================
# ======= UTILITIES =======
# =========================
def dbfs(x: np.ndarray, eps=1e-12) -> float:
    return 20 * np.log10(np.sqrt(np.mean(x**2)) + eps)

def clean_audio(y, sr=SR, top_db=TRIM_TOP_DB):
    y, _ = librosa.effects.trim(y, top_db=top_db)
    return y

def extract_syllables(y, sr=SR):
    if len(y) < MIN_SAMPLES:
        return []

    frames = librosa.onset.onset_detect(
        y=y,
        sr=sr,
        hop_length=ONSET_HOP,
        backtrack=ONSET_BACKTRACK,
    )
    samples = librosa.frames_to_samples(frames, hop_length=ONSET_HOP)

    sylls = []
    for i, start in enumerate(samples):
        end = samples[i + 1] if i + 1 < len(samples) else len(y)
        if end <= start:
            continue

        seg = y[start:end]
        if len(seg) < MIN_SAMPLES:
            continue
        if dbfs(seg) < ENERGY_GATE_DB:
            continue

        sylls.append((seg, int(start)))
    return sylls

def mfcc_seq(seg, sr=SR, n_mfcc=N_MFCC, n_fft=MFCC_NFFT, hop=MFCC_HOP):
    seg = np.asarray(seg, dtype=float)

    if len(seg) < 8:
        return np.zeros((n_mfcc, 1), dtype=float)

    n_fft_eff = min(n_fft, len(seg))
    if n_fft_eff < 32:
        n_fft_eff = len(seg)

    hop_eff = min(hop, max(1, len(seg) // 2))

    M = librosa.feature.mfcc(
        y=seg,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft_eff,
        hop_length=hop_eff,
    )
    return np.nan_to_num(M, nan=0.0, posinf=0.0, neginf=0.0)

def delta_mfcc_seq(seg, sr=SR):
    M = mfcc_seq(seg, sr=sr)
    n_frames = M.shape[1]

    if n_frames < 3:
        return np.zeros_like(M)

    width = min(9, n_frames)
    if width % 2 == 0:
        width -= 1
    if width < 3:
        return np.zeros_like(M)

    try:
        dM = librosa.feature.delta(M, width=width, mode="nearest")
        return np.nan_to_num(dM, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return np.zeros_like(M)

def mfcc_mean(seg, sr=SR):
    M = mfcc_seq(seg, sr=sr)
    return np.mean(M, axis=1)

def spectral_centroid_mean(seg, sr=SR):
    c = librosa.feature.spectral_centroid(
        y=np.asarray(seg, dtype=float),
        sr=sr,
        n_fft=min(MFCC_NFFT, max(32, len(seg))),
        hop_length=min(MFCC_HOP, max(1, len(seg) // 2)),
    )
    c = np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)
    return float(np.mean(c))

def duration_seconds(seg, sr=SR):
    return float(len(seg) / sr)

def dtw_cost(X, Y):
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    Y = np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)

    if X.ndim != 2 or Y.ndim != 2:
        return np.inf
    if X.shape[1] == 0 or Y.shape[1] == 0:
        return np.inf

    X = X + 1e-8
    Y = Y + 1e-8

    try:
        D, wp = librosa.sequence.dtw(
            X=X,
            Y=Y,
            metric="cosine",
            subseq=False,
            backtrack=True,
        )
        if len(wp) == 0:
            return np.inf
        val = float(D[-1, -1]) / len(wp)
        return val if np.isfinite(val) else np.inf
    except Exception:
        return np.inf

def cosine_sim(a, b, eps=1e-12):
    na = np.linalg.norm(a) + eps
    nb = np.linalg.norm(b) + eps
    return float(np.dot(a, b) / (na * nb))

def best_shift_xcorr(seg, cand, max_shift=ALIGN_MAX_SHIFT, normalize=True):
    s = np.asarray(seg, dtype=float) - np.mean(seg)
    c = np.asarray(cand, dtype=float) - np.mean(cand)

    if normalize:
        s = s / (np.linalg.norm(s) + 1e-12)
        c = c / (np.linalg.norm(c) + 1e-12)

    xcorr = fftconvolve(s, c[::-1], mode="full")
    center = len(c) - 1
    lo = max(0, center - max_shift)
    hi = min(len(xcorr), center + max_shift + 1)
    window = xcorr[lo:hi]
    rel = np.argmax(window) + lo - center
    best_score = float(np.max(window)) if len(window) else 0.0
    return int(rel), best_score

def crop_to_local(seg_len, cand, shift):
    if shift < 0:
        cand_eff = cand[-shift:]
    else:
        cand_eff = np.pad(cand, (shift, 0), mode="constant")

    if len(cand_eff) > seg_len:
        cand_eff = cand_eff[:seg_len]
    elif len(cand_eff) < seg_len:
        cand_eff = np.pad(cand_eff, (0, seg_len - len(cand_eff)), mode="constant")
    return cand_eff

def reconstruct_weighted_shifted(weight, shift, syllable, total_len, insert_pos):
    out = np.zeros(total_len, dtype=float)
    p = int(round(insert_pos + shift))
    s = np.asarray(syllable, dtype=float)

    if p < 0:
        s = s[-p:]
        p = 0
    if p >= total_len:
        return out
    if p + len(s) > total_len:
        s = s[: total_len - p]
    if len(s) > 0:
        out[p:p + len(s)] += weight * s
    return out

def reconstruct_direct_segment(seg, total_len, insert_pos):
    out = np.zeros(total_len, dtype=float)
    seg = np.asarray(seg, dtype=float)
    p = int(insert_pos)
    if p < 0 or p >= total_len:
        return out
    if p + len(seg) > total_len:
        seg = seg[: total_len - p]
    if len(seg) > 0:
        out[p:p + len(seg)] += seg
    return out

def insert_shifted(seg, shift_samples):
    if shift_samples < 0:
        return seg[-shift_samples:]
    return np.pad(seg, (shift_samples, 0), mode="constant")

def make_two_bird_mixture(seg1, seg2, g1, g2, sh1, sh2):
    s1 = g1 * insert_shifted(seg1, sh1)
    s2 = g2 * insert_shifted(seg2, sh2)

    L = max(len(s1), len(s2))
    if len(s1) < L:
        s1 = np.pad(s1, (0, L - len(s1)), mode="constant")
    if len(s2) < L:
        s2 = np.pad(s2, (0, L - len(s2)), mode="constant")
    return s1 + s2

def make_single_bird_mixture(seg, gain, shift):
    return gain * insert_shifted(seg, shift)

def random_gain(rng):
    return rng.uniform(GAIN_MIN, GAIN_MAX)

def random_shift_samples(rng):
    return int(round(rng.uniform(SHIFT_MIN_S, SHIFT_MAX_S) * SR))

# ================================
# ======= DICTIONARY BUILD =======
# ================================
def build_bird_dictionary(bird_dir, bird_name):
    entries = []
    for fname in os.listdir(bird_dir):
        if not fname.lower().endswith(".wav"):
            continue

        path = os.path.join(bird_dir, fname)
        y, _ = librosa.load(path, sr=SR)
        y = clean_audio(y, sr=SR, top_db=TRIM_TOP_DB)
        sylls = extract_syllables(y, sr=SR)

        for local_idx, (seg, start) in enumerate(sylls):
            entries.append({
                "y": seg,
                "mfcc_mean": mfcc_mean(seg, SR),
                "mfcc_seq": mfcc_seq(seg, SR),
                "delta_mfcc_seq": delta_mfcc_seq(seg, SR),
                "duration_s": duration_seconds(seg, SR),
                "centroid_mean": spectral_centroid_mean(seg, SR),
                "bird_name": bird_name,
                "source_file": fname,
                "source_syllable_idx": int(local_idx),
                "start_sample_in_file": int(start),
            })
    return entries

# ================================
# ===== CANDIDATE COLLECTION =====
# ================================
def normalize_inverse_cost(vals):
    vals = np.asarray(vals, dtype=float)
    if len(vals) == 0:
        return vals
    finite = np.isfinite(vals)
    out = np.zeros_like(vals, dtype=float)
    if np.sum(finite) == 0:
        return out
    v = vals[finite]
    vmax = np.max(v)
    vmin = np.min(v)
    if abs(vmax - vmin) < 1e-12:
        out[finite] = 1.0
    else:
        out[finite] = (vmax - v) / (vmax - vmin)
    return out

def normalize_similarity(vals):
    vals = np.asarray(vals, dtype=float)
    if len(vals) == 0:
        return vals
    vmax = np.max(vals)
    vmin = np.min(vals)
    if abs(vmax - vmin) < 1e-12:
        return np.ones_like(vals, dtype=float)
    return (vals - vmin) / (vmax - vmin)

def coarse_shortlist(seg, bdict, k=TOPK_COARSE):
    seg_mfcc_mean = mfcc_mean(seg, sr=SR)
    sims = [(i, cosine_sim(seg_mfcc_mean, bdict[i]["mfcc_mean"])) for i in range(len(bdict))]
    sims.sort(key=lambda x: x[1], reverse=True)
    return sims[: min(k, len(sims))]

def collect_candidates_for_bird(seg, bdict):
    seg_len = len(seg)
    seg_mfcc_seq = mfcc_seq(seg, sr=SR)
    seg_delta_seq = delta_mfcc_seq(seg, sr=SR)
    seg_duration = duration_seconds(seg, SR)
    seg_centroid = spectral_centroid_mean(seg, SR)

    shortlist = coarse_shortlist(seg, bdict, k=TOPK_COARSE)
    if len(shortlist) == 0:
        return []

    raw = []
    for i, cosv in shortlist:
        cand = bdict[i]["y"]

        dtw_mfcc = dtw_cost(seg_mfcc_seq, bdict[i]["mfcc_seq"])
        dtw_delta = dtw_cost(seg_delta_seq, bdict[i]["delta_mfcc_seq"])
        if not np.isfinite(dtw_mfcc):
            dtw_mfcc = 1e9
        if not np.isfinite(dtw_delta):
            dtw_delta = 1e9

        dur_ratio = min(seg_duration, bdict[i]["duration_s"]) / (max(seg_duration, bdict[i]["duration_s"]) + 1e-12)
        centroid_diff = abs(seg_centroid - bdict[i]["centroid_mean"])

        shift, xcorr_score = best_shift_xcorr(seg, cand, max_shift=ALIGN_MAX_SHIFT, normalize=True)
        cand_local = crop_to_local(seg_len, cand, shift)

        raw.append({
            "index": int(i),
            "cosine": float(cosv),
            "dtw_mfcc": float(dtw_mfcc),
            "dtw_delta": float(dtw_delta),
            "dur_ratio": float(dur_ratio),
            "centroid_diff": float(centroid_diff),
            "shift": int(shift),
            "xcorr_score": float(xcorr_score),
            "cand_full": cand,
            "cand_local": cand_local,
        })

    cos_vals = [r["cosine"] for r in raw]
    dtw_vals = [r["dtw_mfcc"] for r in raw]
    ddtw_vals = [r["dtw_delta"] for r in raw]
    dur_vals = [r["dur_ratio"] for r in raw]
    cent_vals = [r["centroid_diff"] for r in raw]
    xcorr_vals = [r["xcorr_score"] for r in raw]

    cos_n = normalize_similarity(cos_vals)
    dtw_n = normalize_inverse_cost(dtw_vals)
    ddtw_n = normalize_inverse_cost(ddtw_vals)
    dur_n = normalize_similarity(dur_vals)
    cent_n = normalize_inverse_cost(cent_vals)
    xcorr_n = normalize_similarity(xcorr_vals)

    for j, r in enumerate(raw):
        r["combined_score"] = float(
            0.25 * cos_n[j] +
            0.25 * dtw_n[j] +
            0.15 * ddtw_n[j] +
            0.15 * dur_n[j] +
            0.10 * cent_n[j] +
            0.10 * xcorr_n[j]
        )

    raw.sort(key=lambda z: z["combined_score"], reverse=True)
    return raw[: min(TOPK_FINAL_PER_BIRD, len(raw))]

# ================================
# ===== HYPOTHESIS FITTING =======
# ================================
def fit_single(seg, cand_info, slot):
    A = cand_info["cand_local"].reshape(-1, 1)
    w, _ = nnls(A, seg)
    recon = A @ w
    mse = float(np.mean((seg - recon) ** 2))
    return {
        "type": "single",
        "slot": slot,
        "mse": mse,
        "weights": [float(w[0])],
        "cand_infos": [cand_info],
        "A": A,
        "support_score": float(cand_info["combined_score"]),
    }

def fit_same_bird_pair(seg, cand_a, cand_b, slot):
    A = np.column_stack([cand_a["cand_local"], cand_b["cand_local"]])
    w, _ = nnls(A, seg)
    recon = A @ w
    mse = float(np.mean((seg - recon) ** 2))
    return {
        "type": "same_bird_pair",
        "slot": slot,
        "mse": mse,
        "weights": [float(w[0]), float(w[1])],
        "cand_infos": [cand_a, cand_b],
        "A": A,
        "support_score": float(0.5 * (cand_a["combined_score"] + cand_b["combined_score"])),
    }

def fit_cross_bird_pair(seg, cand1, cand2):
    A = np.column_stack([cand1["cand_local"], cand2["cand_local"]])
    w, _ = nnls(A, seg)
    recon = A @ w
    mse = float(np.mean((seg - recon) ** 2))
    return {
        "type": "cross_bird_pair",
        "mse": mse,
        "weights": [float(w[0]), float(w[1])],
        "cand_infos": [cand1, cand2],
        "A": A,
        "support_score": float(0.5 * (cand1["combined_score"] + cand2["combined_score"])),
    }

def best_hypotheses(seg, bird_dicts):
    cands_b1 = collect_candidates_for_bird(seg, bird_dicts[0])
    cands_b2 = collect_candidates_for_bird(seg, bird_dicts[1])

    if len(cands_b1) == 0 and len(cands_b2) == 0:
        return None

    b1_hyps = [fit_single(seg, c, 0) for c in cands_b1]
    if len(cands_b1) >= 2:
        b1_hyps += [fit_same_bird_pair(seg, a, b, 0) for a, b in itertools.combinations(cands_b1, 2)]
    best_b1 = None if len(b1_hyps) == 0 else min(b1_hyps, key=lambda x: x["mse"])

    b2_hyps = [fit_single(seg, c, 1) for c in cands_b2]
    if len(cands_b2) >= 2:
        b2_hyps += [fit_same_bird_pair(seg, a, b, 1) for a, b in itertools.combinations(cands_b2, 2)]
    best_b2 = None if len(b2_hyps) == 0 else min(b2_hyps, key=lambda x: x["mse"])

    cross_hyps = []
    if len(cands_b1) > 0 and len(cands_b2) > 0:
        for c1 in cands_b1:
            for c2 in cands_b2:
                cross_hyps.append(fit_cross_bird_pair(seg, c1, c2))
    best_cross = None if len(cross_hyps) == 0 else min(cross_hyps, key=lambda x: x["mse"])

    return best_b1, best_b2, best_cross

def contribution_improves(seg, hyp):
    if hyp is None:
        return []

    A = hyp["A"]
    mse_full = hyp["mse"]
    weights = np.array(hyp["weights"], dtype=float)

    improves = []
    for j in range(len(weights)):
        w_tmp = weights.copy()
        w_tmp[j] = 0.0
        mse_wo = float(np.mean((seg - (A @ w_tmp)) ** 2))
        imp = float((mse_wo - mse_full) / (mse_wo + 1e-12))
        improves.append(imp)
    return improves

FEATURE_NAMES = [
    "mse_b1", "mse_b2", "mse_cross", "best_single_mse", "best_single_slot",
    "pair_improve",
    "support_b1", "support_b2", "support_cross",
    "rel_improve_b1", "rel_improve_b2", "rel_improve_cross",
    "cross_weight_min", "cross_weight_max", "cross_weight_sum", "cross_weight_ratio",
    "cross_imp_min", "cross_imp_max",
]

def extract_decision_features(seg, bird_dicts):
    hyps = best_hypotheses(seg, bird_dicts)
    if hyps is None:
        return None

    best_b1, best_b2, best_cross = hyps

    def hyp_mse(h):
        return np.inf if h is None else float(h["mse"])

    def hyp_support(h):
        return 0.0 if h is None else float(h["support_score"])

    def hyp_weight_sum(h):
        return 0.0 if h is None else float(np.sum(h["weights"]))

    def hyp_weight_max(h):
        return 0.0 if h is None else float(np.max(h["weights"]))

    def hyp_weight_min(h):
        return 0.0 if h is None else float(np.min(h["weights"]))

    mse_b1 = hyp_mse(best_b1)
    mse_b2 = hyp_mse(best_b2)
    mse_cross = hyp_mse(best_cross)

    best_single_mse = min(mse_b1, mse_b2)
    best_single_slot = 0 if mse_b1 <= mse_b2 else 1

    pair_improve = 0.0 if not np.isfinite(mse_cross) else float((best_single_mse - mse_cross) / (best_single_mse + 1e-12))

    cross_support = hyp_support(best_cross)
    b1_support = hyp_support(best_b1)
    b2_support = hyp_support(best_b2)

    cross_improves = contribution_improves(seg, best_cross)
    cross_imp_min = 0.0 if len(cross_improves) == 0 else float(np.min(cross_improves))
    cross_imp_max = 0.0 if len(cross_improves) == 0 else float(np.max(cross_improves))

    cross_weight_min = hyp_weight_min(best_cross)
    cross_weight_max = hyp_weight_max(best_cross)
    cross_weight_sum = hyp_weight_sum(best_cross)
    cross_weight_ratio = 0.0 if cross_weight_max <= 0 else float(cross_weight_min / (cross_weight_max + 1e-12))

    energy = np.mean(seg**2) + 1e-12
    rel_improve_b1 = float((energy - mse_b1) / energy) if np.isfinite(mse_b1) else 0.0
    rel_improve_b2 = float((energy - mse_b2) / energy) if np.isfinite(mse_b2) else 0.0
    rel_improve_cross = float((energy - mse_cross) / energy) if np.isfinite(mse_cross) else 0.0

    return {
        "mse_b1": mse_b1,
        "mse_b2": mse_b2,
        "mse_cross": mse_cross,
        "best_single_mse": best_single_mse,
        "best_single_slot": float(best_single_slot),
        "pair_improve": pair_improve,
        "support_b1": b1_support,
        "support_b2": b2_support,
        "support_cross": cross_support,
        "rel_improve_b1": rel_improve_b1,
        "rel_improve_b2": rel_improve_b2,
        "rel_improve_cross": rel_improve_cross,
        "cross_weight_min": cross_weight_min,
        "cross_weight_max": cross_weight_max,
        "cross_weight_sum": cross_weight_sum,
        "cross_weight_ratio": cross_weight_ratio,
        "cross_imp_min": cross_imp_min,
        "cross_imp_max": cross_imp_max,
    }

# ================================
# ===== DECISION MODEL TRAIN =====
# ================================
label_to_int = {"B1_only": 0, "B2_only": 1, "B1_B2": 2}
int_to_label = {0: "B1_only", 1: "B2_only", 2: "B1_B2"}

def build_labeled_synthetic_dataset(entries_b1, entries_b2, bird_dicts, n_two_bird, n_single_per_bird, rng):
    X = []
    y = []

    for _ in range(n_two_bird):
        e1 = entries_b1[rng.integers(0, len(entries_b1))]
        e2 = entries_b2[rng.integers(0, len(entries_b2))]
        mix = make_two_bird_mixture(
            e1["y"], e2["y"],
            random_gain(rng), random_gain(rng),
            random_shift_samples(rng), random_shift_samples(rng),
        )
        feats = extract_decision_features(mix, bird_dicts)
        if feats is None:
            continue
        X.append([feats[k] for k in FEATURE_NAMES])
        y.append(label_to_int["B1_B2"])

    for _ in range(n_single_per_bird):
        e1 = entries_b1[rng.integers(0, len(entries_b1))]
        mix = make_single_bird_mixture(e1["y"], random_gain(rng), random_shift_samples(rng))
        feats = extract_decision_features(mix, bird_dicts)
        if feats is None:
            continue
        X.append([feats[k] for k in FEATURE_NAMES])
        y.append(label_to_int["B1_only"])

    for _ in range(n_single_per_bird):
        e2 = entries_b2[rng.integers(0, len(entries_b2))]
        mix = make_single_bird_mixture(e2["y"], random_gain(rng), random_shift_samples(rng))
        feats = extract_decision_features(mix, bird_dicts)
        if feats is None:
            continue
        X.append([feats[k] for k in FEATURE_NAMES])
        y.append(label_to_int["B2_only"])

    return np.asarray(X, dtype=float), np.asarray(y, dtype=int)

def train_decision_model(bird_dicts, rng):
    entries_b1 = bird_dicts[0]
    entries_b2 = bird_dicts[1]

    X_train, y_train = build_labeled_synthetic_dataset(
        entries_b1,
        entries_b2,
        bird_dicts,
        n_two_bird=N_TRAIN_TWO_BIRD,
        n_single_per_bird=N_TRAIN_SINGLE_PER_BIRD,
        rng=rng,
    )

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            multi_class="multinomial",
            max_iter=3000,
            class_weight="balanced",
            random_state=SEED,
        )),
    ])
    clf.fit(X_train, y_train)

    info = {
        "n_train_samples": int(len(y_train)),
        "n_train_two_bird": int(np.sum(y_train == label_to_int["B1_B2"])),
        "n_train_bird1_only": int(np.sum(y_train == label_to_int["B1_only"])),
        "n_train_bird2_only": int(np.sum(y_train == label_to_int["B2_only"])),
        "feature_names": FEATURE_NAMES,
        "reconstruction_rule": "direct observed segment for one-bird decisions; exemplar-based NNLS for two-bird decisions",
    }
    return clf, info

# ================================
# ===== REAL SEGMENT DECISION =====
# ================================
def process_one_real_syllable(seg, start, bird_dicts, decision_model, seg_idx=None):
    feats = extract_decision_features(seg, bird_dicts)
    base_log = {
        "segment_index": int(seg_idx) if seg_idx is not None else -1,
        "start_sample": int(start),
        "end_sample": int(start + len(seg)),
        "start_time_s": float(start / SR),
        "end_time_s": float((start + len(seg)) / SR),
        "mid_time_s": float((start + 0.5 * len(seg)) / SR),
        "segment_length": int(len(seg)),
        "segment_dbfs": dbfs(seg),
        "accepted": False,
        "pred_label": "None",
        "pred_proba_B1_only": None,
        "pred_proba_B2_only": None,
        "pred_proba_B1_B2": None,
        "rejection_reason": "",
        "mse_before": float(np.mean(seg**2)),
        "mse_after": None,
        "pair_improve": None,
        "relative_improvement": None,
        "support_b1": None,
        "support_b2": None,
        "support_cross": None,
        "cross_weight_min": None,
        "cross_weight_max": None,
        "cross_weight_ratio": None,
        "cross_imp_min": None,
        "cross_imp_max": None,
        "raw_weight_bird1": 0.0,
        "raw_weight_bird2": 0.0,
        "contribution_bird1": 0.0,
        "contribution_bird2": 0.0,
        "mixture_reference_weight": 1.0,
        "reconstruction_mode": "",
    }

    if feats is None:
        base_log["rejection_reason"] = "no_features"
        return [], base_log

    x = np.asarray([[feats[k] for k in FEATURE_NAMES]], dtype=float)
    pred_int = int(decision_model.predict(x)[0])
    pred_label = int_to_label[pred_int]
    pred_proba = decision_model.predict_proba(x)[0].tolist()

    hyps = best_hypotheses(seg, bird_dicts)
    best_b1, best_b2, best_cross = hyps

    chosen_hyp = None
    if pred_label == "B1_only":
        chosen_hyp = best_b1
    elif pred_label == "B2_only":
        chosen_hyp = best_b2
    elif pred_label == "B1_B2":
        chosen_hyp = best_cross

    base_log.update({
        "pred_label": pred_label,
        "pred_proba_B1_only": float(pred_proba[0]),
        "pred_proba_B2_only": float(pred_proba[1]),
        "pred_proba_B1_B2": float(pred_proba[2]),
        "pair_improve": feats["pair_improve"],
        "support_b1": feats["support_b1"],
        "support_b2": feats["support_b2"],
        "support_cross": feats["support_cross"],
        "cross_weight_min": feats["cross_weight_min"],
        "cross_weight_max": feats["cross_weight_max"],
        "cross_weight_ratio": feats["cross_weight_ratio"],
        "cross_imp_min": feats["cross_imp_min"],
        "cross_imp_max": feats["cross_imp_max"],
    })

    if pred_label in ["B1_only", "B2_only"]:
        # HYBRID CHANGE:
        # use the actual observed mixture syllable directly
        # for the selected single active bird
        mse_after = 0.0
        rel_improve = 1.0
        base_log["mse_after"] = mse_after
        base_log["relative_improvement"] = rel_improve
        base_log["accepted"] = True
        base_log["reconstruction_mode"] = "direct_observed_segment"

        bird_idx = 0 if pred_label == "B1_only" else 1
        if bird_idx == 0:
            base_log["raw_weight_bird1"] = 1.0
            base_log["raw_weight_bird2"] = 0.0
            base_log["contribution_bird1"] = 1.0
            base_log["contribution_bird2"] = 0.0
        else:
            base_log["raw_weight_bird1"] = 0.0
            base_log["raw_weight_bird2"] = 1.0
            base_log["contribution_bird1"] = 0.0
            base_log["contribution_bird2"] = 1.0

        updates = [("direct", bird_idx, start, seg)]
        return updates, base_log

    if chosen_hyp is None:
        base_log["rejection_reason"] = "chosen_hypothesis_missing"
        return [], base_log

    mse_after = float(chosen_hyp["mse"])
    rel_improve = float((base_log["mse_before"] - mse_after) / (base_log["mse_before"] + 1e-12))
    base_log["mse_after"] = mse_after
    base_log["relative_improvement"] = rel_improve
    base_log["reconstruction_mode"] = "exemplar_nnls"

    # Time-varying contribution logging:
    # raw_weight_* stores the NNLS gain for each source candidate.
    # contribution_* normalizes the energy of each reconstructed local source
    # so that Bird 1 + Bird 2 = 1 for accepted two-bird segments.
    weights_arr = np.asarray(chosen_hyp["weights"], dtype=float)
    A = chosen_hyp["A"]
    if len(weights_arr) >= 2:
        base_log["raw_weight_bird1"] = float(weights_arr[0])
        base_log["raw_weight_bird2"] = float(weights_arr[1])
        local_energies = [float(np.sum((A[:, j] * weights_arr[j]) ** 2)) for j in range(2)]
        total_local_energy = float(np.sum(local_energies)) + 1e-12
        base_log["contribution_bird1"] = float(local_energies[0] / total_local_energy)
        base_log["contribution_bird2"] = float(local_energies[1] / total_local_energy)

    if rel_improve < MIN_MSE_IMPROVE:
        base_log["rejection_reason"] = "failed_global_acceptance"
        return [], base_log

    updates = []
    improves = contribution_improves(seg, chosen_hyp)
    for b_idx, (w, c, imp) in enumerate(zip(chosen_hyp["weights"], chosen_hyp["cand_infos"], improves)):
        if w > WEIGHT_THRESH and imp >= 0.0:
            updates.append(("exemplar", b_idx, float(w), int(c["shift"]), c["cand_full"]))

    if len(updates) == 0:
        base_log["rejection_reason"] = "no_final_updates"
        return [], base_log

    base_log["accepted"] = True
    return updates, base_log

# ================================
# ===== FIGURE FUNCTIONS =========
# ================================
def mel_db(y, sr=SR):
    S = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=MEL_NFFT,
        hop_length=MEL_HOP,
        n_mels=MEL_N_MELS,
    )
    return librosa.power_to_db(S, ref=np.max)

def choose_representative_syllable(sylls):
    if not sylls:
        return None
    scores = [float(np.sqrt(np.mean(seg**2) + 1e-12)) for seg, _ in sylls]
    return int(np.argmax(scores))

def plot_segmentation_panel(y, sr, sylls, title, highlight_idx=None):
    fig = plt.figure(figsize=(10.5, 5.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.3], hspace=0.30)
    axw = fig.add_subplot(gs[0, 0])
    axm = fig.add_subplot(gs[1, 0])

    librosa.display.waveshow(y, sr=sr, ax=axw)
    axw.set_title(title, pad=10)
    axw.set_xlabel("Time (s)")
    axw.set_ylabel("Amplitude")
    axw.grid(alpha=0.20, linestyle="--")

    if sylls:
        ylo, yhi = axw.get_ylim()
        for i, (seg, start) in enumerate(sylls):
            end = start + len(seg)
            t0 = start / sr
            t1 = end / sr
            axw.axvline(t0, alpha=0.18, linewidth=0.7)
            if highlight_idx is not None and i == highlight_idx:
                axw.add_patch(Rectangle((t0, ylo), t1 - t0, yhi - ylo, fill=False, linewidth=1.6))

    S_db = mel_db(y, sr)
    img = librosa.display.specshow(
        S_db,
        sr=sr,
        hop_length=MEL_HOP,
        x_axis="time",
        y_axis="mel",
        ax=axm,
    )
    axm.set_title("Mel spectrogram (dB)", pad=8)
    cbar = fig.colorbar(img, ax=axm, format="%+2.0f dB", pad=0.015)
    cbar.set_label("dB", rotation=270, labelpad=12)
    return fig

def plot_local_worked_example(seg, sr, seg_log, bird_dicts):
    hyps = best_hypotheses(seg, bird_dicts)
    if hyps is None:
        return None

    best_b1, best_b2, best_cross = hyps
    pred_label = seg_log["pred_label"]

    if pred_label == "B1_only":
        fig = plt.figure(figsize=(10.2, 7.6))
        gs = fig.add_gridspec(3, 1, hspace=0.38)

        ax1 = fig.add_subplot(gs[0, 0])
        librosa.display.waveshow(seg, sr=sr, ax=ax1)
        ax1.set_title("Local mixture segment (predicted label: Bird 1 only)", pad=10)
        ax1.set_ylabel("Amp.")
        ax1.grid(alpha=0.20, linestyle="--")

        ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
        librosa.display.waveshow(seg, sr=sr, ax=ax2)
        ax2.set_title("Observed segment assigned directly to Bird 1", pad=8)
        ax2.set_ylabel("Amp.")
        ax2.grid(alpha=0.20, linestyle="--")

        ax3 = fig.add_subplot(gs[2, 0], sharex=ax1)
        zeros = np.zeros_like(seg)
        librosa.display.waveshow(zeros, sr=sr, ax=ax3)
        ax3.set_title("Residual", pad=8)
        ax3.set_ylabel("Amp.")
        ax3.set_xlabel("Time (s)")
        ax3.grid(alpha=0.20, linestyle="--")
        return fig

    if pred_label == "B2_only":
        fig = plt.figure(figsize=(10.2, 7.6))
        gs = fig.add_gridspec(3, 1, hspace=0.38)

        ax1 = fig.add_subplot(gs[0, 0])
        librosa.display.waveshow(seg, sr=sr, ax=ax1)
        ax1.set_title("Local mixture segment (predicted label: Bird 2 only)", pad=10)
        ax1.set_ylabel("Amp.")
        ax1.grid(alpha=0.20, linestyle="--")

        ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
        librosa.display.waveshow(seg, sr=sr, ax=ax2)
        ax2.set_title("Observed segment assigned directly to Bird 2", pad=8)
        ax2.set_ylabel("Amp.")
        ax2.grid(alpha=0.20, linestyle="--")

        ax3 = fig.add_subplot(gs[2, 0], sharex=ax1)
        zeros = np.zeros_like(seg)
        librosa.display.waveshow(zeros, sr=sr, ax=ax3)
        ax3.set_title("Residual", pad=8)
        ax3.set_ylabel("Amp.")
        ax3.set_xlabel("Time (s)")
        ax3.grid(alpha=0.20, linestyle="--")
        return fig

    chosen_hyp = best_cross
    if chosen_hyp is None:
        return None

    fig = plt.figure(figsize=(10.2, 8.4))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.0, 1.0, 1.0, 1.0], hspace=0.42)

    ax1 = fig.add_subplot(gs[0, 0])
    librosa.display.waveshow(seg, sr=sr, ax=ax1)
    ax1.set_title("Local mixture segment (predicted label: Bird 1 + Bird 2)", pad=10)
    ax1.set_ylabel("Amp.")
    ax1.grid(alpha=0.20, linestyle="--")

    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    for c in chosen_hyp["cand_infos"]:
        librosa.display.waveshow(c["cand_local"], sr=sr, ax=ax2, alpha=0.8)
    ax2.set_title("Aligned candidate waveform(s)", pad=8)
    ax2.set_ylabel("Amp.")
    ax2.grid(alpha=0.20, linestyle="--")

    ax3 = fig.add_subplot(gs[2, 0], sharex=ax1)
    A = chosen_hyp["A"]
    w = np.asarray(chosen_hyp["weights"], dtype=float)
    recon = A @ w
    resid = seg - recon
    librosa.display.waveshow(seg, sr=sr, ax=ax3, alpha=0.9)
    librosa.display.waveshow(recon, sr=sr, ax=ax3, alpha=0.8)
    ax3.set_title("Mixture vs local reconstruction", pad=8)
    ax3.set_ylabel("Amp.")
    ax3.grid(alpha=0.20, linestyle="--")

    ax4 = fig.add_subplot(gs[3, 0], sharex=ax1)
    librosa.display.waveshow(resid, sr=sr, ax=ax4)
    ax4.set_title("Residual", pad=8)
    ax4.set_xlabel("Time (s)")
    ax4.set_ylabel("Amp.")
    ax4.grid(alpha=0.20, linestyle="--")

    return fig

def plot_global_waveforms(y_mix, sep_signals, sep_sum, sr=SR, title_prefix=""):
    fig, axes = plt.subplots(
        4, 1,
        figsize=(11.5, 10.0),
        sharex=True,
        constrained_layout=False
    )
    fig.subplots_adjust(hspace=0.65, top=0.95, bottom=0.08)

    ax0, ax1, ax2, ax3 = axes

    librosa.display.waveshow(y_mix, sr=sr, ax=ax0)
    ax0.set_title(f"{title_prefix} Mixture", fontsize = 11 , pad=14)
    ax0.set_ylabel("Amp.")
    ax0.grid(alpha=0.2, linestyle="--")

    librosa.display.waveshow(sep_signals[0], sr=sr, ax=ax1)
    ax1.set_title("Separated Bird 1", fontsize=11, pad=14)
    ax1.set_ylabel("Amp.")
    ax1.grid(alpha=0.2, linestyle="--")

    librosa.display.waveshow(sep_signals[1], sr=sr, ax=ax2)
    ax2.set_title("Separated Bird 2", fontsize=11, pad=14)
    ax2.set_ylabel("Amp.")
    ax2.grid(alpha=0.2, linestyle="--")

    librosa.display.waveshow(y_mix, sr=sr, ax=ax3, alpha=0.9)
    librosa.display.waveshow(sep_sum, sr=sr, ax=ax3, alpha=0.75)
    ax3.set_title("Mixture vs sum of separated outputs",fontsize=11, pad=14)
    ax3.set_ylabel("Amp.")
    ax3.set_xlabel("Time (s)")
    ax3.grid(alpha=0.2, linestyle="--")

    win_s = 0.35
    win = int(win_s * sr)
    if len(y_mix) > win + 2:
        energy = np.convolve(y_mix**2, np.ones(win) / win, mode="valid")
        p0 = int(np.argmax(energy))
        t0 = p0 / sr
        t1 = (p0 + win) / sr

        ax_in = inset_axes(ax3, width="28%", height="45%", loc="upper right", borderpad=1.2)
        seg_mix = y_mix[p0:p0 + win]
        seg_sum = sep_sum[p0:p0 + win]
        librosa.display.waveshow(seg_mix, sr=sr, ax=ax_in)
        librosa.display.waveshow(seg_sum, sr=sr, ax=ax_in, alpha=0.85)
        ax_in.set_title("Zoom", fontsize=9, pad=3)
        ax_in.set_xticks([])
        ax_in.set_yticks([])

        ylo, yhi = ax3.get_ylim()
        ax3.add_patch(Rectangle((t0, ylo), t1 - t0, yhi - ylo, fill=False, linewidth=1.2))

    return fig

def plot_mel_comparison(y_mix, sep_sum, sr=SR, title_prefix=""):
    fig = plt.figure(figsize=(10.8, 6.7))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.34)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)

    S1 = mel_db(y_mix, sr)
    S2 = mel_db(sep_sum, sr)

    vmin = min(np.min(S1), np.min(S2))
    vmax = max(np.max(S1), np.max(S2))

    img1 = librosa.display.specshow(
        S1, sr=sr, hop_length=MEL_HOP, x_axis="time", y_axis="mel",
        ax=ax1, vmin=vmin, vmax=vmax
    )
    ax1.set_title(f"{title_prefix} Mixture mel spectrogram", pad=10)

    img2 = librosa.display.specshow(
        S2, sr=sr, hop_length=MEL_HOP, x_axis="time", y_axis="mel",
        ax=ax2, vmin=vmin, vmax=vmax
    )
    ax2.set_title("Reconstructed-sum mel spectrogram", pad=10)

    cbar = fig.colorbar(img2, ax=[ax1, ax2], format="%+2.0f dB", pad=0.015)
    cbar.set_label("dB", rotation=270, labelpad=12)

    return fig

def plot_contribution_weights_over_time(seg_logs, y_mix, sr=SR, title_prefix=""):
    accepted_logs = [x for x in seg_logs if bool(x.get("accepted", False))]
    if len(accepted_logs) == 0:
        return None

    t_mid = np.asarray([x["mid_time_s"] for x in accepted_logs], dtype=float)
    b1 = np.asarray([x.get("contribution_bird1", 0.0) for x in accepted_logs], dtype=float)
    b2 = np.asarray([x.get("contribution_bird2", 0.0) for x in accepted_logs], dtype=float)
    mix_ref = np.ones_like(t_mid)

    fig, ax1 = plt.subplots(figsize=(11.2, 5.8))

    ax1.step(t_mid, mix_ref, where="mid", linestyle="--", label="Input mixture reference weight")
    ax1.step(t_mid, b1, where="mid", label="Bird 1 contribution weight")
    ax1.step(t_mid, b2, where="mid", label="Bird 2 contribution weight")
    ax1.set_ylim(-0.05, 1.08)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Normalized contribution weight")
    ax1.set_title(f"{title_prefix} Source contribution weights over time", pad=10)
    ax1.grid(alpha=0.20, linestyle="--")
    ax1.legend(loc="upper right")

    # Add a light RMS envelope of the mixture to show where vocal energy occurs.
    win = max(1, int(0.025 * sr))
    hop = max(1, int(0.010 * sr))
    if len(y_mix) >= win:
        frame_starts = np.arange(0, len(y_mix) - win + 1, hop)
        rms = np.asarray([np.sqrt(np.mean(y_mix[i:i + win] ** 2) + 1e-12) for i in frame_starts])
        if np.max(rms) > 0:
            rms = rms / np.max(rms)
        t_rms = (frame_starts + 0.5 * win) / sr
        ax2 = ax1.twinx()
        ax2.plot(t_rms, rms, alpha=0.25, label="Mixture normalized RMS")
        ax2.set_ylim(0, 1.08)
        ax2.set_ylabel("Normalized mixture RMS")

    fig.tight_layout()
    return fig

def plot_batch_bar(values, labels, ylabel, title, basepath):
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(values))
    ax.bar(x, values)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=10)
    ax.grid(axis="y", alpha=0.2, linestyle="--")
    fig.tight_layout()
    savefig_dual(fig, basepath)

# ================================
# ===== LOGGING HELPERS ==========
# ================================
def write_batch_config(mixture_files):
    cfg = {
        "SR": SR,
        "ONSET_HOP": ONSET_HOP,
        "ONSET_BACKTRACK": ONSET_BACKTRACK,
        "MIN_SEG_LEN_S": MIN_SEG_LEN_S,
        "TRIM_TOP_DB": TRIM_TOP_DB,
        "ENERGY_GATE_DB": ENERGY_GATE_DB,
        "ALIGN_MAX_SHIFT_S": ALIGN_MAX_SHIFT_S,
        "ALIGN_MAX_SHIFT": ALIGN_MAX_SHIFT,
        "N_MFCC": N_MFCC,
        "MFCC_NFFT": MFCC_NFFT,
        "MFCC_HOP": MFCC_HOP,
        "TOPK_COARSE": TOPK_COARSE,
        "TOPK_FINAL_PER_BIRD": TOPK_FINAL_PER_BIRD,
        "MIN_MSE_IMPROVE": MIN_MSE_IMPROVE,
        "WEIGHT_THRESH": WEIGHT_THRESH,
        "N_TRAIN_TWO_BIRD": N_TRAIN_TWO_BIRD,
        "N_TRAIN_SINGLE_PER_BIRD": N_TRAIN_SINGLE_PER_BIRD,
        "iso_dirs": iso_dirs,
        "mix_dir": mix_dir,
        "mixture_files": mixture_files,
        "hybrid_rule": "direct observed segment for one-bird predictions",
    }
    with open(run_config_json, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

def write_segment_logs_csv(seg_logs, out_csv):
    if len(seg_logs) == 0:
        return
    fieldnames = list(seg_logs[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(seg_logs)

def write_contribution_weights_csv(seg_logs, out_csv):
    if len(seg_logs) == 0:
        return

    fieldnames = [
        "segment_index",
        "start_time_s",
        "end_time_s",
        "mid_time_s",
        "pred_label",
        "reconstruction_mode",
        "accepted",
        "mixture_reference_weight",
        "raw_weight_bird1",
        "raw_weight_bird2",
        "contribution_bird1",
        "contribution_bird2",
        "pred_proba_B1_only",
        "pred_proba_B2_only",
        "pred_proba_B1_B2",
    ]

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in seg_logs:
            writer.writerow({k: row.get(k, None) for k in fieldnames})

# ================================
# ===== PER-MIXTURE PROCESS ======
# ================================
def process_mixture_file(mix_path, bird_dicts, decision_model):
    mix_name = os.path.splitext(os.path.basename(mix_path))[0]
    mix_out_dir = os.path.join(output_root, mix_name)
    os.makedirs(mix_out_dir, exist_ok=True)

    figs_dir = os.path.join(mix_out_dir, "paper_figures")
    os.makedirs(figs_dir, exist_ok=True)

    diagnostics_dir = os.path.join(mix_out_dir, "diagnostics")
    os.makedirs(diagnostics_dir, exist_ok=True)

    segment_log_csv = os.path.join(diagnostics_dir, "segment_diagnostics.csv")
    contribution_weights_csv = os.path.join(diagnostics_dir, "source_contribution_weights_over_time.csv")
    mixture_summary_json = os.path.join(diagnostics_dir, "mixture_summary.json")

    print(f"\n=== Processing: {mix_name} ===")

    y_mix, _ = librosa.load(mix_path, sr=SR)
    y_mix = clean_audio(y_mix, sr=SR, top_db=TRIM_TOP_DB)
    mix_sylls = extract_syllables(y_mix, sr=SR)
    mix_len = len(y_mix)

    print(f"Mixture syllables detected: {len(mix_sylls)}")

    hi_mix = choose_representative_syllable(mix_sylls)
    fig = plot_segmentation_panel(
        y_mix,
        SR,
        mix_sylls,
        f"{mix_name}: mixture segmentation",
        highlight_idx=hi_mix,
    )
    savefig_dual(fig, os.path.join(figs_dir, "Fig1_segmentation"))

    sep_signals = [np.zeros(mix_len, dtype=float) for _ in range(2)]
    all_seg_logs = []

    for idx, (seg, start) in enumerate(mix_sylls):
        updates, seg_log = process_one_real_syllable(seg, start, bird_dicts, decision_model, seg_idx=idx)
        all_seg_logs.append(seg_log)

        for upd in updates:
            if upd[0] == "direct":
                _, b_idx, insert_pos, direct_seg = upd
                addition = reconstruct_direct_segment(direct_seg, mix_len, insert_pos)
                sep_signals[b_idx] += addition
            else:
                _, b_idx, weight, shift, cand = upd
                addition = reconstruct_weighted_shifted(weight, shift, cand, mix_len, start)
                sep_signals[b_idx] += addition

        if idx % 10 == 0 or idx == len(mix_sylls) - 1:
            print(f"Syllable {idx+1}/{len(mix_sylls)} processed.")

    for i, y in enumerate(sep_signals):
        sf.write(os.path.join(mix_out_dir, f"bird{i+1}.wav"), y, SR)
    sf.write(os.path.join(mix_out_dir, "mixture_cleaned.wav"), y_mix, SR)

    write_segment_logs_csv(all_seg_logs, segment_log_csv)
    write_contribution_weights_csv(all_seg_logs, contribution_weights_csv)

    sep_sum = sep_signals[0] + sep_signals[1]
    mse_global = np.mean((y_mix - sep_sum) ** 2)
    explained_var = 1.0 - (mse_global / (np.var(y_mix) + 1e-12))
    power_mix = np.sum(y_mix**2)
    power_sum = np.sum(sep_sum**2)
    energy_ratio = power_sum / (power_mix + 1e-12)

    accepted_count = sum(int(bool(x["accepted"])) for x in all_seg_logs)
    rel_vals = [x["relative_improvement"] for x in all_seg_logs if x["relative_improvement"] is not None]
    mean_local_improve = float(np.mean(rel_vals)) if len(rel_vals) else np.nan
    pair_vals = [x["pair_improve"] for x in all_seg_logs if x["pair_improve"] is not None]
    mean_pair_improve = float(np.mean(pair_vals)) if len(pair_vals) else np.nan

    pred_b1_only = sum(1 for x in all_seg_logs if x["accepted"] and x["pred_label"] == "B1_only")
    pred_b2_only = sum(1 for x in all_seg_logs if x["accepted"] and x["pred_label"] == "B2_only")
    pred_b1b2 = sum(1 for x in all_seg_logs if x["accepted"] and x["pred_label"] == "B1_B2")

    direct_single_count = sum(1 for x in all_seg_logs if x["accepted"] and x["reconstruction_mode"] == "direct_observed_segment")
    exemplar_count = sum(1 for x in all_seg_logs if x["accepted"] and x["reconstruction_mode"] == "exemplar_nnls")

    bird_energies = [float(np.sum(y**2)) for y in sep_signals]

    local_fig_written = False
    if hi_mix is not None and hi_mix < len(mix_sylls):
        ex_seg, _ = mix_sylls[hi_mix]
        ex_log = all_seg_logs[hi_mix]
        fig = plot_local_worked_example(ex_seg, SR, ex_log, bird_dicts)
        if fig is not None:
            savefig_dual(fig, os.path.join(figs_dir, "Fig2_local_example"))
            local_fig_written = True

    fig = plot_global_waveforms(y_mix, sep_signals, sep_sum, sr=SR, title_prefix=mix_name + ":")
    savefig_dual(fig, os.path.join(figs_dir, "Fig3_global_waveforms"))

    fig = plot_mel_comparison(y_mix, sep_sum, sr=SR, title_prefix=mix_name + ":")
    savefig_dual(fig, os.path.join(figs_dir, "Fig4_mel_comparison"))

    fig = plot_contribution_weights_over_time(all_seg_logs, y_mix, sr=SR, title_prefix=mix_name + ":")
    if fig is not None:
        savefig_dual(fig, os.path.join(figs_dir, "Fig5_source_contribution_weights_over_time"))

    mixture_summary = {
        "mix_name": mix_name,
        "mix_path": mix_path,
        "n_samples": int(len(y_mix)),
        "n_syllables_detected": int(len(mix_sylls)),
        "mse_global": float(mse_global),
        "explained_variance": float(explained_var),
        "energy_ratio": float(energy_ratio),
        "accepted_local_fits": int(accepted_count),
        "mean_local_relative_improvement": float(mean_local_improve) if not np.isnan(mean_local_improve) else None,
        "mean_pair_improve": float(mean_pair_improve) if not np.isnan(mean_pair_improve) else None,
        "pred_segments_bird1_only": int(pred_b1_only),
        "pred_segments_bird2_only": int(pred_b2_only),
        "pred_segments_bird1_bird2": int(pred_b1b2),
        "direct_single_segment_assignments": int(direct_single_count),
        "exemplar_two_bird_reconstructions": int(exemplar_count),
        "bird1_output_energy": bird_energies[0],
        "bird2_output_energy": bird_energies[1],
        "local_example_generated": bool(local_fig_written),
        "contribution_weights_csv": contribution_weights_csv,
    }

    with open(mixture_summary_json, "w", encoding="utf-8") as f:
        json.dump(mixture_summary, f, indent=2, ensure_ascii=False)

    print("Assessment:")
    print(f" - MSE (mixture vs sum): {mse_global:.4e}")
    print(f" - Explained variance (1 - MSE/Var): {explained_var:.4f}")
    print(f" - Energy ratio (outputs / mixture): {energy_ratio:.4f}")
    print(f" - Accepted local fits: {accepted_count}/{len(all_seg_logs)}")
    print(f" - Mean local relative improvement: {mean_local_improve:.4f}" if not np.isnan(mean_local_improve) else " - Mean local relative improvement: n/a")
    print(f" - Mean pair improvement: {mean_pair_improve:.4f}" if not np.isnan(mean_pair_improve) else " - Mean pair improvement: n/a")
    print(f" - Predicted Bird1-only segments: {pred_b1_only}")
    print(f" - Predicted Bird2-only segments: {pred_b2_only}")
    print(f" - Predicted Bird1+Bird2 segments: {pred_b1b2}")
    print(f" - Direct one-bird segment assignments: {direct_single_count}")
    print(f" - Exemplar-based two-bird reconstructions: {exemplar_count}")

    return mixture_summary

# ================================
# ============== MAIN ============
# ================================
def main():
    rng = np.random.default_rng(SEED)
    random.seed(SEED)

    mix_files = sorted([f for f in os.listdir(mix_dir) if f.lower().endswith(".wav")])
    if len(mix_files) == 0:
        raise ValueError(f"No .wav files found in {mix_dir}")

    print("Building per-bird syllable dictionaries ...")
    bird_dicts = [
        build_bird_dictionary(iso_dirs[0], "Green 04"),
        build_bird_dictionary(iso_dirs[1], "Green 05"),
    ]
    print("Dictionary sizes:", [len(b) for b in bird_dicts])

    write_batch_config(mix_files)

    print("\nTraining learned decision model on synthetic data ...")
    decision_model, model_info = train_decision_model(bird_dicts, rng)
    with open(decision_model_info_json, "w", encoding="utf-8") as f:
        json.dump(model_info, f, indent=2, ensure_ascii=False)
    print("Decision model info saved to:", decision_model_info_json)

    all_summaries = []
    for fname in mix_files:
        mix_path = os.path.join(mix_dir, fname)
        summary = process_mixture_file(mix_path, bird_dicts, decision_model)
        all_summaries.append(summary)

    if len(all_summaries) > 0:
        fieldnames = list(all_summaries[0].keys())
        with open(summary_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_summaries)

    print("\n=== Batch complete ===")
    print("Summary CSV written to:", summary_csv)

    evs = [x["explained_variance"] for x in all_summaries]
    msel = [x["mse_global"] for x in all_summaries]
    er = [x["energy_ratio"] for x in all_summaries]
    loc = [x["mean_local_relative_improvement"] for x in all_summaries if x["mean_local_relative_improvement"] is not None]
    labels = [x["mix_name"] for x in all_summaries]

    print("\nOverall across real mixtures:")
    print(f" - Number of mixtures: {len(all_summaries)}")
    print(f" - Mean explained variance: {np.mean(evs):.4f}")
    print(f" - Mean global MSE: {np.mean(msel):.4e}")
    print(f" - Mean energy ratio: {np.mean(er):.4f}")
    if len(loc):
        print(f" - Mean local relative improvement: {np.mean(loc):.4f}")

    plot_batch_bar(
        evs,
        labels,
        ylabel="Explained variance",
        title="Explained variance across real mixtures",
        basepath=os.path.join(batch_fig_dir, "real_mixture_summary_explained_variance"),
    )

    if len(loc) == len(labels):
        plot_batch_bar(
            loc,
            labels,
            ylabel="Mean local relative improvement",
            title="Mean local relative improvement across real mixtures",
            basepath=os.path.join(batch_fig_dir, "real_mixture_summary_local_improvement"),
        )

if __name__ == "__main__":
    main()