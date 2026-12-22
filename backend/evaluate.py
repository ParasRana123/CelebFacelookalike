"""
Comprehensive Evaluation Suite for CelebFacelookalike (VGGFace ResNet50 + Cosine Similarity).

Computes resume-worthy and scientifically honest metrics directly on the indexed
celebrity embeddings (14,713 images across 126 identities, 2048-D L2-normalized):
  1. Dataset & index statistics
  2. Leave-one-out identification / retrieval (Rank-1/3/5/10, Macro Rank-1, MRR, mAP)
     - Both standard LOO and near-duplicate-filtered LOO (cos_sim < 0.9999)
  3. 5-fold stratified Nearest-Centroid classification (Accuracy, Macro/Weighted P/R/F1)
  4. Face verification over balanced genuine/impostor pairs
     (ROC-AUC, EER, optimal threshold, TAR@FAR=1%, TAR@FAR=0.1%, d-prime, sim distributions)
  5. Latency & memory benchmarks (mmap vs pickle load, vectorized BLAS np.dot vs sklearn loop)
  6. Optional (--with-model): live MTCNN + VGGFace ResNet50 end-to-end inference latency

Usage:
    python evaluate.py
    python evaluate.py --with-model --num-live-samples 20
"""

import argparse
import collections
import json
import os
import pickle
import sys
import time
import tracemalloc

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine_similarity
from sklearn.model_selection import StratifiedKFold

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "Data")
if not os.path.exists(DATA_DIR):
    DATA_DIR = os.path.join(PROJECT_DIR, "data")

EMBEDDING_PKL = os.path.join(BASE_DIR, "embedding.pkl")
FILENAMES_PKL = os.path.join(BASE_DIR, "filenames.pkl")
NORMALIZED_NPY = os.path.join(BASE_DIR, "normalized_embeddings.npy")
OUTPUT_JSON = os.path.join(BASE_DIR, "evaluation_results.json")


def extract_identity(path_str: str) -> str:
    """Extract ground-truth celebrity folder name from a stored path."""
    parts = str(path_str).replace("\\", "/").split("/")
    if len(parts) >= 2:
        return parts[-2].strip()
    return "UNKNOWN"


def load_data():
    with open(FILENAMES_PKL, "rb") as f:
        filenames = pickle.load(f)

    t0 = time.perf_counter()
    emb_mmap = np.load(NORMALIZED_NPY, mmap_mode="r")
    mmap_load_ms = (time.perf_counter() - t0) * 1000.0

    # Materialize float32 matrix for fast batched BLAS evaluation
    emb = np.array(emb_mmap, dtype=np.float32, copy=True)

    # Ensure unit L2 norm
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb /= norms

    raw_labels = [extract_identity(p) for p in filenames]
    unique_labels = sorted(set(raw_labels))
    label_to_id = {name: i for i, name in enumerate(unique_labels)}
    y = np.array([label_to_id[name] for name in raw_labels], dtype=np.int32)

    return filenames, emb, y, unique_labels, mmap_load_ms


def compute_dataset_stats(filenames, emb, y, unique_labels):
    counts = np.bincount(y)
    stats = {
        "total_images": int(emb.shape[0]),
        "embedding_dim": int(emb.shape[1]),
        "embedding_dtype": str(emb.dtype),
        "num_identities": int(len(unique_labels)),
        "images_per_identity_min": int(counts.min()),
        "images_per_identity_max": int(counts.max()),
        "images_per_identity_mean": round(float(counts.mean()), 2),
        "images_per_identity_median": round(float(np.median(counts)), 2),
        "nan_count": int(np.isnan(emb).sum()),
        "inf_count": int(np.isinf(emb).sum()),
        "normalized_npy_size_mb": round(os.path.getsize(NORMALIZED_NPY) / (1024 ** 2), 2)
        if os.path.exists(NORMALIZED_NPY)
        else None,
        "embedding_pkl_size_mb": round(os.path.getsize(EMBEDDING_PKL) / (1024 ** 2), 2)
        if os.path.exists(EMBEDDING_PKL)
        else None,
        "filenames_pkl_size_mb": round(os.path.getsize(FILENAMES_PKL) / (1024 ** 2), 2)
        if os.path.exists(FILENAMES_PKL)
        else None,
    }
    return stats


def _eval_retrieval_batch(sim_batch, y_batch, y_all, class_counts, batch_start, dup_threshold=None):
    """Evaluate exact image-level and unique-identity retrieval metrics for a batch."""
    bsz, n_total = sim_batch.shape
    row_idx = np.arange(bsz)
    col_self = batch_start + row_idx

    # Mask self-similarity
    sim_batch[row_idx, col_self] = -np.inf

    dup_queries = 0
    if dup_threshold is not None:
        dup_mask = sim_batch >= dup_threshold
        dup_queries = int(dup_mask.any(axis=1).sum())
        sim_batch[dup_mask] = -np.inf

    # Sort all similarities descending per row
    order = np.argsort(-sim_batch, axis=1)
    sorted_labels = y_all[order]
    matches = sorted_labels == y_batch[:, None]

    # Exclude self (and any masked duplicates) from AP denominator
    if dup_threshold is not None:
        n_masked_same = (dup_mask & (y_all[None, :] == y_batch[:, None])).sum(axis=1)
        valid_pos = np.maximum(0, class_counts[y_batch] - 1 - n_masked_same)
    else:
        valid_pos = class_counts[y_batch] - 1

    # Image-level Rank-K (is a same-identity image within top-K?)
    r1_img = matches[:, 0]
    r3_img = matches[:, :3].any(axis=1)
    r5_img = matches[:, :5].any(axis=1)
    r10_img = matches[:, :10].any(axis=1)

    # Raw image-level MRR & exact mAP
    mrr_img = np.zeros(bsz, dtype=np.float64)
    ap_vals = np.zeros(bsz, dtype=np.float64)
    # Unique-identity Rank-K & MRR (matches app behavior of returning top-K distinct celebrities)
    r1_uniq = np.zeros(bsz, dtype=bool)
    r3_uniq = np.zeros(bsz, dtype=bool)
    r5_uniq = np.zeros(bsz, dtype=bool)
    r10_uniq = np.zeros(bsz, dtype=bool)
    mrr_uniq = np.zeros(bsz, dtype=np.float64)
    valid_query = valid_pos > 0

    for i in range(bsz):
        if not valid_query[i]:
            continue
        m_row = matches[i]
        pos_ranks = np.flatnonzero(m_row)  # 0-indexed
        if pos_ranks.size == 0:
            continue

        # Image-level MRR
        first_rank = pos_ranks[0] + 1
        mrr_img[i] = 1.0 / first_rank

        # Exact Average Precision (over all valid positives in the gallery)
        # Note: limit to valid (unmasked) positions automatically since masked are -inf (at end)
        tp_cumsum = np.arange(1, pos_ranks.size + 1, dtype=np.float64)
        precisions = tp_cumsum / (pos_ranks + 1.0)
        # Guard against any masked item accidentally matching y_batch
        k_pos = int(valid_pos[i])
        if pos_ranks.size > k_pos:
            precisions = precisions[:k_pos]
        ap_vals[i] = precisions.sum() / k_pos

        # Unique-identity ranking (walk sorted_labels until true identity appears)
        target = y_batch[i]
        seen = set()
        uniq_rank = 0
        # Only need to check up to first_rank (since match is guaranteed there)
        for lbl in sorted_labels[i, : first_rank]:
            if lbl not in seen:
                seen.add(int(lbl))
                uniq_rank += 1
                if lbl == target:
                    break
        if uniq_rank == 1:
            r1_uniq[i] = True
        if uniq_rank <= 3:
            r3_uniq[i] = True
        if uniq_rank <= 5:
            r5_uniq[i] = True
        if uniq_rank <= 10:
            r10_uniq[i] = True
        mrr_uniq[i] = 1.0 / uniq_rank

    return {
        "valid_query": valid_query,
        "dup_queries": dup_queries,
        "r1_img": r1_img,
        "r3_img": r3_img,
        "r5_img": r5_img,
        "r10_img": r10_img,
        "mrr_img": mrr_img,
        "ap": ap_vals,
        "r1_uniq": r1_uniq,
        "r3_uniq": r3_uniq,
        "r5_uniq": r5_uniq,
        "r10_uniq": r10_uniq,
        "mrr_uniq": mrr_uniq,
    }


def compute_leave_one_out_metrics(emb, y, num_classes, batch_size=512, dup_threshold=None):
    n = emb.shape[0]
    class_counts = np.bincount(y, minlength=num_classes)

    r1_img = np.zeros(n, dtype=bool)
    r3_img = np.zeros(n, dtype=bool)
    r5_img = np.zeros(n, dtype=bool)
    r10_img = np.zeros(n, dtype=bool)
    mrr_img = np.zeros(n, dtype=np.float64)
    ap_vals = np.zeros(n, dtype=np.float64)

    r1_uniq = np.zeros(n, dtype=bool)
    r3_uniq = np.zeros(n, dtype=bool)
    r5_uniq = np.zeros(n, dtype=bool)
    r10_uniq = np.zeros(n, dtype=bool)
    mrr_uniq = np.zeros(n, dtype=np.float64)
    valid_mask = np.zeros(n, dtype=bool)

    dup_query_count = 0
    near_dup_pair_count = 0
    t0 = time.perf_counter()

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        sim_batch = emb[start:end] @ emb.T  # float32 BLAS matmul

        if dup_threshold is None:
            # Count exact/near-duplicate pairs once (upper triangle)
            row_idx = np.arange(end - start)
            col_self = start + row_idx
            tmp = sim_batch.copy()
            tmp[row_idx, col_self] = -np.inf
            # count pairs (i < j) with sim >= 0.9999
            for r in range(end - start):
                gi = start + r
                near_dup_pair_count += int((tmp[r, gi + 1 :] >= 0.9999).sum())

        res = _eval_retrieval_batch(
            sim_batch, y[start:end], y, class_counts, start, dup_threshold=dup_threshold
        )
        dup_query_count += res["dup_queries"]
        valid_mask[start:end] = res["valid_query"]
        r1_img[start:end] = res["r1_img"]
        r3_img[start:end] = res["r3_img"]
        r5_img[start:end] = res["r5_img"]
        r10_img[start:end] = res["r10_img"]
        mrr_img[start:end] = res["mrr_img"]
        ap_vals[start:end] = res["ap"]
        r1_uniq[start:end] = res["r1_uniq"]
        r3_uniq[start:end] = res["r3_uniq"]
        r5_uniq[start:end] = res["r5_uniq"]
        r10_uniq[start:end] = res["r10_uniq"]
        mrr_uniq[start:end] = res["mrr_uniq"]

    elapsed = time.perf_counter() - t0
    v = valid_mask

    # Macro-averaged metrics across all 126 identities (equal weight per celebrity)
    macro_r1 = []
    macro_r5_uniq = []
    macro_mrr_uniq = []
    macro_ap = []
    for c in range(num_classes):
        cm = v & (y == c)
        if cm.any():
            macro_r1.append(r1_img[cm].mean())
            macro_r5_uniq.append(r5_uniq[cm].mean())
            macro_mrr_uniq.append(mrr_uniq[cm].mean())
            macro_ap.append(ap_vals[cm].mean())

    result = {
        "queries_evaluated": int(v.sum()),
        "queries_with_near_duplicate": int(dup_query_count) if dup_threshold is not None else None,
        "elapsed_sec": round(elapsed, 2),
        "rank1_accuracy_pct": round(float(r1_img[v].mean() * 100), 2),
        "rank3_image_accuracy_pct": round(float(r3_img[v].mean() * 100), 2),
        "rank5_image_accuracy_pct": round(float(r5_img[v].mean() * 100), 2),
        "rank10_image_accuracy_pct": round(float(r10_img[v].mean() * 100), 2),
        "rank3_unique_identity_pct": round(float(r3_uniq[v].mean() * 100), 2),
        "rank5_unique_identity_pct": round(float(r5_uniq[v].mean() * 100), 2),
        "rank10_unique_identity_pct": round(float(r10_uniq[v].mean() * 100), 2),
        "mrr_image": round(float(mrr_img[v].mean()), 4),
        "mrr_unique_identity": round(float(mrr_uniq[v].mean()), 4),
        "mAP": round(float(ap_vals[v].mean()), 4),
        "macro_rank1_pct": round(float(np.mean(macro_r1) * 100), 2),
        "macro_rank5_unique_pct": round(float(np.mean(macro_r5_uniq) * 100), 2),
        "macro_mrr_unique": round(float(np.mean(macro_mrr_uniq)), 4),
        "macro_mAP": round(float(np.mean(macro_ap)), 4),
    }
    if dup_threshold is None:
        result["near_duplicate_pairs_ge_0_9999"] = int(near_dup_pair_count)
    return result


def compute_centroid_cv_metrics(emb, y, num_classes, n_splits=5, seed=42):
    """5-fold stratified Nearest-Centroid (Cosine Prototype) classification."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    top1_list, top5_list = [], []
    macro_p_list, macro_r_list, macro_f1_list, weighted_f1_list = [], [], [], []

    for train_idx, test_idx in skf.split(emb, y):
        X_tr, y_tr = emb[train_idx], y[train_idx]
        X_te, y_te = emb[test_idx], y[test_idx]

        # Compute L2-normalized class prototype (centroid)
        centroids = np.zeros((num_classes, emb.shape[1]), dtype=np.float32)
        for c in range(num_classes):
            vec = X_tr[y_tr == c].mean(axis=0)
            norm = np.linalg.norm(vec)
            centroids[c] = vec / norm if norm > 0 else vec

        sims = X_te @ centroids.T
        preds_top1 = np.argmax(sims, axis=1)
        top5 = np.argpartition(-sims, kth=4, axis=1)[:, :5]
        in_top5 = np.any(top5 == y_te[:, None], axis=1)

        top1_list.append(accuracy_score(y_te, preds_top1))
        top5_list.append(float(in_top5.mean()))
        macro_p_list.append(precision_score(y_te, preds_top1, average="macro", zero_division=0))
        macro_r_list.append(recall_score(y_te, preds_top1, average="macro", zero_division=0))
        macro_f1_list.append(f1_score(y_te, preds_top1, average="macro", zero_division=0))
        weighted_f1_list.append(f1_score(y_te, preds_top1, average="weighted", zero_division=0))

    def mean_std(arr, scale=1.0):
        return {
            "mean": round(float(np.mean(arr) * scale), 2 if scale == 100 else 4),
            "std": round(float(np.std(arr) * scale), 2 if scale == 100 else 4),
        }

    return {
        "folds": n_splits,
        "top1_accuracy_pct": mean_std(top1_list, 100.0),
        "top5_accuracy_pct": mean_std(top5_list, 100.0),
        "macro_precision": mean_std(macro_p_list, 1.0),
        "macro_recall": mean_std(macro_r_list, 1.0),
        "macro_f1": mean_std(macro_f1_list, 1.0),
        "weighted_f1": mean_std(weighted_f1_list, 1.0),
    }


def compute_verification_metrics(emb, y, num_classes, n_pos=50000, n_neg=50000, seed=42):
    """Balanced genuine vs impostor pair verification benchmark."""
    rng = np.random.default_rng(seed)
    class_indices = [np.flatnonzero(y == c) for c in range(num_classes)]

    # Sample genuine (same-identity) pairs uniformly across classes
    pos_scores = np.empty(n_pos, dtype=np.float32)
    valid_classes = [c for c in range(num_classes) if len(class_indices[c]) >= 2]
    chosen_classes = rng.choice(valid_classes, size=n_pos, replace=True)
    for idx, c in enumerate(chosen_classes):
        idxs = class_indices[c]
        a, b = rng.choice(idxs, size=2, replace=False)
        pos_scores[idx] = float(np.dot(emb[a], emb[b]))

    # Sample impostor (different-identity) pairs
    neg_scores = np.empty(n_neg, dtype=np.float32)
    count = 0
    while count < n_neg:
        batch = min(n_neg - count, 10000)
        ia = rng.integers(0, len(y), size=batch)
        ib = rng.integers(0, len(y), size=batch)
        diff = y[ia] != y[ib]
        ia, ib = ia[diff], ib[diff]
        scores = np.einsum("ij,ij->i", emb[ia], emb[ib])
        take = min(len(scores), n_neg - count)
        neg_scores[count : count + take] = scores[:take]
        count += take

    y_true = np.concatenate([np.ones(n_pos, dtype=np.int32), np.zeros(n_neg, dtype=np.int32)])
    y_score = np.concatenate([pos_scores, neg_scores])

    roc_auc = float(roc_auc_score(y_true, y_score))
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr

    eer_idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    eer_thresh = float(thresholds[eer_idx])

    preds = (y_score >= eer_thresh).astype(np.int32)
    ver_acc = float(accuracy_score(y_true, preds))
    ver_prec = float(precision_score(y_true, preds))
    ver_rec = float(recall_score(y_true, preds))
    ver_f1 = float(f1_score(y_true, preds))

    # TAR @ FAR = 1% and 0.1%
    tar_at_far_1 = float(np.interp(0.01, fpr, tpr))
    tar_at_far_01 = float(np.interp(0.001, fpr, tpr))
    tar_at_far_5 = float(np.interp(0.05, fpr, tpr))

    # Optimal accuracy threshold search across ROC thresholds (subsampled)
    best_acc = ver_acc
    best_thresh = eer_thresh
    # FPR + FNR minimized gives max accuracy on balanced pairs
    acc_curve = 1.0 - 0.5 * (fpr + fnr)
    best_idx = int(np.argmax(acc_curve))
    best_acc = float(acc_curve[best_idx])
    best_thresh = float(thresholds[best_idx])

    # Cosine similarity distribution stats & d-prime separability
    pos_mean, pos_std = float(pos_scores.mean()), float(pos_scores.std())
    neg_mean, neg_std = float(neg_scores.mean()), float(neg_scores.std())
    d_prime = float(abs(pos_mean - neg_mean) / np.sqrt(0.5 * (pos_std ** 2 + neg_std ** 2)))

    return {
        "genuine_pairs": n_pos,
        "impostor_pairs": n_neg,
        "sampling": "class-balanced genuine pairs, random cross-identity impostor pairs (seed=42)",
        "roc_auc": round(roc_auc, 4),
        "eer_pct": round(eer * 100, 2),
        "eer_threshold": round(eer_thresh, 4),
        "accuracy_at_eer_pct": round(ver_acc * 100, 2),
        "precision_at_eer": round(ver_prec, 4),
        "recall_at_eer": round(ver_rec, 4),
        "f1_at_eer": round(ver_f1, 4),
        "best_accuracy_pct": round(best_acc * 100, 2),
        "best_accuracy_threshold": round(best_thresh, 4),
        "tar_at_far_5pct": round(tar_at_far_5 * 100, 2),
        "tar_at_far_1pct": round(tar_at_far_1 * 100, 2),
        "tar_at_far_0_1pct": round(tar_at_far_01 * 100, 2),
        "genuine_cos_sim_mean": round(pos_mean, 4),
        "genuine_cos_sim_std": round(pos_std, 4),
        "impostor_cos_sim_mean": round(neg_mean, 4),
        "impostor_cos_sim_std": round(neg_std, 4),
        "d_prime_separability": round(d_prime, 3),
        "genuine_near_dup_rate_ge_0_9999_pct": round(float((pos_scores >= 0.9999).mean() * 100), 3),
    }


def compute_system_benchmarks(emb, filenames, mmap_load_ms, seed=42):
    rng = np.random.default_rng(seed)

    # 1. Pickle load time & peak memory vs mmap
    tracemalloc.start()
    t0 = time.perf_counter()
    with open(EMBEDDING_PKL, "rb") as f:
        raw_pkl = pickle.load(f)
    pkl_load_ms = (time.perf_counter() - t0) * 1000.0
    _, pkl_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    raw_arr = np.asarray(raw_pkl, dtype=np.float32)
    del raw_pkl

    # Measure mmap open memory
    tracemalloc.start()
    t0 = time.perf_counter()
    mm = np.load(NORMALIZED_NPY, mmap_mode="r")
    mmap_reopen_ms = (time.perf_counter() - t0) * 1000.0
    _, mmap_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del mm

    # 2. Vectorized BLAS cosine search latency (matching main.py recommend())
    q_indices = rng.choice(emb.shape[0], size=500, replace=False)
    # Warmup
    for _ in range(10):
        s = np.dot(emb, emb[q_indices[0]])
        _ = np.argsort(s)[::-1]

    vec_times_ms = []
    for idx in q_indices:
        feat = emb[idx]
        t0 = time.perf_counter()
        feat_norm = np.linalg.norm(feat)
        q = feat / feat_norm if feat_norm > 0 else feat
        similarity = np.dot(emb, q)
        _ = np.argsort(similarity)[::-1]
        vec_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # Dot-product only latency (excluding argsort)
    dot_times_ms = []
    for idx in q_indices:
        q = emb[idx]
        t0 = time.perf_counter()
        _ = np.dot(emb, q)
        dot_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # 3. Naive sklearn pairwise loop baseline (typical unoptimized tutorial approach)
    naive_times_ms = []
    for idx in q_indices[:10]:
        q = raw_arr[idx].reshape(1, -1)
        t0 = time.perf_counter()
        sims = [sk_cosine_similarity(q, raw_arr[j].reshape(1, -1))[0][0] for j in range(raw_arr.shape[0])]
        _ = sorted(range(len(sims)), key=lambda k: sims[k], reverse=True)
        naive_times_ms.append((time.perf_counter() - t0) * 1000.0)

    vec_mean_ms = float(np.mean(vec_times_ms))
    naive_mean_ms = float(np.mean(naive_times_ms))
    del raw_arr

    return {
        "pickle_load_ms": round(pkl_load_ms, 2),
        "pickle_peak_ram_mb": round(pkl_peak_bytes / (1024 ** 2), 2),
        "mmap_load_ms": round(min(mmap_load_ms, mmap_reopen_ms), 2),
        "mmap_initial_load_ms": round(mmap_load_ms, 2),
        "mmap_reopen_ms": round(mmap_reopen_ms, 2),
        "mmap_peak_ram_overhead_mb": round(mmap_peak_bytes / (1024 ** 2), 4),
        "load_speedup_x": round(pkl_load_ms / max(mmap_reopen_ms, 1e-6), 1),
        "vectorized_search_mean_ms": round(vec_mean_ms, 3),
        "vectorized_search_p50_ms": round(float(np.percentile(vec_times_ms, 50)), 3),
        "vectorized_search_p95_ms": round(float(np.percentile(vec_times_ms, 95)), 3),
        "vectorized_search_p99_ms": round(float(np.percentile(vec_times_ms, 99)), 3),
        "vectorized_dot_only_mean_ms": round(float(np.mean(dot_times_ms)), 3),
        "vectorized_qps": round(1000.0 / vec_mean_ms, 1),
        "naive_sklearn_loop_mean_ms": round(naive_mean_ms, 2),
        "search_speedup_vs_naive_x": round(naive_mean_ms / max(vec_mean_ms, 1e-6), 1),
    }


def benchmark_live_pipeline(num_samples=20, seed=42):
    """Benchmark MTCNN detection rate + end-to-end VGGFace ResNet50 latency."""
    import glob
    import types
    import cv2
    from PIL import Image

    # Keras 2.x compatibility shim for keras-vggface
    if "keras.engine.topology" not in sys.modules:
        _topology = types.ModuleType("keras.engine.topology")
        try:
            from keras.utils import layer_utils as _layer_utils
            _topology.get_source_inputs = getattr(_layer_utils, "get_source_inputs", None)
        except Exception:
            pass
        if getattr(_topology, "get_source_inputs", None) is None:
            from tensorflow.keras.utils import get_source_inputs as _gsi
            _topology.get_source_inputs = _gsi
        sys.modules["keras.engine.topology"] = _topology

    if "keras.utils.data_utils" not in sys.modules:
        _data_utils = types.ModuleType("keras.utils.data_utils")
        from tensorflow.keras.utils import get_file as _gf
        _data_utils.get_file = _gf
        sys.modules["keras.utils.data_utils"] = _data_utils

    if "keras.utils.layer_utils" not in sys.modules:
        _layer_utils_mod = types.ModuleType("keras.utils.layer_utils")
        from tensorflow.keras.utils import get_source_inputs as _gsi
        _layer_utils_mod.get_source_inputs = _gsi
        sys.modules["keras.utils.layer_utils"] = _layer_utils_mod

    from mtcnn import MTCNN
    from keras_vggface.utils import preprocess_input
    from keras_vggface.vggface import VGGFace

    rng = np.random.default_rng(seed)
    all_imgs = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        all_imgs.extend(glob.glob(os.path.join(DATA_DIR, "*", ext)))
    if not all_imgs:
        return {"error": "No images found in Data/"}

    chosen = rng.choice(all_imgs, size=min(num_samples, len(all_imgs)), replace=False)
    detector = MTCNN()
    model = VGGFace(model="resnet50", include_top=False, input_shape=(224, 224, 3), pooling="avg")
    emb = np.load(NORMALIZED_NPY, mmap_mode="r")

    # Warmup
    dummy = np.zeros((1, 224, 224, 3), dtype=np.float32)
    _ = model(preprocess_input(dummy), training=False)

    det_times, emb_times, total_times = [], [], []
    mtcnn_hits = 0

    for path in chosen:
        t_start = time.perf_counter()
        img = cv2.imread(str(path))
        if img is None:
            continue
        t0 = time.perf_counter()
        res = detector.detect_faces(img)
        det_ms = (time.perf_counter() - t0) * 1000.0
        if res:
            mtcnn_hits += 1
            x, y, w, h = res[0]["box"]
            pad_x, pad_y = int(w * 0.1), int(h * 0.1)
            x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
            x2, y2 = min(img.shape[1], x + w + pad_x), min(img.shape[0], y + h + pad_y)
            face = img[y1:y2, x1:x2]
        else:
            face = img
        if face is None or face.size == 0:
            face = img

        t1 = time.perf_counter()
        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(face_rgb).resize((224, 224))
        arr = np.expand_dims(np.asarray(pil_img, dtype="float64"), axis=0)
        feat = np.asarray(model(preprocess_input(arr), training=False)).flatten()
        feat /= max(np.linalg.norm(feat), 1e-8)
        _ = np.dot(emb, feat)
        emb_ms = (time.perf_counter() - t1) * 1000.0

        det_times.append(det_ms)
        emb_times.append(emb_ms)
        total_times.append((time.perf_counter() - t_start) * 1000.0)

    n = len(total_times)
    return {
        "samples_tested": n,
        "mtcnn_detection_rate_pct": round((mtcnn_hits / max(n, 1)) * 100, 2),
        "mtcnn_detect_mean_ms": round(float(np.mean(det_times)), 1),
        "vggface_embed_and_search_mean_ms": round(float(np.mean(emb_times)), 1),
        "end_to_end_mean_ms": round(float(np.mean(total_times)), 1),
        "end_to_end_p50_ms": round(float(np.percentile(total_times, 50)), 1),
        "end_to_end_p95_ms": round(float(np.percentile(total_times, 95)), 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate CelebFacelookalike embeddings and pipeline.")
    parser.add_argument("--with-model", action="store_true", help="Also benchmark live MTCNN + VGGFace inference.")
    parser.add_argument("--num-live-samples", type=int, default=20, help="Number of images for live benchmark.")
    args = parser.parse_args()

    print("=== [1/5] Loading Embeddings & Metadata ===")
    filenames, emb, y, unique_labels, mmap_load_ms = load_data()
    dataset_stats = compute_dataset_stats(filenames, emb, y, unique_labels)
    print(json.dumps(dataset_stats, indent=2))

    print("\n=== [2/5] Leave-One-Out Identification & Retrieval (All 14,713 Queries) ===")
    loo_all = compute_leave_one_out_metrics(emb, y, len(unique_labels), dup_threshold=None)
    print("Standard LOO:", json.dumps(loo_all, indent=2))

    print("\n=== [2b/5] Duplicate-Filtered LOO (excluding pairs with cos_sim >= 0.9999) ===")
    loo_nodup = compute_leave_one_out_metrics(emb, y, len(unique_labels), dup_threshold=0.9999)
    print("Dup-filtered LOO:", json.dumps(loo_nodup, indent=2))

    print("\n=== [3/5] 5-Fold Stratified Nearest-Centroid Classification ===")
    centroid_cv = compute_centroid_cv_metrics(emb, y, len(unique_labels), n_splits=5, seed=42)
    print(json.dumps(centroid_cv, indent=2))

    print("\n=== [4/5] Face Verification (50,000 Genuine + 50,000 Impostor Pairs) ===")
    verification = compute_verification_metrics(emb, y, len(unique_labels), n_pos=50000, n_neg=50000, seed=42)
    print(json.dumps(verification, indent=2))

    print("\n=== [5/5] Latency & Memory Benchmarks ===")
    benchmarks = compute_system_benchmarks(emb, filenames, mmap_load_ms, seed=42)
    print(json.dumps(benchmarks, indent=2))

    results = {
        "model": {
            "backbone": "VGGFace (ResNet50, include_top=False, global average pooling)",
            "parameters": 23561152,
            "embedding_dim": int(emb.shape[1]),
            "detector": "MTCNN (with Haar Cascade & center-crop fallbacks)",
            "similarity_metric": "Cosine Similarity on L2-normalized float32 embeddings",
        },
        "dataset": dataset_stats,
        "identification_loo": loo_all,
        "identification_loo_deduped": loo_nodup,
        "classification_nearest_centroid_5fold": centroid_cv,
        "verification": verification,
        "system_benchmarks": benchmarks,
    }

    if args.with_model:
        print(f"\n=== [Bonus] Live MTCNN + VGGFace End-to-End Benchmark ({args.num_live_samples} images) ===")
        results["live_pipeline_benchmark"] = benchmark_live_pipeline(num_samples=args.num_live_samples)
        print(json.dumps(results["live_pipeline_benchmark"], indent=2))

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full evaluation report to: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
