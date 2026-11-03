import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

Y_TRUE_COL = 3
Q05_COL = 4
Q50_COL = 5
Q95_COL = 6
XYZ_SLICE = slice(0, 3)

def resolve_data_dir(root: Path) -> Path:
    if (root / "output_npy").is_dir():
        return root / "output_npy"
    return root

def list_npy(folder: Path) -> List[Path]:
    return sorted([p for p in folder.glob("*.npy") if p.is_file()])

def testloss_rel_l2(pred: np.ndarray, true: np.ndarray, p: int = 2) -> float:
    pred = pred.reshape(1, -1)
    true = true.reshape(1, -1)
    diff_norm = np.linalg.norm(pred - true, ord=p, axis=1)
    true_norm = np.linalg.norm(true, ord=p, axis=1)
    return float(np.mean(diff_norm / (true_norm + 1e-12)))

def r2_score(pred: np.ndarray, true: np.ndarray) -> float:
    ss_res = float(np.sum((pred - true) ** 2))
    ss_tot = float(np.sum((true - np.mean(true)) ** 2))
    return 1.0 - ss_res / (ss_tot + 1e-8)

def cqr_scores(arr: np.ndarray, clip_nonnegative: bool = False) -> np.ndarray:
    y = arr[:, Y_TRUE_COL]
    ql = arr[:, Q05_COL]
    qu = arr[:, Q95_COL]
    s = np.maximum(ql - y, y - qu)
    if clip_nonnegative:
        s = np.maximum(s, 0.0)
    return s

def split_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    if scores.size == 0:
        raise ValueError("No scores for conformal quantile.")
    n = scores.size
    q_level = math.ceil((n + 1) * (1 - alpha)) / n
    q_level = min(max(q_level, 0.0), 1.0)
    return float(np.quantile(scores, q_level, method="higher"))

def interval_metrics_from_arrays(arrays: Iterable[np.ndarray], alpha: float) -> Dict[str, float]:
    y = np.concatenate([arr[:, Y_TRUE_COL] for arr in arrays])
    ql = np.concatenate([arr[:, Q05_COL] for arr in arrays])
    qu = np.concatenate([arr[:, Q95_COL] for arr in arrays])

    covered = (y >= ql) & (y <= qu)
    coverage = float(np.mean(covered))
    target = 1.0 - alpha
    widths = qu - ql

    return {
        "target_coverage": target,
        "empirical_coverage": coverage,
        "coverage_error_abs": float(abs(coverage - target)),
        "mean_width": float(np.mean(widths)),
        "median_width": float(np.median(widths)),
        "num_points": int(y.size),
    }

def per_vehicle_point_metrics(arr: np.ndarray) -> Dict[str, float]:
    y = arr[:, Y_TRUE_COL]
    pred = arr[:, Q50_COL]
    return {
        "num_points": int(arr.shape[0]),
        "L2_v": testloss_rel_l2(pred, y),
        "R2": r2_score(pred, y),
    }

def block_ids_from_xyz(xyz: np.ndarray, block_shape: Tuple[int, int, int]) -> np.ndarray:
    lx, ly, lz = block_shape
    xyz_min = xyz.min(axis=0)
    xyz_max = xyz.max(axis=0)
    denom = np.maximum(xyz_max - xyz_min, 1e-12)
    norm = (xyz - xyz_min) / denom
    norm = np.clip(norm, 0.0, 1.0 - 1e-12)

    ix = np.floor(norm[:, 0] * lx).astype(np.int64)
    iy = np.floor(norm[:, 1] * ly).astype(np.int64)
    iz = np.floor(norm[:, 2] * lz).astype(np.int64)

    ix = np.clip(ix, 0, lx - 1)
    iy = np.clip(iy, 0, ly - 1)
    iz = np.clip(iz, 0, lz - 1)

    return ix + lx * (iy + ly * iz)

def collect_block_scores(
    cali_files: Iterable[Path], block_shape: Tuple[int, int, int], clip_nonnegative: bool
) -> Tuple[List[List[float]], np.ndarray]:
    lx, ly, lz = block_shape
    k = lx * ly * lz
    scores_per_block: List[List[float]] = [[] for _ in range(k)]
    counts = np.zeros(k, dtype=np.int64)

    for f in cali_files:
        arr = np.load(f)
        bid = block_ids_from_xyz(arr[:, XYZ_SLICE], block_shape)
        s = cqr_scores(arr, clip_nonnegative=clip_nonnegative)
        for b in range(k):
            mask = bid == b
            n_b = int(mask.sum())
            if n_b > 0:
                counts[b] += n_b
                scores_per_block[b].extend(s[mask].tolist())

    return scores_per_block, counts

def compute_global_qhat(cali_files: Iterable[Path], alpha: float, clip_nonnegative: bool) -> float:
    all_scores = []
    for f in cali_files:
        all_scores.append(cqr_scores(np.load(f), clip_nonnegative=clip_nonnegative))
    return split_conformal_quantile(np.concatenate(all_scores), alpha)

def compute_block_qhat(
    cali_files: Iterable[Path],
    alpha: float,
    block_shape: Tuple[int, int, int],
    min_scores: int,
    fallback_qhat: float,
    clip_nonnegative: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    scores_per_block, counts = collect_block_scores(cali_files, block_shape, clip_nonnegative)
    q_all = np.full(len(scores_per_block), fallback_qhat, dtype=np.float64)
    for b, s in enumerate(scores_per_block):
        if len(s) >= min_scores:
            q_all[b] = split_conformal_quantile(np.asarray(s, dtype=np.float64), alpha)
    return q_all, counts

def compute_hybrid_qhat(
    cali_files: Iterable[Path],
    alpha: float,
    block_shape: Tuple[int, int, int],
    min_scores: int,
    gate_scale: float,
    gate_bias: float,
    clip_nonnegative: bool,
) -> Tuple[np.ndarray, np.ndarray, float]:
    q_global = compute_global_qhat(cali_files, alpha, clip_nonnegative)
    scores_per_block, counts = collect_block_scores(cali_files, block_shape, clip_nonnegative)

    q_all = np.full(len(scores_per_block), q_global, dtype=np.float64)
    for b, s in enumerate(scores_per_block):
        n_b = len(s)
        if n_b == 0:
            q_all[b] = q_global
            continue
        q_local = split_conformal_quantile(np.asarray(s, dtype=np.float64), alpha)
        count_ratio = n_b / max(min_scores, 1)
        gate = gate_scale * (count_ratio - 1.0) + gate_bias
        lambda_local = 1.0 / (1.0 + np.exp(-gate))
        q_all[b] = lambda_local * q_local + (1.0 - lambda_local) * q_global

    return q_all, counts, q_global

def apply_global(arr: np.ndarray, qhat: float) -> np.ndarray:
    out = arr.copy()
    out[:, Q05_COL] -= qhat
    out[:, Q95_COL] += qhat
    return out

def apply_block(arr: np.ndarray, q_all: np.ndarray, block_shape: Tuple[int, int, int]) -> np.ndarray:
    out = arr.copy()
    bid = block_ids_from_xyz(out[:, XYZ_SLICE], block_shape)
    out[:, Q05_COL] -= q_all[bid]
    out[:, Q95_COL] += q_all[bid]
    return out

def main() -> None:
    parser = argparse.ArgumentParser(description="Conformal calibration for PatchGTO-QR npy outputs")
    parser.add_argument(
        "--cali_dir",
        type=Path,
        required=True,
        help="Calibration result dir (or its output_npy subdir)",
    )
    parser.add_argument(
        "--test_dir",
        type=Path,
        required=True,
        help="Test result dir (or its output_npy subdir)",
    )
    parser.add_argument("--alpha", type=float, default=0.1, help="Miscoverage level alpha")
    parser.add_argument("--mode", choices=["global", "block", "hybrid"], default="global")
    parser.add_argument("--block_shape", type=str, default="5,5,5", help="e.g. 5,5,5")
    parser.add_argument(
        "--min_scores",
        type=int,
        default=50,
        help="For block: minimum local scores to use local qhat. For hybrid: n_min pivot in sigmoid gate.",
    )
    parser.add_argument(
        "--hybrid_gate_scale",
        type=float,
        default=6.0,
        help="Only for hybrid mode. Gate slope in lambda_k=sigmoid(gate).",
    )
    parser.add_argument(
        "--hybrid_gate_bias",
        type=float,
        default=0.0,
        help="Only for hybrid mode. Gate bias in lambda_k=sigmoid(gate).",
    )
    parser.add_argument(
        "--clip_score_nonnegative",
        action="store_true",
        help="If set, use score=max(q05-y, y-q95, 0) (expand-only, conservative). "
             "Default is allow-shrink score=max(q05-y, y-q95).",
    )
    parser.add_argument("--out_root", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--model-label", default="QR")
    args = parser.parse_args()
    if not 0 < args.alpha < 1 or args.min_scores < 1:
        raise ValueError("alpha must be in (0, 1) and min_scores must be positive")

    cali_dir = resolve_data_dir(args.cali_dir)
    test_dir = resolve_data_dir(args.test_dir)
    cali_files = list_npy(cali_dir)
    test_files = list_npy(test_dir)

    if not cali_files:
        raise FileNotFoundError(f"No npy files found in calibration dir: {cali_dir}")
    if not test_files:
        raise FileNotFoundError(f"No npy files found in test dir: {test_dir}")

    if {f.stem for f in cali_files} & {f.stem for f in test_files}:
        raise ValueError("Calibration and test vehicle IDs must be disjoint")

    block_shape = tuple(int(x) for x in args.block_shape.split(","))
    if len(block_shape) != 3 or any(v < 1 for v in block_shape):
        raise ValueError("--block_shape must be like 5,5,5")

    alpha_tag = str(args.alpha).replace(".", "p")
    bs_tag = "x".join(map(str, block_shape))
    if args.mode == "global":
        run_name = f"global_a{alpha_tag}"
    elif args.mode == "block":
        run_name = f"block_{bs_tag}_ms{args.min_scores}_a{alpha_tag}"
    else:
        gs_tag = str(args.hybrid_gate_scale).replace(".", "p")
        gb_tag = str(args.hybrid_gate_bias).replace(".", "p")
        run_name = f"hybrid_{bs_tag}_ms{args.min_scores}_gs{gs_tag}_gb{gb_tag}_a{alpha_tag}"

    out_dir = args.out_root / run_name
    out_npy_dir = out_dir / "output_npy"
    out_npy_dir.mkdir(parents=True, exist_ok=True)

    test_arrays_uncal = [np.load(f) for f in test_files]
    uncal_metrics = interval_metrics_from_arrays(test_arrays_uncal, args.alpha)

    per_vehicle_uncal = []
    for f, arr in zip(test_files, test_arrays_uncal):
        row = {"file": f.name}
        row.update(per_vehicle_point_metrics(arr))
        per_vehicle_uncal.append(row)

    qhat_summary: Dict[str, object] = {"mode": args.mode}

    if args.mode == "global":
        q_global = compute_global_qhat(cali_files, args.alpha, args.clip_score_nonnegative)
        qhat_summary.update({"q_global": float(q_global)})

        for f in test_files:
            arr = np.load(f)
            cal = apply_global(arr, q_global)
            np.save(out_npy_dir / f.name, cal)

    elif args.mode == "block":
        q_global = compute_global_qhat(cali_files, args.alpha, args.clip_score_nonnegative)
        q_all, counts = compute_block_qhat(
            cali_files=cali_files,
            alpha=args.alpha,
            block_shape=block_shape,
            min_scores=args.min_scores,
            fallback_qhat=q_global,
            clip_nonnegative=args.clip_score_nonnegative,
        )
        np.save(out_dir / "q_all_hat.npy", q_all)
        np.save(out_dir / "block_counts.npy", counts)

        qhat_summary.update(
            {
                "block_shape": block_shape,
                "min_scores": int(args.min_scores),
                "fallback_qhat_global": float(q_global),
                "q_all_min": float(np.min(q_all)),
                "q_all_max": float(np.max(q_all)),
                "q_all_mean": float(np.mean(q_all)),
                "avg_points_per_block_all": float(np.mean(counts)),
                "avg_points_per_block_nonempty": float(np.mean(counts[counts > 0])) if np.any(counts > 0) else 0.0,
                "median_points_per_block": float(np.median(counts)),
                "nonempty_blocks": int(np.sum(counts > 0)),
                "blocks_ge_min_scores": int(np.sum(counts >= args.min_scores)),
            }
        )

        for f in test_files:
            arr = np.load(f)
            cal = apply_block(arr, q_all, block_shape)
            np.save(out_npy_dir / f.name, cal)

    else:
        q_all, counts, q_global = compute_hybrid_qhat(
            cali_files=cali_files,
            alpha=args.alpha,
            block_shape=block_shape,
            min_scores=args.min_scores,
            gate_scale=args.hybrid_gate_scale,
            gate_bias=args.hybrid_gate_bias,
            clip_nonnegative=args.clip_score_nonnegative,
        )
        np.save(out_dir / "q_all_hat.npy", q_all)
        np.save(out_dir / "block_counts.npy", counts)

        qhat_summary.update(
            {
                "block_shape": block_shape,
                "min_scores": int(args.min_scores),
                "hybrid_gate_scale": float(args.hybrid_gate_scale),
                "hybrid_gate_bias": float(args.hybrid_gate_bias),
                "q_global": float(q_global),
                "q_all_min": float(np.min(q_all)),
                "q_all_max": float(np.max(q_all)),
                "q_all_mean": float(np.mean(q_all)),
                "avg_points_per_block_all": float(np.mean(counts)),
                "avg_points_per_block_nonempty": float(np.mean(counts[counts > 0])) if np.any(counts > 0) else 0.0,
                "median_points_per_block": float(np.median(counts)),
                "nonempty_blocks": int(np.sum(counts > 0)),
                "blocks_ge_min_scores": int(np.sum(counts >= args.min_scores)),
            }
        )

        for f in test_files:
            arr = np.load(f)
            cal = apply_block(arr, q_all, block_shape)
            np.save(out_npy_dir / f.name, cal)

    post_files = list_npy(out_npy_dir)
    test_arrays_post = [np.load(f) for f in post_files]
    post_metrics = interval_metrics_from_arrays(test_arrays_post, args.alpha)
    post_metrics["width_ratio_vs_uncalibrated"] = (
        post_metrics["mean_width"] / max(uncal_metrics["mean_width"], 1e-12)
    )

    per_vehicle_post = []
    for f, arr in zip(post_files, test_arrays_post):
        row = {"file": f.name}
        row.update(per_vehicle_point_metrics(arr))
        per_vehicle_post.append(row)

    summary = {
        "alpha": float(args.alpha),
        "mode": args.mode,
        "layout": "qr_7col",
        "cali_dir": str(cali_dir),
        "test_dir": str(test_dir),
        "out_dir": str(out_dir),
        "num_cali_files": len(cali_files),
        "num_test_files": len(test_files),
        "qhat_summary": qhat_summary,
        "clip_score_nonnegative": bool(args.clip_score_nonnegative),
        "metrics_uncalibrated": uncal_metrics,
        "metrics_post_conformal": post_metrics,
    }

    with open(out_dir / "conformal_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    with open(out_dir / "per_vehicle_metrics_uncalibrated.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "num_points", "L2_v", "R2"])
        writer.writeheader()
        writer.writerows(per_vehicle_uncal)

    with open(out_dir / "per_vehicle_metrics_post_conformal.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "num_points", "L2_v", "R2"])
        writer.writeheader()
        writer.writerows(per_vehicle_post)

    main_row = {
        "base_model": args.model_label,
        "conformal": args.mode,
        "alpha": args.alpha,
        "target_coverage": 1.0 - args.alpha,
        "empirical_coverage_uncal": uncal_metrics["empirical_coverage"],
        "empirical_coverage_post": post_metrics["empirical_coverage"],
        "cov_err_abs_uncal": uncal_metrics["coverage_error_abs"],
        "cov_err_abs_post": post_metrics["coverage_error_abs"],
        "mean_width_uncal": uncal_metrics["mean_width"],
        "mean_width_post": post_metrics["mean_width"],
        "median_width_uncal": uncal_metrics["median_width"],
        "median_width_post": post_metrics["median_width"],
        "width_ratio_vs_uncal": post_metrics["width_ratio_vs_uncalibrated"],
        "L2_v_mean_over_vehicles": float(np.mean([x["L2_v"] for x in per_vehicle_uncal])),
        "R2_mean_over_vehicles": float(np.mean([x["R2"] for x in per_vehicle_uncal])),
        "output_npy_dir": str(out_npy_dir.resolve()),
    }

    with open(out_dir / "main_metrics_row.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(main_row.keys()))
        writer.writeheader()
        writer.writerow(main_row)

    print("\n=== Conformal Done ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved calibrated npy to: {out_npy_dir}")
    print(f"Saved summary json to:  {out_dir / 'conformal_summary.json'}")
    print(f"Saved per-vehicle csv to: {out_dir / 'per_vehicle_metrics_uncalibrated.csv'}")
    print(f"Saved main-row csv to: {out_dir / 'main_metrics_row.csv'}")

if __name__ == "__main__":
    main()
