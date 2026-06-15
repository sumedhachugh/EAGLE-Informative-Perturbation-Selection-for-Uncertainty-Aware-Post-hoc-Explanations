"""Consolidated evaluation metrics for active learning explanations.
(Image-only).

"""
import argparse
import os
from os.path import dirname
import sys
import warnings

import numpy as np
import pickle as pkl
import tqdm

import json
import time
import datetime
import uuid
from scipy.stats import t as t_dist

parent_dir = dirname(os.path.abspath(os.getcwd()))
sys.path.append(parent_dir)

from bayes.data_routines import get_dataset_by_name
from bayes.models import get_xtrain
from bayes.regression import BayesianLinearRegression

LDATA, LINVERSE, LSCALED, LDISTANCES, LY = list(range(5))

IMAGE_DATASETS = {"imagenet_bee", "imagenet_corn", "mnist7", "mnist3"}

parser = argparse.ArgumentParser()
parser.add_argument("--kernel", required=True)
parser.add_argument("--dataset", required=True)
parser.add_argument("--save_loc", required=True)
parser.add_argument("--n_examples", required=True, type=int, default=3)
parser.add_argument("--n_samples", default=500, type=int)
parser.add_argument("--initial_points", default=10, type=int)
parser.add_argument("--batch_size", default=10, type=int)
parser.add_argument("--to_consider", default=500, type=int,
                    help="Candidate pool size per iteration. Default: 500 for image.")
parser.add_argument("--width", default=0.75, type=float,
                    help="LIME kernel width multiplier. "
                         "kernel_width = width * sqrt(n_segs). Default: 0.75.")
parser.add_argument("--seed", default=0, type=int)
parser.add_argument("--verbose", action="store_true")
parser.add_argument("--acquisition", required=True,
                    choices=["fs", "eig", "eagle", "bald"])



def assert_image_dataset(name):
    """Raise a clear error if the dataset is not an image dataset."""
    if "imagenet" not in name and "mnist" not in name:
        raise ValueError(
            f"Dataset '{name}' is not an image dataset. "
            f"This script only supports imagenet_* and mnist* datasets."
        )


def select_acq(args):
    if args.acquisition == "eagle":
        from bayes.explanations import BayesLocalExplanations, explain_many
    else:
        raise ValueError(args.acquisition)
    return BayesLocalExplanations, explain_many


def _lime_kernel(d, kernel_width):
    return np.sqrt(np.exp(-(d ** 2) / kernel_width ** 2))


# ─── Image experiment setup

def setup_image_experiment(dataset_name):

    assert_image_dataset(dataset_name)
    data = get_dataset_by_name(dataset_name)

    if "imagenet" in dataset_name:
        from bayes.models import process_imagenet_get_model
        model_and_data = process_imagenet_get_model(data)
        modality = "imagenet"
    elif "mnist" in dataset_name:
        from bayes.models import process_mnist_get_model
        model_and_data = process_mnist_get_model(data)
        modality = "mnist"
    else:
        raise ValueError(f"Unknown image dataset: {dataset_name}")

    return data, model_and_data, modality


def get_image_instance_config(model_and_data, instance_idx, width=0.75):

    instance = model_and_data["xtest"][instance_idx]
    segs = model_and_data["xtest_segs"][instance_idx]
    n_segs = len(np.unique(segs))

    # Create the wrapped model for this specific image + segment map
    wrapped_model = model_and_data["model"](instance, segs)

    # Mock training data: one row all-ON, one row all-OFF
    mock_xtrain = get_xtrain(segs)

    # All superpixel features are categorical (binary: 0 or 1)
    cat_indices = list(range(n_segs))

    kernel_width = width * np.sqrt(n_segs)
    explain_data = np.ones(n_segs)

    return {
        "explain_data": explain_data,
        "classifier_f": wrapped_model,
        "n_segs": n_segs,
        "kernel_width": kernel_width,
        "mock_xtrain": mock_xtrain,
        "cat_indices": cat_indices,
    }


# ─── CI Width Helper ────────────────────────────────────────────────────────

def _ci_width_t(scale, N, alpha=0.10):
   
    df = max(N - 1, 1)
    z_crit = t_dist.ppf(1.0 - alpha / 2.0, df)
    widths = 2.0 * z_crit * scale
    return float(np.mean(widths))


# ─── Core Metric Computation ───────────────────────────────────────────────

def compute_all_metrics(rdata, y, distances, kernel_width,
                        initial_points, batch_size, cred_int=95):

    n_total = rdata.shape[0]
    d_features = rdata.shape[1]
    d = d_features + 1  # with intercept

    # Evaluation schedule
    eval_points = [initial_points]
    t = initial_points + batch_size
    while t <= n_total:
        eval_points.append(t)
        t += batch_size
    if eval_points[-1] != n_total:
        eval_points.append(n_total)

    # Prior quantities: V_0 = (1/lambda)I, lambda = d_features (auto setting)
    lambda_val = d_features
    log_det_V_prior = -d * np.log(lambda_val)         # log|V_0|
    trace_V_prior = d / lambda_val                      # Tr(V_0)
    H_prior = 0.5 * d * np.log(2 * np.pi * np.e) + 0.5 * log_det_V_prior

    curve = []
    for n_t in eval_points:
        rdata_t = rdata[:n_t]
        y_t = y[:n_t]
        distances_t = distances[:n_t]
        weights_t = _lime_kernel(distances_t, kernel_width)

        # Fit BLR
        blr = BayesianLinearRegression(percent=cred_int)
        try:
            blr.fit(rdata_t, y_t, weights_t)
        except np.linalg.LinAlgError:
            warnings.warn(f"Singular matrix at n={n_t}, skipping")
            continue

        V = blr.V_Phi  # posterior covariance (d x d)

        # Eigenvalues & log-determinant of posterior covariance
        eigenvalues = np.linalg.eigvalsh(V)
        sign, log_det_V = np.linalg.slogdet(V)
        if sign <= 0:
            log_det_V = float('nan')

        trace_V = float(np.trace(V))

        # 1. D-efficiency
        d_efficiency = float(np.exp((log_det_V_prior - log_det_V) / d))

        # 2. A-efficiency
        a_efficiency = trace_V_prior / trace_V if trace_V > 0 else float('nan')

        # 3. Cumulative information gain
        H_posterior = 0.5 * d * np.log(2 * np.pi * np.e) + 0.5 * log_det_V
        cumulative_info_gain = float(H_prior - H_posterior)

        # 4. Condition number
        eig_min = eigenvalues[0]
        eig_max = eigenvalues[-1]
        condition_number = float(eig_max / eig_min) if eig_min > 1e-15 else float('inf')

        # 5. Effective sample size
        ess = float(n_t * np.exp((log_det_V_prior - log_det_V) / d))

        # 6. Credible interval width 90%
        s2 = blr.s_2
        N = blr.N
        coef_var = s2 * np.diag(V)[1:]  # marginal variances, skip intercept
        coef_std = np.sqrt(np.maximum(coef_var, 1e-15))
        ci_width_90 = _ci_width_t(coef_std, N, alpha=0.10)

        # 7. log(|V_0| / |V_t|)
        log_det_cov_ratio = float(log_det_V_prior - log_det_V) \
            if np.isfinite(log_det_V) else float('nan')

        curve.append({
            "n_perturbations":      int(n_t),
            "d_efficiency":         d_efficiency,
            "a_efficiency":         a_efficiency,
            "cumulative_info_gain": cumulative_info_gain,
            "condition_number":     condition_number,
            "ess":                  ess,
            "ci_width_90":          ci_width_90,
            "log_det_cov_ratio":    log_det_cov_ratio,
            "coef":                 blr.coef_.tolist(),
        })

    return curve


def compute_aucc(curve, metric_key):
    """Area Under the Convergence Curve via trapezoidal rule."""
    if len(curve) < 2:
        return float('nan')
    ns = np.array([s["n_perturbations"] for s in curve])
    vals = np.array([s[metric_key] for s in curve])
    mask = np.isfinite(vals)
    if mask.sum() < 2:
        return float('nan')
    return float(np.trapz(vals[mask], ns[mask]))


# ─── Main Experiment Loop ───────────────────────────────────────────────────

METRIC_KEYS = [
    "d_efficiency",
    "a_efficiency",
    "cumulative_info_gain",
    "condition_number",
    "ess",
    "ci_width_90",
    "log_det_cov_ratio",
]


def run_consolidated(args):
    """Run image explanations and compute all seven metrics."""
    assert_image_dataset(args.dataset)
    BayesLocalExplanations, explain_many = select_acq(args)
    os.makedirs(args.save_loc, exist_ok=True)

    run_id = (datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
              + "_" + uuid.uuid4().hex[:6])

    metrics_path = os.path.join(
        args.save_loc,
        f"metrics_{args.acquisition}_{args.dataset}_s{args.seed}"
        f"_n{args.n_samples}_{run_id}.jsonl"
    )
    pkl_path = os.path.join(
        args.save_loc,
        f"curves_{args.acquisition}_{args.dataset}_s{args.seed}"
        f"_n{args.n_samples}_{run_id}.pkl"
    )

    # ── Dataset & model setup ───────────────────────────────────────────
    data, model_and_data, modality = setup_image_experiment(args.dataset)
    n_available = model_and_data["xtest"].shape[0]
    label = int(model_and_data["label"])
    print(f"[{modality.upper()}] Loaded {n_available} images, target label={label}")

    n_examples = min(args.n_examples, n_available)
    all_curves = []
    all_meta = []  # store per-instance metadata (n_segs, etc.)

    for i in tqdm.tqdm(range(n_examples),
                       desc=f"{args.acquisition}/{args.dataset}"):
        t0 = time.perf_counter()

        # ── Per-instance configuration ──────────────────────────────────
        img_cfg = get_image_instance_config(model_and_data, i, width=args.width)
        kernel_width_i = img_cfg["kernel_width"]

        init_kwargs = {
            "training_data": img_cfg["mock_xtrain"],
            "data": "image",
            "kernel": args.kernel,
            "categorical_features": img_cfg["cat_indices"],
            "discretize_continuous": False,
            "verbose": args.verbose,
            "width": args.width,
        }

        exp_kwargs = {
            "classifier_f": img_cfg["classifier_f"],
            "label": label,
            "n_samples": args.n_samples,
            "focus_sample": True,
            "only_coef": False,
            "feature_selection": False,
            "focus_sample_batch_size": args.batch_size,
            "focus_sample_initial_points": args.initial_points,
            "enumerate_initial": True,
            "to_consider": args.to_consider,
        }

        explain_data = img_cfg["explain_data"]
        instance_meta = {
            "n_segs": img_cfg["n_segs"],
            "kernel_width": kernel_width_i,
        }

        # ── Run explanation ─────────────────────────────────────────────
        exp_init = BayesLocalExplanations(**init_kwargs)
        output = exp_init.explain(data=explain_data, **exp_kwargs)
        t_explain = time.perf_counter() - t0

        # ── Compute metrics ─────────────────────────────────────────────
        curve = compute_all_metrics(
            output["data"], output["y"], output["distances"],
            kernel_width_i,
            initial_points=args.initial_points,
            batch_size=args.batch_size,
        )
        all_curves.append(curve)
        all_meta.append(instance_meta)

        # ── Per-instance record ─────────────────────────────────────────
        rec = {
            "i": i,
            "seed": args.seed,
            "n_samples": args.n_samples,
            "acquisition": args.acquisition,
            "dataset": args.dataset,
            "batch_size": args.batch_size,
            "initial_points": args.initial_points,
            "to_consider": args.to_consider,
            "t_explain_s": float(t_explain),
            "d_features": output["data"].shape[1],
            "curve_n": [s["n_perturbations"] for s in curve],
        }
        rec.update(instance_meta)

        for m in METRIC_KEYS:
            rec[f"aucc_{m}"]  = compute_aucc(curve, m)
            rec[f"final_{m}"] = curve[-1][m] if curve else None
            rec[f"curve_{m}"] = [s[m] for s in curve]

        with open(metrics_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

        if args.verbose:
            print(f"  Instance {i}: d={output['data'].shape[1]}, "
                  f"t={t_explain:.1f}s, "
                  f"D-eff={curve[-1]['d_efficiency']:.4f}, "
                  f"CI90={curve[-1]['ci_width_90']:.6f}")

    # ── Summary ─────────────────────────────────────────────────────────
    def safe_stats(vals):
        arr = np.array([v for v in vals if v is not None], dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return {"mean": None, "std": None}
        return {"mean": float(arr.mean()), "std": float(arr.std())}

    summary = {
        "type": "summary",
        "seed": args.seed,
        "n_samples": args.n_samples,
        "acquisition": args.acquisition,
        "dataset": args.dataset,
        "batch_size": args.batch_size,
        "initial_points": args.initial_points,
        "n_examples": n_examples,
    }

    for m in METRIC_KEYS:
        aucc_vals = [compute_aucc(c, m) for c in all_curves]
        stats = safe_stats(aucc_vals)
        summary[f"aucc_{m}_mean"] = stats["mean"]
        summary[f"aucc_{m}_std"]  = stats["std"]

        final_vals = [c[-1][m] if c else None for c in all_curves]
        stats = safe_stats(final_vals)
        summary[f"final_{m}_mean"] = stats["mean"]
        summary[f"final_{m}_std"]  = stats["std"]

    with open(metrics_path, "a") as f:
        f.write(json.dumps(summary) + "\n")

    with open(pkl_path, "wb") as f:
        pkl.dump({
            "curves": all_curves,
            "summary": summary,
            "meta": all_meta,
        }, f)



if __name__ == "__main__":
    args = parser.parse_args()
    np.random.seed(args.seed)
    run_consolidated(args)
