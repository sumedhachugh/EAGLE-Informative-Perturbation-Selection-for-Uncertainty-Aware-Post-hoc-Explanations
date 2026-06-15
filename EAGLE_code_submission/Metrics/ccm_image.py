"""CCM (Combined Consistency Metric) evaluation — multi-seed protocol for  MNIST and ImageNet datasets.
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
from scipy.stats import norm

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
parser.add_argument("--n_runs", default=20, type=int,
                    help="Number of independent runs per instance (BELIEF uses 20)")
parser.add_argument("--rbo_p", default=0.2, type=float,
                    help="RBO persistence parameter (BELIEF uses 0.2)")
parser.add_argument("--verbose", action="store_true")
parser.add_argument("--acquisition", required=True,
                    choices=["fs", "eig", "eagle", "bald"])


# ─── Helpers ────────────────────────────────────────────────────────────────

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


# ─── Image experiment setup ─────────────────────────────────────────────────

def setup_image_experiment(dataset_name):
    """Load image data and model."""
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
    """Build per-instance configuration for an image explanation.

    Returns dict with: explain_data, classifier_f, n_segs, kernel_width,
                       mock_xtrain, cat_indices
    """
    instance = model_and_data["xtest"][instance_idx]
    segs = model_and_data["xtest_segs"][instance_idx]
    n_segs = len(np.unique(segs))

    wrapped_model = model_and_data["model"](instance, segs)
    mock_xtrain = get_xtrain(segs)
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



def _rbo_ext(list1, list2, p=0.2):
    """Extrapolated Rank-Biased Overlap between two ranked lists."""
    if len(list1) == 0 and len(list2) == 0:
        return 1.0
    if len(list1) == 0 or len(list2) == 0:
        return 0.0

    S = min(len(list1), len(list2))
    k_max = max(len(list1), len(list2))

    x_d = 0.0
    agreements = []
    set1 = set()
    set2 = set()

    for d in range(1, k_max + 1):
        if d <= len(list1):
            set1.add(list1[d - 1])
        if d <= len(list2):
            set2.add(list2[d - 1])

        if d <= len(list1) and list1[d - 1] in set2:
            x_d += 1
        if d <= len(list2) and list2[d - 1] in set1:
            x_d += 1
        if d <= len(list1) and d <= len(list2) and list1[d - 1] == list2[d - 1]:
            x_d -= 1

        agreements.append(x_d / d)

    rbo_sum = 0.0
    for d in range(1, k_max + 1):
        rbo_sum += p ** (d - 1) * agreements[d - 1]

    rbo_ext_val = (1 - p) * rbo_sum + p ** k_max * agreements[-1]
    return float(rbo_ext_val)



def _compute_asfe_frequentist(coef_matrix):
    """Compute ASFE from coefficient matrix across multiple runs.

    For each feature j, compute binary entropy from the proportion of
    positive vs negative coefficients across runs. Average across features.
    """
    n_runs, n_features = coef_matrix.shape

    entropies = np.zeros(n_features)
    for j in range(n_features):
        n_pos = np.sum(coef_matrix[:, j] > 0)
        n_neg = np.sum(coef_matrix[:, j] < 0)
        n_total = n_pos + n_neg
        if n_total == 0:
            entropies[j] = 1.0
            continue
        p_plus = n_pos / n_total
        p_minus = n_neg / n_total
        if p_plus == 0 or p_minus == 0:
            entropies[j] = 0.0
        else:
            entropies[j] = -(p_plus * np.log2(p_plus)
                             + p_minus * np.log2(p_minus))

    asfe = float(np.mean(entropies))
    return asfe, entropies



def _compute_ars(coef_matrix, p=0.2):
    """Compute Average Rank Similarity from coefficient matrix across runs.

    Separate positive and negative coefficients per run, rank by absolute
    magnitude, compute pairwise RBO, average.
    ARS = (mean_rbo_pos + mean_rbo_neg) / 2
    """
    n_runs, n_features = coef_matrix.shape

    pos_ranks_all = []
    neg_ranks_all = []

    for r in range(n_runs):
        coefs = coef_matrix[r]
        pos_idx = np.where(coefs > 0)[0]
        if len(pos_idx) > 0:
            pos_sorted = pos_idx[np.argsort(-np.abs(coefs[pos_idx]))]
            pos_ranks_all.append(pos_sorted.tolist())
        else:
            pos_ranks_all.append([])

        neg_idx = np.where(coefs < 0)[0]
        if len(neg_idx) > 0:
            neg_sorted = neg_idx[np.argsort(-np.abs(coefs[neg_idx]))]
            neg_ranks_all.append(neg_sorted.tolist())
        else:
            neg_ranks_all.append([])

    def _mean_pairwise_rbo(ranked_lists, p):
        n = len(ranked_lists)
        total = 0.0
        count = 0
        for i in range(n):
            for j in range(n):
                if len(ranked_lists[i]) == 0 and len(ranked_lists[j]) == 0:
                    total += 1.0
                elif len(ranked_lists[i]) == 0 or len(ranked_lists[j]) == 0:
                    total += 0.0
                else:
                    total += _rbo_ext(ranked_lists[i], ranked_lists[j], p=p)
                count += 1
        return total / count if count > 0 else 0.0

    mean_rbo_pos = _mean_pairwise_rbo(pos_ranks_all, p)
    mean_rbo_neg = _mean_pairwise_rbo(neg_ranks_all, p)

    ars = (mean_rbo_pos + mean_rbo_neg) / 2.0
    return float(ars)


def _compute_asfe_analytical(blr):
    """ASFE computed analytically from BLR posterior.

    p+_j = Phi(mu_j / sqrt(s2 * V_jj))
    H(beta_j) = -p+ log2 p+ - p- log2 p-
    ASFE = mean(H)
    """
    mu = blr.coef_
    s2 = blr.s_2
    V_diag = np.diag(blr.V_Phi)[1:]
    sigma = np.sqrt(np.maximum(s2 * V_diag, 1e-30))
    p_plus = norm.cdf(mu / sigma)
    p_plus = np.clip(p_plus, 1e-15, 1.0 - 1e-15)
    p_minus = 1.0 - p_plus
    H = -(p_plus * np.log2(p_plus) + p_minus * np.log2(p_minus))
    return float(np.mean(H))



def run_single_explanation(BayesLocalExplanations, init_kwargs, exp_kwargs,
                           explain_data, seed):
    """Run one explanation with a specific random seed, return output."""
    np.random.seed(seed)
    exp_init = BayesLocalExplanations(**init_kwargs)
    output = exp_init.explain(data=explain_data, **exp_kwargs)
    return output



def compute_ccm_at_budgets(all_outputs, kernel_width,
                            initial_points, batch_size,
                            rbo_p=0.2, cred_int=95):

    n_runs = len(all_outputs)

    # Determine eval schedule from the shortest run
    n_total = min(out["data"].shape[0] for out in all_outputs)
    eval_points = [initial_points]
    t = initial_points + batch_size
    while t <= n_total:
        eval_points.append(t)
        t += batch_size
    if eval_points[-1] != n_total:
        eval_points.append(n_total)

    curve = []

    for n_t in eval_points:
        coef_list = []
        blr_for_analytical = None

        for run_idx, output in enumerate(all_outputs):
            rdata = output["data"]
            y = output["y"]
            distances = output["distances"]

            actual_n = min(n_t, rdata.shape[0])
            rdata_t = rdata[:actual_n]
            y_t = y[:actual_n]
            distances_t = distances[:actual_n]
            weights_t = _lime_kernel(distances_t, kernel_width)

            blr = BayesianLinearRegression(percent=cred_int)
            try:
                blr.fit(rdata_t, y_t, weights_t, compute_creds=False)
            except np.linalg.LinAlgError:
                continue

            coef_list.append(blr.coef_.copy())
            if run_idx == 0:
                blr_for_analytical = blr

        if len(coef_list) < 2:
            warnings.warn(f"Only {len(coef_list)} valid runs at n={n_t}, skipping")
            continue

        coef_matrix = np.array(coef_list)

        # 1. ASFE (frequentist, matching BELIEF)
        asfe, per_feature_entropy = _compute_asfe_frequentist(coef_matrix)

        # 2. ARS (pairwise RBO, matching BELIEF)
        ars = _compute_ars(coef_matrix, p=rbo_p)

        # 3. CCM
        ccm = (1.0 - asfe) * ars

        # 4. Analytical ASFE (from first run's posterior)
        asfe_analytical = float('nan')
        if blr_for_analytical is not None:
            asfe_analytical = _compute_asfe_analytical(blr_for_analytical)

        curve.append({
            "n_perturbations":   int(n_t),
            "asfe":              asfe,
            "ars":               ars,
            "ccm":               ccm,
            "asfe_analytical":   asfe_analytical,
            "n_valid_runs":      len(coef_list),
            "sign_entropy":      per_feature_entropy.tolist(),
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



METRIC_KEYS = [
    "asfe",
    "ars",
    "ccm",
    "asfe_analytical",
]


def run_ccm(args):
    """Run multi-seed image explanations and compute CCM metrics."""
    assert_image_dataset(args.dataset)
    BayesLocalExplanations, explain_many = select_acq(args)
    os.makedirs(args.save_loc, exist_ok=True)

    run_id = (datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
              + "_" + uuid.uuid4().hex[:6])

    metrics_path = os.path.join(
        args.save_loc,
        f"ccm_{args.acquisition}_{args.dataset}_s{args.seed}"
        f"_n{args.n_samples}_r{args.n_runs}_{run_id}.jsonl"
    )
    pkl_path = os.path.join(
        args.save_loc,
        f"ccm_curves_{args.acquisition}_{args.dataset}_s{args.seed}"
        f"_n{args.n_samples}_r{args.n_runs}_{run_id}.pkl"
    )

    # ── Dataset & model setup ───────────────────────────────────────────
    data, model_and_data, modality = setup_image_experiment(args.dataset)
    n_available = model_and_data["xtest"].shape[0]
    label = int(model_and_data["label"])
    print(f"[{modality.upper()}] Loaded {n_available} images, target label={label}")

    n_examples = min(args.n_examples, n_available)
    all_curves = []

    for i in tqdm.tqdm(range(n_examples),
                       desc=f"{args.acquisition}/{args.dataset}"):
        t0 = time.perf_counter()

        seeds = [args.seed * 10000 + i * 1000 + r
                 for r in range(args.n_runs)]

        # ── Per-instance setup ──────────────────────────────────────────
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

        explain_data_i = img_cfg["explain_data"]

        all_outputs = []
        for r, seed in enumerate(seeds):
            if args.verbose:
                print(f"  Instance {i}, run {r+1}/{args.n_runs}, "
                      f"seed={seed}, n_segs={img_cfg['n_segs']}")

            output = run_single_explanation(
                BayesLocalExplanations, init_kwargs, exp_kwargs,
                explain_data_i, seed
            )
            all_outputs.append({
                "data": output["data"],
                "y": output["y"],
                "distances": output["distances"],
            })

        d_features = img_cfg["n_segs"]
        t_total = time.perf_counter() - t0

        curve = compute_ccm_at_budgets(
            all_outputs, kernel_width_i,
            initial_points=args.initial_points,
            batch_size=args.batch_size,
            rbo_p=args.rbo_p,
        )
        all_curves.append(curve)
        rec = {
            "i": i,
            "seed": args.seed,
            "n_samples": args.n_samples,
            "n_runs": args.n_runs,
            "rbo_p": args.rbo_p,
            "acquisition": args.acquisition,
            "dataset": args.dataset,
            "batch_size": args.batch_size,
            "initial_points": args.initial_points,
            "d_features": d_features,
            "kernel_width": kernel_width_i,
            "t_total_s": float(t_total),
            "t_per_run_s": float(t_total / args.n_runs),
            "curve_n": [s["n_perturbations"] for s in curve],
        }
        for m in METRIC_KEYS:
            rec[f"aucc_{m}"]  = compute_aucc(curve, m)
            rec[f"final_{m}"] = curve[-1][m] if curve else None
            rec[f"curve_{m}"] = [s[m] for s in curve]

        with open(metrics_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

        final = curve[-1] if curve else {}
        print(f"  Instance {i}: d={d_features}, "
              f"t={t_total:.1f}s ({t_total/args.n_runs:.1f}s/run), "
              f"CCM={final.get('ccm', 'N/A'):.4f}, "
              f"ASFE={final.get('asfe', 'N/A'):.4f}")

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
        "n_runs": args.n_runs,
        "rbo_p": args.rbo_p,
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
        pkl.dump({"curves": all_curves, "summary": summary}, f)



if __name__ == "__main__":
    args = parser.parse_args()
    np.random.seed(args.seed)
    run_ccm(args)
