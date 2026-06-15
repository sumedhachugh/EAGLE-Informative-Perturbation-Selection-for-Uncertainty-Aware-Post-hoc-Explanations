"""CCM (Combined Consistency Metric) evaluation — multi-seed protocol.

Reference: BELIEF (Bora et al., UAI 2025) 
  - Run each instance N_runs times with different random seeds
  - At each budget step, collect coefficients from all runs
  - Compute ASFE from coefficient sign frequencies across runs
  - Compute ARS from pairwise Rank-Biased Overlap (RBO) across runs
  - CCM = (1 - ASFE)*ARS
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
from multiprocessing import Pool

parent_dir = dirname(os.path.abspath(os.getcwd()))
sys.path.append(parent_dir)

from bayes.data_routines import get_dataset_by_name
from bayes.models import process_tabular_data_get_model
from bayes.regression import BayesianLinearRegression

LDATA, LINVERSE, LSCALED, LDISTANCES, LY = list(range(5))

parser = argparse.ArgumentParser()
parser.add_argument("--kernel", required=True)
parser.add_argument("--dataset", required=True)
parser.add_argument("--save_loc", required=True)
parser.add_argument("--n_examples", required=True, type=int, default=5)
parser.add_argument("--n_samples", default=500, type=int)
parser.add_argument("--initial_points", default=10, type=int)
parser.add_argument("--batch_size", default=10, type=int)
parser.add_argument("--seed", default=0, type=int)
parser.add_argument("--n_runs", default=20, type=int)
parser.add_argument("--rbo_p", default=0.2, type=float)
parser.add_argument("--verbose", action="store_true")
parser.add_argument("--n_threads", type=int, default=1,)
parser.add_argument("--acquisition", required=True,choices=["eagle"])


def select_acq(args):
    if args.acquisition == "eagle":
        from bayes.explanations import BayesLocalExplanations, explain_many
    else:
        raise ValueError(args.acquisition)
    return BayesLocalExplanations, explain_many


def _lime_kernel(d, kernel_width):
    return np.sqrt(np.exp(-(d ** 2) / kernel_width ** 2))

def _rbo_ext(list1, list2, p=0.2):
    """Extrapolated Rank-Biased Overlap between two ranked lists.

    Implements RBO_ext from Webber, Moffat & Zobel (2010).
    Lists are arrays of item identifiers (e.g., feature indices),
    ordered from most to least important.

    Args:
        list1, list2: Ranked lists (1D arrays/lists of hashable items).
        p: Persistence parameter. Lower p weighs top ranks more heavily.
           BELIEF uses p=0.2.

    Returns:
        RBO score in [0, 1]. 1 = identical rankings.
    """
    if len(list1) == 0 and len(list2) == 0:
        return 1.0
    if len(list1) == 0 or len(list2) == 0:
        return 0.0

    S = min(len(list1), len(list2))
    k_max = max(len(list1), len(list2))

    # Compute overlap at each depth d
    x_d = 0.0   # running intersection size
    agreements = []  # A_d = |S1[:d] ∩ S2[:d]| / d
    set1 = set()
    set2 = set()

    for d in range(1, k_max + 1):
        if d <= len(list1):
            set1.add(list1[d - 1])
        if d <= len(list2):
            set2.add(list2[d - 1])

        # Incremental overlap: check if newly added items appear in the other set
        if d <= len(list1) and list1[d - 1] in set2:
            x_d += 1
        if d <= len(list2) and list2[d - 1] in set1:
            x_d += 1
        # If both lists added the same item at depth d, we double-counted
        if d <= len(list1) and d <= len(list2) and list1[d - 1] == list2[d - 1]:
            x_d -= 1

        agreements.append(x_d / d)

    # Summation part of RBO
    rbo_sum = 0.0
    for d in range(1, k_max + 1):
        rbo_sum += p ** (d - 1) * agreements[d - 1]

    # Extrapolation
    rbo_ext_val = (1 - p) * rbo_sum + p ** k_max * agreements[-1]

    return float(rbo_ext_val)



def _compute_asfe_frequentist(coef_matrix):
    """Compute ASFE from coefficient matrix across multiple runs.
      Args:
        coef_matrix: (n_runs, n_features) array of coefficients.

    Returns:
        asfe: float, average sign flip entropy.
        per_feature_entropy: (n_features,) array.
    """
    n_runs, n_features = coef_matrix.shape

    entropies = np.zeros(n_features)
    for j in range(n_features):
        n_pos = np.sum(coef_matrix[:, j] > 0)
        n_neg = np.sum(coef_matrix[:, j] < 0)
        n_total = n_pos + n_neg
        if n_total == 0:
            entropies[j] = 1.0  # all zero → maximally uncertain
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
    Args:
        coef_matrix: (n_runs, n_features) array of coefficients.
        p: RBO persistence parameter.

    Returns:
        ars: float in [0, 1].
    """
    n_runs, n_features = coef_matrix.shape

    # Build ranked lists of feature indices for positive and negative coefs
    pos_ranks_all = []
    neg_ranks_all = []

    for r in range(n_runs):
        coefs = coef_matrix[r]
        # Positive features, sorted by magnitude descending
        pos_idx = np.where(coefs > 0)[0]
        if len(pos_idx) > 0:
            pos_sorted = pos_idx[np.argsort(-np.abs(coefs[pos_idx]))]
            pos_ranks_all.append(pos_sorted.tolist())
        else:
            pos_ranks_all.append([])

        # Negative features, sorted by magnitude descending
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
    """ASFE computed analytically from BLR posterior (no multi-run needed).

    p⁺_j = Φ(μ_j / sqrt(s² V_jj))
    H(β_j) = -p⁺ log₂ p⁺ - p⁻ log₂ p⁻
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


# ═══════════════════════════════════════════════════════════════════════════
# run multiple seeds, compute CCM at each budget step
# ═══════════════════════════════════════════════════════════════════════════

def run_single_explanation(BayesLocalExplanations, init_kwargs, exp_kwargs,
                           explain_data, seed):
    """Run one explanation with a specific random seed, return output."""
    np.random.seed(seed)
    exp_init = BayesLocalExplanations(**init_kwargs)
    output = exp_init.explain(data=explain_data, **exp_kwargs)
    return output


# ─── Parallellization────────────────────────────────────

_worker_init_kwargs = None
_worker_exp_kwargs = None
_worker_acq_name = None


def _pool_initializer(init_kwargs, exp_kwargs, acquisition_name):
    """Called once per worker process. Sets shared globals."""
    global _worker_init_kwargs, _worker_exp_kwargs, _worker_acq_name
    _worker_init_kwargs = init_kwargs
    _worker_exp_kwargs = exp_kwargs
    _worker_acq_name = acquisition_name


def _explain_one_run(worker_args):
    """Worker: reseed numpy, run one explain(), return full output dict."""
    instance, worker_seed = worker_args

    np.random.seed(worker_seed)

    if _worker_acq_name == "eagle":
        from bayes.explanations import BayesLocalExplanations
    else:
        raise ValueError(_worker_acq_name)

    exp_init = BayesLocalExplanations(**_worker_init_kwargs)
    output = exp_init.explain(data=instance, **_worker_exp_kwargs)
    return {
        "data": output["data"],
        "y": output["y"],
        "distances": output["distances"],
    }


def compute_ccm_at_budgets(all_outputs, kernel_width,
                            initial_points, batch_size,
                            rbo_p=0.2, cred_int=95):
    """Given outputs from N runs, replay BLR and compute CCM at each budget.

    Args:
        all_outputs: List of dicts from explain(), one per run.
        kernel_width: LIME kernel width.
        initial_points: Seed perturbation count.
        batch_size: Acquisition batch size.
        rbo_p: RBO persistence parameter.
        cred_int: Credible interval percent for BLR.

    Returns:
        List of dicts, one per evaluation step.
    """
    n_runs = len(all_outputs)

    n_total = all_outputs[0]["data"].shape[0]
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

        coef_matrix = np.array(coef_list)  # (n_valid_runs, n_features)

        # 1. ASFE 
        asfe, per_feature_entropy = _compute_asfe_frequentist(coef_matrix)

        # 2. ARS 
        ars = _compute_ars(coef_matrix, p=rbo_p)

        # 3. CCM
        ccm = (1.0 - asfe) * ars

        # 4. Analytical ASFE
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


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

METRIC_KEYS = [
    "asfe",
    "ars",
    "ccm",
    "asfe_analytical",
]


def run_ccm(args):
    """Run multi-seed explanations and compute CCM metrics."""
    data = get_dataset_by_name(args.dataset)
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

    if args.dataset in ["compas", "german", "diabetic", "adult", "magic"]:
        model_and_data = process_tabular_data_get_model(data)
    else:
        raise NotImplementedError(f"Dataset {args.dataset} not supported.")

    xtrain = model_and_data["xtrain"]
    xtest  = model_and_data["xtest"]
    model  = model_and_data["model"]
    categorical_indices = data["cat_indices"]
    label  = model_and_data["label"]

    kernel_width = 0.75 * np.sqrt(xtrain.shape[1])

    init_kwargs = {
        "training_data": xtrain,
        "data": "tabular",
        "kernel": args.kernel,
        "discretize_continuous": True,
        "verbose": args.verbose,
        "categorical_features": categorical_indices,
    }

    exp_kwargs = {
        "classifier_f": model.predict_proba,
        "label": label,
        "n_samples": args.n_samples,
        "ua_sample": True,
        "only_coef": False,
        "feature_selection": False,
        "eagle_sample_batch_size": args.batch_size,
        "eagle_sample_initial_points": args.initial_points,
        "enumerate_initial": True,
    }

    n_examples = min(args.n_examples, len(xtest))
    all_curves = []
    use_parallel = args.n_threads > 1

    if use_parallel:
        pool = Pool(
            processes=args.n_threads,
            initializer=_pool_initializer,
            initargs=(init_kwargs, exp_kwargs, args.acquisition),
        )

    try:
        for i in tqdm.tqdm(range(n_examples), desc=f"{args.acquisition}"):
            t0 = time.perf_counter()

            # Run N independent explanations with different seeds
            seeds = [args.seed * 10000 + i * 1000 + r for r in range(args.n_runs)]

            if use_parallel:
                worker_args = [(xtest[i], s) for s in seeds]
                all_outputs = pool.map(_explain_one_run, worker_args)
            else:
                all_outputs = []
                for r, seed in enumerate(seeds):
                    if args.verbose:
                        print(f"  Instance {i}, run {r+1}/{args.n_runs}, seed={seed}")
                    output = run_single_explanation(
                        BayesLocalExplanations, init_kwargs, exp_kwargs,
                        xtest[i], seed
                    )
                    all_outputs.append(output)

            t_total = time.perf_counter() - t0

            # Compute CCM at each budget step
            curve = compute_ccm_at_budgets(
                all_outputs, kernel_width,
                initial_points=args.initial_points,
                batch_size=args.batch_size,
                rbo_p=args.rbo_p,
            )
            all_curves.append(curve)

            # Per-instance record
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
                "n_features": all_outputs[0]["data"].shape[1],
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

    finally:
        if use_parallel:
            pool.close()
            pool.join()

    # ── Summary ──────────────────────────────────────────────────────────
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
