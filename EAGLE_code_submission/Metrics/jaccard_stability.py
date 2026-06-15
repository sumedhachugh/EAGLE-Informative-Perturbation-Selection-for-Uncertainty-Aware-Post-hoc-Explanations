"""Jaccard similarity stability experiments 
"""
import argparse
from copy import deepcopy
import logging
import os
from os.path import dirname
import sys
import warnings

import numpy as np
import pickle as pkl
import tqdm

import json
import time
import datetime, uuid
from multiprocessing import Pool

parent_dir = dirname(os.path.abspath(os.getcwd()))
sys.path.append(parent_dir)

from bayes.data_routines import get_dataset_by_name
from bayes.models import process_tabular_data_get_model, get_xtrain
from bayes.regression import BayesianLinearRegression

LDATA, LINVERSE, LSCALED, LDISTANCES, LY = list(range(5))

parser = argparse.ArgumentParser()
parser.add_argument("--kernel", required=True)
parser.add_argument("--dataset", required=True)
parser.add_argument("--save_loc", required=True)
parser.add_argument("--n_examples", required=True, type=int, default=10)
parser.add_argument("--n_samples", default=500, type=int)
parser.add_argument("--initial_points", default=10, type=int)
parser.add_argument("--batch_size", default=10, type=int)
parser.add_argument("--n_repeats", default=10, type=int,
                    help="Number of times to re-explain the same instance.")
parser.add_argument("--n_threads", type=int, default=10,
                    help="Number of parallel workers for repeats. "
                         "Set to 1 for sequential (original behavior).")
parser.add_argument("--verbose", action="store_true")
parser.add_argument("--seed", default=0, type=int)
parser.add_argument("--acquisition", required=True,
                    choices=["fs", "eig", "eagle", "bald"])

K_VALUES = [3, 5, 10]


def select_acq(args):
    if args.acquisition == "eagle":
        from bayes.explanations import BayesLocalExplanations, explain_many
    else:
        raise ValueError(args.acquisition)
    return BayesLocalExplanations, explain_many


def top_k_set(coef, k):
    """Returns indices of the top-k features by absolute importance."""
    return set(np.argsort(np.abs(coef))[-k:].tolist())


def pairwise_jaccard(coef_list, k):
    """Mean pairwise Jaccard similarity of top-k feature sets across runs."""
    n = len(coef_list)
    scores = []
    for i in range(n):
        for j in range(i + 1, n):
            set_i = top_k_set(coef_list[i], k)
            set_j = top_k_set(coef_list[j], k)
            intersection = len(set_i & set_j)
            union = len(set_i | set_j)
            scores.append(intersection / union if union > 0 else 1.0)
    return float(np.mean(scores)) if scores else 1.0


# ─── Parallel────────────────────────────────────

_worker_init_kwargs = None
_worker_exp_kwargs = None
_worker_acq_name = None


def _pool_initializer(init_kwargs, exp_kwargs, acquisition_name):
    """Called once per worker process. Sets shared globals."""
    global _worker_init_kwargs, _worker_exp_kwargs, _worker_acq_name
    _worker_init_kwargs = init_kwargs
    _worker_exp_kwargs = exp_kwargs
    _worker_acq_name = acquisition_name


def _explain_one_repeat(worker_args):
    """Worker: reseed numpy, run one explain(), return coefficients."""
    instance, worker_seed = worker_args

    np.random.seed(worker_seed)

    if _worker_acq_name == "eagle":
        from bayes.explanations import BayesLocalExplanations
    else:
        raise ValueError(_worker_acq_name)

    exp_init = BayesLocalExplanations(**_worker_init_kwargs)
    # With only_coef=True, explain() returns the coefficient array directly
    coef = exp_init.explain(data=instance, **_worker_exp_kwargs)
    return coef


def run_jaccard(args):
    """Runs the Jaccard stability experiment."""
    data = get_dataset_by_name(args.dataset)
    BayesLocalExplanations, explain_many = select_acq(args)
    os.makedirs(args.save_loc, exist_ok=True)

    run_id = (datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
              + "_" + uuid.uuid4().hex[:6])

    metrics_path = os.path.join(
        args.save_loc,
        f"metrics_jaccard_{args.acquisition}_{args.dataset}_s{args.seed}"
        f"_n{args.n_samples}_{run_id}.jsonl"
    )
    pkl_path = os.path.join(
        args.save_loc,
        f"jaccard_{args.acquisition}_{args.dataset}_s{args.seed}"
        f"_n{args.n_samples}_{run_id}.pkl"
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
        "focus_sample": True,
        "only_coef": True,
        "feature_selection": False,
        "focus_sample_batch_size": args.batch_size,
        "focus_sample_initial_points": args.initial_points,
        "enumerate_initial": True,
    }

    all_results = []
    use_parallel = args.n_threads > 1

    if use_parallel:
        pool = Pool(
            processes=args.n_threads,
            initializer=_pool_initializer,
            initargs=(init_kwargs, exp_kwargs, args.acquisition),
        )

    try:
        for i in tqdm.tqdm(range(args.n_examples), desc=f"{args.acquisition}"):
            t0 = time.perf_counter()

            if use_parallel:
                worker_args = []
                for r in range(args.n_repeats):
                    worker_seed = (args.seed * 100000 + i * 1000 + r) % (2**31)
                    worker_args.append((xtest[i], worker_seed))
                coef_list = pool.map(_explain_one_repeat, worker_args)
            else:
                exp_init = BayesLocalExplanations(**init_kwargs)
                coef_list = []
                for r in range(args.n_repeats):
                    # With only_coef=True, explain() returns coefficient array directly
                    coef = exp_init.explain(data=xtest[i], **exp_kwargs)
                    coef_list.append(coef)

            t_total = time.perf_counter() - t0

            # Compute Jaccard metrics
            metrics = {}
            for k in K_VALUES:
                if k < len(coef_list[0]):
                    metrics[f"jaccard_k{k}"] = pairwise_jaccard(coef_list, k)

            rec = {
                "i": i,
                "seed": args.seed,
                "n_samples": args.n_samples,
                "acquisition": args.acquisition,
                "dataset": args.dataset,
                "n_repeats": args.n_repeats,
                "batch_size": args.batch_size,
                "initial_points": args.initial_points,
                "t_total_s": float(t_total),
                **metrics,
            }
            all_results.append(rec)

            with open(metrics_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

    finally:
        if use_parallel:
            pool.close()
            pool.join()

    # ── Summary ──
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
        "n_repeats": args.n_repeats,
        "n_examples": args.n_examples,
    }

    metric_keys = [f"jaccard_k{k}" for k in K_VALUES]
    for key in metric_keys:
        vals = [r.get(key) for r in all_results]
        stats = safe_stats(vals)
        summary[f"{key}_mean"] = stats["mean"]
        summary[f"{key}_std"] = stats["std"]

    with open(metrics_path, "a") as f:
        f.write(json.dumps(summary) + "\n")

    with open(pkl_path, "wb") as f:
        pkl.dump({"results": all_results, "summary": summary}, f)

    # Print
    print(f"\n{'='*70}")
    print(f"{args.acquisition.upper()} on {args.dataset} (n={args.n_samples}) — Stability")
    print(f"{'='*70}")
    for k in K_VALUES:
        val = summary.get(f"jaccard_k{k}_mean")
        std = summary.get(f"jaccard_k{k}_std")
        if val is not None:
            print(f"  Jaccard@{k}:        {val:.4f} ± {std:.4f}")
    print(f"\nSaved: {metrics_path}\n       {pkl_path}")


if __name__ == "__main__":
    args = parser.parse_args()
    np.random.seed(args.seed)
    run_jaccard(args)