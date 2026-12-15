"""Figures, tables and statistical tests of the inference experiments (``run.py``).

Reads ``data/results/inference/<experiment>/results.csv`` and writes ``figures/`` (PNG/PDF) and ``tables/`` (CSV and booktabs LaTeX) in the same folder.

Tables (``tables/<name>.csv`` and ``.tex``):
    - ``<E>_reference_check`` (all but E5): tasks per query type, and how many were discarded for a low reference ESS, a
      non-converged or disagreeing check, or a failed reference, and how many are near-certain discrete tasks.
    - E1: ``E1_errors`` (median RMSE and W1 per check, query type, method and N) and ``E1_convergence_slopes`` (slope of
      log RMSE versus log N, about -1/2 for a consistent estimator).
    - E2: ``E2_task_summary`` (RMSE with MCSE, runtime and diagnostics per task, method and N), ``E2_paired_tests``
      (RB method versus its baseline per query type at equal N and at equal time: median relative RMSE reduction with
      bootstrap 95% CI, fraction of units improved, Wilcoxon p-value with Holm correction, primary or secondary
      endpoint), ``E2_paired_tests_without_near_certain`` (the same tests without the near-certain discrete tasks, if there are any),
      ``E2_paired_tests_without_burn_in`` (the same tests of GS and RBGS with the estimated time of the kept sweeps),
      ``E2_paired_tests_w1`` and ``E2_paired_tests_error_std`` (the same tests with the Wasserstein distance and with the
      standard deviation of the error over the repetitions, which does not depend on the error of the reference),
      ``E2_time_to_epsilon`` (time to reach RMSE epsilon and its RB/baseline ratio), ``E2_diagnostics`` (n_eff / N,
      R-hat, ESS per second, exact and acceptance rates) and ``E2_convergence`` (R-hat of the runs with the largest N).
    - E3: ``E3_regimes`` (relative RMSE reduction and n_eff / N per factor, level, query type and pair, with the base
      units as the base level of every factor).
    - E4: ``E4_decomposition``, ``E4_block_moves`` and ``E4_rejection`` (RMSE, W1, R-hat, ESS per second and rates of
      each variant per N).
    - E5: ``E5_costs`` (setup time a and time per sample b of runtime(N) = a + b N, and kernel evaluations per sample,
      per factor level and method) and ``E5_slopes`` (log-log slope of b versus each numeric factor).
    - E6: the tables of E2 (``E6_task_summary``, ``E6_paired_tests``, ``E6_time_to_epsilon``, ``E6_diagnostics``) on the
      continuous queries of the SPBN classifiers learned from real data, with the units (dataset and classifier) as the
      paired observations, ``E6_block_moves`` and ``E6_block_moves_tests`` (ablation of the block moves of RBGS, if
      ``run.py --stage add_methods --add_methods RBGS-noblock`` ran), and ``E6_crps`` (ratio of the CRPS of the estimates with respect to the true values to the
      CRPS of the reference posterior, per method, query type and N).
    - E7: ``E7_classification`` (log-loss, Brier, accuracy, probability error and runtime per dataset, model, missing
      rate and method), ``E7_overall`` (the same per missing rate and method), ``E7_per_dataset`` (class posterior
      error and clipped log-loss per dataset and method), ``E7_log_loss_summary`` (fraction of runs whose true class
      gets probability zero, and mean and median log-loss with the 1e-12 floor and clipped at ``LOG_LOSS_FLOOR``), and
      for the log-loss, the clipped log-loss and the probability error ``E7_<metric>_ranking.csv`` and ``E7_<metric>_friedman.csv`` (ranks and Friedman test with the datasets as
      blocks), overall and per missing rate (``E7_<metric>_rate<r>``).

Figures (``figures/<name>.png`` and ``.pdf``):
    - ``E1_rmse_vs_n``, ``E2_rmse_vs_n``, ``E2_rmse_vs_time`` (and the same for E6) and ``E4_<ablation>_rmse_vs_n``: median RMSE over the
      tasks (with IQR band) versus N or runtime, on log-log axes; ``E2_time_ratios`` (and E6): box plots of the per-task
      t_epsilon ratios RB/baseline per query type.
    - ``E3_regimes``: relative RMSE reduction (top) and n_eff / N (bottom) versus each factor.
    - ``E5_time_per_sample``: time per sample versus each factor.
    - ``E7_missing_rate``: class posterior error, clipped log-loss and accuracy versus the missing rate;
      ``E7_<metric>_cd_diagram`` (PNG and PDF): critical difference diagram.

Usage (from the library root):
    python -m src.experiments.inference.analysis E2 [--quick] [--epsilon 0.02] [--output_dir <folder>]
"""

# region Imports
import argparse
import json
import warnings
from pathlib import Path
from typing import cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from ...utils.model_comparison import (
    compute_friedman_test,
    get_ranking_matrix,
    plot_critical_difference_diagram,
)

# endregion Imports

# src/experiments/<group>/<module>.py -> library root
LIBRARY_ROOT_PATH = Path(__file__).resolve().parents[3]
RESULT_PATH = LIBRARY_ROOT_PATH / "data" / "results" / "inference"
# Each Rao-Blackwellized method and its non-Rao-Blackwellized counterpart (hypotheses H1 and H2)
GIBBS_PAIR = ("GS", "RBGS")
PAIRS = [("LW", "RBLW"), GIBBS_PAIR]
METHOD_COLORS = {
    "LW": "#1976D2",
    "RBLW": "#FFB300",
    "GS": "#388E3C",
    "RBGS": "#D81B60",
    "RBGS-noblock": "#7B1FA2",
    "MeanImpute": "#757575",
    "kNNImpute": "#00897B",
}
# Marker of each method, the same in all the figures, so that they can be told apart without the color,
METHOD_MARKERS = {
    "LW": "^",
    "RBLW": "o",
    "GS": "D",
    "RBGS": "s",
    "RBGS-noblock": "P",
    "MeanImpute": "v",
    "kNNImpute": "X",
}
# Names of the methods and query types in the figures, as in the paper,
METHOD_NAMES = {
    "LW": "LW",
    "RBLW": "RB-LW",
    "GS": "GS",
    "RBGS": "RB-GS",
    "RBGS-noblock": "RB-GS without block moves",
    "MeanImpute": "Mean imputation",
    "kNNImpute": "$k$-NN imputation",
}
QUERY_TYPE_NAMES = {
    "clg": "CLG queries",
    "s_continuous": r"Continuous queries of $\mathbf{S}$",
    "discrete": "Discrete queries",
}
# Names of the query types in the figure of E3, whose panels are narrow,
SHORT_QUERY_TYPE_NAMES = {
    "clg": "CLG queries",
    "s_continuous": r"cont. queries of $\mathbf{S}$",
}
# Names of the factors of E3 and E5 in the figures,
FACTOR_NAMES = {
    "frac_clg": r"Fraction of CLG variables $|\mathbf{R}| / n$",
    "location": "Location of the evidence",
    "n_discrete_parents_R": r"Configurations $n_{\boldsymbol{\delta}}$",
    "n_rb_ancestors": r"Unobserved CLG ancestors $n_{\mathrm{anc}}$",
    "rarity": r"Prior tail quantile $q_{\mathrm{tail}}$",
    "n_nodes": "Number of variables $n$",
    "n_train": "Training instances $N$",
}
# Names of the factors of E3 in two lines, for its narrow panels,
REGIME_AXIS_NAMES = {
    "frac_clg": "Fraction of CLG\nvariables $|\\mathbf{R}| / n$",
    "location": "Location of\nthe evidence",
    "n_discrete_parents_R": "Configurations\n$n_{\\boldsymbol{\\delta}}$",
    "n_rb_ancestors": "Unobserved CLG\nancestors $n_{\\mathrm{anc}}$",
    "rarity": "Tail quantile\n$q_{\\mathrm{tail}}$",
}
# Text width of the paper in inches (468 pt),
PAPER_TEXT_WIDTH = 6.5
# Height of the figures with one row of panels, in inches,
PAPER_ROW_HEIGHT = 2.1
# Width of each critical difference diagram in inches, two of which are printed side by side,
CD_DIAGRAM_WIDTH = 3.15
# Factor of the height of the critical difference diagrams, so that their rows do not overlap at that width,
CD_DIAGRAM_STRETCH = 1.7
# Style shared by all the figures. They are drawn at their printed size, so these are the printed font sizes and widths,
PAPER_STYLE = {
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "axes.linewidth": 0.6,
    "axes.grid": True,
    "axes.grid.which": "major",
    "axes.axisbelow": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "lines.linewidth": 1.2,
    "lines.markersize": 3,
    # TrueType fonts instead of Type 3, which some publishers reject,
    "pdf.fonttype": 42,
}
# Order of the methods in the legends,
METHOD_ORDER = list(METHOD_NAMES)
# Minimum fraction of the tasks whose runtime range covers a budget for the median RMSE at that budget to be plotted;
# beyond it the median would only reflect the few fastest or slowest tasks,
MIN_TASK_COVERAGE = 0.5
# Ablation of the block moves in E6 (``run.py --stage add_methods``): the RB effect without block moves, and the effect
# of the block moves within RBGS,
BLOCK_PAIRS = [("GS", "RBGS-noblock"), ("RBGS-noblock", "RBGS")]
# Number of bootstrap samples for the confidence intervals of the median relative RMSE reduction and the time ratios
N_BOOTSTRAP = 2000
# Number of budgets for the RMSE curves at common wall-clock times
N_BUDGETS = 12
# Discrete tasks whose reference gives more than this probability to one category are near-certain: every method tends to
# be exact on them, so the comparisons are repeated without them (same value as in run.py)
NEAR_CERTAIN_PROBABILITY = 0.99
# Base levels of the regime factors of E3, whose units are shared by all the factors ("base" units); keep in sync with
# run.REGIME_BASE_LEVELS
REGIME_BASE_LEVELS = {
    "frac_clg": 0.5,
    "n_discrete_parents_R": 0,
    "location": "both",
    "rarity": 0.5,
}
# Regime levels of E3 plotted at an equal number of samples: the setup dominates the runtime of LW and RBLW, so their
# common budgets would compare very different numbers of samples, and GS and RBGS have no common budget,
EQUAL_SAMPLES_LEVELS = {("frac_clg", "0.9")}
# Errors below this tolerance are exact up to the precision of the reference (the grid integration error is ~1e-7)
EXACT_TOLERANCE = 1e-5
# RMSE above which a task counts as failed in the E4 tables
LARGE_RMSE = 0.05
# Floor of the probability of the true class in the clipped log-loss of E7. run.py clips it at 1e-12, so an instance whose
# true class gets probability zero costs 27.6 and dominates the mean. With M = 1000 samples, a probability below 1 / M
# is not resolved by a sampler, so the clipped log-loss uses 1e-3 (a loss of at most 6.9 per instance),
LOG_LOSS_FLOOR = 1e-3
# Loss of an instance at the 1e-12 floor of run.py,
ZERO_PROBABILITY_LOSS = -np.log(1e-12)
# R-hat threshold of converged chains
MAX_RHAT = 1.01


# region Error aggregation
def add_error_columns(results: pd.DataFrame) -> pd.DataFrame:
    """Adds ``error``, the scalar error of every run: the normalized mean error for continuous queries and the maximum absolute probability error for discrete queries (both are 0 for a perfect estimate)"""
    results = results.copy()
    if "err_mean" not in results:
        results["err_mean"] = np.nan
    if "prob_error" not in results:
        results["prob_error"] = np.nan
    if "query_type" not in results:
        results["query_type"] = "discrete"
    results["error"] = np.where(
        results["query_type"] == "discrete", results["prob_error"], results["err_mean"]
    )
    return results


def task_summary(
    results: pd.DataFrame, extra_keys: list[str] | None = None
) -> pd.DataFrame:
    """RMSE over the repetitions of every (task, method, sample size), with its Monte Carlo standard error (delta method),
    and the mean runtime, kernel evaluations, W1 distance and diagnostics"""
    keys = [
        "task_id",
        "query_type",
        "method",
        "n_samples",
        "reference_max_probability",
    ] + (extra_keys or [])
    keys = [k for k in keys if k in results]
    aggregations = {
        "squared_error": ("error", lambda e: np.mean(np.square(e))),
        "squared_error_se": (
            "error",
            lambda e: (
                np.std(np.square(e), ddof=1) / np.sqrt(len(e)) if len(e) > 1 else np.nan
            ),
        ),
        "error_std": ("error", "std"),
        "runtime": ("runtime", "mean"),
        "n_reps": ("error", "size"),
    }
    for column in [
        "w1",
        "err_std",
        "kernel_evaluations",
        "n_eff",
        "rhat",
        "max_rhat",
        "mean_exact_rate",
        "mean_acceptance_rate",
        "mean_block_acceptance_rate",
    ]:
        if column in results:
            aggregations[column] = (column, "mean")
    summary = results.groupby(keys, dropna=False).agg(**aggregations).reset_index()
    summary["rmse"] = np.sqrt(summary["squared_error"])
    summary["rmse_se"] = summary["squared_error_se"] / (
        2 * summary["rmse"].replace(0, np.nan)
    )
    return summary.drop(columns=["squared_error", "squared_error_se"])


def _loglog_interpolate(x: np.ndarray, y: np.ndarray, x_new: np.ndarray) -> np.ndarray:
    """Interpolation of y(x) in log-log scale, NaN outside the range of x"""
    order = np.argsort(x)
    x, y = np.asarray(x, dtype=float)[order], np.asarray(y, dtype=float)[order]
    valid = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 2:
        return np.full(len(x_new), np.nan)
    return np.exp(
        np.interp(np.log(x_new), np.log(x), np.log(y), left=np.nan, right=np.nan)
    )


def time_to_epsilon(curve: pd.DataFrame, epsilon: float) -> float:
    """Time t_epsilon at which the RMSE(t) curve of a task and method (rows over the sample sizes) first reaches epsilon,
    interpolated in log-log scale. If the cheapest run already reaches it, it is the time of that run (an upper bound),
    and it is infinity if no run reaches it.
    """
    curve = curve.sort_values("runtime")
    times, errors = curve["runtime"].to_numpy(), curve["rmse"].to_numpy()
    if errors[0] <= epsilon:
        return float(times[0])
    for i in range(1, len(errors)):
        if errors[i] <= epsilon:
            if errors[i - 1] <= 0 or errors[i] <= 0:
                return float(times[i])
            fraction = (np.log(errors[i - 1]) - np.log(epsilon)) / (
                np.log(errors[i - 1]) - np.log(errors[i])
            )
            return float(
                np.exp(
                    np.log(times[i - 1])
                    + fraction * (np.log(times[i]) - np.log(times[i - 1]))
                )
            )
    return np.inf


def rmse_at_budgets(
    summary: pd.DataFrame, methods: tuple[str, str], n_budgets: int = N_BUDGETS
) -> pd.DataFrame:
    """RMSE of both methods of a pair at common wall-clock budgets per task: geometric budgets over the range of times
    that both methods cover, interpolated in log-log scale"""
    rows = []
    for task_id, task in summary[summary["method"].isin(methods)].groupby("task_id"):
        curves = {m: task[task["method"] == m] for m in methods}
        if any(len(c) < 2 for c in curves.values()):
            continue
        lo = max(c["runtime"].min() for c in curves.values())
        hi = min(c["runtime"].max() for c in curves.values())
        if not hi > lo:
            continue
        budgets = np.geomspace(lo, hi, n_budgets)
        for budget_index, budget in enumerate(budgets):
            row = {
                "task_id": task_id,
                "query_type": task["query_type"].iloc[0],
                "budget_index": budget_index,
                "budget": budget,
            }
            for m, c in curves.items():
                row[m] = _loglog_interpolate(
                    c["runtime"].to_numpy(), c["rmse"].to_numpy(), np.array([budget])
                )[0]
            rows.append(row)
    return pd.DataFrame(rows)


def unit_of(task_ids: pd.Series) -> pd.Series:
    """Unit of each task: the prefix of its identifier before the first "/", i.e., the network in the synthetic
    experiments, and without the name of the classifier, i.e., the dataset, on real data.
    Tasks of the same unit share the network or the training data, so they are not independent.
    """
    units = task_ids.astype(str).str.split("/").str[0]
    return units.str.replace(r"_SP-(?:NB|TAN|BAN)$", "", regex=True)


def unit_medians(
    df: pd.DataFrame, value_columns: list[str], keys: list[str]
) -> pd.DataFrame:
    """Median over the tasks of each unit (see ``unit_of``) of ``value_columns``, per ``keys``.
    The paired tests use one value per unit, so that the correlated tasks of a network count once.
    """
    df = df.assign(unit=unit_of(df["task_id"]))
    return df.groupby(["unit", *keys])[value_columns].median().reset_index()


# endregion Error aggregation


# region Statistical tests
def holm_correction(p_values: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (NaN p-values are left as NaN and do not count as tests)"""
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p_values), np.nan)
    valid = np.flatnonzero(np.isfinite(p_values))
    order = valid[np.argsort(p_values[valid])]
    m = len(order)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def bootstrap_ci(
    values: np.ndarray, statistic=np.median, n: int = N_BOOTSTRAP, seed: int = 0
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    samples = [statistic(rng.choice(values, len(values))) for _ in range(n)]
    return tuple(np.quantile(samples, [0.025, 0.975]))


def paired_comparison(baseline: np.ndarray, proposed: np.ndarray) -> dict:
    """Paired comparison of the RMSEs of the units (networks or datasets, see ``unit_medians``): the median relative
    reduction (baseline - proposed) / baseline with a bootstrap 95% CI, the fraction of units where the proposed method is
    better, and the Wilcoxon signed-rank p-value (with at least 5 units)
    """
    baseline, proposed = np.asarray(baseline, dtype=float), np.asarray(
        proposed, dtype=float
    )
    valid = np.isfinite(baseline) & np.isfinite(proposed) & (baseline > 0)
    baseline, proposed = baseline[valid], proposed[valid]
    reduction = (baseline - proposed) / baseline
    # NOTE: Differences below EXACT_TOLERANCE are floating point noise (e.g., both methods exact), so they are ties,
    proposed = np.where(np.abs(reduction) <= EXACT_TOLERANCE, baseline, proposed)
    reduction = (baseline - proposed) / baseline
    p_value = np.nan
    if len(reduction) >= 5 and np.any(baseline != proposed):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p_value = float(wilcoxon(baseline, proposed, zero_method="wilcox").pvalue)
    lo, hi = bootstrap_ci(reduction)
    return {
        "n_units": int(len(reduction)),
        "median_reduction": float(np.median(reduction)) if len(reduction) else np.nan,
        "ci_low": lo,
        "ci_high": hi,
        "frac_better": (
            float(np.mean(proposed < baseline)) if len(reduction) else np.nan
        ),
        "p_value": p_value,
    }


def pair_tests(
    summary: pd.DataFrame,
    budgets: dict[tuple, pd.DataFrame],
    pairs: list[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """Paired comparisons of every pair, query type and sample size (equal N) or budget (equal time), Holm-corrected
    together. The RMSEs of the tasks of each unit (network or dataset) are summarized by their median, and the units are
    the paired observations."""
    rows = []
    for baseline, proposed in pairs or PAIRS:
        for query_type, by_type in summary.groupby("query_type"):
            wide = by_type.pivot_table(
                index=["task_id", "n_samples"], columns="method", values="rmse"
            )
            if baseline not in wide or proposed not in wide:
                continue
            wide = unit_medians(wide.reset_index(), [baseline, proposed], ["n_samples"])
            for n_samples, group in wide.groupby("n_samples"):
                rows.append(
                    {
                        "pair": f"{proposed} vs {baseline}",
                        "query_type": query_type,
                        "comparison": "equal N",
                        "level": n_samples,
                        **paired_comparison(group[baseline], group[proposed]),
                    }
                )
            at_budgets = budgets.get((baseline, proposed), pd.DataFrame())
            if len(at_budgets):
                at_budgets = unit_medians(
                    at_budgets[at_budgets["query_type"] == query_type],
                    [baseline, proposed, "budget"],
                    ["budget_index"],
                )
                for budget_index, group in at_budgets.groupby("budget_index"):
                    rows.append(
                        {
                            "pair": f"{proposed} vs {baseline}",
                            "query_type": query_type,
                            "comparison": "equal time",
                            # groupby keys are typed as generic scalars; budget_index is an integer (from enumerate)
                            "level": f"budget {cast(int, budget_index) + 1}/{N_BUDGETS} (median {group['budget'].median():.3g} s)",
                            **paired_comparison(group[baseline], group[proposed]),
                        }
                    )
    tests = pd.DataFrame(rows)
    if len(tests):
        # Sample sizes that only one family uses (e.g., the Gibbs sizes for the LW pair) leave no paired tasks
        tests = tests[tests["n_units"] > 0].reset_index(drop=True)
    if len(tests):
        # Primary endpoint: equal time at the largest budget covered by both methods, one test per pair and query type;
        # the other numbers of samples and budgets are secondary. Holm corrects the primary tests together, and the
        # secondary tests of each pair, query type and comparison (equal N or equal time) as a separate family, since
        # with 10 units one family of all of them could never reject,
        primary = (tests["comparison"] == "equal time") & tests["level"].astype(
            str
        ).str.startswith(f"budget {N_BUDGETS}/")
        tests.insert(2, "endpoint", np.where(primary, "primary", "secondary"))
        tests["p_holm"] = np.nan
        families = np.where(
            primary,
            "primary",
            tests["pair"] + "|" + tests["query_type"] + "|" + tests["comparison"],
        )
        for _, index in tests.groupby(families).groups.items():
            tests.loc[index, "p_holm"] = holm_correction(
                tests.loc[index, "p_value"].to_numpy()
            )
        tests = tests.sort_values("endpoint", kind="stable").reset_index(drop=True)
    return tests


def without_near_certain(summary: pd.DataFrame) -> pd.DataFrame:
    """Drops the discrete tasks whose reference probability of the most probable category exceeds
    ``NEAR_CERTAIN_PROBABILITY`` (the continuous tasks are kept)"""
    if "reference_max_probability" not in summary:
        return summary
    near_certain = (summary["query_type"] == "discrete") & (
        summary["reference_max_probability"] > NEAR_CERTAIN_PROBABILITY
    )
    return summary[~near_certain]


def with_metric(summary: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Replaces the RMSE by another error metric, so that the paired tests can be repeated with it.

    Args:
        summary: Output of ``task_summary``.
        metric: Column with the metric, "w1" or "error_std".

    Returns:
        The rows in which the metric is defined (the Wasserstein distance is only computed for continuous queries), or no
        rows if the metric is missing.
    """
    if metric not in summary:
        return summary.iloc[:0]
    return summary.assign(rmse=summary[metric]).dropna(subset=["rmse"])


def without_burn_in(summary: pd.DataFrame) -> pd.DataFrame:
    """Replaces the runtimes of GS and RBGS by the estimated time of their kept sweeps.

    The runtime of a Gibbs sampler is a + b N, where the intercept a includes the burn-in, so the time of the kept sweeps
    is b N. The slope b is fitted per task and method.

    Args:
        summary: Output of ``task_summary``.

    Returns:
        The rows of GS and RBGS with the new runtimes, without the curves that have fewer than two sample sizes or a
        non-positive slope.
    """
    curves = []
    for _, curve in summary[summary["method"].isin(GIBBS_PAIR)].groupby(
        ["task_id", "method"]
    ):
        if curve["n_samples"].nunique() < 2:
            continue
        slope = np.polyfit(curve["n_samples"], curve["runtime"], 1)[0]
        if slope > 0:
            curves.append(curve.assign(runtime=slope * curve["n_samples"]))
    return pd.concat(curves) if curves else summary.iloc[:0]


# endregion Statistical tests


# region Output helpers
def save_table(
    df: pd.DataFrame, path: Path, caption: str = "", float_format: str = "%.3g"
) -> None:
    """Writes a table as CSV and as a booktabs LaTeX table"""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path.with_suffix(".csv"), index=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        latex = df.to_latex(
            index=False,
            float_format=float_format,
            na_rep="--",
            caption=caption or None,
            label=f"tab:{path.stem}",
            escape=True,
        )
    path.with_suffix(".tex").write_text(latex)


def save_figure(fig: matplotlib.figure.Figure, path: Path, tight: bool = False) -> None:
    """Saves a figure as PNG and PDF, and closes it.

    Args:
        fig: Figure to save.
        path: Path of the figure, without suffix.
        tight: Whether to crop the figure to its contents, instead of keeping its size.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    bbox = "tight" if tight else None
    # ``with_suffix`` would cut the names with a decimal point, e.g., "rate0.1",
    fig.savefig(path.with_name(f"{path.name}.png"), dpi=200, bbox_inches=bbox)
    fig.savefig(path.with_name(f"{path.name}.pdf"), bbox_inches=bbox)
    plt.close(fig)


def _paper_subplots(
    n_rows: int, n_columns: int, height: float = PAPER_ROW_HEIGHT, **kwargs
) -> tuple[matplotlib.figure.Figure, np.ndarray]:
    """Creates a grid of panels with the text width of the paper, whose layout leaves room for ``_shared_legend``.

    Args:
        n_rows: Number of rows of panels.
        n_columns: Number of columns of panels.
        height: Height of the figure in inches.
        **kwargs: Other arguments of ``plt.subplots``.

    Returns:
        The figure and the 2D array of its axes.
    """
    return plt.subplots(
        n_rows,
        n_columns,
        figsize=(PAPER_TEXT_WIDTH, height),
        squeeze=False,
        layout="constrained",
        **kwargs,
    )


def _method_sort_key(method: str) -> int:
    """Position of a method in the legends (``METHOD_ORDER``), unknown methods last."""
    return METHOD_ORDER.index(method) if method in METHOD_ORDER else len(METHOD_ORDER)


def _shared_legend(
    fig: matplotlib.figure.Figure, axes: np.ndarray, n_columns: int | None = None
) -> None:
    """Adds one legend below the panels with the methods of all of them, in ``METHOD_ORDER``.

    Args:
        fig: Figure created with ``_paper_subplots``.
        axes: Axes of its panels.
        n_columns: Number of columns of the legend, by default one per label.
    """
    handles = {}
    for ax in np.ravel(axes):
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    labels = sorted(
        handles,
        key=lambda name: _method_sort_key(
            next((m for m, n in METHOD_NAMES.items() if n == name), name)
        ),
    )
    fig.legend(
        [handles[label] for label in labels],
        labels,
        loc="outside lower center",
        ncol=n_columns or len(labels),
    )


def plot_error_curves(summary: pd.DataFrame, x: str, path: Path) -> None:
    """Median over tasks (with the interquartile range) of the RMSE versus ``x`` ("n_samples" or "runtime") per query type
    and method.

    For runtime, the curve of each task is interpolated in log-log scale on common budgets, and the median is only drawn
    at the budgets covered by at least ``MIN_TASK_COVERAGE`` of the tasks.

    Args:
        summary: RMSE per task, method and number of samples (``task_summary``).
        x: "n_samples" or "runtime".
        path: Path of the figure, without suffix.
    """
    query_types = sorted(summary["query_type"].unique())
    fig, axes = _paper_subplots(1, len(query_types), sharex=True)
    for ax, query_type in zip(axes[0], query_types):
        by_type = summary[summary["query_type"] == query_type]
        for method in sorted(by_type["method"].unique(), key=_method_sort_key):
            group = by_type[by_type["method"] == method]
            if x == "n_samples":
                stats = (
                    group.groupby("n_samples")["rmse"]
                    .quantile([0.25, 0.5, 0.75])
                    .unstack()
                )
                xs = stats.index.to_numpy(dtype=float)
            else:
                lo, hi = group["runtime"].min(), group["runtime"].max()
                if not hi > lo:
                    continue
                xs = np.geomspace(lo, hi, 40)
                curves = np.array(
                    [
                        _loglog_interpolate(
                            task["runtime"].to_numpy(), task["rmse"].to_numpy(), xs
                        )
                        for _, task in group.groupby("task_id")
                    ]
                )
                coverage = np.mean(~np.isnan(curves), axis=0)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    stats = pd.DataFrame(
                        np.nanquantile(curves, [0.25, 0.5, 0.75], axis=0).T,
                        columns=[0.25, 0.5, 0.75],
                    )
                stats[coverage < MIN_TASK_COVERAGE] = np.nan
            color = METHOD_COLORS.get(method)
            ax.plot(
                xs,
                stats[0.5],
                marker=METHOD_MARKERS.get(method, "o") if x == "n_samples" else None,
                label=METHOD_NAMES.get(method, method),
                color=color,
            )
            ax.fill_between(
                xs, stats[0.25], stats[0.75], alpha=0.15, color=color, linewidth=0
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Number of samples $M$" if x == "n_samples" else "Runtime (s)")
        ax.set_title(QUERY_TYPE_NAMES.get(query_type, query_type))
    axes[0][0].set_ylabel("RMSE")
    _shared_legend(fig, axes)
    save_figure(fig, path)


def plot_time_ratios(ratios: pd.DataFrame, epsilon: float, path: Path) -> None:
    """Distribution over the tasks of the ratio of the times that each Rao--Blackwellized method and its counterpart need
    to reach an RMSE of ``epsilon``, per query type.

    Ratios of 0 or infinity (only one method reaches ``epsilon``) are left out of the boxes.

    Args:
        ratios: One row per pair, query type and task, with the column "ratio" (``time_ratios``).
        epsilon: Target RMSE.
        path: Path of the figure, without suffix.
    """
    query_types = sorted(ratios["query_type"].unique())
    pairs = [f"{proposed} vs {baseline}" for baseline, proposed in PAIRS]
    fig, axes = _paper_subplots(1, 1)
    ax = axes[0][0]
    width = 0.35
    for k, (pair, (baseline, proposed)) in enumerate(zip(pairs, PAIRS)):
        data, positions = [], []
        for i, query_type in enumerate(query_types):
            values = ratios.loc[
                (ratios["pair"] == pair) & (ratios["query_type"] == query_type), "ratio"
            ].to_numpy(dtype=float)
            values = values[np.isfinite(values) & (values > 0)]
            if len(values):
                data.append(values)
                positions.append(i + (k - 0.5) * width)
        if not data:
            continue
        boxes = ax.boxplot(
            data,
            positions=positions,
            widths=width * 0.85,
            patch_artist=True,
            showfliers=True,
            flierprops={"markersize": 2},
            medianprops={"color": "black"},
        )
        for box in boxes["boxes"]:
            box.set_facecolor(METHOD_COLORS[proposed])
            box.set_alpha(0.7)
        ax.plot(
            [],
            [],
            color=METHOD_COLORS[proposed],
            linewidth=6,
            alpha=0.7,
            label=f"{METHOD_NAMES[proposed]} / {METHOD_NAMES[baseline]}",
        )
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_yscale("log")
    ax.set_xticks(range(len(query_types)))
    ax.set_xticklabels([QUERY_TYPE_NAMES.get(q, q) for q in query_types])
    ax.set_ylabel(f"Time ratio to RMSE $\\leq {epsilon}$")
    ax.grid(False, axis="x")
    _shared_legend(fig, axes)
    save_figure(fig, path)


def load_results(experiment_path: Path) -> pd.DataFrame:
    results_file = experiment_path / "results.csv"
    if not results_file.exists():
        raise FileNotFoundError(
            f"No results in {results_file}; run src.experiments.inference.run first."
        )
    # NOTE: The levels are read as strings, otherwise pandas parses some chunks of the column as numbers and splits a
    # level in two ("3" and "3.0"),
    return add_error_columns(
        pd.read_csv(results_file, dtype={"level": str}, low_memory=False)
    )


# endregion Output helpers


# region Experiment analyses
def analyze_comparison(
    results: pd.DataFrame, output: Path, epsilon: float, prefix: str
) -> pd.DataFrame:
    """E2 (and every comparison of the pairs): error curves, tests at equal N and equal time, and t_epsilon ratios"""
    summary = task_summary(results)
    save_table(
        summary, output / "tables" / f"{prefix}_task_summary", float_format="%.4g"
    )
    plot_error_curves(summary, "n_samples", output / "figures" / f"{prefix}_rmse_vs_n")
    plot_error_curves(summary, "runtime", output / "figures" / f"{prefix}_rmse_vs_time")
    budgets = {pair: rmse_at_budgets(summary, pair) for pair in PAIRS}
    tests = pair_tests(summary, budgets)
    if len(tests):
        save_table(
            tests,
            output / "tables" / f"{prefix}_paired_tests",
            caption="Median relative RMSE reduction of the Rao--Blackwellized methods, with bootstrap 95\\% CIs and "
            "Holm-corrected Wilcoxon signed-rank p-values (primary endpoint: equal time at the largest common budget).",
        )
    # Sensitivity analysis: the same tests without the near-certain discrete tasks
    filtered = without_near_certain(summary)
    if len(filtered) < len(summary):
        filtered_budgets = {pair: rmse_at_budgets(filtered, pair) for pair in PAIRS}
        filtered_tests = pair_tests(filtered, filtered_budgets)
        if len(filtered_tests):
            save_table(
                filtered_tests,
                output / "tables" / f"{prefix}_paired_tests_without_near_certain",
                caption=f"Paired tests without the discrete tasks whose reference probability of the most probable "
                f"category exceeds {NEAR_CERTAIN_PROBABILITY}.",
            )
    # The same tests with other metrics: the RMSE only measures the posterior mean, which does not depend on the bandwidth
    # of the KDE, whereas W1 measures the whole posterior. The standard deviation does not include the reference error,
    for metric, description in [
        ("w1", "Wasserstein distance to the reference"),
        ("error_std", "standard deviation of the error over the repetitions"),
    ]:
        by_metric = with_metric(summary, metric)
        if not len(by_metric):
            continue
        metric_tests = pair_tests(
            by_metric, {pair: rmse_at_budgets(by_metric, pair) for pair in PAIRS}
        )
        if len(metric_tests):
            save_table(
                metric_tests,
                output / "tables" / f"{prefix}_paired_tests_{metric}",
                caption=f"Paired tests with the {description} instead of the RMSE.",
            )
    # Sensitivity analysis: the tests of the Gibbs samplers without the time of the burn-in. The runtimes do not change the
    # tests at equal N, so only those at equal time are kept,
    kept = without_burn_in(summary)
    if len(kept):
        kept_tests = pair_tests(
            kept, {GIBBS_PAIR: rmse_at_budgets(kept, GIBBS_PAIR)}, [GIBBS_PAIR]
        )
        if len(kept_tests):
            save_table(
                kept_tests[kept_tests["comparison"] == "equal time"],
                output / "tables" / f"{prefix}_paired_tests_without_burn_in",
                caption="Paired tests of the Gibbs samplers at equal time, with the estimated time of the kept sweeps "
                "instead of the runtime, i.e., without the burn-in.",
            )
    rows, task_ratios = [], []
    for baseline, proposed in PAIRS:
        for query_type, by_type in summary.groupby("query_type"):
            ratios = []
            for task_id, task in by_type.groupby("task_id"):
                n_before = len(ratios)
                curves = {m: task[task["method"] == m] for m in (baseline, proposed)}
                if any(len(c) == 0 for c in curves.values()):
                    continue
                t_base, t_prop = (
                    time_to_epsilon(curves[m], epsilon) for m in (baseline, proposed)
                )
                # A method that never reaches epsilon counts as infinitely slow, so the ratio is 0 or infinity
                # when only one of them reaches it, and undefined when neither does,
                if np.isinf(t_base) and np.isinf(t_prop):
                    ratios.append(np.nan)
                elif np.isinf(t_base):
                    ratios.append(0.0)
                else:
                    ratios.append(t_prop / t_base)
                if len(ratios) > n_before:
                    task_ratios.append(
                        {
                            "pair": f"{proposed} vs {baseline}",
                            "query_type": query_type,
                            "task_id": task_id,
                            "ratio": ratios[-1],
                        }
                    )
            ratios = np.asarray(ratios, dtype=float)
            finite = ratios[~np.isnan(ratios)]
            if len(ratios):
                rows.append(
                    {
                        "pair": f"{proposed} vs {baseline}",
                        "query_type": query_type,
                        "epsilon": epsilon,
                        "n_tasks": len(ratios),
                        "n_reached": len(finite),
                        "n_only_baseline": int(np.sum(np.isposinf(finite))),
                        "n_only_proposed": int(np.sum(finite == 0)),
                        "median_time_ratio": (
                            float(np.median(finite)) if len(finite) else np.nan
                        ),
                        "frac_faster": (
                            float(np.mean(finite < 1)) if len(finite) else np.nan
                        ),
                    }
                )
    if rows:
        save_table(
            pd.DataFrame(rows),
            output / "tables" / f"{prefix}_time_to_epsilon",
            caption=f"Ratio of the times needed to reach RMSE $\\leq {epsilon}$ (below 1 favors Rao--Blackwellization).",
        )
        plot_time_ratios(
            pd.DataFrame(task_ratios),
            epsilon,
            output / "figures" / f"{prefix}_time_ratios",
        )
    diagnostics_table(summary, output, prefix)
    convergence_table(results, output, prefix)
    return summary


def diagnostics_table(summary: pd.DataFrame, output: Path, prefix: str) -> pd.DataFrame:
    """Diagnostics of every method, query type and sample size (medians over the tasks): the normalized effective sample
    size n_eff / N (importance sampling ESS for LW and RBLW, bulk ESS of the query for GS and RBGS), the ESS per second,
    and for the Gibbs samplers the R-hat of the query, the maximum R-hat and the exact, acceptance and block acceptance
    rates averaged over the variables"""
    if "n_eff" not in summary:
        return pd.DataFrame()
    summary = summary.copy()
    summary["neff_frac"] = summary["n_eff"] / summary["n_samples"]
    summary["ess_per_second"] = summary["n_eff"] / summary["runtime"]
    columns = [
        c
        for c in [
            "neff_frac",
            "ess_per_second",
            "rhat",
            "max_rhat",
            "mean_exact_rate",
            "mean_acceptance_rate",
            "mean_block_acceptance_rate",
        ]
        if c in summary and summary[c].notna().any()
    ]
    table = (
        summary.groupby(["method", "query_type", "n_samples"])[columns]
        .median()
        .reset_index()
    )
    save_table(
        table,
        output / "tables" / f"{prefix}_diagnostics",
        caption="Diagnostics of the inference methods (medians over the tasks): $n_{\\mathrm{eff}} / N$, ESS per second, "
        "$\\widehat{R}$ and the rates of the Gibbs samplers.",
    )
    return table


def convergence_table(results: pd.DataFrame, output: Path, prefix: str) -> pd.DataFrame:
    """Convergence of the runs of the Gibbs samplers with the largest number of samples.

    Args:
        results: One row per run.
        output: Folder of the experiment.
        prefix: Prefix of the table name.

    Returns:
        Per query type and method: the runs whose R-hat is defined (it is not if the query is exact or its draws are
        constant), the median and the 90th percentile of the R-hat of the query, the fraction of these runs below
        ``MAX_RHAT`` (an infinite R-hat counts as not converged), and the medians of n_eff / N and of the rates.
    """
    if "rhat" not in results or not results["rhat"].notna().any():
        return pd.DataFrame()
    gibbs = results[results["method"].isin([*GIBBS_PAIR, "RBGS-noblock"])]
    gibbs = gibbs[gibbs["n_samples"] == gibbs["n_samples"].max()]
    rows = []
    for (query_type, method), runs in gibbs.groupby(["query_type", "method"]):
        rhat = runs["rhat"].dropna()
        row = {
            "query_type": query_type,
            "method": method,
            "n_samples": runs["n_samples"].iloc[0],
            "n_runs": len(runs),
            "n_rhat": len(rhat),
            "median_rhat": rhat.median(),
            "q90_rhat": rhat.quantile(0.9, interpolation="nearest"),
            "frac_converged": (rhat < MAX_RHAT).mean() if len(rhat) else np.nan,
            "median_neff_frac": (runs["n_eff"] / runs["n_samples"]).median(),
        }
        for rate in ["mean_exact_rate", "mean_block_acceptance_rate"]:
            if rate in runs:
                row[rate] = runs[rate].median()
        rows.append(row)
    table = pd.DataFrame(rows)
    save_table(
        table,
        output / "tables" / f"{prefix}_convergence",
        caption="Convergence of the Gibbs samplers with the largest number of samples, over the runs.",
    )
    return table


def _read_jsonl(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.DataFrame(
        [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    )


def reference_check_table(
    output: Path, prefix: str, input_path: Path | None = None
) -> pd.DataFrame:
    """Fraction of the tasks discarded because their reference failed the checks of ``checked_reference`` (low ESS of the
    LW reference, non-converged Gibbs chains, or disagreement between both estimates), per configuration and query type.
    The configuration is the unit identifier without its network index (e.g., "frac_clg=0.3"). The last rows
    (configuration "all") are the totals per query type and of all the tasks. ``input_path`` is the folder of the
    references and tasks, ``output`` by default.
    """
    input_path = input_path or output
    references = _read_jsonl(input_path / "references.jsonl")
    tasks = _read_jsonl(input_path / "tasks.jsonl")
    if not len(references) or (references["method"] == "none").all():
        return pd.DataFrame()
    references = references.merge(
        tasks[["task_id", "query_type"]], on="task_id", how="left"
    )
    unit = references["task_id"].str.split("/").str[0]
    references["configuration"] = unit.str.replace(r"_\d+$", "", regex=True)
    message = references["message"].fillna("")
    references["low_ess"] = message.str.contains("ESS")
    references["not_converged"] = message.str.contains("R-hat")
    references["disagreement"] = message.str.contains("differ")
    probabilities = references.get("probabilities", pd.Series([{}] * len(references)))
    references["near_certain"] = references["ok"] & probabilities.map(
        lambda p: bool(p) and max(p.values()) > NEAR_CERTAIN_PROBABILITY
    )
    references["failed"] = ~references["ok"] & ~(
        references["low_ess"] | references["not_converged"] | references["disagreement"]
    )
    table = (
        references.groupby(["configuration", "query_type"])
        .agg(
            n_tasks=("ok", "size"),
            n_kept=("ok", "sum"),
            n_low_ess=("low_ess", "sum"),
            n_not_converged=("not_converged", "sum"),
            n_disagreement=("disagreement", "sum"),
            n_failed=("failed", "sum"),
            n_near_certain=("near_certain", "sum"),
        )
        .reset_index()
    )
    table["frac_discarded"] = 1.0 - table["n_kept"] / table["n_tasks"]
    counts = [c for c in table if c.startswith("n_")]
    totals = table.groupby("query_type", as_index=False)[counts].sum()
    if len(totals) > 1:
        overall = {"query_type": "all", **totals[counts].sum().to_dict()}
        totals = pd.concat([totals, pd.DataFrame([overall])], ignore_index=True)
    else:
        totals["query_type"] = "all"
    totals["configuration"] = "all"
    totals["frac_discarded"] = 1.0 - totals["n_kept"] / totals["n_tasks"]
    table = pd.concat([table, totals], ignore_index=True)
    save_table(
        table,
        output / "tables" / f"{prefix}_reference_check",
        caption="Tasks discarded because their reference failed the checks: low effective sample size of the LW reference, "
        "non-converged Gibbs chains, disagreement between both estimates, or a numerical failure.",
    )
    return table


def analyze_e1(results: pd.DataFrame, output: Path) -> None:
    """E1: errors per check and the convergence slope of log RMSE versus log N (close to -1/2 for consistent estimators)"""
    summary = task_summary(results, ["check"])
    table = (
        summary.groupby(["check", "query_type", "method", "n_samples"])[["rmse", "w1"]]
        .median()
        .reset_index()
    )
    save_table(
        table,
        output / "tables" / "E1_errors",
        caption="Median RMSE and $W_1$ distance of the correctness checks.",
    )
    slopes = []
    for (check, query_type, method), group in summary.groupby(
        ["check", "query_type", "method"]
    ):
        task_slopes = []
        for _, task in group.groupby("task_id"):
            valid = task["rmse"] > EXACT_TOLERANCE
            if valid.sum() >= 2:
                task_slopes.append(
                    np.polyfit(
                        np.log(task.loc[valid, "n_samples"]),
                        np.log(task.loc[valid, "rmse"]),
                        1,
                    )[0]
                )
        exact = bool((group["rmse"] <= EXACT_TOLERANCE).all())
        slopes.append(
            {
                "check": check,
                "query_type": query_type,
                "method": method,
                "slope": float(np.median(task_slopes)) if task_slopes else np.nan,
                "exact": exact,
            }
        )
    save_table(
        pd.DataFrame(slopes),
        output / "tables" / "E1_convergence_slopes",
        caption="Median slope of $\\log$ RMSE versus $\\log N$; exact methods have zero error up to the precision of "
        "the reference.",
    )
    plot_error_curves(
        summary,
        "n_samples",
        output / "figures" / "E1_rmse_vs_n",
    )


# Order of the non-numeric levels of the regime factors
LEVEL_ORDER = {"S": 0, "both": 1, "R": 2}


def _sort_levels(table: pd.DataFrame) -> pd.DataFrame:
    """Sorts the rows by factor and by the numeric value of the level (or ``LEVEL_ORDER``), so the levels are plotted in
    their natural order (10, 20, 50, 100) instead of the string order (10, 100, 20, 50)
    """

    def _key(level) -> float:
        try:
            return float(level)
        except (TypeError, ValueError):
            return float(LEVEL_ORDER.get(str(level), len(LEVEL_ORDER)))

    table = table.copy()
    table["_level_key"] = table["level"].map(_key)
    table = table.sort_values(["factor", "_level_key"], kind="stable").drop(
        columns="_level_key"
    )
    return table.reset_index(drop=True)


def analyze_e3(results: pd.DataFrame, output: Path) -> None:
    """E3: relative RMSE reduction of each pair at the largest common sample size and budget, and n_eff / N, versus every
    factor. The query types are analyzed separately: their gains are very different and the reference check discards
    different fractions of their tasks at each level, so pooled values would change with the mix of query types.
    """
    summary = task_summary(results, ["factor", "level"])
    # The "base" units are the base level of every factor that has one
    base = summary[summary["factor"] == "base"]
    summary = pd.concat(
        [summary[summary["factor"] != "base"]]
        + [
            base.assign(factor=factor, level=level)
            for factor, level in REGIME_BASE_LEVELS.items()
        ],
        ignore_index=True,
    )
    summary["level"] = summary["level"].astype(str)
    rows = []
    for (factor, level, query_type), group in summary.groupby(
        ["factor", "level", "query_type"]
    ):
        for baseline, proposed in PAIRS:
            wide = group.pivot_table(
                index=["task_id", "n_samples"], columns="method", values="rmse"
            ).reset_index()
            if baseline not in wide or proposed not in wide:
                continue
            n_max = wide.dropna(subset=[baseline, proposed])["n_samples"].max()
            # One value per network: the tasks of a network are correlated
            at_n = unit_medians(
                wide[wide["n_samples"] == n_max], [baseline, proposed], ["n_samples"]
            )
            budgets = rmse_at_budgets(group, (baseline, proposed))
            last = (
                unit_medians(
                    budgets[budgets["budget_index"] == budgets["budget_index"].max()],
                    [baseline, proposed],
                    ["budget_index"],
                )
                if len(budgets)
                else budgets
            )
            row = {
                "factor": factor,
                "level": level,
                "query_type": query_type,
                "pair": f"{proposed} vs {baseline}",
                "n_tasks": group["task_id"].nunique(),
                "n_samples": n_max,
                **{
                    f"equal_N_{k}": v
                    for k, v in paired_comparison(
                        at_n[baseline], at_n[proposed]
                    ).items()
                },
            }
            if len(last):
                row.update(
                    {
                        f"equal_time_{k}": v
                        for k, v in paired_comparison(
                            last[baseline], last[proposed]
                        ).items()
                    }
                )
            if baseline == "LW":
                neff = (
                    group[group["n_samples"] == n_max]
                    .groupby("method")["n_eff"]
                    .median()
                )
                row["neff_frac_LW"] = neff.get("LW", np.nan) / n_max
                row["neff_frac_RBLW"] = neff.get("RBLW", np.nan) / n_max
            rows.append(row)
    table = pd.DataFrame(rows)
    if not len(table):
        return
    # The Holm correction is applied over the levels of each factor, query type and pair (one family per research question)
    for column in ["equal_N_p_value", "equal_time_p_value"]:
        if column in table:
            table[column.replace("p_value", "p_holm")] = table.groupby(
                ["factor", "query_type", "pair"]
            )[column].transform(lambda p: holm_correction(p.to_numpy()))
    save_table(
        table,
        output / "tables" / "E3_regimes",
        caption="Relative RMSE reduction per regime factor.",
    )

    plot_regimes(_sort_levels(table), output / "figures" / "E3_regimes")


def _level_labels(factor: str, levels: pd.Series) -> list[str]:
    """Tick labels of the levels of a factor: the number of configurations 4^m of m discrete parents of R, the set of the
    evidence location, and the level itself otherwise."""
    if factor == "n_discrete_parents_R":
        return [str(4 ** int(float(level))) for level in levels]
    if factor == "location":
        labels = {"S": r"$\mathbf{S}$", "R": r"$\mathbf{R}$"}
        return [labels.get(str(level), str(level)) for level in levels]
    if factor == "rarity":
        # Powers of ten are short enough for the narrow panels,
        return [
            "0.5" if float(level) == 0.5 else f"$10^{{{np.log10(float(level)):.0f}}}$"
            for level in levels
        ]
    return [f"{float(level):g}" for level in levels]


def plot_regimes(table: pd.DataFrame, path: Path) -> None:
    """Relative RMSE reduction of each pair (one row per query type) and n_eff / M of LW and RBLW (last row) versus the
    levels of each factor.

    The reductions are those at equal time (largest common budget, with the bootstrap CI). The reductions at an equal
    number of samples are only in the table, since they overlap with the former. A level without a common budget has no
    point, except those of ``EQUAL_SAMPLES_LEVELS``, which show the reduction at the largest common number of samples with
    a hollow marker that is not joined to the rest. The number of tasks kept by the reference check is written at the
    bottom of each level. The figure is drawn at the text width of the paper, so its font sizes are the printed ones.

    Args:
        table: Rows of ``E3_regimes`` sorted by factor and level (``_sort_levels``).
        path: Path of the figure, without suffix.
    """
    factors = list(dict.fromkeys(table["factor"]))
    query_types = sorted(table["query_type"].unique())
    n_rows = len(query_types) + 1
    fig, axes = _paper_subplots(
        n_rows,
        len(factors),
        height=0.6 + 1.3 * n_rows,
        sharex="col",
        sharey="row",
    )
    for column, factor in enumerate(factors):
        by_factor = table[table["factor"] == factor]
        levels = list(dict.fromkeys(by_factor["level"]))
        if factor == "rarity":
            # From the base (q_tail = 0.5) to the rarest evidence,
            levels = levels[::-1]
        positions = {level: i for i, level in enumerate(levels)}
        for row, query_type in enumerate(query_types):
            _plot_regime_reductions(
                axes[row][column],
                by_factor[by_factor["query_type"] == query_type],
                factor,
                positions,
            )
        ax = axes[-1][column]
        group = by_factor[by_factor["pair"] == "RBLW vs LW"]
        group = group.assign(x=group["level"].map(positions)).sort_values("x")
        for method in ["LW", "RBLW"]:
            for query_type, linestyle in zip(query_types, ["-", "--", ":"]):
                by_type = group[group["query_type"] == query_type]
                ax.plot(
                    by_type["x"],
                    by_type[f"neff_frac_{method}"],
                    marker=METHOD_MARKERS[method],
                    linestyle=linestyle,
                    label=f"{METHOD_NAMES[method]}, {SHORT_QUERY_TYPE_NAMES.get(query_type, query_type)}",
                    color=METHOD_COLORS[method],
                )
        ax.set_yscale("log")
        ax.grid(False, axis="x")
        ax.set_xlim(-0.45, len(levels) - 0.55)
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels(_level_labels(factor, pd.Series(levels)))
        ax.set_xlabel(REGIME_AXIS_NAMES.get(factor, factor))
    for row, query_type in enumerate(query_types):
        name = SHORT_QUERY_TYPE_NAMES.get(query_type, query_type)
        axes[row][0].set_ylabel(f"RMSE reduction (%)\n{name}")
        # Room for the number of tasks below the CIs,
        low, high = axes[row][0].get_ylim()
        axes[row][0].set_ylim(low - 0.14 * (high - low), high)
    axes[-1][0].set_ylabel(r"$n_{\mathrm{eff}} / M$")
    fig.align_ylabels(axes[:, 0])
    # With three columns, the first one has the reductions and the other two the ESS of each method,
    _shared_legend(fig, axes[[0, -1], 0], n_columns=3)
    save_figure(fig, path)


def _plot_regime_reductions(
    ax: matplotlib.axes.Axes,
    table: pd.DataFrame,
    factor: str,
    positions: dict[str, int],
) -> None:
    """Draws the panel of one factor and query type of ``plot_regimes``.

    Args:
        ax: Axes of the panel.
        table: Rows of ``E3_regimes`` of the factor and query type.
        factor: Name of the factor.
        positions: Horizontal position of each level.
    """
    ax.axhline(0, color="gray", lw=0.8)
    # The pairs are shifted horizontally so that their CIs do not overlap,
    for (baseline, proposed), shift in zip(PAIRS, (-0.13, 0.13)):
        group = table[table["pair"] == f"{proposed} vs {baseline}"]
        if "equal_time_median_reduction" not in group:
            continue
        group = group.assign(x=group["level"].map(positions)).sort_values("x")
        at_equal_samples = group["level"].map(
            lambda level: (factor, str(level)) in EQUAL_SAMPLES_LEVELS
        )
        label = f"{METHOD_NAMES[proposed]} vs {METHOD_NAMES[baseline]}"
        for rows, metric, style in [
            (
                group[~at_equal_samples],
                "equal_time",
                {"label": label},
            ),
            (
                group[at_equal_samples],
                "equal_N",
                {"linestyle": "none", "elinewidth": 1.2, "markerfacecolor": "white"},
            ),
        ]:
            median = 100 * rows[f"{metric}_median_reduction"]
            ax.errorbar(
                rows["x"] + shift,
                median,
                yerr=[
                    median - 100 * rows[f"{metric}_ci_low"],
                    100 * rows[f"{metric}_ci_high"] - median,
                ],
                marker=METHOD_MARKERS[proposed],
                capsize=2,
                color=METHOD_COLORS[proposed],
                **style,
            )
    n_tasks = table.groupby("level")["n_tasks"].max()
    for level, position in positions.items():
        ax.text(
            position,
            0.02,
            str(n_tasks.get(level, 0)),
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=6,
            color="dimgray",
        )
    ax.grid(False, axis="x")


def analyze_e4(results: pd.DataFrame, output: Path) -> None:
    """E4: decomposition of the RBLW gain, block moves and rejection rounds"""
    summary = task_summary(results, ["ablation"])
    summary["ess_per_second"] = summary.get("n_eff", np.nan) / summary["runtime"]
    for ablation, group in summary.groupby("ablation"):
        columns = [
            "rmse",
            "w1",
            "runtime",
            "ess_per_second",
            "max_rhat",
            "mean_exact_rate",
            "mean_acceptance_rate",
            "mean_block_acceptance_rate",
        ]
        columns = [c for c in columns if c in group and group[c].notna().any()]
        table = group.groupby(["method", "n_samples"])[columns].median().reset_index()
        # NOTE: The median hides the tasks where a sampler fails (e.g., Gibbs chains stuck in the wrong class without
        # block moves), so the mean RMSE and the number of tasks with a large RMSE are reported too,
        by_task = group.groupby(["method", "n_samples"])["rmse"]
        table["rmse_mean"] = by_task.mean().to_numpy()
        table["n_tasks_large_rmse"] = by_task.apply(
            lambda rmse: int((rmse > LARGE_RMSE).sum())
        ).to_numpy()
        table["n_tasks"] = by_task.size().to_numpy()
        # Fraction of the Gibbs runs whose chains did not converge on the query (R-hat >= 1.01 or infinite, e.g., chains
        # stuck in different modes); the medians above ignore infinite R-hats,
        runs = results[(results["ablation"] == ablation) & results["rhat"].notna()]
        if len(runs):
            unconverged = (
                runs.assign(unconverged=~(runs["rhat"] < MAX_RHAT))
                .groupby(["method", "n_samples"])["unconverged"]
                .mean()
            )
            table["frac_unconverged"] = pd.MultiIndex.from_frame(
                table[["method", "n_samples"]]
            ).map(unconverged.to_dict().get)
        if ablation == "decomposition":
            reference = table[table["method"] == "LW"].set_index("n_samples")["rmse"]
            table["rmse_relative_to_LW"] = table["rmse"] / table["n_samples"].map(
                reference
            )
        save_table(
            table,
            output / "tables" / f"E4_{ablation}",
            caption=f"Ablation: {ablation} (medians over tasks).",
        )
        plot_error_curves(
            group,
            "n_samples",
            output / "figures" / f"E4_{ablation}_rmse_vs_n",
        )


def analyze_e5(results: pd.DataFrame, output: Path) -> None:
    """E5: setup time a and time per sample b of runtime(N) = a + b N per method and factor level, kernel evaluations per
    sample, and the log-log slope of b versus every numeric factor"""
    rows = []
    for (factor, level, unit_id, method), group in results.groupby(
        ["factor", "level", "unit_id", "method"]
    ):
        means = (
            group.groupby("n_samples")[["runtime", "kernel_evaluations"]]
            .mean()
            .reset_index()
        )
        if len(means) < 2:
            continue
        per_sample, setup = np.polyfit(means["n_samples"], means["runtime"], 1)
        rows.append(
            {
                "factor": factor,
                "level": level,
                "unit_id": unit_id,
                "method": method,
                "setup_time": setup,
                "time_per_sample": per_sample,
                "kernel_evaluations_per_sample": float(
                    (means["kernel_evaluations"] / means["n_samples"]).median()
                ),
            }
        )
    fits = pd.DataFrame(rows)
    if not len(fits):
        return
    table = (
        fits.groupby(["factor", "level", "method"])[
            ["setup_time", "time_per_sample", "kernel_evaluations_per_sample"]
        ]
        .median()
        .reset_index()
    )
    save_table(
        table,
        output / "tables" / "E5_costs",
        caption="Setup time and time per sample (median over networks).",
        float_format="%.3g",
    )
    slopes = []
    for (factor, method), group in table.groupby(["factor", "method"]):
        levels = pd.to_numeric(group["level"], errors="coerce")
        valid = (levels > 0) & (group["time_per_sample"] > 0)
        if valid.sum() >= 2:
            slopes.append(
                {
                    "factor": factor,
                    "method": method,
                    "loglog_slope": np.polyfit(
                        np.log(levels[valid]),
                        np.log(group.loc[valid, "time_per_sample"]),
                        1,
                    )[0],
                }
            )
    if slopes:
        save_table(
            pd.DataFrame(slopes),
            output / "tables" / "E5_slopes",
            caption="Log-log slope of the time per sample versus each factor.",
        )
    factors = [f for f in FACTOR_NAMES if f in set(table["factor"])]
    fig, axes = _paper_subplots(1, len(factors), sharey=True)
    for ax, factor in zip(axes[0], factors):
        by_factor = table[table["factor"] == factor]
        # The ticks are the levels of the factor over all the methods.
        ticks = np.unique(pd.to_numeric(by_factor["level"], errors="coerce").to_numpy())
        if factor == "n_discrete_parents_R":
            ticks = 4.0**ticks
        for method in sorted(by_factor["method"].unique(), key=_method_sort_key):
            group = by_factor[by_factor["method"] == method]
            levels = pd.to_numeric(group["level"], errors="coerce").to_numpy()
            if factor == "n_discrete_parents_R":
                levels = 4.0**levels
            order = np.argsort(levels)
            ax.plot(
                levels[order],
                group["time_per_sample"].to_numpy()[order],
                marker=METHOD_MARKERS.get(method, "o"),
                label=METHOD_NAMES.get(method, method),
                color=METHOD_COLORS.get(method),
            )
        ax.set_yscale("log")
        if factor != "frac_clg":
            ax.set_xscale("log")
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{tick:g}" for tick in ticks])
        ax.minorticks_off()
        ax.set_yscale("log")
        ax.set_xlabel(FACTOR_NAMES.get(factor, factor))
    axes[0][0].set_ylabel("Time per sample (s)")
    _shared_legend(fig, axes)
    save_figure(fig, output / "figures" / "E5_time_per_sample")


def _friedman_and_cd(
    matrix: pd.DataFrame, output: Path, name: str, lower_better: bool
) -> None:
    """Friedman test and critical difference diagram of a (blocks x methods) metric matrix"""
    matrix = matrix.dropna()
    if matrix.shape[0] < 3 or matrix.shape[1] < 2:
        print(
            f"{name}: not enough complete blocks ({matrix.shape[0]}) for the Friedman test."
        )
        return
    matrix = matrix.rename(columns=lambda m: METHOD_NAMES.get(m, m))
    labels = {m: m for m in matrix.columns}
    ranking = get_ranking_matrix(
        matrix,
        labels,
        output / "tables" / f"{name}_ranking.csv",
        lower_better=lower_better,
    )
    statistic, p_value = compute_friedman_test(ranking)
    pd.DataFrame(
        [{"statistic": statistic, "p_value": p_value, "n_blocks": matrix.shape[0]}]
    ).to_csv(output / "tables" / f"{name}_friedman.csv", index=False)
    (output / "figures").mkdir(parents=True, exist_ok=True)
    plot_critical_difference_diagram(
        matrix,
        labels,
        output / "figures" / f"{name}_cd_diagram.png",
        lower_better=lower_better,
        # The Friedman test is reported in the table and in the caption of the paper, not in the diagram,
        label_colors={METHOD_NAMES[m]: color for m, color in METHOD_COLORS.items()},
        large_ranks=True,
    )
    # The diagram is saved again, as PNG and PDF, at the size and with the style of the figures of the paper,
    fig = plt.gcf()
    _resize_cd_diagram(fig)
    save_figure(fig, output / "figures" / f"{name}_cd_diagram", tight=True)
    plt.close("all")


def _resize_cd_diagram(fig: matplotlib.figure.Figure) -> None:
    """Shrinks a critical difference diagram to its printed size, with the font sizes and line widths of the other figures.

    Args:
        fig: Figure drawn by ``plot_critical_difference_diagram``.
    """
    ax = fig.axes[0]
    for text in ax.texts:
        # The ticks of the scale and the average ranks are numbers, and the rest are the names of the methods,
        is_number = text.get_text().replace(".", "").isdigit()
        text.set_fontsize(PAPER_STYLE["xtick.labelsize" if is_number else "font.size"])
    for line in ax.lines:
        # Only the lines of the methods have 3 points, and the widest of the rest join the methods that do not differ,
        if len(line.get_xdata()) == 3:
            line.set_linewidth(PAPER_STYLE["lines.linewidth"])
        elif line.get_linewidth() > 2:
            line.set_linewidth(2)
        else:
            line.set_linewidth(PAPER_STYLE["axes.linewidth"])
    # The rows of the methods need more height than in the original diagram, whose fonts are smaller relative to its size,
    width, height = fig.get_size_inches()
    fig.set_size_inches(width, CD_DIAGRAM_STRETCH * height)
    # The positions are relative to the axes but the fonts are not, so the size is adjusted in a few steps,
    for _ in range(5):
        fig.canvas.draw()
        width = fig.get_tightbbox().width
        fig.set_size_inches(fig.get_size_inches() * CD_DIAGRAM_WIDTH / width)


def block_moves_table(results: pd.DataFrame, output: Path) -> None:
    """Ablation of the block moves in E6: paired tests of GS vs RBGS without block moves (the effect of
    Rao-Blackwellization alone) and of RBGS without vs with block moves (the effect of the block moves), at equal N and
    equal time, plus the median and mean RMSE, the tasks with an RMSE above ``LARGE_RMSE`` and the runtime per method
    at the largest common budget of GS and RBGS-noblock (the median hides the tasks where the chains get stuck).
    """
    gibbs = results[results["method"].isin(["GS", "RBGS", "RBGS-noblock"])]
    tasks = set(gibbs.loc[gibbs["method"] == "RBGS-noblock", "task_id"])
    summary = task_summary(gibbs[gibbs["task_id"].isin(tasks)])
    budgets = {pair: rmse_at_budgets(summary, pair) for pair in BLOCK_PAIRS}
    tests = pair_tests(summary, budgets, BLOCK_PAIRS)
    if len(tests):
        save_table(
            tests,
            output / "tables" / "E6_block_moves_tests",
            caption="Ablation of the block moves: RBGS without block moves versus GS (Rao--Blackwellization alone), "
            "and RBGS versus RBGS without block moves (block moves).",
        )
    largest = summary["n_samples"].max()
    at_n = summary[summary["n_samples"] == largest]
    table = (
        at_n.groupby(["method", "query_type"])
        .agg(
            n_tasks=("rmse", "size"),
            median_rmse=("rmse", "median"),
            mean_rmse=("rmse", "mean"),
            n_tasks_large_rmse=("rmse", lambda r: int((r > LARGE_RMSE).sum())),
            median_runtime=("runtime", "median"),
        )
        .reset_index()
    )
    table.insert(2, "n_samples", largest)
    save_table(
        table,
        output / "tables" / "E6_block_moves",
        caption=f"Gibbs samplers with $M = {largest}$ on the tasks of the block-move ablation: median and mean RMSE, "
        f"tasks with an RMSE above {LARGE_RMSE}, and median runtime.",
    )


def analyze_e6(results: pd.DataFrame, output: Path, epsilon: float) -> None:
    """E6: the comparison of E2 on the continuous queries of real-data classifiers, and the CRPS with respect to the true
    values. The CRPS is in the units of each feature, so it is reported as its ratio to the CRPS of the reference
    posterior, which is 1 for an exact estimate."""
    main = results[results["method"].isin(["LW", "RBLW", "GS", "RBGS"])]
    analyze_comparison(main, output, epsilon, "E6")
    if (results["method"] == "RBGS-noblock").any():
        block_moves_table(results, output)
    if "crps" not in results:
        return
    per_task = (
        results.groupby(["task_id", "query_type", "method", "n_samples"])[
            ["crps", "reference_crps"]
        ]
        .mean()
        .reset_index()
    )
    per_task["crps_ratio"] = per_task["crps"] / per_task["reference_crps"].replace(
        0, np.nan
    )
    table = (
        per_task.groupby(["method", "query_type", "n_samples"])
        .agg(
            n_tasks=("task_id", "size"),
            median_crps_ratio=("crps_ratio", "median"),
            mean_crps_ratio=("crps_ratio", "mean"),
        )
        .reset_index()
    )
    save_table(
        table,
        output / "tables" / "E6_crps",
        caption="CRPS of the estimates with respect to the true values, relative to the CRPS of the reference posterior "
        "(medians over the tasks; 1 is the CRPS of the reference).",
    )


def analyze_e7(results: pd.DataFrame, output: Path) -> None:
    """E7: classification with missing features per dataset, model and missing rate, and Friedman tests on the log-loss,
    the clipped log-loss (``LOG_LOSS_FLOOR``) and the class posterior error"""
    results = results.copy()
    if "log_loss" in results:
        results["log_loss_clipped"] = np.minimum(
            results["log_loss"], -np.log(LOG_LOSS_FLOOR)
        )
        results["zero_probability"] = (
            results["log_loss"] >= ZERO_PROBABILITY_LOSS - 1e-9
        ).astype(float)
    columns = [
        c
        for c in [
            "log_loss",
            "log_loss_clipped",
            "zero_probability",
            "brier",
            "correct",
            "prob_error",
            "runtime",
        ]
        if c in results
    ]
    per_dataset = (
        results.groupby(["dataset", "method"])[
            [c for c in ["prob_error", "log_loss_clipped"] if c in results]
        ]
        .mean()
        .reset_index()
    )
    save_table(
        per_dataset,
        output / "tables" / "E7_per_dataset",
        caption="Class posterior error and clipped log-loss per dataset (means over classifiers, missing rates, test "
        "instances and repetitions).",
    )
    if "zero_probability" in results:
        save_table(
            results.groupby("method")[
                ["zero_probability", "log_loss", "log_loss_clipped"]
            ]
            .agg(["mean", "median"])
            .pipe(lambda t: t.set_axis(["_".join(c) for c in t.columns], axis=1))
            .reset_index(),
            output / "tables" / "E7_log_loss_summary",
            caption="Fraction of runs whose true class gets probability zero, and mean and median log-loss with the "
            "1e-12 and the clipped floors.",
        )
    table = (
        results.groupby(["dataset", "model", "missing_rate", "method"])[columns]
        .mean()
        .reset_index()
    )
    table = table.rename(columns={"correct": "accuracy"})
    save_table(
        table,
        output / "tables" / "E7_classification",
        caption="Classification with missing features (means over test instances and repetitions).",
    )
    overall = (
        results.groupby(["missing_rate", "method"])[columns]
        .mean()
        .reset_index()
        .rename(columns={"correct": "accuracy"})
    )
    save_table(
        overall,
        output / "tables" / "E7_overall",
        caption="Classification with missing features, all datasets.",
    )
    # The blocks of the Friedman tests are the datasets: the classifiers and missing rates of a dataset share its data, so
    # they are averaged within the dataset instead of being counted as independent blocks
    for metric, lower_better in [
        ("log_loss", True),
        ("log_loss_clipped", True),
        ("prob_error", True),
    ]:
        if metric not in results:
            continue
        matrix = results.pivot_table(
            index="dataset", columns="method", values=metric, aggfunc="mean"
        )
        _friedman_and_cd(matrix, output, f"E7_{metric}", lower_better=lower_better)
        for missing_rate, by_rate in results.groupby("missing_rate"):
            matrix = by_rate.pivot_table(
                index="dataset", columns="method", values=metric, aggfunc="mean"
            )
            _friedman_and_cd(
                matrix,
                output,
                f"E7_{metric}_rate{missing_rate}",
                lower_better=lower_better,
            )

    # The mean log-loss is dominated by the instances with p(true class) = 0 (clipped at 1e-12), so the figure shows the
    # clipped log-loss instead. The Brier score is only in the tables,
    metrics = {
        "prob_error": "Class posterior error",
        "log_loss_clipped": "Clipped log-loss",
        "accuracy": "Accuracy",
    }
    metrics = {m: label for m, label in metrics.items() if m in overall}
    fig, axes = _paper_subplots(1, len(metrics))
    for ax, (metric, label) in zip(axes[0], metrics.items()):
        for method in sorted(overall["method"].unique(), key=_method_sort_key):
            group = overall[overall["method"] == method]
            ax.plot(
                group["missing_rate"],
                group[metric],
                marker=METHOD_MARKERS.get(method, "o"),
                label=METHOD_NAMES.get(method, method),
                color=METHOD_COLORS.get(method),
            )
        ax.set_xlabel("Missing rate")
        ax.set_title(label)
        ax.set_xticks(sorted(overall["missing_rate"].unique()))
    axes[0][0].set_yscale("log")
    _shared_legend(fig, axes)
    save_figure(fig, output / "figures" / "E7_missing_rate")


# endregion Experiment analyses


# region Main
def analyze(
    experiment: str, input_dir: Path, epsilon: float, output_dir: Path | None = None
) -> Path:
    """Runs the analysis of an experiment.

    Args:
        experiment: Name of the experiment, e.g., "E2".
        input_dir: Folder with the results of the experiments.
        epsilon: Target RMSE of the time-to-epsilon comparison.
        output_dir: Folder where the tables and figures are written, ``input_dir`` by default.

    Returns:
        Folder of the experiment that contains the tables and figures.
    """
    input_path = input_dir / experiment
    output = (output_dir or input_dir) / experiment
    results = load_results(input_path)
    reference_check_table(output, experiment, input_path)
    with plt.rc_context(PAPER_STYLE):
        match experiment:
            case "E1":
                analyze_e1(results, output)
            case "E2":
                analyze_comparison(results, output, epsilon, "E2")
            case "E3":
                analyze_e3(results, output)
            case "E4":
                analyze_e4(results, output)
            case "E5":
                analyze_e5(results, output)
            case "E6":
                analyze_e6(results, output, epsilon)
            case "E7":
                analyze_e7(results, output)
            case _:
                raise ValueError(f"Unknown experiment {experiment!r}.")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "experiment", choices=["E1", "E2", "E3", "E4", "E5", "E6", "E7"]
    )
    parser.add_argument(
        "--quick", action="store_true", help="Analyze the results of a --quick run."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        help="Folder of the experiment results (default data/results/inference).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        help="Folder where the tables and figures are written, to keep those of --input_dir (default, the same folder).",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.02,
        help="Target RMSE of the time-to-epsilon comparison.",
    )
    args = parser.parse_args()
    input_dir = (
        Path(args.input_dir)
        if args.input_dir
        else (RESULT_PATH / "quick" if args.quick else RESULT_PATH)
    )
    path = analyze(
        args.experiment,
        input_dir,
        args.epsilon,
        Path(args.output_dir) if args.output_dir else None,
    )
    print(f"Figures and tables in {path / 'figures'} and {path / 'tables'}")

# endregion Main
