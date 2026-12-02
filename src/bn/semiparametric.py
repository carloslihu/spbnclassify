import json
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pybnesian as pbn
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.special import logsumexp
from scipy.stats import norm, rankdata

from ..utils.constants import TRUE_ANOMALY_LABEL
from .base import BayesianNetwork

# Thresholds of the inference diagnostics below which a RuntimeWarning is emitted
MIN_EFFECTIVE_SAMPLE_SIZE = 100
MAX_RHAT = 1.05


class SemiParametricBayesianNetwork(
    BayesianNetwork, pbn.SemiparametricBN
):  # Method Resolution Order important (save/load)
    """SemiParametric Bayesian Network class"""

    bn_type = pbn.SemiparametricBNType()
    search_operators = ["arcs", "node_type"]

    def __init__(
        self,
        search_score: str = "validated-lik",
        arc_blacklist: list[tuple[str, str]] = [],
        arc_whitelist: list[tuple[str, str]] = [],
        type_blacklist: list[tuple[str, pbn.FactorType]] = [],
        type_whitelist: list[tuple[str, pbn.FactorType]] = [],
        callback: pbn.Callback = None,
        max_indegree: int = 0,
        max_iters: int = 2147483647,
        epsilon: int = 0,
        patience: int = 0,
        seed: int | None = None,
        num_folds: int = 5,
        test_holdout_ratio: float = 0.2,
        max_train_data_size: int = 0,
        verbose: bool = False,
        feature_names_in_: list[str] = [],
        n_features_in_: int = 0,
        true_label: str = TRUE_ANOMALY_LABEL,
        prediction_label: str = "binary_predicted_label",
    ) -> None:
        """Initializes the SemiParametric Bayesian Network with the nodes, arcs, node_types and the structure learning parameters

        Args:
            nodes (list[str], optional): list of nodes. Defaults to [].
            arcs (list[tuple[str, str]], optional): list of arcs. Defaults to [].
            node_types (list[tuple[str, pbn.FactorType]], optional): list of node types. Defaults to [].
            search_score (str): Search score to be used for the structure learning. The possible scores ((validate_options.cpp)) are:
                - "cv-lik" (Cross-Validated likelihood)
                - "holdout-lik" (Hold-out likelihood)
                - "validated-lik" (Validated likelihood with cross-validation). Defaults to "validated-lik".
            arc_blacklist (list[tuple[str, str]], optional): Arc blacklist (forbidden arcs). Defaults to [].
            arc_whitelist (list[tuple[str, str]], optional): Arc whitelist (forced arcs). Defaults to [].
            type_blacklist (list[tuple[str, pbn.FactorType]], optional): Node type blacklist (forbidden node types). Defaults to [].
            type_whitelist (list[tuple[str, pbn.FactorType]], optional): Node type whitelist (forced node types). Defaults to [].
            max_indegree (int, optional): Maximum indegree allowed in the graph. Defaults to 0.
            max_iters (int, optional): Maximum number of search iterations. Defaults to 2147483647.
            epsilon (int, optional): Minimum delta score allowed for each operator. If the new operator is less than epsilon, the search process is stopped. Defaults to 0.
            patience (int, optional): The patience parameter (only used with pbn.ValidatedScore). Defaults to 0.
            seed (int | None, optional): Seed parameter of the score (if needed). Defaults to None.
            num_folds (int, optional): Number of folds for the CVLikelihood and ValidatedLikelihood scores. Defaults to 5.
            test_holdout_ratio (float, optional): Parameter for the HoldoutLikelihood and ValidatedLikelihood scores. Defaults to 0.2.
            max_train_data_size (int, optional): Maximum sample size to be used for the structure learning. Defaults to 0.
            verbose (bool, optional): If True the progress will be displayed, otherwise nothing will be displayed. Defaults to False.
            true_label (str, optional): The true label column name. Defaults to TRUE_ANOMALY_LABEL.
            prediction_label (str, optional): The predicted label column name. Defaults to "binary_predicted_label".
        """
        pbn.SemiparametricBN.__init__(self, nodes=[])
        BayesianNetwork.__init__(
            self,
            search_score=search_score,
            arc_blacklist=arc_blacklist,
            arc_whitelist=arc_whitelist,
            type_blacklist=type_blacklist,
            type_whitelist=type_whitelist,
            callback=callback,
            max_indegree=max_indegree,
            max_iters=max_iters,
            epsilon=epsilon,
            patience=patience,
            seed=seed,
            num_folds=num_folds,
            test_holdout_ratio=test_holdout_ratio,
            max_train_data_size=max_train_data_size,
            verbose=verbose,
            feature_names_in_=feature_names_in_,
            n_features_in_=n_features_in_,
            true_label=true_label,
            prediction_label=prediction_label,
        )

    def __str__(self) -> str:
        """Returns the string representation of the SemiParametric Bayesian Network

        Returns:
            str: The string representation
        """
        return "SemiParametric " + BayesianNetwork.__str__(self)

    def _fit_parameters(
        self, X: pd.DataFrame, y: pd.Series | None = None
    ) -> pbn.BayesianNetwork:
        data = pd.concat([X, y], axis=1)
        pbn.SemiparametricBN.fit(self, data)
        return self

    def _parent_values(self, node: str, assignments: pd.DataFrame) -> pd.DataFrame:
        """Returns the parent columns of ``node`` (an empty frame with the same index for root nodes)"""
        parents = self.cpd(node).evidence()
        return (
            assignments[parents]
            if len(parents) > 0
            else pd.DataFrame(index=assignments.index)
        )

    def _node_logl(self, node: str, assignments: pd.DataFrame) -> np.ndarray:
        """Row-wise log-likelihood of ``node`` given its parents under its conditional distribution"""
        point_df = self._parent_values(node, assignments).copy()
        column = assignments[node]
        # Discrete columns stay categorical, as pybnesian requires
        if not isinstance(column.dtype, pd.CategoricalDtype):
            column = column.astype(float)
        point_df.insert(0, node, column)
        return np.asarray(self.cpd(node).logl(point_df), dtype=float)

    def _discrete_nodes(self) -> set[str]:
        """Returns the discrete nodes (e.g., the class label of a classifier)"""
        return {
            node
            for node in self.nodes()
            if self.cpd(node).type() == pbn.DiscreteFactorType()
        }

    def _categories(self) -> dict[str, list[str]]:
        """Returns the categories of every discrete node, in the order of its CPD. pybnesian requires all the categories
        of the variable (in this order), which are taken from a forward sample"""
        discrete_nodes = self._discrete_nodes()
        if len(discrete_nodes) == 0:
            return {}
        sample = BayesianNetwork.sample(self, 1, seed=0)
        return {node: sample[node].cat.categories.tolist() for node in discrete_nodes}

    def _evidence_column(self, node: str, value, n_rows: int):
        """Returns the evidence ``value`` of ``node`` to clamp a column of ``n_rows`` rows: a float, or a categorical with the categories of the discrete CPD"""
        if node not in self._discrete_nodes():
            return float(value)
        categories = self._categories()[node]
        if value not in categories:
            raise ValueError(
                f"Evidence {value!r} is not a category of {node}: {categories}."
            )
        return pd.Categorical([value] * n_rows, categories=categories)

    def _sampled_nodes(self, rao_blackwellize: bool = True) -> set[str]:
        """Returns the CKDE and discrete nodes and their ancestors, i.e. the ancestor-closed set that must be sampled
        to keep the topological order in likelihood weighting. The rest are LinearGaussian nodes, which are Rao-Blackwellized.
        With ``rao_blackwellize=False`` every node is sampled (S = X, R = ∅), i.e. plain likelihood weighting / Gibbs sampling.
        """
        if not rao_blackwellize:
            return set(self.nodes())
        sampled = {
            node
            for node in self.nodes()
            if self.cpd(node).type() in (pbn.CKDEType(), pbn.DiscreteFactorType())
        }
        for node in reversed(list(self.graph().topological_sort())):
            if node in sampled:
                sampled.update(self.parents(node))
        return sampled

    @staticmethod
    def _stream_seed(seed_sequence: np.random.SeedSequence) -> int:
        """Integer seed in [0, 2**31 - 1) for the pybnesian samplers drawn from an independent ``SeedSequence`` stream"""
        return int(np.random.default_rng(seed_sequence).integers(2**31 - 1))

    def _rb_nodes(self, sampled_nodes: set[str]) -> list[str]:
        """Returns the non-sampled LinearGaussian nodes R in topological order"""
        return [
            node
            for node in self.graph().topological_sort()
            if node not in sampled_nodes
            and self.cpd(node).type() == pbn.LinearGaussianCPDType()
        ]

    def _clg_conditional(
        self, sampled_nodes: set[str], discrete_values: dict[str, str] = {}
    ) -> dict:
        """Computes the Gaussian distribution of the non-sampled LinearGaussian nodes R given the sampled nodes S.
        Since S is ancestor-closed, R = c + B_S S + B_R R + eps with eps ~ N(0, diag(var)), so with A = (I - B_R)^-1
        R | S ~ N(A c + A B_S S, A diag(var) A^T): the mean is affine in S and the covariance does not depend on S.
        The CPDs of R conditioned on discrete parents (CLinearGaussianCPD) use the parameters of ``discrete_values``,
        so the discrete nodes of S are not part of the continuous conditioning nodes.

        Returns:
            dict: The R nodes, the continuous S nodes, the intercept A c, the coefficients A B_S and the covariance of R | S.
        """
        topo_order = list(self.graph().topological_sort())
        rb_nodes = self._rb_nodes(sampled_nodes)
        discrete_nodes = self._discrete_nodes()
        conditioning_nodes = [
            node
            for node in topo_order
            if node in sampled_nodes and node not in discrete_nodes
        ]
        rb_index = {node: i for i, node in enumerate(rb_nodes)}
        conditioning_index = {node: i for i, node in enumerate(conditioning_nodes)}

        intercept = np.zeros(len(rb_nodes))
        variance = np.zeros(len(rb_nodes))
        B_S = np.zeros((len(rb_nodes), len(conditioning_nodes)))
        B_R = np.zeros((len(rb_nodes), len(rb_nodes)))
        for i, node in enumerate(rb_nodes):
            cpd = self.cpd(node)
            if isinstance(cpd, pbn.CLinearGaussianCPD):
                cpd = cpd.conditional_factor(
                    pbn.Assignment(
                        {
                            parent: discrete_values[parent]
                            for parent in cpd.evidence()
                            if parent in discrete_nodes
                        }
                    )
                )
            beta = np.asarray(cpd.beta, dtype=float)
            intercept[i] = beta[0]
            variance[i] = cpd.variance
            for parent, coef in zip(cpd.evidence(), beta[1:]):
                if parent in rb_index:
                    B_R[i, rb_index[parent]] = coef
                else:
                    B_S[i, conditioning_index[parent]] = coef

        # B_R is strictly lower triangular in topological order, so I - B_R is invertible
        A = np.linalg.inv(np.eye(len(rb_nodes)) - B_R)
        return {
            "nodes": rb_nodes,
            "conditioning_nodes": conditioning_nodes,
            "intercept": A @ intercept,
            "coefficients": A @ B_S,
            "covariance": (A * variance) @ A.T,
        }

    def _rao_blackwellize_clg(
        self,
        assignments: pd.DataFrame,
        evidence: dict[str, float],
        sampled_nodes: set[str],
    ) -> tuple[np.ndarray, pd.DataFrame, dict[str, float | np.ndarray]]:
        """Rao-Blackwellizes the non-sampled LinearGaussian nodes R given the sampled values S of each row (see ``_clg_conditional``).
        With E the evidence nodes of R and Q the rest, the Gaussian conditioning gives in closed form:
            - log p(e_E | S), the evidence log-likelihood marginalizing Q.
            - Q | S, e_E ~ N(m_Q + K (e_E - m_E), Sigma_QQ - K Sigma_EQ) with K = Sigma_QE Sigma_EE^-1, whose covariance does not depend on the continuous values of S (only on the discrete parents of R).

        Args:
            assignments (pd.DataFrame): Sampled assignments (one row per sample).
            evidence (dict[str, float]): Observed variables.
            sampled_nodes (set[str]): Ancestor-closed set of nodes whose sampled values are conditioned on. It must contain all the CKDE nodes.

        With discrete parents of R (e.g., the class label of a classifier), the rows are grouped by their discrete values, each with its own CLG.

        Returns:
            tuple[np.ndarray, pd.DataFrame, dict[str, float | np.ndarray]]: The row-wise log p(e_E | S), the assignments with the posterior means
            in the Q columns (and the evidence in the E columns), and the posterior std of each Q node: a float if it is the same for all rows,
            or the per-row std if it depends on the discrete parents.
        """
        log_lik = np.zeros(len(assignments), dtype=float)
        rb_nodes = self._rb_nodes(sampled_nodes)
        if len(rb_nodes) == 0:
            return log_lik, assignments, {}

        discrete_nodes = self._discrete_nodes()
        discrete_parents = sorted(
            {
                parent
                for node in rb_nodes
                for parent in self.parents(node)
                if parent in discrete_nodes
            }
        )
        if len(discrete_parents) == 0:
            groups = {(): np.arange(len(assignments))}
        else:
            groups = assignments.groupby(
                discrete_parents, observed=True, sort=False
            ).indices

        query_nodes = [node for node in rb_nodes if node not in evidence]
        query_means = np.zeros((len(assignments), len(query_nodes)))
        query_std = np.zeros((len(assignments), len(query_nodes)))
        for key, rows in groups.items():
            key = key if isinstance(key, tuple) else (key,)
            clg = self._clg_conditional(sampled_nodes, dict(zip(discrete_parents, key)))
            conditioning_values = (
                assignments[clg["conditioning_nodes"]].iloc[rows].to_numpy(dtype=float)
            )
            log_lik[rows], query_means[rows], query_std[rows] = self._condition_clg(
                clg, conditioning_values, evidence
            )

        for node in rb_nodes:
            if node in evidence:
                assignments[node] = float(evidence[node])
        posterior_std = {}
        for k, node in enumerate(query_nodes):
            assignments[node] = query_means[:, k]
            std = query_std[:, k]
            posterior_std[node] = float(std[0]) if np.all(std == std[0]) else std
        return log_lik, assignments, posterior_std

    @staticmethod
    def _condition_clg(
        clg: dict, conditioning_values: np.ndarray, evidence: dict[str, float]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Conditions the CLG of ``_clg_conditional`` on the sampled values of each row and on the evidence of R (see ``_rao_blackwellize_clg``).

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: The row-wise log p(e_E | S), the posterior means of the Q nodes per row and their posterior std (broadcast to the rows).
        """
        rb_nodes = clg["nodes"]
        n_rows = len(conditioning_values)
        log_lik = np.zeros(n_rows, dtype=float)
        means = clg["intercept"][None, :] + conditioning_values @ clg["coefficients"].T
        covariance = clg["covariance"]
        evidence_index = [i for i, node in enumerate(rb_nodes) if node in evidence]
        query_index = [i for i, node in enumerate(rb_nodes) if node not in evidence]

        query_means = means[:, query_index]
        query_covariance = covariance[np.ix_(query_index, query_index)]
        if len(evidence_index) > 0:
            evidence_values = np.array(
                [float(evidence[rb_nodes[i]]) for i in evidence_index]
            )
            residuals = evidence_values[None, :] - means[:, evidence_index]
            chol = cholesky(
                covariance[np.ix_(evidence_index, evidence_index)], lower=True
            )
            whitened = solve_triangular(chol, residuals.T, lower=True)
            log_lik = (
                -0.5 * np.sum(whitened**2, axis=0)
                - np.sum(np.log(np.diag(chol)))
                - 0.5 * len(evidence_index) * np.log(2.0 * np.pi)
            )
            # gain = K^T = Sigma_EE^-1 Sigma_EQ
            cross_covariance = covariance[np.ix_(evidence_index, query_index)]
            gain = cho_solve((chol, True), cross_covariance)
            query_means = query_means + residuals @ gain
            query_covariance = query_covariance - cross_covariance.T @ gain

        query_std = np.broadcast_to(
            np.sqrt(np.diag(query_covariance)), (n_rows, len(query_index))
        )
        return log_lik, query_means, query_std

    def _export_inference(
        self,
        infer_dict: dict[str, dict],
        json_file_path: Path | None = None,
        pdf_file_path: Path | None = None,
    ) -> None:
        """Exports the inference results to JSON and/or the network graph to PDF"""
        if json_file_path:
            # Builds new dicts so the returned infer_dict is not modified
            export_dict = {
                **infer_dict,
                "parameters": {
                    **infer_dict["parameters"],
                    "weights": infer_dict["parameters"]["weights"].tolist(),
                    "assignments": infer_dict["parameters"]["assignments"].to_dict(
                        orient="list"
                    ),
                },
            }
            with open(json_file_path, "w") as f:
                json.dump(self._json_safe(export_dict), f, indent=4)
        if pdf_file_path:
            self.save(pdf_file_path)

    @classmethod
    def _json_safe(cls, value):
        """Recursively replaces the non-finite floats (e.g., NaN diagnostics) by None, which strict JSON parsers accept as null,
        and the arrays (e.g., the per-row posterior std) by lists"""
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, dict):
            return {key: cls._json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [cls._json_safe(item) for item in value]
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    @staticmethod
    def _warn_diagnostics(
        rhat: dict[str, float], effective_sample_size: dict[str, float]
    ) -> None:
        """Emits a RuntimeWarning for the nodes whose R-hat exceeds ``MAX_RHAT`` or whose effective sample size is below ``MIN_EFFECTIVE_SAMPLE_SIZE``"""
        high_rhat = {node: value for node, value in rhat.items() if value > MAX_RHAT}
        if high_rhat:
            warnings.warn(
                f"R-hat above {MAX_RHAT} for {high_rhat}: the chains have not converged or are too short for their "
                "autocorrelation, increase burn_in or the draws per chain (n_samples / n_chains).",
                RuntimeWarning,
                stacklevel=4,
            )
        low_ess = {
            node: value
            for node, value in effective_sample_size.items()
            if value < MIN_EFFECTIVE_SAMPLE_SIZE
        }
        if low_ess:
            warnings.warn(
                f"Effective sample size below {MIN_EFFECTIVE_SAMPLE_SIZE} for {low_ess}: the estimates are unreliable, "
                "increase n_samples.",
                RuntimeWarning,
                stacklevel=4,
            )

    @staticmethod
    def _kde_bandwidth(
        samples: np.ndarray,
        weights: np.ndarray,
        effective_sample_size: float | None = None,
    ) -> float:
        """Weighted Silverman's rule of thumb h = 1.06 * std_w * n_eff**(-1/5) of the posterior KDE, with the effective sample
        size n_eff = 1 / sum(w**2) unless a finite ``effective_sample_size`` is given (e.g., the MCMC ESS). If h is not finite
        or not positive (e.g., all the samples are equal), h = max(std_w, 1), or h = 1 if std_w is not finite.
        """
        weighted_mean = np.sum(weights * samples)
        weighted_std = np.sqrt(np.sum(weights * (samples - weighted_mean) ** 2))
        n_eff = (
            effective_sample_size
            if effective_sample_size is not None and np.isfinite(effective_sample_size)
            else 1.0 / np.sum(weights**2)
        )
        bandwidth = 1.06 * weighted_std * (n_eff ** (-1.0 / 5.0))
        if not np.isfinite(bandwidth) or bandwidth <= 0:
            # NOTE: max(inf, 1) is inf and max(nan, 1.0) is nan, so a non-finite std falls back to 1.
            bandwidth = max(weighted_std, 1.0) if np.isfinite(weighted_std) else 1.0
        return float(bandwidth)

    def _posterior_density(
        self,
        query_node: str,
        point: pd.Series,
        assignments: pd.DataFrame,
        weights: np.ndarray,
        posterior_std: dict[str, float | np.ndarray],
        effective_sample_size: float | None = None,
    ) -> float:
        """Estimates the posterior density of ``query_node`` at ``point`` from weighted samples (the posterior probability of the category ``point[query_node]`` for discrete nodes).
        Sampled columns use a weighted Gaussian KDE, Rao-Blackwellized CLG columns (the keys of ``posterior_std``)
        a weighted mixture of their CLG posteriors N(posterior mean of the row, posterior std of the row).
        ``effective_sample_size`` overrides the importance-sampling n_eff = 1 / sum(w**2) of the bandwidth (e.g., the autocorrelation-aware ESS of MCMC samples).
        """

        def _kernel_values(samples: np.ndarray) -> np.ndarray:
            bandwidth = self._kde_bandwidth(samples, weights, effective_sample_size)

            # Computes Gaussian kernel values at the target point[query_node]
            normalized_deltas = (float(point[query_node]) - samples) / bandwidth
            kernel_values = np.exp(-0.5 * normalized_deltas**2) / (
                np.sqrt(2.0 * np.pi) * bandwidth
            )

            return kernel_values

        if isinstance(assignments[query_node].dtype, pd.CategoricalDtype):
            # Discrete nodes: the weighted frequency of the category, i.e. the posterior probability mass
            kernel_values = (assignments[query_node] == point[query_node]).to_numpy(
                dtype=float
            )
        elif query_node in posterior_std:
            # Rao-Blackwellized CLG nodes: the rows hold the posterior means, and the posterior std is a float shared by all rows
            # or a per-row array if it depends on the discrete parents of R
            kernel_values = norm.pdf(
                float(point[query_node]),
                loc=assignments[query_node].to_numpy(dtype=float),
                scale=posterior_std[query_node],
            )
        else:
            # Estimate the density at ``point`` with a weighted Gaussian KDE per query node.
            samples = assignments[query_node].to_numpy(dtype=float)
            kernel_values = _kernel_values(samples)

        # Weighted sum of kernels
        posterior_value = np.sum(weights * kernel_values)
        return posterior_value

    def infer(
        self,
        evidence: dict[str, float] = {},
        json_file_path: Path | None = None,
        pdf_file_path: Path | None = None,
        n_samples: int = 1000,
        seed: int = 0,
        method: Literal["lw", "gibbs"] = "lw",
        n_chains: int = 100,
        burn_in: int = 100,
        thinning: int = 1,
        max_rejection_tries: int = 10,
        rao_blackwellize: bool = True,
        block_moves: bool = True,
        checkpoints: list[int] | None = None,
        checkpoint_callback: Callable[[int], dict] | None = None,
    ) -> dict[str, dict]:
        """
        Performs inference on the Bayesian network using the provided evidence, with likelihood weighting (``method="lw"``) or collapsed Gibbs sampling (``method="gibbs"``).
        Both support discrete nodes (e.g., the class label of a classifier) and are Rao-Blackwellized: only the CKDE and discrete nodes and their ancestors are sampled, and the remaining LinearGaussian nodes are replaced by their exact CLG posterior.
        The assignments of the Rao-Blackwellized nodes hold their posterior mean per row, and ``posterior_std`` their posterior std (the same for all rows, or per row if it depends on the discrete parents of the Rao-Blackwellized nodes).
        See ``_infer_lw`` and ``_infer_gibbs`` for the details of each method.
        Args:
            evidence (dict[str, float], optional): A dictionary mapping node names to their observed values (hard evidence only), e.g. {"A": 1.2, "D": -0.4} (categories for the discrete nodes, e.g. {"C": "u"}). Defaults to an empty dictionary.
            json_file_path (Path | None, optional): If provided, exports the inference results to this file in JSON format.
            pdf_file_path (Path | None, optional): If provided, exports the graphical representation of the inference to this file in PDF format.
            n_samples (int, optional): The number of samples to return (over all chains for Gibbs sampling). Defaults to 1,000.
            seed (int, optional): The random seed for reproducibility. Defaults to 0.
            method (Literal["lw", "gibbs"], optional): The inference method, likelihood weighting ("lw") or Gibbs sampling ("gibbs"). Defaults to "lw".
            n_chains (int, optional): The number of independent chains run in parallel. Only used when method="gibbs". Defaults to 100.
            burn_in (int, optional): The number of initial sweeps discarded in each chain. Only used when method="gibbs". Defaults to 100.
            thinning (int, optional): Keep one sweep every ``thinning`` sweeps after burn-in. Only used when method="gibbs". Defaults to 1.
            max_rejection_tries (int, optional): Maximum rejection sampling rounds per update before falling back to Metropolis-Hastings. Only used when method="gibbs". Defaults to 10.
            rao_blackwellize (bool, optional): If True (default), the LinearGaussian nodes outside the ancestors of the CKDE and discrete nodes are Rao-Blackwellized (RBLW / RBGS).
                If False, every node is sampled (S = X, R = ∅), i.e. plain likelihood weighting / single-site Gibbs sampling without block moves, which is the non-Rao-Blackwellized
                baseline: everything else (seeding, sweeps, diagnostics) is identical. Defaults to True.
            block_moves (bool, optional): If False, the block moves of the discrete nodes are disabled (ablation of RBGS). Only used when method="gibbs"
                and ``rao_blackwellize=True`` (standard Gibbs sampling never uses them). Defaults to True.
            checkpoints (list[int] | None, optional): Numbers of samples at which the results of the Gibbs chains are also returned, in
                ``infer_dict["checkpoints"]`` (see ``_infer_gibbs``). Only used when method="gibbs". Defaults to None.
            checkpoint_callback (Callable[[int], dict] | None, optional): Called with each checkpoint; the dict it returns is stored with the
                checkpoint. Only used when method="gibbs". Defaults to None.
        Returns:
            dict[str, dict]: A dictionary containing the structure of the Bayesian network (list of arcs), the evidence, the method, ``rao_blackwellize`` and the parameters of the inference results.
            The parameters include the normalized weights (uniform for Gibbs sampling), the assignments, the posterior std of the Rao-Blackwellized nodes (``posterior_std``) and the diagnostics of the method:
                - "lw": the effective sample size n_eff = 1 / sum(w**2) (``effective_sample_size``) and the estimate of log f(e) (``log_evidence``).
                - "gibbs": per node ``exact_rate``, ``acceptance_rate``, ``rhat``, ``effective_sample_size`` and ``tail_effective_sample_size``.

        Raises:
            ValueError: If ``method`` is not "lw" or "gibbs".
        """
        if method == "lw":
            infer_dict = self._infer_lw(evidence, n_samples, seed, rao_blackwellize)
        elif method == "gibbs":
            infer_dict = self._infer_gibbs(
                evidence,
                n_samples,
                n_chains,
                burn_in,
                thinning,
                seed,
                max_rejection_tries,
                rao_blackwellize,
                block_moves,
                checkpoints,
                checkpoint_callback,
            )
        else:
            raise ValueError(
                f"Unknown inference method {method!r}, expected 'lw' or 'gibbs'."
            )
        self._export_inference(infer_dict, json_file_path, pdf_file_path)
        return infer_dict

    def _infer_lw(
        self,
        evidence: dict[str, float],
        n_samples: int,
        seed: int,
        rao_blackwellize: bool = True,
    ) -> dict[str, dict]:
        """
        Performs likelihood weighting inference on the Bayesian network using the provided evidence.
        By default it is Rao-Blackwellized: only the CKDE and discrete nodes and their ancestors are sampled, and the remaining LinearGaussian nodes are replaced by their exact CLG posterior.
        The weights include the evidence likelihood of the sampled nodes and the marginal likelihood of the evidence on the remaining LinearGaussian nodes.
        Each node draws from its own independent stream spawned from ``np.random.SeedSequence(seed)``, so runs with different seeds are independent.
        Args:
            evidence (dict[str, float]): A dictionary mapping node names to their observed values (hard evidence only).
            n_samples (int): The number of samples to draw.
            seed (int): The random seed for reproducibility.
            rao_blackwellize (bool, optional): If False, every node is sampled (plain likelihood weighting). Defaults to True.
        Returns:
            dict[str, dict]: The inference results (see ``infer``). The parameters include the effective sample size n_eff = 1 / sum(w**2) (``effective_sample_size``).
            A small n_eff compared to ``n_samples`` means the weights are degenerate (e.g., unlikely evidence on the sampled nodes), so the estimates are unreliable
            and more samples are needed: a RuntimeWarning is emitted below ``MIN_EFFECTIVE_SAMPLE_SIZE``.
        """
        # Initialize batched assignments and per-sample log weights.
        topo_order = list(self.graph().topological_sort())
        assignments = pd.DataFrame(index=np.arange(n_samples), columns=topo_order)
        log_weights = np.zeros(n_samples, dtype=float)
        infer_dict = {
            "structure": self.arcs(),
            "evidence": dict(evidence),
            "method": "lw",
            "rao_blackwellize": rao_blackwellize,
            "parameters": {},
        }

        # CKDE and discrete nodes and their ancestors are sampled, the rest of CLG nodes are Rao-Blackwellized.
        sampled = self._sampled_nodes(rao_blackwellize)

        # One independent stream per node (indexed by topological position): seed + node_index would make run r at node i
        # reuse the stream of run r + 1 at node i - 1, correlating repetitions with consecutive seeds.
        node_seeds = [
            self._stream_seed(child)
            for child in np.random.SeedSequence(seed).spawn(len(topo_order))
        ]

        # Sample variables in topological order and accumulate log weights.
        for node_index, node in enumerate(topo_order):
            if node not in sampled:
                continue
            cpd = self.cpd(node)
            # Clamp evidence and add its log-likelihood under the current parents.
            if node in evidence:
                assignments[node] = self._evidence_column(
                    node, evidence[node], n_samples
                )
                log_weights += self._node_logl(node, assignments)
            # Sample all rows at once from the conditional distribution of this node.
            else:
                assignments[node] = cpd.sample(
                    n_samples,
                    self._parent_values(node, assignments),
                    seed=node_seeds[node_index],
                ).to_pandas()

        # Evidence on the Rao-Blackwellized CLG nodes, with their non-evidence nodes marginalized.
        log_rb_evidence, assignments, posterior_std = self._rao_blackwellize_clg(
            assignments, evidence, sampled
        )
        log_weights += log_rb_evidence

        # Normalize log weights to get importance weights.
        weights = np.exp(log_weights - logsumexp(log_weights))
        effective_sample_size = float(1.0 / np.sum(weights**2))
        # If every sampled node is observed (e.g., none is sampled), all weights are equal and every row is the exact
        # posterior, so the sample size does not matter
        has_free_sampled = any(node not in evidence for node in sampled)
        if has_free_sampled and effective_sample_size < MIN_EFFECTIVE_SAMPLE_SIZE:
            warnings.warn(
                f"Effective sample size {effective_sample_size:.1f} below {MIN_EFFECTIVE_SAMPLE_SIZE}: the weights are "
                "degenerate (e.g., unlikely evidence on the sampled nodes), so the estimates are unreliable, increase n_samples.",
                RuntimeWarning,
                stacklevel=3,
            )
        infer_dict["parameters"] = {
            "weights": weights,
            "assignments": assignments,
            "posterior_std": posterior_std,
            "effective_sample_size": effective_sample_size,
            # log of the mean unnormalized weight, the importance sampling estimate of log f(e)
            "log_evidence": float(logsumexp(log_weights) - np.log(n_samples)),
        }
        return infer_dict

    def posterior(
        self,
        query_node: str,
        evidence: dict[str, float],
        point: pd.Series,
        n_samples: int = 1000,
        seed: int = 0,
        infer_dict: dict[str, dict] = {},
        method: Literal["lw", "gibbs"] = "lw",
        n_chains: int = 100,
        burn_in: int = 100,
        thinning: int = 1,
        rao_blackwellize: bool = True,
        block_moves: bool = True,
    ) -> float:
        """
        Approximate the posterior density of query nodes at ``point`` using likelihood weighting (``method="lw"``) or Gibbs sampling (``method="gibbs"``).
        Uses a weighted Gaussian kernel density estimation (KDE) over the samples for the sampled nodes, and a mixture of the exact CLG posteriors for the Rao-Blackwellized LinearGaussian nodes.
        For Gibbs sampling, the KDE bandwidth uses the autocorrelation-aware effective sample size of the query node.
        Parameters
        ----------
        query_node : str
            Variable to return posterior samples for.
        evidence : dict[str, float]
            Observed variables, e.g. {"A": 1.2, "D": -0.4}
        point : pd.Series
            The point at which to evaluate the posterior density, e.g. pd.Series({"A": 1.0, "D": -0.5})
        n_samples : int
            The number of samples to return (over all chains for Gibbs sampling). Defaults to 1,000.
        seed : int
            The random seed for reproducibility. Defaults to 0.
        infer_dict : dict[str, dict]
            Optional dictionary containing the results of a previous ``infer`` call with the same evidence and method. If provided, it will be used to avoid redundant computations. Defaults to an empty dictionary.
        method : Literal["lw", "gibbs"]
            The inference method, likelihood weighting ("lw") or Gibbs sampling ("gibbs"). Defaults to "lw".
        n_chains : int
            The number of independent chains run in parallel. Only used when method="gibbs". Defaults to 100.
        burn_in : int
            The number of initial sweeps discarded in each chain. Only used when method="gibbs". Defaults to 100.
        thinning : int
            Keep one sweep every ``thinning`` sweeps after burn-in. Only used when method="gibbs". Defaults to 1.
        rao_blackwellize : bool
            If False, every node is sampled and its density is a KDE (plain likelihood weighting / Gibbs sampling, see ``infer``). Defaults to True.
        block_moves : bool
            If False, the block moves of the discrete nodes are disabled (see ``infer``). Only used when method="gibbs". Defaults to True.
        Returns
        -------
        float
            The estimated posterior density of the query node at the specified point (its posterior probability for discrete nodes).

        Raises
        ------
        ValueError
            If the query node is in the evidence, or if ``infer_dict`` was computed with a different evidence, method or ``rao_blackwellize``.
        """
        if query_node in evidence:
            raise ValueError("Query node and evidence nodes must be disjoint.")
        if infer_dict != {} and infer_dict.get("evidence") != evidence:
            raise ValueError("infer_dict was computed with a different evidence.")
        if infer_dict != {} and infer_dict.get("method") != method:
            raise ValueError("infer_dict was computed with a different method.")
        # Older/hand-built dicts without the key are Rao-Blackwellized
        if (
            infer_dict != {}
            and infer_dict.get("rao_blackwellize", True) != rao_blackwellize
        ):
            raise ValueError(
                "infer_dict was computed with a different rao_blackwellize."
            )
        if infer_dict == {}:
            infer_dict = self.infer(
                evidence=evidence,
                n_samples=n_samples,
                seed=seed,
                method=method,
                n_chains=n_chains,
                burn_in=burn_in,
                thinning=thinning,
                rao_blackwellize=rao_blackwellize,
                block_moves=block_moves,
            )

        # The Gibbs KDE bandwidth uses the autocorrelation-aware effective sample size of the query node
        effective_sample_size = (
            infer_dict["parameters"].get("effective_sample_size", {}).get(query_node)
            if method == "gibbs"
            else None
        )
        return self._posterior_density(
            query_node,
            point,
            infer_dict["parameters"]["assignments"],
            infer_dict["parameters"]["weights"],
            infer_dict["parameters"]["posterior_std"],
            effective_sample_size,
        )

    def _kernel_cache(self, node: str, discrete_values: dict[str, str] = {}) -> dict:
        """Precomputes the Gaussian-mixture representation of the CPD of the continuous ``node``.

        A CKDE conditional p(x | pa) = f(x, pa) / f(pa) with Gaussian kernels of bandwidth H is the mixture
        sum_j w_j(pa) N(x; m_j(pa), s2), with w_j ∝ N(pa; pa_j, H_pp), m_j = x_j + H_xp H_pp^-1 (pa - pa_j)
        and s2 = H_xx - H_xp H_pp^-1 H_px. A LinearGaussian CPD is the single component N(x; beta0 + beta·pa, variance).
        CPDs with discrete parents (HCKDE, CLinearGaussianCPD) use the conditional factor of ``discrete_values``,
        so the parents of the returned kernel are only the continuous ones.
        """
        cpd = self.cpd(node)
        if isinstance(cpd, (pbn.HCKDE, pbn.CLinearGaussianCPD)):
            discrete_nodes = self._discrete_nodes()
            cpd = cpd.conditional_factor(
                pbn.Assignment(
                    {
                        parent: discrete_values[parent]
                        for parent in self.parents(node)
                        if parent in discrete_nodes
                    }
                )
            )
        if cpd.type() == pbn.LinearGaussianCPDType():
            beta = np.asarray(cpd.beta, dtype=float)
            return {
                "type": "lg",
                "parents": cpd.evidence(),
                "beta0": beta[0],
                "betas": beta[1:],
                "var": float(cpd.variance),
            }

        kde = cpd.kde_joint()
        variables = kde.variables()  # [node, *parents]
        H = np.atleast_2d(np.asarray(kde.bandwidth, dtype=float))
        D = kde.dataset().to_pandas()[variables].to_numpy(dtype=float)
        parents = variables[1:]
        x_train = D[:, 0]
        if len(parents) == 0:
            s2 = H[0, 0]
            cache = {"whiten": None, "reg": np.zeros(0), "offset": x_train}
        else:
            H_pp_inv = np.linalg.inv(H[1:, 1:])
            reg = H[0, 1:] @ H_pp_inv
            s2 = H[0, 0] - reg @ H[1:, 0]
            # H_pp^-1 = A A^T, so (pa - pa_j)^T H_pp^-1 (pa - pa_j) = ||pa A - pa_j A||^2
            whiten = np.linalg.cholesky(H_pp_inv)
            z_train = D[:, 1:] @ whiten
            cache = {
                "whiten": whiten,
                "z_train": z_train,
                "z_train_sq": np.sum(z_train**2, axis=1),
                "reg": reg,
                "offset": x_train - D[:, 1:] @ reg,
            }
        cache.update(
            {
                "type": "ckde",
                "parents": parents,
                "var": float(s2),
                # Each conditional is a mixture of Gaussians with common variance s2, hence bounded
                "log_bound": -0.5 * np.log(2.0 * np.pi * s2),
            }
        )
        return cache

    @staticmethod
    def _conditional_mixture(
        kernel: dict, state: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Returns the (unnormalized) log-weights and means, both (n_chains, n_components), and the common
        variance of the Gaussian mixture p(x | pa) for every chain in ``state``."""
        pa = state[kernel["parents"]].to_numpy(dtype=float)
        if kernel["type"] == "lg":
            means = kernel["beta0"] + pa @ kernel["betas"]
            return np.zeros((len(state), 1)), means[:, None], kernel["var"]

        means = kernel["offset"][None, :] + (pa @ kernel["reg"])[:, None]
        if kernel["whiten"] is None:
            log_w = np.zeros_like(means)
        else:
            z = pa @ kernel["whiten"]
            sq_dist = (
                np.sum(z**2, axis=1)[:, None]
                + kernel["z_train_sq"][None, :]
                - 2.0 * z @ kernel["z_train"].T
            )
            log_w = -0.5 * np.maximum(sq_dist, 0.0)
        return log_w, means, kernel["var"]

    @classmethod
    def _mixture_logl(cls, kernel: dict, node: str, state: pd.DataFrame) -> np.ndarray:
        """Row-wise log p(x | pa) of ``node`` from its cached Gaussian mixture (see ``_kernel_cache``), equal to ``_node_logl``
        but in numpy: log sum_j w_j N(x; m_j, var) with the weights normalized in log space.
        """
        log_w, means, var = cls._conditional_mixture(kernel, state)
        x = state[node].to_numpy(dtype=float)[:, None]
        return (
            logsumexp(log_w - 0.5 * (x - means) ** 2 / var, axis=1)
            - logsumexp(log_w, axis=1)
            - 0.5 * np.log(2.0 * np.pi * var)
        )

    @staticmethod
    def _lg_children_gaussian(
        node: str, state: pd.DataFrame, lg_children: list[str], kernels: dict[str, dict]
    ) -> tuple[np.ndarray, float] | None:
        """Product of the LinearGaussian children likelihoods as a function of ``node``, from their cached kernels (see ``_kernel_cache``).
        Each child c ~ N(beta0 + beta_x x + beta_o·o, var) is Gaussian in x, so the product is N(x; mu, tau2) up to a constant.
        Returns None if no child depends on ``node``."""
        precision = 0.0
        weighted_sum = np.zeros(len(state))
        for child in lg_children:
            kernel = kernels[child]
            parents = kernel["parents"]
            node_index = parents.index(node)
            beta_x = kernel["betas"][node_index]
            if beta_x == 0.0:
                continue
            others = [p for p in parents if p != node]
            other_betas = np.delete(kernel["betas"], node_index)
            rest = kernel["beta0"] + state[others].to_numpy(dtype=float) @ other_betas
            residual = state[child].to_numpy(dtype=float) - rest
            precision += beta_x**2 / kernel["var"]
            weighted_sum += beta_x * residual / kernel["var"]
        if precision == 0.0:
            return None
        tau2 = 1.0 / precision
        return tau2 * weighted_sum, tau2

    def _rb_evidence_model(
        self,
        sampled_nodes: set[str],
        evidence: dict[str, float],
        discrete_values: dict[str, str] = {},
    ) -> dict | None:
        """Precomputes p(e_E | S) = N(e_E; c_E + C_E s, Sigma_EE) of the evidence E on the non-sampled LinearGaussian nodes
        given the continuous sampled values s and the ``discrete_values`` of their discrete parents (see ``_clg_conditional``).
        Returns None if there is no such evidence.
        """
        clg = self._clg_conditional(sampled_nodes, discrete_values)
        evidence_index = [i for i, node in enumerate(clg["nodes"]) if node in evidence]
        if len(evidence_index) == 0:
            return None
        covariance = clg["covariance"][np.ix_(evidence_index, evidence_index)]
        _, log_det = np.linalg.slogdet(covariance)
        return {
            "conditioning_nodes": clg["conditioning_nodes"],
            "evidence_values": np.array(
                [float(evidence[clg["nodes"][i]]) for i in evidence_index]
            ),
            "intercept": clg["intercept"][evidence_index],
            "coefficients": clg["coefficients"][evidence_index],
            "precision": np.linalg.inv(covariance),
            # Normalizing constant of the Gaussian, which depends on the discrete values
            "log_norm": -0.5 * (log_det + len(evidence_index) * np.log(2.0 * np.pi)),
        }

    @staticmethod
    def _rb_evidence_logl(rb_evidence: dict, state: pd.DataFrame) -> np.ndarray:
        """Row-wise log p(e_E | S) of the model of ``_rb_evidence_model``"""
        conditioning_values = state[rb_evidence["conditioning_nodes"]].to_numpy(
            dtype=float
        )
        residuals = (
            rb_evidence["evidence_values"][None, :]
            - rb_evidence["intercept"][None, :]
            - conditioning_values @ rb_evidence["coefficients"].T
        )
        return rb_evidence["log_norm"] - 0.5 * np.sum(
            (residuals @ rb_evidence["precision"]) * residuals, axis=1
        )

    @staticmethod
    def _rb_evidence_gaussian(
        node: str, state: pd.DataFrame, rb_evidence: dict
    ) -> tuple[np.ndarray, float] | None:
        """p(e_E | S) as a function of the sampled ``node`` x = s_j. With a = C_E[:, j], P = Sigma_EE^-1 and the residual
        r = e_E - c_E - C_E s + a x (which does not depend on x), it is N(x; a^T P r / a^T P a, 1 / a^T P a) up to a constant.
        Returns None if the evidence does not depend on ``node``."""
        a = rb_evidence["coefficients"][
            :, rb_evidence["conditioning_nodes"].index(node)
        ]
        if not np.any(a):
            return None
        precision_a = rb_evidence["precision"] @ a
        tau2 = 1.0 / (a @ precision_a)
        conditioning_values = state[rb_evidence["conditioning_nodes"]].to_numpy(
            dtype=float
        )
        residuals = (
            rb_evidence["evidence_values"][None, :]
            - rb_evidence["intercept"][None, :]
            - conditioning_values @ rb_evidence["coefficients"].T
            + state[node].to_numpy(dtype=float)[:, None] * a[None, :]
        )
        return tau2 * (residuals @ precision_a), tau2

    @staticmethod
    def _gaussian_product(
        first: tuple[np.ndarray, float] | None,
        second: tuple[np.ndarray, float] | None,
    ) -> tuple[np.ndarray, float] | None:
        """N(x; mu1, tau1) N(x; mu2, tau2) is N(x; mu, tau) up to a constant, with 1 / tau = 1 / tau1 + 1 / tau2 and
        mu = tau (mu1 / tau1 + mu2 / tau2). A None factor is ignored."""
        if first is None:
            return second
        if second is None:
            return first
        (mu1, tau1), (mu2, tau2) = first, second
        tau = 1.0 / (1.0 / tau1 + 1.0 / tau2)
        return tau * (mu1 / tau1 + mu2 / tau2), tau

    @staticmethod
    def _sample_mixture(
        log_w: np.ndarray, means: np.ndarray, var: float, rng: np.random.Generator
    ) -> np.ndarray:
        """Draws one value per row from a Gaussian mixture (component chosen with the Gumbel-max trick)"""
        component = np.argmax(log_w + rng.gumbel(size=log_w.shape), axis=1)
        mean = means[np.arange(len(means)), component]
        return mean + np.sqrt(var) * rng.standard_normal(len(means))

    def _gibbs_update(
        self,
        node: str,
        state: pd.DataFrame,
        kernels: dict[str, dict],
        lg_children: list[str],
        ckde_children: list[str],
        rng: np.random.Generator,
        max_rejection_tries: int,
        rb_evidence: dict | None = None,
    ) -> tuple[np.ndarray, int, int]:
        """Samples ``node`` from its full conditional p(x | Markov blanket) for every chain.

        q(x) = p(x | pa) * prod_{LG children} p(c | .) * p(e_E | S) is a Gaussian mixture sampled exactly, where p(e_E | S)
        is the evidence likelihood of the integrated-out LinearGaussian nodes (see ``_rb_evidence_gaussian``). CKDE children
        g(x) = prod_{CKDE children} p(c | .), evaluated with their cached mixtures (``_mixture_logl``), are handled by
        rejection sampling with the bound g <= G, and the chains
        still pending after ``max_rejection_tries`` rounds take one Metropolis-Hastings step with proposal q.

        Returns:
            tuple[np.ndarray, int, int]: The new values, the number of exact draws and the number of changed values.
        """
        log_w, means, var = self._conditional_mixture(kernels[node], state)
        lg_gaussian = self._gaussian_product(
            self._lg_children_gaussian(node, state, lg_children, kernels),
            (
                self._rb_evidence_gaussian(node, state, rb_evidence)
                if rb_evidence is not None
                else None
            ),
        )
        if lg_gaussian is not None:
            mu_lg, tau2 = lg_gaussian
            # N(x; m_j, var) N(x; mu_lg, tau2) = N(m_j; mu_lg, var + tau2) N(x; m*_j, v*)
            log_w = log_w + norm.logpdf(
                means, loc=mu_lg[:, None], scale=np.sqrt(var + tau2)
            )
            post_var = 1.0 / (1.0 / var + 1.0 / tau2)
            means = post_var * (means / var + mu_lg[:, None] / tau2)
            var = post_var

        n_chains = len(state)
        if len(ckde_children) == 0:
            return self._sample_mixture(log_w, means, var, rng), n_chains, n_chains

        def _log_g(rows: np.ndarray, values: np.ndarray) -> np.ndarray:
            proposed_state = state.loc[rows].copy()
            proposed_state[node] = values
            # The cached mixture is much faster than the pybnesian CKDE logl
            log_g = sum(
                self._mixture_logl(kernels[c], c, proposed_state) for c in ckde_children
            )
            return np.nan_to_num(log_g, nan=-np.inf)

        log_bound = sum(kernels[c]["log_bound"] for c in ckde_children)
        new_values = state[node].to_numpy(dtype=float).copy()
        pending = np.ones(n_chains, dtype=bool)
        for _ in range(max_rejection_tries):
            rows = np.flatnonzero(pending)
            if len(rows) == 0:
                break
            proposal = self._sample_mixture(log_w[rows], means[rows], var, rng)
            accept = np.log(rng.random(len(rows))) < _log_g(rows, proposal) - log_bound
            new_values[rows[accept]] = proposal[accept]
            pending[rows[accept]] = False
        n_exact = n_chains - int(pending.sum())
        n_changed = n_exact

        # MH fallback with the same proposal q: alpha = min(1, g(x*) / g(x))
        rows = np.flatnonzero(pending)
        if len(rows) > 0:
            proposal = self._sample_mixture(log_w[rows], means[rows], var, rng)
            log_alpha = _log_g(rows, proposal) - _log_g(rows, new_values[rows])
            accept = np.log(rng.random(len(rows))) < log_alpha
            new_values[rows[accept]] = proposal[accept]
            n_changed += int(accept.sum())
        return new_values, n_exact, n_changed

    @staticmethod
    def _discrete_groups(
        state: pd.DataFrame, discrete_nodes: list[str]
    ) -> list[tuple[dict[str, str], np.ndarray]]:
        """Groups the rows of ``state`` by the values of ``discrete_nodes``. Returns (values, positional rows) per group."""
        if len(discrete_nodes) == 0:
            return [({}, np.arange(len(state)))]
        groups = state.groupby(discrete_nodes, observed=True, sort=False).indices
        return [
            (
                {
                    node: str(value)
                    for node, value in zip(
                        discrete_nodes, key if isinstance(key, tuple) else (key,)
                    )
                },
                np.asarray(rows, dtype=int),
            )
            for key, rows in groups.items()
        ]

    def _gibbs_context(self, sampled: set[str], evidence: dict[str, float]) -> dict:
        """Precomputes the structure used by the Gibbs updates with discrete nodes: the discrete parents of every node, the
        children in S of every sampled node, the discrete parents of the integrated-out nodes R and the lazy
        caches of the kernels and of p(e_R | S) per discrete configuration."""
        discrete = self._discrete_nodes()
        discrete_parents = {
            node: [p for p in self.parents(node) if p in discrete]
            for node in self.nodes()
        }
        children = {
            node: [c for c in self.children(node) if c in sampled] for node in sampled
        }
        has_rb_evidence = any(node in evidence for node in self._rb_nodes(sampled))
        # p(e_R | S) depends on the discrete parents of R (through their CLinearGaussianCPDs)
        rb_discrete_parents = (
            sorted(
                {p for node in self._rb_nodes(sampled) for p in discrete_parents[node]}
            )
            if has_rb_evidence
            else []
        )
        # Block of each free discrete node: its free continuous children in S (in topological order), which are proposed
        # again with the node by ``_gibbs_block_update``, and the nodes outside the block whose CPD depends on the block
        topo_order = list(self.graph().topological_sort())
        categories = self._categories()
        blocks, block_scores = {}, {}
        for node in sampled:
            # Block moves need another category to propose
            if node not in discrete or node in evidence or len(categories[node]) < 2:
                continue
            block = [
                c
                for c in topo_order
                if c in children[node] and c not in discrete and c not in evidence
            ]
            if len(block) == 0:
                continue
            moved = {node, *block}
            blocks[node] = block
            block_scores[node] = [node] + [
                m
                for m in topo_order
                if m in sampled
                and m not in moved
                and any(p in moved for p in self.parents(m))
            ]
        return {
            "blocks": blocks,
            "block_scores": block_scores,
            "sampled": sampled,
            "evidence": evidence,
            "discrete": discrete,
            "categories": categories,
            "discrete_parents": discrete_parents,
            "children": children,
            "has_rb_evidence": has_rb_evidence,
            "rb_discrete_parents": rb_discrete_parents,
            "kernels": {},
            "rb_evidence": {},
        }

    def _gibbs_kernel(self, context: dict, node: str, values: dict[str, str]) -> dict:
        """Cached ``_kernel_cache`` of the continuous ``node`` for the discrete parent ``values``"""
        key = (node, tuple(values[p] for p in context["discrete_parents"][node]))
        if key not in context["kernels"]:
            context["kernels"][key] = self._kernel_cache(node, values)
        return context["kernels"][key]

    def _gibbs_rb_evidence(self, context: dict, values: dict[str, str]) -> dict | None:
        """Cached ``_rb_evidence_model`` for the ``values`` of the discrete parents of R"""
        if not context["has_rb_evidence"]:
            return None
        key = tuple(values[p] for p in context["rb_discrete_parents"])
        if key not in context["rb_evidence"]:
            context["rb_evidence"][key] = self._rb_evidence_model(
                context["sampled"],
                context["evidence"],
                {p: values[p] for p in context["rb_discrete_parents"]},
            )
        return context["rb_evidence"][key]

    def _gibbs_node_logl(
        self, context: dict, node: str, state: pd.DataFrame
    ) -> np.ndarray:
        """Row-wise log p(x | pa) of the sampled ``node``: the cached mixture of each discrete configuration for continuous nodes
        (see ``_mixture_logl``), and the pybnesian DiscreteFactor for discrete nodes"""
        if node in context["discrete"]:
            return self._node_logl(node, state)
        logl = np.empty(len(state))
        for values, rows in self._discrete_groups(
            state, context["discrete_parents"][node]
        ):
            kernel = self._gibbs_kernel(context, node, values)
            logl[rows] = self._mixture_logl(kernel, node, state.iloc[rows])
        return logl

    def _gibbs_rb_logl(self, context: dict, state: pd.DataFrame) -> np.ndarray:
        """Row-wise log p(e_R | S), grouping the rows by the values of the discrete parents of R (zero without evidence on R)"""
        logl = np.zeros(len(state))
        if not context["has_rb_evidence"]:
            return logl
        for values, rows in self._discrete_groups(
            state, context["rb_discrete_parents"]
        ):
            logl[rows] = self._rb_evidence_logl(
                self._gibbs_rb_evidence(context, values), state.iloc[rows]
            )
        return logl

    def _gibbs_sample_node(
        self, context: dict, node: str, state: pd.DataFrame, rng: np.random.Generator
    ) -> np.ndarray:
        """Draws the continuous ``node`` from p(x | pa) for every row, with the cached mixture of each discrete configuration"""
        values = np.empty(len(state))
        for parent_values, rows in self._discrete_groups(
            state, context["discrete_parents"][node]
        ):
            kernel = self._gibbs_kernel(context, node, parent_values)
            log_w, means, var = self._conditional_mixture(kernel, state.iloc[rows])
            values[rows] = self._sample_mixture(log_w, means, var, rng)
        return values

    def _gibbs_block_update(
        self, node: str, state: pd.DataFrame, context: dict, rng: np.random.Generator
    ) -> int:
        """Metropolis-Hastings move of the discrete ``node`` jointly with its block B of free continuous children in S, in place.

        Single-site updates mix slowly when the categories of ``node`` separate its children (e.g., the class label of a classifier):
        changing the category requires children values that fit the new one. The move proposes a uniformly chosen different
        category k' and redraws B in topological order from their CPDs given k', so their own terms cancel in the acceptance ratio:
        log alpha = sum_{m in M} [log p(m | pa'_m) - log p(m | pa_m)] + log p(e_R | S') - log p(e_R | S), where M is ``node`` and the
        nodes outside B whose parents are in {node} ∪ B (e.g., the observed children). The proposal is symmetric in the category.

        Returns:
            int: The number of accepted moves.
        """
        categories = context["categories"][node]
        if len(categories) < 2:
            return 0
        block = context["blocks"][node]
        score_nodes = context["block_scores"][node]
        n_chains = len(state)

        codes = state[node].cat.codes.to_numpy()
        new_codes = (codes + rng.integers(1, len(categories), size=n_chains)) % len(
            categories
        )
        proposed = state.copy()
        proposed[node] = pd.Categorical.from_codes(new_codes, categories=categories)
        for child in block:
            proposed[child] = self._gibbs_sample_node(context, child, proposed, rng)

        log_alpha = sum(
            self._gibbs_node_logl(context, m, proposed)
            - self._gibbs_node_logl(context, m, state)
            for m in score_nodes
        ) + (
            self._gibbs_rb_logl(context, proposed) - self._gibbs_rb_logl(context, state)
        )
        log_alpha = np.nan_to_num(log_alpha, nan=-np.inf)
        accept = np.log(rng.random(n_chains)) < log_alpha

        state[node] = pd.Categorical.from_codes(
            np.where(accept, new_codes, codes), categories=categories
        )
        for child in block:
            state[child] = np.where(
                accept,
                proposed[child].to_numpy(dtype=float),
                state[child].to_numpy(dtype=float),
            )
        return int(accept.sum())

    def _gibbs_update_continuous(
        self,
        node: str,
        state: pd.DataFrame,
        context: dict,
        rng: np.random.Generator,
        max_rejection_tries: int,
    ) -> tuple[np.ndarray, int, int]:
        """``_gibbs_update`` of the continuous ``node`` with discrete nodes in the network: the chains are grouped by the values of the
        discrete parents of ``node``, of its children in S and of R, so that every CPD of the full conditional is non-hybrid within a group.
        """
        children = context["children"][node]
        group_nodes = sorted(
            set(context["discrete_parents"][node])
            .union(*(context["discrete_parents"][c] for c in children))
            .union(context["rb_discrete_parents"])
        )
        new_values = np.empty(len(state))
        n_exact = n_changed = 0
        for values, rows in self._discrete_groups(state, group_nodes):
            group_state = (
                state
                if len(rows) == len(state)
                else state.iloc[rows].reset_index(drop=True)
            )
            kernels = {
                n: self._gibbs_kernel(context, n, values) for n in [node, *children]
            }
            new_values[rows], group_exact, group_changed = self._gibbs_update(
                node,
                group_state,
                kernels,
                [c for c in children if kernels[c]["type"] == "lg"],
                [c for c in children if kernels[c]["type"] == "ckde"],
                rng,
                max_rejection_tries,
                self._gibbs_rb_evidence(context, values),
            )
            n_exact += group_exact
            n_changed += group_changed
        return new_values, n_exact, n_changed

    def _gibbs_update_discrete(
        self, node: str, state: pd.DataFrame, context: dict, rng: np.random.Generator
    ) -> tuple[pd.Categorical, int, int]:
        """Samples the discrete ``node`` exactly from its full conditional for every chain, enumerating its categories k:
        log p(k | .) = log p(k | pa) + sum_{c in S children} log p(c | pa_c) + log p(e_R | S) + const, where p(e_R | S) only
        depends on k if ``node`` is a discrete parent of R (through the CLinearGaussianCPDs of R).

        Returns:
            tuple[pd.Categorical, int, int]: The new values, the number of exact draws (all) and the number of changed values.
        """
        categories = context["categories"][node]
        terms = [node, *context["children"][node]]
        uses_rb_evidence = node in context["rb_discrete_parents"]
        log_p = np.empty((len(state), len(categories)))
        trial = state.copy()
        for k, category in enumerate(categories):
            trial[node] = pd.Categorical([category] * len(state), categories=categories)
            log_p[:, k] = sum(self._gibbs_node_logl(context, c, trial) for c in terms)
            if uses_rb_evidence:
                log_p[:, k] += self._gibbs_rb_logl(context, trial)
        log_p = np.nan_to_num(log_p, nan=-np.inf)
        codes = np.argmax(log_p + rng.gumbel(size=log_p.shape), axis=1)
        new_values = pd.Categorical.from_codes(codes, categories=categories)
        n_changed = int(np.sum(codes != state[node].cat.codes.to_numpy()))
        return new_values, len(state), n_changed

    @staticmethod
    def _split_chains(draws: np.ndarray) -> np.ndarray:
        """Splits each chain of ``draws`` (n_draws, n_chains) into its first and last halves (dropping the middle draw if n_draws
        is odd), so that within-chain trends show up as between-chain differences. Returns (n_draws // 2, 2 * n_chains).
        """
        half = draws.shape[0] // 2
        return np.concatenate([draws[:half], draws[draws.shape[0] - half :]], axis=1)

    @staticmethod
    def _rank_normalize(draws: np.ndarray) -> np.ndarray:
        """Rank-normalizes the pooled ``draws``: z = Phi^-1((rank - 3/8) / (n + 1/4)) with average ranks for ties (Vehtari et al., 2021)"""
        ranks = rankdata(draws, method="average").reshape(draws.shape)
        return norm.ppf((ranks - 3.0 / 8.0) / (draws.size + 1.0 / 4.0))

    @staticmethod
    def _rhat_raw(chains: np.ndarray) -> float:
        """R-hat of already split ``chains`` (n, m): sqrt(var+ / W), with W the mean within-chain variance and
        var+ = (n - 1) / n W + B / n the pooled variance. Returns NaN for constant draws, and infinity if every chain is
        constant but they differ (e.g., stuck chains).
        """
        n = chains.shape[0]
        within = np.mean(np.var(chains, axis=0, ddof=1))
        between_over_n = np.var(np.mean(chains, axis=0), ddof=1)
        # Relative tolerance for the rounding errors of the variance of constant chains
        tolerance = 1e-12 * max(np.var(chains), np.finfo(float).tiny)
        if within <= tolerance:
            return np.inf if between_over_n > tolerance else np.nan
        return float(np.sqrt(((n - 1) / n * within + between_over_n) / within))

    @classmethod
    def _split_rhat(cls, draws: np.ndarray) -> float:
        """Rank-normalized split-R-hat (Vehtari et al., 2021) of ``draws`` (n_draws, n_chains): the maximum of the split-R-hat
        of the rank-normalized draws (bulk) and of the rank-normalized folded draws |x - median| (tails). Values close to 1
        (e.g., < 1.01-1.05) indicate convergence. Returns NaN with fewer than 4 draws or 2 chains, or constant draws.
        """
        if draws.shape[0] < 4 or draws.shape[1] < 2:
            return np.nan
        chains = cls._split_chains(draws)
        rhat_bulk = cls._rhat_raw(cls._rank_normalize(chains))
        rhat_tail = cls._rhat_raw(
            cls._rank_normalize(np.abs(chains - np.median(chains)))
        )
        return float(max(rhat_bulk, rhat_tail))

    @staticmethod
    def _ess_raw(chains: np.ndarray) -> float:
        """Autocorrelation-aware effective sample size (Stan/BDA3) of already split ``chains`` (n, m): n m / tau, with the
        integrated autocorrelation time tau = -1 + 2 sum_t rho_t truncated with Geyer's initial monotone positive sequence.
        """
        n, m = chains.shape
        n_total = n * m
        if np.max(chains) - np.min(chains) < np.finfo(float).resolution:
            return float(n_total)
        # Biased autocovariance of each chain at every lag via FFT
        centered = chains - np.mean(chains, axis=0)
        n_fft = 2 ** int(np.ceil(np.log2(2 * n)))
        spectrum = np.fft.rfft(centered, n=n_fft, axis=0)
        acov = np.fft.irfft(spectrum * np.conjugate(spectrum), n=n_fft, axis=0)[:n] / n
        mean_acov = np.mean(acov, axis=1)

        within = mean_acov[0] * n / (n - 1)
        var_plus = within * (n - 1) / n
        if m > 1:
            var_plus += np.var(np.mean(chains, axis=0), ddof=1)
        rho = np.zeros(n)
        rho[0] = 1.0
        rho_even = 1.0
        rho_odd = 1.0 - (within - mean_acov[1]) / var_plus
        rho[1] = rho_odd
        # Geyer's initial positive sequence: sum pairs of autocorrelations while they are positive
        t = 1
        while t < n - 3 and rho_even + rho_odd > 0.0:
            rho_even = 1.0 - (within - mean_acov[t + 1]) / var_plus
            rho_odd = 1.0 - (within - mean_acov[t + 2]) / var_plus
            if rho_even + rho_odd >= 0.0:
                rho[t + 1] = rho_even
                rho[t + 2] = rho_odd
            t += 2
        max_t = t - 2
        if rho_even > 0.0:
            rho[max_t + 1] = rho_even
        # Geyer's initial monotone sequence: the pair sums must be non-increasing
        t = 1
        while t <= max_t - 2:
            if rho[t + 1] + rho[t + 2] > rho[t - 1] + rho[t]:
                rho[t + 1] = rho[t + 2] = (rho[t - 1] + rho[t]) / 2.0
            t += 2
        tau = -1.0 + 2.0 * np.sum(rho[: max_t + 1]) + np.sum(rho[max_t + 1 : max_t + 2])
        tau = max(tau, 1.0 / np.log10(n_total))
        return float(n_total / tau)

    @classmethod
    def _mcmc_effective_sample_size(cls, draws: np.ndarray) -> float:
        """Bulk effective sample size (Vehtari et al., 2021) of ``draws`` (n_draws, n_chains): the autocorrelation-aware ESS
        of the rank-normalized split chains. Returns NaN with fewer than 4 draws per chain.
        """
        if draws.shape[0] < 4:
            return np.nan
        return cls._ess_raw(cls._rank_normalize(cls._split_chains(draws)))

    @classmethod
    def _tail_effective_sample_size(cls, draws: np.ndarray) -> float:
        """Tail effective sample size (Vehtari et al., 2021) of ``draws`` (n_draws, n_chains): the minimum ESS of the indicators
        I(x <= q_0.05) and I(x <= q_0.95), i.e. of the 5% and 95% quantile estimates. Returns NaN with fewer than 4 draws per chain.
        """
        if draws.shape[0] < 4:
            return np.nan
        return min(
            cls._ess_raw(
                cls._split_chains((draws <= np.quantile(draws, prob)).astype(float))
            )
            for prob in (0.05, 0.95)
        )

    @classmethod
    def _discrete_diagnostics(
        cls, draws: pd.Series, categories: list[str], n_kept: int, n_chains: int
    ) -> tuple[float, float, float]:
        """R-hat, bulk and tail effective sample sizes of the discrete ``draws`` (rows ordered sweep by sweep), computed on the
        indicator I(x = k) of every category k (whose mean estimates P(k | e)): the maximum R-hat and the minimum effective sample sizes.
        Returns NaN as ``_split_rhat`` and ``_mcmc_effective_sample_size``, or if no indicator varies (R-hat).
        """
        indicators = [
            (draws.to_numpy() == category).astype(float).reshape(n_kept, n_chains)
            for category in categories
        ]
        rhats = [cls._split_rhat(indicator) for indicator in indicators]
        rhat = np.nan if np.all(np.isnan(rhats)) else float(np.nanmax(rhats))
        # The rank normalization of a binary indicator is affine, so its bulk ESS is also the ESS of the probability estimate
        ess = min(
            cls._mcmc_effective_sample_size(indicator) for indicator in indicators
        )
        return rhat, ess, ess

    def _infer_gibbs(
        self,
        evidence: dict[str, float],
        n_samples: int,
        n_chains: int,
        burn_in: int,
        thinning: int,
        seed: int,
        max_rejection_tries: int,
        rao_blackwellize: bool = True,
        block_moves: bool = True,
        checkpoints: list[int] | None = None,
        checkpoint_callback: Callable[[int], dict] | None = None,
    ) -> dict[str, dict]:
        """
        Performs collapsed (Rao-Blackwellized) Gibbs sampling inference on the Bayesian network using the provided evidence.
        As in ``_infer_lw``, only the CKDE and discrete nodes and their ancestors S are sampled: the remaining LinearGaussian nodes R are integrated out, so the chains target p(S | e) ∝ p(S, e_S) p(e_R | S), and R is finally replaced by its exact CLG posterior p(R | S, e).
        Each unobserved node X of S is sampled from its full conditional p(x | .) ∝ p(x | Pa(x)) prod_{c in S} p(c | Pa(c)) p(e_R | S):
            - For a continuous X, p(x | Pa(x)) is a Gaussian mixture (CKDE kernels, or one component for LinearGaussian CPDs), and multiplying it by the LinearGaussian children in S and by p(e_R | S) (both Gaussian in x) keeps it a Gaussian mixture, which is sampled exactly.
              CKDE children have no closed form, so they are handled by rejection sampling using the bound p(c | .) <= 1 / sqrt(2 pi s2_c).
              Chains not accepted after ``max_rejection_tries`` rounds take one Metropolis-Hastings step with the same proposal, which still leaves the full conditional invariant.
              The CPDs with discrete parents (HCKDE, CLinearGaussianCPD) are non-hybrid given the current discrete values, so the chains are grouped by them.
            - For a discrete X (e.g., the class label of a classifier), the full conditional is evaluated on every category and sampled exactly (see ``_gibbs_update_discrete``).
        ``n_chains`` independent chains are run in batch. Integrating R out avoids the slow mixing of Gibbs sampling between strongly dependent nodes of S and R.
        Args:
            evidence (dict[str, float]): A dictionary mapping node names to their observed values (categories for the discrete nodes).
            n_samples (int): The total number of samples (over all chains) to keep after burn-in and thinning.
            n_chains (int): The number of independent chains run in parallel.
            burn_in (int): The number of initial sweeps discarded in each chain.
            thinning (int): Keep one sweep every ``thinning`` sweeps after burn-in.
            seed (int): The random seed for reproducibility.
            max_rejection_tries (int): Maximum rejection sampling rounds per update before falling back to Metropolis-Hastings.
            rao_blackwellize (bool, optional): If False, plain (standard) Gibbs sampling: every node is sampled (S = X, R = ∅) with single-site
                updates only, i.e. without the block moves of the discrete nodes. Defaults to True.
            block_moves (bool, optional): If False, the block moves of the discrete nodes are disabled. Defaults to True.
            checkpoints (list[int] | None, optional): Numbers of samples N_k at which the results are also computed, as if the chains had
                stopped there: since the chains are the same, they equal the results of separate runs with ``n_samples=N_k`` and the same
                seed, so one run gives the results of several sample sizes. The chains run up to the largest of ``n_samples`` and the
                checkpoints. ``infer_dict["checkpoints"][N_k]`` holds ``parameters`` (as in the returned dict) and ``runtime``, the seconds of
                a separate run: the time since the start of this call, without the time spent computing the results of earlier
                checkpoints. Defaults to None.
            checkpoint_callback (Callable[[int], dict] | None, optional): Called with N_k when the chains reach each checkpoint, before its
                results are computed; the dict it returns is stored as ``infer_dict["checkpoints"][N_k]["callback"]``. Defaults to None.
        Returns:
            dict[str, dict]: The inference results (see ``infer``). The parameters include the (uniform) weights and:
                - ``exact_rate`` (per sampled node): the fraction of exact draws from the full conditional.
                - ``acceptance_rate`` (per sampled node): the fraction of updates that changed the value.
                - ``rhat`` (per non-evidence node): the rank-normalized split-R-hat over the chains of the returned values (posterior means for the Rao-Blackwellized
                  nodes). Values above ~1.01-1.05 mean that the chains have not converged or are too short for their autocorrelation (increase ``burn_in`` or the
                  draws per chain, i.e. ``n_samples / n_chains``).
                - ``effective_sample_size`` (per non-evidence node): the bulk effective sample size of the returned values. Much smaller than ``n_samples`` means
                  highly autocorrelated chains (increase ``n_samples`` or ``thinning``).
                - ``tail_effective_sample_size`` (per non-evidence node): the effective sample size of the 5% and 95% quantile estimates.
              For discrete nodes, the diagnostics are computed on the indicators of their categories (see ``_discrete_diagnostics``).
            The diagnostics are NaN with fewer than 4 kept sweeps per chain (and R-hat with fewer than 2 chains or constant values).
            A RuntimeWarning is emitted if any R-hat exceeds ``MAX_RHAT`` or any bulk effective sample size is below ``MIN_EFFECTIVE_SAMPLE_SIZE``.
        """
        start = time.perf_counter()
        rng = np.random.default_rng(seed)

        def _next_seed() -> int:
            return int(rng.integers(2**31 - 1))

        topo_order = list(self.graph().topological_sort())
        # Only the ancestor-closed set S of CKDE and discrete nodes and their ancestors is sampled, the rest is integrated out.
        sampled = self._sampled_nodes(rao_blackwellize)
        sampled_order = [node for node in topo_order if node in sampled]
        free_nodes = [node for node in sampled_order if node not in evidence]
        # Children outside S are integrated out, and their evidence enters through p(e_R | S)
        context = self._gibbs_context(sampled, evidence)
        if not rao_blackwellize or not block_moves:
            # Standard Gibbs sampling (or the ablation without block moves): single-site updates only
            context["blocks"], context["block_scores"] = {}, {}
        discrete_nodes = context["discrete"]
        infer_dict = {
            "structure": self.arcs(),
            "evidence": dict(evidence),
            "method": "gibbs",
            "rao_blackwellize": rao_blackwellize,
            "block_moves": block_moves,
            "parameters": {},
        }

        # Initialize the chains by forward sampling S (ancestor-closed) with the evidence clamped.
        state = pd.DataFrame(index=np.arange(n_chains))
        for node in sampled_order:
            if node in evidence:
                state[node] = self._evidence_column(node, evidence[node], n_chains)
                continue
            values = (
                self.cpd(node)
                .sample(n_chains, self._parent_values(node, state), seed=_next_seed())
                .to_pandas()
            )
            state[node] = (
                pd.Categorical(
                    values.astype(str), categories=context["categories"][node]
                )
                if node in discrete_nodes
                else values.to_numpy(dtype=float)
            )

        checkpoints = sorted(set(checkpoints or []))
        n_samples = max([n_samples, *checkpoints])
        n_kept_sweeps = int(np.ceil(n_samples / n_chains))
        n_sweeps = burn_in + n_kept_sweeps * thinning
        # Checkpoints by number of kept sweeps (several numbers of samples can share one)
        checkpoint_sweeps = {}
        for n_checkpoint in checkpoints:
            checkpoint_sweeps.setdefault(
                int(np.ceil(n_checkpoint / n_chains)), []
            ).append(n_checkpoint)
        exact = {node: 0 for node in free_nodes}
        changed = {node: 0 for node in free_nodes}
        block_accepted = {node: 0 for node in context["blocks"]}
        kept_states = []
        results_time = 0.0
        checkpoint_results = {}

        for sweep in range(n_sweeps):
            for node in free_nodes:
                if node in discrete_nodes:
                    new_values, n_exact, n_changed = self._gibbs_update_discrete(
                        node, state, context, rng
                    )
                else:
                    new_values, n_exact, n_changed = self._gibbs_update_continuous(
                        node, state, context, rng, max_rejection_tries
                    )
                state[node] = new_values
                exact[node] += n_exact
                changed[node] += n_changed
                if node in context["blocks"]:
                    block_accepted[node] += self._gibbs_block_update(
                        node, state, context, rng
                    )

            if sweep >= burn_in and (sweep - burn_in) % thinning == thinning - 1:
                kept_states.append(state.copy())
                for n_checkpoint in checkpoint_sweeps.get(len(kept_states), []):
                    callback = (
                        checkpoint_callback(n_checkpoint) if checkpoint_callback else {}
                    )
                    results_start = time.perf_counter()
                    parameters = self._gibbs_results(
                        kept_states,
                        n_checkpoint,
                        n_chains,
                        sweep + 1,
                        exact,
                        changed,
                        block_accepted,
                        evidence,
                        sampled,
                        sampled_order,
                        topo_order,
                        context,
                        free_nodes,
                        warn=False,
                    )
                    results_end = time.perf_counter()
                    checkpoint_results[n_checkpoint] = {
                        "parameters": parameters,
                        # As a separate run: sampling up to here plus the results of this checkpoint only
                        "runtime": results_end - start - results_time,
                        "callback": callback,
                    }
                    results_time += results_end - results_start

        infer_dict["parameters"] = self._gibbs_results(
            kept_states,
            n_samples,
            n_chains,
            n_sweeps,
            exact,
            changed,
            block_accepted,
            evidence,
            sampled,
            sampled_order,
            topo_order,
            context,
            free_nodes,
        )
        if checkpoints:
            infer_dict["checkpoints"] = checkpoint_results
        return infer_dict

    def _gibbs_results(
        self,
        kept_states: list[pd.DataFrame],
        n_samples: int,
        n_chains: int,
        n_sweeps: int,
        exact: dict[str, int],
        changed: dict[str, int],
        block_accepted: dict[str, int],
        evidence: dict,
        sampled: set[str],
        sampled_order: list[str],
        topo_order: list[str],
        context: dict,
        free_nodes: list[str],
        warn: bool = True,
    ) -> dict:
        """Parameters of the Gibbs sampling results (see ``_infer_gibbs``) from the sweeps kept so far.

        Args:
            kept_states: The kept sweeps, each with one row per chain.
            n_samples: Number of samples to return (the first ones, sweep by sweep).
            n_chains: Number of chains.
            n_sweeps: Sweeps run so far (including burn-in), for the rates.
            exact: Exact draws per node so far.
            changed: Updates that changed the value per node so far.
            block_accepted: Accepted block moves per node so far.
            evidence: The evidence.
            sampled: The sampled nodes S.
            sampled_order: S in topological order.
            topo_order: All nodes in topological order.
            context: The Gibbs context (``_gibbs_context``).
            free_nodes: The unobserved nodes of S.
            warn: Whether to warn about the convergence diagnostics.

        Returns:
            dict: The parameters of the inference results.
        """
        discrete_nodes = context["discrete"]
        # The chains sample p(S | e), so the Rao-Blackwellized nodes only need p(R | S, e) and the evidence likelihood is not a weight.
        all_assignments = pd.concat(kept_states, ignore_index=True)[sampled_order]
        _, all_assignments, posterior_std = self._rao_blackwellize_clg(
            all_assignments, evidence, sampled
        )
        all_assignments = all_assignments[topo_order]

        # Convergence diagnostics of the returned values (posterior means for the Rao-Blackwellized nodes) on all the kept
        # sweeps, whose rows are ordered sweep by sweep, i.e. (n_kept_sweeps, n_chains) per node
        n_kept = len(kept_states)
        query_nodes = [node for node in topo_order if node not in evidence]
        assignments = all_assignments.iloc[:n_samples].reset_index(drop=True)
        # The per-row posterior std (discrete parents of R) must match the returned rows
        for node, std in posterior_std.items():
            if isinstance(std, np.ndarray):
                std = std[: len(assignments)]
                posterior_std[node] = float(std[0]) if np.all(std == std[0]) else std
        # Only the first n_samples draws are returned, so the effective sample sizes are scaled accordingly
        kept_fraction = len(assignments) / len(all_assignments)
        rhat, effective_sample_size, tail_effective_sample_size = {}, {}, {}
        for node in query_nodes:
            if node in discrete_nodes:
                node_rhat, node_ess, node_tail_ess = self._discrete_diagnostics(
                    all_assignments[node], context["categories"][node], n_kept, n_chains
                )
            else:
                draws = (
                    all_assignments[node]
                    .to_numpy(dtype=float)
                    .reshape(n_kept, n_chains)
                )
                node_rhat = self._split_rhat(draws)
                node_ess = self._mcmc_effective_sample_size(draws)
                node_tail_ess = self._tail_effective_sample_size(draws)
            rhat[node] = node_rhat
            effective_sample_size[node] = kept_fraction * node_ess
            tail_effective_sample_size[node] = kept_fraction * node_tail_ess
        # Without free sampled nodes every row is the exact posterior, so there is nothing to diagnose
        if warn and len(free_nodes) > 0:
            self._warn_diagnostics(rhat, effective_sample_size)

        # MCMC samples are equally weighted.
        weights = np.full(len(assignments), 1.0 / len(assignments))
        return {
            "weights": weights,
            "assignments": assignments,
            "posterior_std": posterior_std,
            "exact_rate": {
                node: exact[node] / (n_sweeps * n_chains) for node in free_nodes
            },
            "acceptance_rate": {
                node: changed[node] / (n_sweeps * n_chains) for node in free_nodes
            },
            "block_acceptance_rate": {
                node: block_accepted[node] / (n_sweeps * n_chains)
                for node in block_accepted
            },
            "rhat": rhat,
            "effective_sample_size": effective_sample_size,
            "tail_effective_sample_size": tail_effective_sample_size,
        }
