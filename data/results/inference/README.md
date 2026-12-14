# Inference experiment results

Configuration, tables and figures of the experiments of the article on Rao–Blackwellized inference in semiparametric Bayesian networks (`sections/04-results.tex`).

- `src/experiments/inference/run.py` writes the raw results.
- `src/experiments/inference/analysis.py` builds the tables and figures from them.
- `scripts/run-inference-experiments.sh` runs both, with logs in `logs/inference/`.

```
inference/
├── E1/ E2/ E3/ E4/ E5/ E7/      full runs
└── quick/E1/ … quick/E7/ †      smoke runs (--quick): same layout, tiny sizes
```

The quick runs have 1 network or dataset per configuration and 2 repetitions. They only check that the pipeline works, so no conclusions should be drawn from them.

## What is in the repository

The repository only has the files that support the article, to keep it small. The rest are written when the experiments are run, and `.gitignore` excludes them. They are marked with † below.

| In the repository | Not in the repository (†) |
|---|---|
| `config.json` of each experiment | Raw results and their inputs: `results.csv`, `networks.csv`, `tasks.jsonl`, `references.jsonl` and `units/` |
| Tables as `.csv` | Tables as `.tex`, and the E7 tests per missing rate (`E7_<metric>_rate<r>_*`) and with the unclipped log-loss (`E7_log_loss_ranking`, `E7_log_loss_friedman`) |
| The six figures of the article as `.png`: `E2_rmse_vs_time`, `E3_regimes`, `E5_time_per_sample`, `E7_missing_rate`, `E7_log_loss_clipped_cd_diagram` and `E7_prob_error_cd_diagram` | The other figures, and all the figures as `.pdf` |
| | The smoke runs (`quick/`) |

- `E2_task_summary.csv` and `E6_task_summary.csv` have the error of each task, method and number of samples, so the comparisons of these experiments can be checked without the raw results.
- To get the missing files, run the experiments with `run.py` and the settings in `args` of `config.json`, and then `analysis.py`. The analysis needs the raw results, so it cannot be run from the repository alone.

## What each experiment is

| Folder | Experiment | Unit (one folder in `units/`) |
|---|---|---|
| `E1` | Correctness against exact or grid references (appendix) | A Gaussian BN, a small SPBN or a two-node network |
| `E2` | Main comparison at a fixed budget: RB-LW vs LW, RB-GS vs GS | A base synthetic SPBN |
| `E3` | Regimes in which Rao–Blackwellization helps, one factor at a time | An SPBN for one factor level (`base_<i>` units are shared by all factors) |
| `E4` | Ablations: weights vs mixture estimator, block moves, rejection rounds | An SPBN for one ablation |
| `E5` | Scalability: setup time and time per sample (appendix) | An SPBN for one factor level |
| `E7` | SPBN classifiers with missing features vs imputation | A dataset × classifier (SP-NB, SP-TAN, SP-BAN) |

## Layout of an experiment folder

```
E<k>/
├── config.json          arguments of the run and the specification of every unit
├── networks.csv †       one row per unit
├── tasks.jsonl †        one record per task
├── references.jsonl †   one record per task
├── results.csv †        one row per run
├── units/<unit_id>/ †   the same files for each unit, plus its network and markers
├── tables/              written by the analysis (.csv and booktabs .tex †)
└── figures/             written by the analysis (.png and .pdf †)
```

The four top-level data files concatenate the files of the units. They are rewritten after each stage, from the units of the current configuration only.

### `config.json`

- `args`: every command-line argument of the run (sample sizes, repetitions, reference sizes, Gibbs settings, workers, seed, …).
- `units`: the full specification of each unit (generator configuration, evidence settings, methods, sample sizes, seeds).

### `units/<unit_id>/` †

Each unit is independent and is written as its stages finish, so a relaunched run skips finished units.

| File | Written by | Contents |
|---|---|---|
| `network.pkl` | reference stage | The fitted network or classifier, loaded by the timed stage |
| `network.json` | both stages | The unit's row of `networks.csv` (the timed stage adds the device) |
| `train_features.csv` | reference stage (E7) | Training features, used to fit the imputers |
| `test_rows.csv` | reference stage (E7) | The test instances whose features are removed |
| `tasks.jsonl`, `references.jsonl` | reference stage | The unit's tasks and references |
| `results_gpu.csv`, `results_cpu.csv` | timed stage | Runs of the LW family (GPU worker) and of the Gibbs family and imputation (CPU worker); the two parts run at the same time |
| `timing_gpu.json`, `timing_cpu.json` | timed stage | GPU and cores of the worker of each part |
| `results.csv` | timed stage | The unit's runs (both parts concatenated) |
| `references_done` | reference stage | Empty marker: the references are complete |
| `done_gpu`, `done_cpu` | timed stage | Empty markers: each part is finished |
| `done` | timed stage | Empty marker: the unit is finished |

Units of the quick runs made before the stages were split have no `network.pkl` or `references_done`.

### `networks.csv` † (one row per unit)

| Column | Meaning |
|---|---|
| `unit_id`, `kind` | Unit and its type (`synthetic`, `gaussian`, `classifier`, …) |
| `factor`, `level` | Factor varied in the unit and its value (`base` for the base configuration) |
| `n_nodes`, `n_arcs` | Variables and arcs of the network |
| `n_discrete`, `n_ckde`, `n_clg` | Variables of each CPD type |
| `n_sampled`, `n_rb` | \|S\| (sampled) and \|R\| (CLG variables integrated out) |
| `frac_rb` | \|R\|/n |
| `n_delta` | δ, number of configurations of the discrete parents of R |
| `mean_ckde_size` | Mean number of kernels (training rows) per CKDE |
| `config_*` | Generator settings of the synthetic SPBN |
| `network_seed` | Seed of the generator |
| `device`, `device_id`, `cpu_cores` | GPU name, GPU identifier and pinned CPU cores of the timed runs |
| `gpu_runs_*`, `cpu_runs_*` | The same for each part of the timed stage |
| `dataset`, `model` (E7) | Dataset and classifier |

### `tasks.jsonl` † (one record per task)

| Field | Meaning |
|---|---|
| `task_id` | `<unit_id>/<query type>_<index>` (E7: `<unit_id>/<missing rate>/<test row>`) |
| `query` | Queried variable |
| `query_type` | `clg` (a CLG variable of R), `s_continuous` (a continuous variable of S), `discrete` |
| `evidence` | Observed variables and their values |
| `factors` | Task descriptors: `n_evidence`, `evidence_location`, `rarity`, `n_evidence_S`, `n_evidence_R`, `n_unobserved_rb_ancestors` (E7: `missing_rate`, `n_missing`, `test_row`) |
| `true_value` | True class of the test instance (E7 only) |

### `references.jsonl` † (one record per task)

The reference posterior against which every method is scored. It never uses the Rao–Blackwellized methods.

| Field | Meaning |
|---|---|
| `method` | `exact` (closed-form Gaussian), `grid` (numerical integration), `lw`, `lw+gibbs`, `lw+stratified` (LW checked against Gibbs or stratified LW), `stratified_lw` (E7) |
| `ok` | Whether the task passed the reference check; tasks with `ok = false` are excluded from the results |
| `message` | Why the task was discarded (low ESS, Gibbs not converged, disagreement) |
| `mean`, `std` | Reference mean and standard deviation (continuous queries) |
| `grid`, `cdf` | Reference CDF on a 1024-point grid, used for the W1 error |
| `probabilities` | Reference class probabilities (discrete queries) |
| `mcse` | Monte Carlo standard error of the reference |
| `effective_sample_size` | ESS of the reference |

### `results.csv` † (one row per task × method × N × repetition)

Columns that do not apply to a row are empty, e.g., `w1` for discrete queries or `rhat` for LW.

**Identification and task description.**
- The `task_id`, `query`, `query_type` and task `factors` columns are copied from `tasks.jsonl`.
- `unit_id` is the statistical unit of the tests, except in E6 and E7, where the unit is the dataset because the classifiers of a dataset are not independent.
- The network columns (`n_nodes`, `n_rb`, `frac_rb`, `n_delta`, `mean_ckde_size`) are copied from `networks.csv`.
- Experiment-specific columns:

| Column | Meaning |
|---|---|
| `reference_method` | `method` of the reference |
| `reference_max_probability` | Largest reference class probability; above 0.99 the task is near-certain and is reported apart |
| `check` (E1) | `gaussian`, `grid`, `two_node_clg`, `two_node_ckde` |
| `factor`, `level` (E2, E3, E5) | Factor and level of the unit |
| `ablation` (E4) | `decomposition`, `block_moves`, `rejection` |

**Run settings and cost.**

| Column | Meaning |
|---|---|
| `method` | `LW`, `RBLW`, `GS`, `RBGS`, ablation variants (`RBLW-KDE`, `RBGS-noblock`, `RBGS-rej<N_rej>`), E7 baselines (`MeanImpute`, `kNNImpute`) |
| `n_samples` | N: weighted samples (LW family) or retained draws (Gibbs family); 0 for imputation |
| `seed` | Repetition index; the same for every method (common random numbers) |
| `runtime` | Wall-clock seconds of the inference call |
| `kernel_evaluations` | CKDE kernel evaluations (hardware-independent cost) |

**Estimates and errors.**

| Column | Meaning |
|---|---|
| `mean`, `std` | Estimated posterior mean and standard deviation |
| `bandwidth` | KDE bandwidth for queries in S (empty for CLG queries, which use the Gaussian mixture) |
| `err_mean` | (mean − mean\*)/σ\* |
| `err_std` | (std − σ\*)/σ\* |
| `w1` | Wasserstein-1 distance to the reference CDF, divided by σ\* |
| `probabilities` | Estimated class probabilities (JSON) |
| `prob_error` | max over classes of \|P̂ − P\*\| |

**Sampler diagnostics.**

| Column | Meaning |
|---|---|
| `n_eff` | LW family: 1/Σw² of the normalized weights; Gibbs family: bulk ESS of the query |
| `log_evidence` | LW estimate of log f(e) |
| `rhat`, `tail_ess` | Rank-normalized split R̂ and tail ESS of the query (Gibbs) |
| `max_rhat` | Worst R̂ over all sampled variables (Gibbs) |
| `mean_exact_rate` | Fraction of updates done by exact rejection sampling instead of the Metropolis–Hastings fallback (Gibbs) |
| `mean_acceptance_rate` | Metropolis–Hastings acceptance rate (Gibbs) |
| `mean_block_acceptance_rate` | Acceptance rate of the block moves of the discrete variables (RB-GS) |

**E7 only.**

| Column | Meaning |
|---|---|
| `dataset`, `model`, `true_label` | Dataset, classifier and true class |
| `missing_rate`, `n_missing` | MCAR rate and number of features removed |
| `log_loss` | −log P̂(true class) |
| `brier` | Σ_c (P̂(c) − 1[c = true])² |
| `correct` | 1 if the most probable class is the true one |
| `prob_error` | Error against the classifier's exact class posterior given the observed features |

## Tables (`tables/`, written by the analysis)

Every table is written as `.csv`. The ones for the article are also written as booktabs `.tex` †.

All the statistics use one value per unit (the SPBN, or the dataset in E6): the median over its tasks of the RMSE over repetitions.
- **Relative reduction:** (RMSE_baseline − RMSE_RB)/RMSE_baseline.
- **Wilcoxon tests:** signed-rank, with Holm correction.
- **CIs:** bootstrap 95%.

| Table | Experiments | Contents |
|---|---|---|
| `<E>_reference_check` | all but E5 | Per configuration and query type: tasks, kept, discarded for low ESS / non-converged check / disagreement / failure, near-certain, fraction discarded |
| `E1_errors` | E1 | Median RMSE and W1 per check, query type, method and N |
| `E1_convergence_slopes` | E1 | Slope of log RMSE vs log N (≈ −1/2 for a consistent estimator), and whether the method is exact |
| `E2_task_summary` | E2 | Per task, method and N: RMSE with its MCSE, runtime, W1, n_eff, kernel evaluations, diagnostics |
| `E2_paired_tests` | E2 | Per pair and query type, at equal N and at equal time: units, median reduction with CI, fraction of units improved, p-value, Holm p-value. The equal-time comparison at the largest common budget is the primary endpoint, with its own Holm correction |
| `E2_paired_tests_without_near_certain` | E2 | The same tests without the near-certain discrete tasks (only if there are any) |
| `E2_paired_tests_without_burn_in` | E2 | The tests of GS and RBGS at equal time, with the estimated time of the kept sweeps instead of the runtime |
| `E2_time_to_epsilon` | E2 | Per pair: tasks reaching RMSE ε, median RB/baseline time ratio, fraction faster |
| `E2_diagnostics` | E2 | Per method, query type and N: n_eff/N, ESS per second, R̂, exact and acceptance rates |
| `<E>_convergence` | E2, E6 | Per query type and Gibbs sampler, with the largest N: R̂ of the query over the runs, fraction below 1.01, n_eff/N and rates |
| `<E>_paired_tests_w1`, `<E>_paired_tests_error_std` | E2, E6 | The paired tests with W1 and with the standard deviation of the error over the repetitions |
| `E3_regimes` | E3 | Per factor, level, query type and pair: tasks, the equal-N and equal-time tests, and n_eff/N of LW and RB-LW |
| `E4_decomposition`, `E4_block_moves`, `E4_rejection` | E4 | Per variant and N: RMSE, runtime and ESS per second; also W1 and the RMSE relative to LW (decomposition), or R̂ and the exact, acceptance and block acceptance rates (block moves, rejection) |
| `E5_costs` | E5 | Per factor level and method: setup time a and time per sample b of runtime(N) = a + bN, kernel evaluations per sample |
| `E5_slopes` | E5 | Log-log slope of b vs each numeric factor |
| `E7_classification` | E7 | Per dataset, model, missing rate and method: log-loss, Brier, accuracy, probability error, runtime |
| `E7_overall` | E7 | The same per missing rate and method |
| `E7_<metric>_ranking.csv` | E7 | Mean of the metric per dataset (rows) and method (columns), the input of the Friedman test; `<metric>` is `log_loss` †, `log_loss_clipped` or `prob_error` |
| `E7_<metric>_friedman.csv` | E7 | Friedman statistic, p-value and number of blocks (datasets) |
| `E7_<metric>_rate<r>_*` † | E7 | The same ranking and test for missing rate r only |

## Figures (`figures/`, written by the analysis)

| Figure | Contents |
|---|---|
| `E1_rmse_vs_n`, `E2_rmse_vs_n`, `E4_<ablation>_rmse_vs_n` † | Median RMSE over the tasks (IQR band) vs N, log-log, one panel per query type |
| `E2_rmse_vs_time` | The same vs runtime |
| `E3_regimes` | Relative RMSE reduction (one row per query type) and n_eff/N (bottom row) vs each factor |
| `E5_time_per_sample` | Time per sample vs each factor |
| `E7_missing_rate` | Metrics vs the missing rate |
| `E7_<metric>_cd_diagram.png` (also `_rate<r>` †) | Critical difference diagram of the Friedman test |
