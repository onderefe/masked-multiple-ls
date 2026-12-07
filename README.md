# masked-multiple-ls

MATLAB code and raw results for the paper

> *Shared Coefficients and Dataset-Specific Binary Masks: Identifiability, Certified Optimization, and a Reproducible Benchmark* (under review).

## The problem

The problem is masked binary least squares with a shared coefficient vector:

```
min over M in {0,1}^(L x p), x in R^p:   J(M,x) = (1/N) * sum_l || b_l - A (m_l .* x) ||^2
```

Here `A` (N x p) is known, and `b_l` (l = 1..L) are the datasets. `m_l` is the binary mask of dataset l, and `x` is the coefficient vector shared by all datasets.

## Contents

```
matlab/        code (all functions; run from this folder)
results/       raw results of the main experiments E1-E5
results_v4/    BEB re-runs with the final bound and validation
results_v4m/   E1-E5 with the final BEB entries (used for the paper)
results_v5/    E2 with equal time budgets for all methods
results_v6/    Theorem 3 sharpness, finite-L simulation, noise margin
```

The suffixes `_v4`, `_v5` and `_v6` refer to revision stages of the manuscript. The paper uses the files listed in the table below.

### Main files in `matlab/`

| File | Purpose |
|---|---|
| `mbls.m` | Methods: least-squares relaxation (LSR), alternating least squares (ALS/ILSE), branch-estimate-bound (BEB), MILP outer approximation (MILP-OA), PSO, GA-MI |
| `ga_hizli.m` | Vectorized two-stage hybrid GA (HGA and corrected HGA-R) |
| `runall.m`, `runall_names.m` | Runs every method on one instance and collects the metrics |
| `experiments.m` | Experiments E1-E5 |
| `beb_v4.m`, `merge_v4.m` | BEB with the final bound; merge into `results_v4m` |
| `e2fair_v5.m` | E2 with equal wall-clock budgets |
| `part3_v6.m` | Theorem 3 sharpness, finite L, noise margin, exact identifiability decision |
| `make_outputs.m`, `analyze_v4.m`, `analyze_v5.m`, `report_v6.m` | Figures, tables and summary numbers |
| `validate.m`, `validate_v4.m` | BEB and MILP-OA against exhaustive search on small instances |

## Requirements

- MATLAB R2022a or later (`pagemldivide`). Tested with R2023a on Windows.
- Toolboxes:

  | Toolbox | Needed for |
  |---|---|
  | Parallel Computing Toolbox | `parfor` in the experiment scripts; 2 workers were used |
  | Optimization Toolbox | MILP-OA (`intlinprog`) |
  | Global Optimization Toolbox | GA-MI (`ga`) |

  The output scripts (`make_outputs`, `analyze_*`, `report_v6`) need no toolbox.

## Reproducing the figures and tables from the saved results (a few minutes)

From the `matlab/` folder:

```matlab
merge_v4;                    % results + results_v4 -> results_v4m
make_outputs('results_v4m'); % figs_v4m/, tables_v4m/
analyze_v4;                  % tables_v4/summary_v4.txt
analyze_v5;                  % tables_v5/
report_v6;                   % figs_v6/, tables_v6/
```

We ran these commands on a clean copy of this repository. All regenerated tables and summary files matched the files used in the manuscript.

| Paper | Produced by | File |
|---|---|---|
| Table II | `make_outputs('results_v4m')` | `tables_v4m/tab_e1.tex` |
| Tables III, IV | `analyze_v5` | `tables_v5/tab_e2_v5.tex`, `tab_e2meta_v5.tex` |
| Table V, numbers in Sec. V-D to V-F | `report_v6` | `tables_v6/summary_v6.txt` |
| Figs. 1, 2, 3, 6 | `make_outputs('results_v4m')` | `figs_v4m/fig_fits`, `fig_excess`, `fig_scaling`, `fig_sources` |
| Figs. 4, 5, 7 | `report_v6` | `figs_v6/fig_identifiability`, `fig_finite`, `fig_margin` |

Table I is text only.

## Re-running the experiments

Each script takes a flag. `true` runs a short smoke test, which writes to `*_quick` folders. `false` runs the full experiment.

| Step | Command | Time (2 workers) |
|---|---|---|
| 1 | `experiments(false)` | about 2 h |
| 2 | `beb_v4(false)`, then `validate_v4` | about 2.5 h |
| 3 | `merge_v4` | seconds |
| 4 | `e2fair_v5(false)` | about 4 h |
| 5 | `part3_v6('sharp',false)` | about 11 min |
|   | `part3_v6('finite',false)` | about 37 min |
|   | `part3_v6('margin',false)` | under 1 min |
|   | `part3_v6('exact',false)` | about 6 min; must run after `sharp` and `finite` |
| 6 | The output commands above | minutes |

All instances are generated from fixed seeds, given in the scripts. Several methods (BEB, MILP-OA, PSO, GA-MI, HGA) stop at a wall-clock time limit. A full re-run on another machine can therefore give slightly different costs, certificates and times. Instance-generation results do not depend on timing: E4 and the Theorem 3 and finite-L simulations.

## License

MIT; see `LICENSE`.
