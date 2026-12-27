# peekguard

[![CI](https://github.com/Raghu3696/peekguard/actions/workflows/ci.yml/badge.svg)](https://github.com/Raghu3696/peekguard/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
![Typed](https://img.shields.io/badge/typing-mypy%20strict-informational)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Statistically rigorous release gates for ML model and feature rollouts.**
Check your canary or A/B test as often as you like, from a cron job or every CI run, and still trust the verdict.

```console
$ peekguard analyze --config experiment.yaml --data exposures.csv
decision   SHIP (exit code 0)
```

## The problem: peeking

Teams ship models behind canaries and A/B tests, then check the dashboard every few hours and stop as soon as the result looks significant. A classical z-test or t-test is only valid if you look **once**, at a sample size fixed in advance. Check it repeatedly and the false-positive rate climbs far above the 5% you think you have:

![False-positive rate vs. number of looks](docs/peeking.png)

The chart shows 4,000 simulated A/A tests per point, where the treatment has no effect at all. Checked at 100 points in time, a 5% z-test "finds" an effect 39% of the time. peekguard stays under 5% however often you look. To reproduce it, run `peekguard simulate` or `python examples/plot_peeking.py`.

peekguard uses **always-valid inference**: the mixture sequential probability ratio test (mSPRT) and the confidence sequences it implies. The guarantee holds simultaneously at every sample size, so stopping the moment the evidence is conclusive is legitimate, not p-hacking.

## Features

- **Always-valid intervals and p-values** (normal-mixture mSPRT), auto-tuned to be tightest at your planned sample size.
- **A release decision, not just statistics**: `SHIP`, `CONTINUE`, `ROLLBACK`, `INCONCLUSIVE` or `INVALID`, each with a **distinct exit code** for CI pipelines.
- **Primary metrics and guardrails.** Primaries must improve. Guardrails must not degrade beyond a tolerance you set ("latency may not regress more than 3%").
- **Mean and ratio metrics** (e.g. revenue per session) with delta-method variances, on an absolute or relative scale.
- **CUPED variance reduction** using pre-experiment covariates.
- **Sample ratio mismatch (SRM) detection.** Broken assignment or logging invalidates the run before any metric is trusted.
- **Family-wise error control** across metrics (Bonferroni).
- **`replay`** re-runs the analysis over time to show when a scheduled job would have stopped.
- Reports as **terminal text, Markdown** (for `$GITHUB_STEP_SUMMARY` or PR comments) **or JSON**.
- Strict config validation: a typo such as `tolerence` is an error, not a silent default.
- Small dependency footprint (NumPy, SciPy, pandas, PyYAML), fully typed (`mypy --strict`), more than 200 tests including Monte Carlo checks of the statistical guarantees.

## Installation

```bash
pip install "git+https://github.com/Raghu3696/peekguard.git"
# or, for development
git clone https://github.com/Raghu3696/peekguard.git && cd peekguard
pip install -e ".[dev]"
```

Requires Python 3.10+. To read Parquet files, install the `parquet` extra:
`pip install "peekguard[parquet] @ git+https://github.com/Raghu3696/peekguard.git"`.

## Quickstart

The repository ships a realistic example: a new ranking model canaried against the current one, with 40,000 users.

```bash
peekguard analyze --config examples/canary.yaml --data examples/good_canary.csv.gz
```

```text
decision   SHIP (exit code 0)
reason     all primary metrics improved and all guardrails are within tolerance
sample     40,000 of 50,000 planned units (control 20,112 / treatment 19,888)
SRM check  ok (p = 0.263, threshold 0.001)

metric               role       effect   always-valid CI (98.8%)  p-value  verdict            notes
-------------------  ---------  -------  -----------------------  -------  -----------------  ------------------
conversion           primary    +7.68%   [+0.46%, +14.89%]        0.0060   WIN                CUPED variance -4%
latency              guardrail  +1.43%   [+0.53%, +2.34%]         <0.0001  PASS (tol 3.00%)
error_rate           guardrail  -0.14%   [-8.10%, +7.83%]         1.0000   PASS (tol 15.00%)
revenue_per_session  guardrail  +10.67%  [+1.37%, +19.98%]        0.0022   PASS (tol 5.00%)
```

Latency got 1.4% worse. The always-valid interval rules out a regression of 3% or more, so the guardrail passes.

The second dataset has the same conversion lift but an 8% latency regression:

```bash
peekguard analyze -c examples/canary.yaml -d examples/bad_canary.csv.gz   # ROLLBACK, exit code 20
peekguard replay  -c examples/canary.yaml -d examples/bad_canary.csv.gz --looks 14
```

```text
look  units   decision  conversion  latency  error_rate  revenue_per_session
----  ------  --------  ----------  -------  ----------  -------------------
1     2,858   CONTINUE  pending     pending  pending     pending
2     5,715   ROLLBACK  pending     fail     pending     pending
...
first terminal decision: ROLLBACK at look 2 after 5,715 units (11% of the planned sample)
```

A gate that checks continuously would have pulled the bad model after **11% of the planned traffic**. A fixed-horizon test would have exposed every planned user to the regression before it was allowed to decide.

## Configuration

```yaml
experiment:
  name: ranker-v2-canary
  variant_column: variant          # column holding the arm label
  control: control
  treatment: treatment
  allocation: {control: 0.5, treatment: 0.5}   # expected split, for SRM detection
  unit_column: user_id             # optional: rejects duplicate units
  timestamp_column: exposed_at     # optional: required by `replay`

analysis:
  alpha: 0.05                      # family-wise error rate
  correction: bonferroni           # or: none
  srm_alpha: 0.001
  planned_sample_size: 50000       # total units across both arms
  min_sample_size: 1000            # never decide on fewer units

metrics:
  - name: conversion
    role: primary                  # primary | guardrail
    type: mean                     # mean | ratio
    column: converted
    covariate: pre_orders          # optional CUPED covariate (mean metrics)
    direction: increase            # increase | decrease (which way is better)
    scale: relative                # relative (lift) | absolute (difference)

  - name: latency
    role: guardrail
    column: latency_ms
    direction: decrease
    tolerance: 0.03                # max acceptable degradation, in units of `scale`

  - name: revenue_per_session
    role: guardrail
    type: ratio
    numerator: revenue
    denominator: sessions
    direction: increase
    tolerance: 0.05
```

Data must have **one row per randomization unit** (user, device, request…) with numeric metric columns. CSV, TSV (optionally gzipped) and Parquet are supported. Rows with other variant labels are set aside and reported. Rows with missing metric values are dropped per metric and reported. Run `peekguard validate -c experiment.yaml -d data.csv` to check both files before an experiment starts. See [`examples/canary.yaml`](examples/canary.yaml) for a full annotated config.

## Decisions and exit codes

Each metric gets a verdict from its always-valid interval, oriented so that positive means "better":

| role | verdict | condition |
|---|---|---|
| primary | `WIN` / `LOSS` | interval entirely above / below 0 |
| guardrail | `PASS` / `FAIL` | interval entirely above / below `-tolerance` |
| either | `PENDING` | otherwise (including while a metric has no variation yet) |

These verdicts combine into one decision. Rules are checked top to bottom:

| decision | when | exit code |
|---|---|---|
| `INVALID` | sample ratio mismatch: the data cannot be trusted | 40 |
| `CONTINUE` | fewer than `min_sample_size` units so far | 10 |
| `ROLLBACK` | any primary `LOSS` or any guardrail `FAIL` | 20 |
| `SHIP` | every primary `WIN` and every guardrail `PASS` | 0 |
| `INCONCLUSIVE` | `planned_sample_size` reached without the above | 30 |
| `CONTINUE` | otherwise: keep collecting data | 10 |

Exit code 2 means a usage, config or data error, and 1 means an unexpected crash. Because of this, a pipeline can never mistake a crash for a decision.

## Using it in CI

Run the gate on a schedule, or after each deploy step, and branch on the exit code. Stop at the first terminal decision (`SHIP`, `ROLLBACK` or `INVALID`).

```yaml
# .github/workflows/canary-gate.yml (excerpt)
- name: Release gate
  id: gate
  run: |
    set +e
    peekguard analyze -c experiment.yaml -d exposures.csv -f markdown -o report.md
    code=$?
    cat report.md >> "$GITHUB_STEP_SUMMARY" 2>/dev/null
    echo "code=$code" >> "$GITHUB_OUTPUT"
    case $code in 0|10|20|30|40) exit 0 ;; *) exit "$code" ;; esac

- name: Promote canary
  if: steps.gate.outputs.code == '0'
  run: ./scripts/promote.sh

- name: Roll back canary
  if: steps.gate.outputs.code == '20' || steps.gate.outputs.code == '40'
  run: ./scripts/rollback.sh
```

## Python API

```python
from peekguard import analyze, load_config, read_table, replay

config = load_config("experiment.yaml")
result = analyze(read_table("exposures.csv"), config)

print(result.decision, result.exit_code, result.reasons)
for m in result.metrics:
    print(m.metric.name, m.verdict, m.effect.estimate, m.interval)
```

The statistical primitives are usable on their own:

```python
from peekguard.stats import NormalMixtureTest, mean_effect, Scale

effect = mean_effect(control_values, treatment_values, scale=Scale.RELATIVE)
# tune for the variance expected at the planned sample size (here: 4x today's data)
test = NormalMixtureTest.tuned(alpha=0.05, planned_variance=effect.variance / 4)
test.confidence_interval(effect.estimate, effect.variance)  # valid at every look
test.p_value(effect.estimate, effect.variance)  # always-valid p-value
```

## How it works

For an effect estimate $\hat\theta$ with sampling variance $V$, peekguard computes the mixture likelihood ratio against "no effect" with a $\mathcal N(0,\tau^2)$ mixing distribution:

$$
\Lambda = \sqrt{\frac{V}{V+\tau^2}}\;\exp\!\left(\frac{\tau^2\,\hat\theta^2}{2V(V+\tau^2)}\right)
$$

Under the null, $\Lambda$ is a nonnegative martingale, so by Ville's inequality $P(\sup_n \Lambda_n \ge 1/\alpha) \le \alpha$. That gives an always-valid p-value $\min(1, 1/\Lambda)$. Inverting the test gives a confidence sequence:

$$
\hat\theta \pm \sqrt{\frac{2V(V+\tau^2)}{\tau^2}\left(\log\frac1\alpha + \tfrac12\log\frac{V+\tau^2}{V}\right)}
$$

The mixing variance is set to $\tau^2 = r^*(\alpha)\,V_{\text{planned}}$, where $r^*$ minimizes the interval width ($r^* \approx 8.2$ at $\alpha = 0.05$). This makes the interval tightest at the planned sample size. Relative effects, $(\bar y_t - \bar y_c)/\lvert\bar y_c\rvert$, and ratio metrics use delta-method variances, and CUPED uses a pooled regression on the pre-experiment covariate. The full derivations are in [docs/methodology.md](docs/methodology.md).

**The price of always-valid inference.** At the planned sample size, the interval is wider than a fixed-horizon one. On the same small effect, `peekguard simulate --effect 0.04` shows roughly 54% power, against 81% for a test run exactly once. In return, you may stop as soon as the evidence is in. Large regressions are caught almost immediately (see the replay above), and the error rate holds however often you look. For release gating, where catching harm early matters most, that is usually the right trade.

## Assumptions and limitations

- Units are independent and randomized at the row level. For cluster-randomized designs, aggregate to the cluster first.
- Inference is asymptotic (CLT-based). `min_sample_size` protects against deciding on tiny samples, and heavy-tailed metrics need more data.
- By default the mixture is re-tuned from the current data at each look. The guarantee is then asymptotic rather than exact, and simulations in the test suite confirm it holds. For an exact guarantee, set a fixed `tau` per metric from pre-experiment data.
- Metric distributions are assumed stable over time. Strong novelty or day-of-week effects can violate this. When intervals from different looks stop overlapping, peekguard warns and refuses to decide on that metric.
- Two arms per analysis. Analyse multi-arm tests pairwise. Additional arms are set aside and reported.
- Quantile metrics such as p95 latency are not supported yet. Use a per-unit mean or a threshold-exceedance rate instead.

## Development

```bash
pip install -e ".[dev,parquet]"
ruff check . && ruff format --check .   # lint + formatting
mypy                                    # strict type checking
pytest --cov                            # tests, including Monte Carlo validity checks
```

Regenerate the example data with `python examples/generate_demo_data.py`, and the README figure with `python examples/plot_peeking.py`. See [CONTRIBUTING.md](CONTRIBUTING.md).

## References

- R. Johari, P. Koomen, L. Pekelis, D. Walsh. *Always Valid Inference: Continuous Monitoring of A/B Tests.* Operations Research, 2022.
- S. R. Howard, A. Ramdas, J. McAuliffe, J. Sekhon. *Time-uniform, nonparametric, nonasymptotic confidence sequences.* Annals of Statistics, 2021.
- H. Robbins. *Statistical methods related to the law of the iterated logarithm.* Annals of Mathematical Statistics, 1970.
- A. Deng, Y. Xu, R. Kohavi, T. Walker. *Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data (CUPED).* WSDM, 2013.
- A. Fabijan et al. *Diagnosing Sample Ratio Mismatch in Online Controlled Experiments.* KDD, 2019.

## License

[MIT](LICENSE)
