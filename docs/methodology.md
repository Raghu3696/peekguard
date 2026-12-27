# Methodology

This document states exactly what peekguard computes, so every number in a report can be checked by hand.

## 1. Data model

Each row is one randomization unit $i$ in arm $a \in \{c, t\}$ (control, treatment), with $n_c$ and $n_t$ units. Units are independent, and assignment is independent of everything measured before exposure.

## 2. Effect estimates

### Mean metrics

For outcome $y$, arm $a$ has mean $\bar y_a$ and variance of the mean $v_a = s_a^2 / n_a$, where $s_a^2$ is the sample variance with ddof = 1.

| scale | estimate $\hat\theta$ | variance $V$ |
|---|---|---|
| absolute | $\bar y_t - \bar y_c$ | $v_t + v_c$ |
| relative | $(\bar y_t - \bar y_c) / \lvert\bar y_c\rvert$ | $v_t/\bar y_c^2 + \bar y_t^2 v_c / \bar y_c^4$ |

For a positive baseline the relative effect equals $\bar y_t / \bar y_c - 1$. Dividing by $\lvert\bar y_c\rvert$ keeps the sign meaningful when the baseline is negative, e.g. a loss shrinking from −10 to −9.5 is +5%. The variance is the first-order delta method for a ratio of independent means and is the same for either sign.

### CUPED

Given a pre-experiment covariate $x$, peekguard estimates $\theta = \operatorname{cov}(y, x) / \operatorname{var}(x)$, pooled over both arms. Each outcome is then replaced by

$$y_i^{\text{adj}} = y_i - \theta\,(x_i - \bar x),$$

where $\bar x$ is the pooled mean, and the formulas above are applied to $y^{\text{adj}}$. Since $E[\bar x_t - \bar x_c] = 0$ under randomization, the adjusted estimate is unbiased up to $O(1/n)$. Its variance falls by about $\rho(y, x)^2$. The report shows the realized reduction $1 - V_{\text{adj}} / V_{\text{raw}}$.

### Ratio metrics

For ratio-of-sums metrics $R_a = \sum y / \sum x$ (e.g. revenue per session, randomized by user), the per-arm variance is given by the delta method:

$$\operatorname{Var}(\hat R_a) \approx \frac{s_y^2 - 2R_a s_{xy} + R_a^2 s_x^2}{n_a\,\bar x_a^2}$$

This accounts for correlation between numerator and denominator within a unit. Naively treating sessions as independent would understate the variance.

### Degenerate cases

No inference is attempted, and the metric stays `PENDING`, when:

- an arm has fewer than two units;
- a denominator mean is zero;
- the control mean is zero on the relative scale;
- the effect's estimated variance is zero (e.g. no errors in either arm yet, or an all-zero treatment arm on the relative scale);
- values are too large for floating point.

Spreads below $64\,\varepsilon_{\text{machine}}$ of the value's magnitude are treated as exactly zero, so floating-point noise in a constant column can never look like signal.

## 3. Always-valid inference

Write $\hat\theta_n$ and $V_n$ for the estimate and its variance after $n$ units. The normal-mixture likelihood ratio against $H_0\colon\theta = \theta_0$, with mixing distribution $\theta \sim \mathcal N(\theta_0, \tau^2)$, is

$$\Lambda_n(\theta_0) = \sqrt{\frac{V_n}{V_n+\tau^2}}\exp\!\left(\frac{\tau^2(\hat\theta_n-\theta_0)^2}{2V_n(V_n+\tau^2)}\right).$$

For Gaussian increments with known variance, $\Lambda_n$ is a nonnegative martingale under $H_0$ with $\Lambda_0 = 1$. By Ville's inequality,

$$P_{H_0}\!\left(\exists n: \Lambda_n \ge 1/\alpha\right) \le \alpha .$$

With estimated variances the guarantee holds asymptotically (Johari et al., 2022). The two outputs are:

- **p-value**: $p_n = \min(1, 1/\Lambda_n(0))$. Under the null, $\Lambda$ ever reaches 1/α with probability at most α, even when checked at every $n$, so $P(\exists n: p_n \le \alpha) \le \alpha$ and the p-value can be monitored continuously.
- **Confidence sequence**: the set of $\theta_0$ with $\Lambda_n(\theta_0) < 1/\alpha$, which is

$$\hat\theta_n \pm \sqrt{\frac{2V_n(V_n+\tau^2)}{\tau^2}\left(\log\frac{1}{\alpha} + \frac{1}{2}\log\frac{V_n+\tau^2}{V_n}\right)} .$$

The test and the interval are exactly dual: the test rejects $\theta_0$ if and only if $\theta_0$ lies outside the interval. The test suite checks this with property-based tests.

### Tuning $\tau^2$

Let $r = \tau^2/V$. The interval half-width at variance $V$ is $\sqrt{2V(1+1/r)(\log(1/\alpha)+\tfrac12\log(1+r))}$, which is minimized at a ratio $r^*(\alpha)$ that depends only on $\alpha$ ($r^*(0.05) \approx 8.2$). peekguard sets

$$\tau^2 = r^*(\alpha)\cdot V_{\text{planned}}, \qquad V_{\text{planned}} = V_n \cdot \frac{n}{N_{\text{planned}}},$$

using the fact that $V_n \propto 1/n$. The interval is therefore tightest at the planned sample size. If `tau` is set in the config, it is used as is.

**Exact vs. approximate.** Ville's inequality is exact for a *fixed* $\tau^2$ and known variances. By default peekguard re-estimates $V_{\text{planned}}$ from the data at every look, so $\tau^2$ drifts slightly between looks. Because $V_n\,n$ converges to a constant, $\tau^2$ converges too, and the guarantee holds asymptotically, not exactly. The test suite checks this exact procedure by simulation: plug-in variances, re-tuning at every look, and chained intervals. The miss rate stays at or below α. For an exact guarantee, fix `tau` per metric from pre-experiment data.

### Chaining looks

`replay`, and `analyze(..., previous=...)`, intersect each new interval with the previous one and keep the running minimum p-value. For a fixed $\tau^2$ both are valid, because the guarantee is simultaneous over all $n$, and both can only sharpen the inference. With the default data-dependent tuning they are valid asymptotically (see above). If the intersection becomes empty, the data contradict the model, for example through non-stationary traffic. peekguard then warns and marks the metric `PENDING`, so a broken model can never ship or roll back by itself.

## 4. Multiple metrics

With $m$ metrics and `correction: bonferroni`, each metric is tested at $\alpha/m$. By the union bound, the probability that *any* metric's interval ever misses its true value is at most $\alpha$. This holds across metrics and across all looks at once.

## 5. Sample ratio mismatch

A chi-square goodness-of-fit test compares observed arm counts with the configured allocation. If $p <$ `srm_alpha` (default 0.001, deliberately strict because the check runs at every look), the decision is `INVALID` whatever the metrics say. An SRM almost always means an assignment, logging or filtering bug that biases every comparison.

## 6. Decision rule

Intervals are re-oriented so that positive means improvement: $[l, u]$ for `increase` metrics, $[-u, -l]$ for `decrease` metrics.

- Primary: `LOSS` if $u < 0$, else `WIN` if $l > 0$, else `PENDING`.
- Guardrail with tolerance $\delta \ge 0$: `FAIL` if $u < -\delta$, else `PASS` if $l > -\delta$, else `PENDING`.

An empty interval is always `PENDING`. Otherwise harmful verdicts are checked first. The overall precedence is INVALID > warm-up CONTINUE > ROLLBACK > SHIP > INCONCLUSIVE > CONTINUE.

A guardrail `PASS` is a non-inferiority conclusion: the degradation is shown to be smaller than $\delta$. A `FAIL` shows that it is larger. Choose $\delta$ as the largest regression you would accept in exchange for the primary win.

## 7. Validation

The test suite includes Monte Carlo checks, run on every CI build, that:

- the type-I error under continuous monitoring stays at or below α (for α = 0.01, 0.05 and 0.10, with 25–100 looks);
- the confidence sequence covers the true effect at *every* look simultaneously with probability ≥ 1 − α, both with known variances and with the engine's plug-in, re-tuned, chained procedure;
- naive repeated z-tests do inflate the error rate, and a single z-test does not;
- delta-method variances for relative and ratio metrics agree with the bootstrap within 12%;
- CUPED is unbiased and achieves the predicted ρ² variance reduction.
