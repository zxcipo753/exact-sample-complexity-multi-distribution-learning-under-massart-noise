# Exact Sample Complexity of Personalized Multi-Distribution Learning under Massart Noise

Peiwei Wu and Qian Peng · December 28, 2026

Corresponding author [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Manuscript source](main.tex) · [Zenodo concept DOI 10.5281/zenodo.25747903](https://doi.org/10.5281/zenodo.25747903) · [Citation metadata](CITATION.cff) · [Verification program](verify.py)

## How many labeled examples are needed?

A learner buys fresh labeled examples from $k$ sources with a common Bayes rule in a known binary class. Each source has pointwise noise at most $1/4$. Its feature law and Bayes risk are unknown. All $k$ predictors must attain excess risk at most $\varepsilon$ on their respective sources with joint probability at least $1-\delta$. In each batch the learner chooses every source count before seeing any answer in that batch.

For $d,k\ge1$, $0<\varepsilon<1/16$ and $0<\delta\le1/10$, put $D=d\ln(1/\varepsilon)+\ln(1/\delta)$. Write $\lambda_1=\max\{1,\ln k\}$, $\lambda_{j+1}=\max\{1,\ln\lambda_j\}$ and $\lambda_\infty=1$.

Theorem 1 determines the worst-case minimax cost over classes of VC dimension at most $d$ for every positive integer $r$ and for unrestricted sampling.

$$
V_r(d)=\Theta\!\left(\frac{k}{\varepsilon}\big[D+\lambda_r\big]\right).
$$

The constants are absolute and independent of $r$. The same rate holds at VC dimension exactly $d$. The unrestricted cost is $\Theta(kD/\varepsilon)$ for every $k$. The first batch count $j$ with $\lambda_j\le D$ already attains that order. The upper bound has a deterministic sample cap. The lower bound holds in expectation even for randomized improper predictors.

## Where the improvement occurs

The [earlier source, Theorems 1–3](https://github.com/zxcipo753/exact-sample-complexity-multi-distribution-learning-under-massart-noise/blob/813bb104bc48cddb41f78e9b155b30fff4f8560c/main.tex) gives the sharp one- and two-batch VC rates, the general lower bound and the block-class rates. For $r\ge3$ its general VC bounds were

$$
c\frac{k}{\varepsilon}(D+\lambda_r)\le V_r(d)\le C\frac{k}{\varepsilon}(D+\lambda_2).
$$

The new general upper bound replaces $\lambda_2$ by $\lambda_r$. At fixed $d,\varepsilon,\delta$ a third batch reduces the asymptotic cost from order $k\ln\ln k$ to order $k\ln\ln\ln k$. When $\lambda_2\le D$ the previous bounds already matched in order.

Sections 4 and 5 run independent screens on random subsets starting in batch one. A trace count on the sources where the pooled fit still makes substantial errors controls the effect of each intermediate fit. One final learning step corrects the union of the disagreement regions. This construction allows personalized, possibly improper predictions and unrestricted computation.

- Theorem 2 treats zero and rules each supported on one of $B\ge k$ disjoint blocks, with at most $M\ge1$ nonzero rules per block. The cost for every batch count is $\Theta((k/\varepsilon)[\ln(1+M)+\ln\min\{B/k,1/\varepsilon\}+\ln(1/\delta)+\lambda_r])$. A single proper predictor suffices even when sources mix blocks.
- Theorem 3 gives two explicit witnesses. Under a total class size bound $S\ge2$, the rate is $\Theta((k/\varepsilon)[\min\{\ln S,d\ln(1/\varepsilon)+\lambda_r\}+\ln(1/\delta)])$ for one batch at every $S$, and for every batch count when $S\ge k^2$.
- Appendix A studies a positive-gain statistic. Its exact laws and tail exponent refer to potential scores before a global cap. The cap changes event probabilities by at most the overflow probability.

## Running the finite checks

From this directory, run

```sh
python3 -I -B -W error verify.py
```

The program uses only the Python 3.8+ standard library and exact integer and rational arithmetic. It reads no data files, uses no network services and draws no random samples. It runs eleven suites and ends with `PASS all finite checks | exact arithmetic only` on success. An unsuccessful check raises an exception.

| Checks | Finite cases covered |
| --- | --- |
| Binary and graph constructions | Binary label words, subspaces, mixture moments, graph incidences over the field of order eight and two-draw likelihoods |
| Prefixes and allocation | Stopped experiments, suffix controls, integer thresholds and a two-batch allocation rule |
| Upper bounds | Pooled lists, comparison tails, class sizes, local loss margins and constants in the repair bounds |
| `check_scores` | Direct row paths, score convolution, formulas (A) and (B), rational bounds on the tilt at $\varepsilon=1/32$ and a saturation inequality |
| `check_overlap` | Affine lines and single deletions at three small field and strip sizes, with two moments for a separate Bernoulli example |
| `check_anchors` | Trace groups on nine sources, size-three subsets, miss counts and nested residual errors |
| `check_one_inclusion` | All 255 nonempty trace families on three positions and all 729 ordered samples for a six-draw singleton example |

The concentration bounds, independence arguments, coupling, asymptotic exponent (C) and minimax quantifiers are proved in the manuscript. The program only checks the stated finite calculations.

## Citation and license

Peiwei Wu and Qian Peng (2026). *Exact Sample Complexity of Personalized Multi-Distribution Learning under Massart Noise*. [Repository](https://github.com/zxcipo753/exact-sample-complexity-multi-distribution-learning-under-massart-noise) · [Zenodo metadata](.zenodo.json)

Released under the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/).

## Author contributions and use of AI

Peiwei Wu and Qian Peng conceived the research program, formulated the algorithmic framework and proof strategy, reviewed and revised the manuscript, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, verification scripting, and manuscript drafting.
