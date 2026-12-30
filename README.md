# Exact Sample Complexity of Personalized Multi-Distribution Learning under Massart Noise

Peiwei Wu and Qian Peng

First released December 28, 2026

Corresponding author: Qian Peng <qianpeng@student.unimelb.edu.au>

**[Read the revised manuscript source](main.tex).** The [PDF](main.pdf) is the [December 28 first release](https://doi.org/10.5281/zenodo.25747904). It predates the batch results below. The citation and release metadata retain the original date.

## Results in the revised source

The learner buys fresh labeled examples from $k$ sources. The sources share a Bayes rule in a known binary class, have pointwise noise at most $1/4$, and keep their Bayes risks hidden. With joint probability at least $1-\delta$, each predictor must be within $\varepsilon$ of its own source's Bayes risk. In a batch all counts are committed before any answers from that batch arrive. Only examples are charged.

Take integers $d,k\ge1$, $0<\varepsilon<1/16$ and $0<\delta\le1/10$. Write $D=d\ln(1/\varepsilon)+\ln(1/\delta)$. Let $\lambda_1=\max\{1,\ln k\}$, $\lambda_{j+1}=\max\{1,\ln\lambda_j\}$ and $\lambda_\infty=1$.

| Family | Sampling | Worst-case minimax number of examples |
| --- | --- | --- |
| VC dimension at most $d$ | One batch | $\Theta((k/\varepsilon)(D+\lambda_1))$ |
| VC dimension at most $d$ | Two batches | $\Theta((k/\varepsilon)(D+\lambda_2))$ |
| VC dimension at most $d$ | Unrestricted, $\lambda_2\le D$ | $\Theta(kD/\varepsilon)$ |
| Zero and single-block rules on $B\ge k$ disjoint blocks, at most $M\ge1$ nonzero rules per block | Any $r$ including unrestricted | $\Theta((k/\varepsilon)[\ln(1+M)+\ln\min\{B/k,1/\varepsilon\}+\ln(1/\delta)+\lambda_r])$ |

For general VC classes and $r\ge3$, the lower bound contains $D+\lambda_r$ and the upper bound contains $D+\lambda_2$. The bounds can differ for very large $k$. The block result allows arbitrary source marginals and returns a common rule. The general two-batch upper bound allows different outputs. The lower bounds permit randomized improper predictors and expected cost. The upper bounds use deterministic caps.

Theorem 3 gives the rates for the two explicit classes and the precise ranges for a total size budget $S$. In particular, for $S=2^{2d}$ and $k\le2^d$, the cost for every batch count is $\Theta((k/\varepsilon)[d+\ln(1/\delta)])$.

## Relation to the first release

The first release treated $d\ge64$ and $0<\varepsilon\le1/64$ at confidence $9/10$. The source revision of December 30, 2026 adds two-batch screening, the block tradeoff for all batch counts, variable confidence, and the cardinality bounds. It covers $d=1$ and retains the two original constructions. The original PDF and release DOI refer to the earlier results only.

[Sun, Theorem 1 and Corollary 3](https://doi.org/10.5281/zenodo.25336625) gave the adaptive VC lower bound and sharp one-batch rate at cap $1/4$ for $\varepsilon\le2^{-10}$. The finite-field arguments are closely related. The revised introduction also compares [Hanashiro, Shetty and Jaillet](https://proceedings.mlr.press/v336/hanashiro26a.html), [Dewasurendra](https://doi.org/10.5281/zenodo.21881501) and [limited-round coin search](https://proceedings.mlr.press/v65/agarwal17c.html). No preprint is a premise of the proofs.

## Checking the files

Run these commands in a complete repository checkout, including the hidden metadata file.

```sh
shasum -a 256 -c SHA256SUMS.txt
OMP_NUM_THREADS=1 python3 -I -B verify.py
```

The manifest covers the six accompanying files. The [script](verify.py) uses integer and rational arithmetic in the Python 3.8+ standard library. It checks finite examples of the conditional binary label law, likelihood moments, prefix comparisons, batch allocations, screening and class sizes. It needs no files or network access. A successful run ends with `PASS all finite checks | exact arithmetic only`. These checks do not certify the general theorems.

## Building from source

The source uses pdfLaTeX with Latin Modern, AMS-LaTeX, AMSFonts, geometry, microtype and hyperref. The bibliography is included. A separate build directory preserves the original PDF and checksums.

```sh
build_dir=$(mktemp -d)
pdflatex -halt-on-error -interaction=nonstopmode -output-directory="$build_dir" main.tex
pdflatex -halt-on-error -interaction=nonstopmode -output-directory="$build_dir" main.tex
printf '%s\n' "$build_dir/main.pdf"
```

## Citation and license

Peiwei Wu and Qian Peng (2026). *Exact Sample Complexity of Personalized Multi-Distribution Learning under Massart Noise*. [First release](https://doi.org/10.5281/zenodo.25747904) · [All versions](https://doi.org/10.5281/zenodo.25747903) · [Repository](https://github.com/zxcipo753/exact-sample-complexity-multi-distribution-learning-under-massart-noise) · [Citation metadata](CITATION.cff) · [Zenodo metadata](.zenodo.json)

Released under the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/).

## AI Disclosure

Peiwei Wu and Qian Peng conceived the research program, shaped the theoretical framework and proof strategy, reviewed and revised the manuscript, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, verification scripting, and manuscript drafting.
