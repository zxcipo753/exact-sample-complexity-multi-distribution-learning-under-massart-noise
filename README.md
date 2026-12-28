# Exact Sample Complexity of Personalized Multi-Distribution Learning under Massart Noise

Peiwei Wu and Qian Peng  
Version 1.0.0 · December 28, 2026  
Corresponding author: Qian Peng <qianpeng@student.unimelb.edu.au>

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Verification script](verify.py) · [Repository](https://github.com/zxcipo753/exact-sample-complexity-multi-distribution-learning-under-massart-noise)

## Results

The learner adaptively requests fresh labeled examples from $k$ sources that share a Bayes classifier. Pointwise noise is at most $1/4$. Each source's Bayes risk is hidden. With probability at least $9/10$, every predictor must achieve excess risk at most $\varepsilon$ on its own source.

For $d\ge64$ and $0<\varepsilon\le1/64$, the worst-case rates over binary classes of VC dimension at most $d$ are as follows.

| Class size | Number of sources | Minimax sample complexity |
| --- | --- | --- |
| At most $2^{2d}$ | $1\le k\le2^d$ | $\Theta(kd/\varepsilon)$ |
| Unrestricted | $1\le k\le(1/\varepsilon)^d$ | $\Theta(kd\ln(1/\varepsilon)/\varepsilon)$ |

Both lower bounds hold for classes of VC dimension exactly $d$. With unrestricted cardinality the logarithmic lower bound holds for every $k$, including $k=1$. For $k>(1/\varepsilon)^d$, the general upper bound has an additional $O(k\ln(10k)/\varepsilon)$ term whose necessity remains open. Section 6 proves matching rates for the two explicit classes for every $k$.

The [August 2026 preprint](https://doi.org/10.5281/zenodo.21881501) proved a near-linear $\Omega_{\eta,\zeta}(k d^{1-\zeta}/\varepsilon)$ lower bound for sufficiently small $\varepsilon$. At noise cap $1/4$, Theorem 1 removes the full $d^{o(1)}$ loss throughout the stated accuracy range. Theorem 2 gives the separation without the cardinality bound.

## Verify the release

Run both commands from the directory containing these files.

```sh
shasum -a 256 -c SHA256SUMS.txt
OMP_NUM_THREADS=1 python3 -I -B verify.py
```

The checksum manifest covers all six companion files, including the hidden Zenodo metadata. Each line should report `OK`. The script uses only the Python 3.8+ standard library, reads no data files and makes no network requests. A successful run exits with status zero and ends with `PASS all finite checks | exact arithmetic only`.

The checks enumerate binary label laws, probe the adaptive stopping rule, compute graph likelihood moments over the field of eight elements, and test the upper-bound inequalities on finite inputs. Section 3 explains how nontermination counts as failure and why a request beyond the cap is recorded before the next answer. The general proofs are in the paper.

## Rebuild the paper

Use pdfLaTeX with Latin Modern, AMS-LaTeX, AMSFonts, geometry, microtype and hyperref. The bibliography is included in the source. The following commands place the rebuilt PDF and auxiliary files in a separate temporary directory so the release checksums remain intact.

```sh
build_dir=$(mktemp -d)
pdflatex -halt-on-error -interaction=nonstopmode -output-directory="$build_dir" main.tex
pdflatex -halt-on-error -interaction=nonstopmode -output-directory="$build_dir" main.tex
printf '%s\n' "$build_dir/main.pdf"
```

## Citation and license

Peiwei Wu and Qian Peng (2026). *Exact Sample Complexity of Personalized Multi-Distribution Learning under Massart Noise*. Preprint, version 1.0.0. See [citation metadata](CITATION.cff) and [Zenodo metadata](.zenodo.json).

Released under the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/).

## AI Disclosure

Peiwei Wu and Qian Peng conceived the research program, shaped the theoretical framework and proof strategy, reviewed and revised the manuscript, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, verification scripting, and manuscript drafting.
