
<!-- README.md is generated from README.Rmd. Please edit that file -->

# tinytx

<!-- badges: start -->

[![R-CMD-check](https://github.com/jasonserviss/tinytx/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/jasonserviss/tinytx/actions/workflows/R-CMD-check.yaml)
<!-- badges: end -->

`tinytx` is a pedagogical R package pairing high-level R orchestration
with a compiled `RcppArmadillo` causal self-attention kernel to show how
character-level language models and a minimal 1-block GPT forward pass
fit together.

## Architecture

- **`R/mini_llm.R`**: Single-file R implementation containing the
  exported `mini_llm()` facade and all `@noRd`-documented internal
  helpers (deterministic vocabulary building, encoding/decoding, bigram
  SGD training, temperature sampling, GELU/MLP blocks, and output
  wrangling).
- **`src/attention_helpers.cpp`**: `RcppArmadillo` implementation of
  causal masking, row-wise softmax, and
  `causal_attention_forward_with_weights()`.
- **`R/RcppExports.R` & `src/RcppExports.cpp`**: Generated `Rcpp`
  bindings registered via `useDynLib(tinytx, .registration = TRUE)`.
- **`tests/testthat/test_invariants.R`**: Invariant checks for
  round-trip tokenization, numerically stable softmax row sums, causal
  attention masking, and `mini_llm()` output schema.

## Installation

`tinytx` compiles C++ code at install time, so you need a working
compiler toolchain (`Rcpp`, `RcppArmadillo`, and on macOS with R 4.6+,
the matching `gfortran` runtime under `/opt/gfortran` if `FLIBS` links
it).

``` r
# install.packages("remotes")
remotes::install_github("<your-github-user>/tinytx")
```

## Quick Start

``` r
library(tinytx)

corpus <- "to be or not to be, that is the question. to be or not."

res <- mini_llm(
  text = corpus,
  steps = 200L,
  lr = 1.0,
  d_model = 16L,
  d_ff = 32L,
  start_char = "t",
  gen_len = 30L,
  temperature = 0.8,
  seed = 42L
)

res$summary
res$sample
```

## Returned Object

`mini_llm()` returns a named list with:

- `summary`: Compact `data.frame` of `vocab_size`, `n_tokens`,
  `loss_start`, `loss_end`, and `loss_delta`.
- `sample`: Autoregressively generated continuation string from the
  bigram baseline.
- `losses`: Numeric vector of per-step bigram cross-entropy losses.
- `attn_weights`: `T x T` causal self-attention weight matrix from
  `causal_attention_forward_with_weights()`.
- `gpt_probs`: Next-token probability matrix from the 1-block Mini-GPT
  head.
- `vocab`: Vocabulary list (`chars`, `vocab_size`, `stoi`, `itos`).

## Status & Checks

Package tests and `R CMD check` run automatically via GitHub Actions on
push (`.github/workflows/R-CMD-check.yaml`).
