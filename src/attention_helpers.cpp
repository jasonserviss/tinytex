// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include <cmath>

// ============================================================================
// Helper 18: apply_causal_mask()
// Role: Sets entries strictly above the main diagonal (j > i) to -inf.
// Terminology & translation:
//   - Causal (autoregressive) masking: Blocking future tokens from leaking
//     information into earlier positions during training.
// Mini-lesson & why it matters: Because exp(-inf) == 0, masking before
//   softmax guarantees zero attention weight on future tokens.
// Watch-outs: Modifies a local copy of scores; ensure T matches Q.n_rows and
//   K.n_rows.
// Follow-up terms: Padding masks, FlashAttention block masking.
// ============================================================================
arma::mat apply_causal_mask(arma::mat scores) {
  // Sequence length (attention score matrix is T x T).
  int T = scores.n_rows;
  // Query position i (0-based indexing in C++).
  for (int i = 0; i < T; ++i) {
    // Key positions j strictly after i (future tokens).
    for (int j = i + 1; j < T; ++j) {
      // Mask future token score so exp(-inf) becomes 0 in softmax.
      scores(i, j) = -arma::datum::inf;
    }
  }
  // Return masked score matrix.
  return scores;
}

// ============================================================================
// Helper 19: softmax_rows_arma()
// Role: C++ / Armadillo row-wise softmax mirroring softmax_rows().
// Terminology & translation:
//   - Kernel parity: Keeping numerical behavior aligned across R and C++ so
//     differential tests can compare them directly.
// Mini-lesson & why it matters: Row-max subtraction prevents overflow in
//   exp() while keeping compiled matrix ops fast.
// Watch-outs: Matches R's margin-1 behavior; verify parity with all.equal()
//   in tests.
// Follow-up terms: BLAS/LAPACK, SIMD vectorization, online softmax.
// ============================================================================
arma::mat softmax_rows_arma(const arma::mat& scores) {
  // Number of rows (tokens).
  int T = scores.n_rows;
  // Pre-allocate output probability matrix.
  arma::mat probs(T, scores.n_cols, arma::fill::zeros);
  // Normalize each row independently.
  for (int i = 0; i < T; ++i) {
    // Row max (log-sum-exp stability guard).
    double m = scores.row(i).max();
    // Shift by row max and exponentiate (-inf -> 0).
    arma::rowvec ex = arma::exp(scores.row(i) - m);
    // Divide by row sum (accu) so probabilities sum to 1.
    probs.row(i) = ex / arma::accu(ex);
  }
  // Return row-normalized probability matrix.
  return probs;
}

// ============================================================================
// Helper 20: causal_attention_forward_with_weights()
// Role: Computes scaled dot-product attention softmax((Q * K^T / sqrt(d_k)) + M) * V
//   and returns both context and weights.
// Terminology & translation:
//   - Query (Q), Key (K), Value (V): Retrieval analogy—what token i is
//     looking for (Q), what each token advertises (K), and what content gets
//     aggregated (V).
//   - Scaling by sqrt(d_k): Prevents large dot products from pushing softmax
//     into near-zero-gradient saturation.
// Mini-lesson & why it matters: Returning weights makes interpretability
//   checks (row sums ~ 1, upper triangle == 0) effortless.
// Watch-outs: Single-head only; multi-head attention splits d_model across
//   heads.
// Follow-up terms: Multi-Head Attention (MHA), Grouped-Query Attention (GQA),
//   FlashAttention, backward pass (dQ, dK, dV).
// ============================================================================
// [[Rcpp::export]]
Rcpp::List causal_attention_forward_with_weights(
    const arma::mat& Q, const arma::mat& K, const arma::mat& V
) {
  // Key/head dimension d_k used to scale dot-product variance.
  double dk = static_cast<double>(Q.n_cols);
  // Scaled similarity scores (T x T) to prevent softmax saturation.
  arma::mat scores = (Q * K.t()) / std::sqrt(dk);
  // Apply causal mask so tokens cannot attend to the future.
  arma::mat masked = apply_causal_mask(scores);
  // Convert masked scores into row-wise attention weights.
  arma::mat weights = softmax_rows_arma(masked);
  // Aggregate Value vectors weighted by attention probabilities.
  arma::mat context = weights * V;
  
  // Return named R list with contextualized states (T x d_v) and causal weights (T x T).
  return Rcpp::List::create(
    Rcpp::_["context"] = context,
    Rcpp::_["weights"] = weights
  );
}
