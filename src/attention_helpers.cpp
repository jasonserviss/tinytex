// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>                                      // Include Rcpp bridge and Armadillo linear algebra types (mat, rowvec).
using namespace arma;                                           // Bring Armadillo matrix/vector types into scope.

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
mat apply_causal_mask(mat scores) {
  int T = scores.n_rows;                                        // Sequence length (attention score matrix is T x T).
  for (int i = 0; i < T; ++i) {                                 // Query position i (0-based indexing in C++).
    for (int j = i + 1; j < T; ++j) {                             // Key positions j strictly after i (future tokens).
      scores(i, j) = -datum::inf;                               // Set future scores to -inf so softmax assigns 0 weight.
    }
  }
  return scores;                                                // Return masked score matrix.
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
mat softmax_rows_arma(const mat& scores) {
  int T = scores.n_rows;                                        // Number of rows (tokens).
  mat probs(T, scores.n_cols, fill::zeros);                     // Pre-allocate output probability matrix.
  for (int i = 0; i < T; ++i) {                                 // Normalize each row independently.
    double m = scores.row(i).max();                             // Row max (log-sum-exp stability guard).
    rowvec ex = exp(scores.row(i) - m);                         // Shift by row max and exponentiate (-inf -> 0).
    probs.row(i) = ex / accu(ex);                               // Divide by row sum (accu) so probabilities sum to 1.
  }
  return probs;                                                 // Return row-normalized probability matrix.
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
    const mat& Q, const mat& K, const mat& V) {
  double dk = static_cast<double>(Q.n_cols);                    // Key/head dimension d_k used to scale dot-product variance.
  mat scores = (Q * K.t()) / std::sqrt(dk);                     // Scaled similarity scores (T x T) to prevent softmax saturation.
  mat masked = apply_causal_mask(scores);                       // Apply causal mask so tokens cannot attend to the future.
  mat weights = softmax_rows_arma(masked);                      // Convert masked scores into row-wise attention weights.
  mat context = weights * V;                                    // Aggregate Value vectors weighted by attention probabilities.

  return Rcpp::List::create(                                    // Return named R list for downstream inspection and testing.
    Rcpp::_["context"] = context,                               // Contextualized hidden states (T x d_v).
    Rcpp::_["weights"] = weights                                // Attention weight matrix (T x T; upper triangle 0, rows sum to 1).
  );
}
