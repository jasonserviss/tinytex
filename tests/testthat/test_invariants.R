test_that("vocabulary encoding and decoding round-trip cleanly", {
  txt <- "to be or not to be, that is the question."
  vocab <- tinytx:::build_vocab(txt)
  ids <- tinytx:::encode_text(txt, vocab)

  expect_type(ids, "integer")
  expect_false(anyNA(ids))
  expect_equal(tinytx:::decode_ids(ids, vocab), txt)
})

test_that("softmax_rows produces valid probability distributions", {
  set.seed(123)
  logits <- matrix(rnorm(15, mean = 5, sd = 20), nrow = 3, ncol = 5)
  logits[1, 1] <- 1e4

  probs <- tinytx:::softmax_rows(logits)
  expect_false(anyNA(probs))
  expect_true(all(probs >= 0))
  expect_equal(rowSums(probs), rep(1, nrow(probs)), tolerance = 1e-8)
})

test_that("causal_attention_forward_with_weights enforces causal mask and row sums", {
  set.seed(7)
  T_len <- 6L
  d_k <- 4L
  Q <- matrix(rnorm(T_len * d_k), nrow = T_len, ncol = d_k)
  K <- matrix(rnorm(T_len * d_k), nrow = T_len, ncol = d_k)
  V <- matrix(rnorm(T_len * d_k), nrow = T_len, ncol = d_k)

  out <- causal_attention_forward_with_weights(Q, K, V)
  W <- out$weights

  expect_named(out, c("context", "weights"))
  expect_equal(dim(out$context), c(T_len, d_k))
  expect_equal(dim(W), c(T_len, T_len))
  expect_equal(rowSums(W), rep(1, T_len), tolerance = 1e-8)

  if (T_len > 1L) {
    upper_vals <- W[upper.tri(W, diag = FALSE)]
    expect_true(all(abs(upper_vals) <= 1e-12))
  }
})

test_that("mini_llm runs end-to-end and returns expected structure", {
  corpus <- "to be or not to be, that is the question. to be or not."
  res <- mini_llm(
    text = corpus,
    steps = 40L,
    lr = 0.5,
    d_model = 8L,
    d_ff = 16L,
    start_char = "t",
    gen_len = 12L,
    temperature = 0.8,
    seed = 42L
  )

  expect_named(
    res,
    c("summary", "sample", "losses", "attn_weights", "gpt_probs", "vocab")
  )
  expect_s3_class(res$summary, "data.frame")
  expect_length(res$losses, 40L)
  expect_true(all(is.finite(res$losses)))
  expect_type(res$sample, "character")
  expect_equal(rowSums(res$gpt_probs), rep(1, nrow(res$gpt_probs)), tolerance = 1e-8)
})

