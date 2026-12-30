#' Run the R + C++ Mini-LLM Course Pipeline
#'
#' Single-entry facade for the `tinytx` hybrid R and `RcppArmadillo`
#' mini-LLM course. It validates user text, trains and samples a
#' character-level bigram baseline, runs a 1-block Mini-GPT forward pass with
#' causal self-attention, and wrangles the results into a tidy list.
#'
#' @details
#' Earlier prototypes separated tokenization, bigram training, sampling, and
#' C++ causal attention into external scripts loaded at runtime. Inside
#' `tinytx`, all R functions live in `R/mini_llm.R` and call the compiled
#' `RcppArmadillo` kernel directly.
#'
#' @param text Character scalar containing the raw training corpus.
#' @param steps Integer number of bigram optimization steps.
#' @param lr Numeric learning rate for stochastic gradient descent (SGD).
#' @param d_model Integer hidden and embedding width for the Mini-GPT pass.
#' @param d_ff Integer feed-forward expansion width for the MLP block.
#' @param start_char Character scalar used as the seed prompt.
#' @param gen_len Integer number of continuation tokens to sample.
#' @param temperature Numeric sampling temperature (`< 1` sharpens, `> 1` flattens).
#' @param seed Integer base RNG seed for reproducibility.
#' @param ... Optional deprecated arguments (warns if `helpers_r` or
#'   `helpers_cpp` are supplied).
#'
#' @return A named list produced by `wrangle_llm_output()` containing:
#'   - `summary`: A compact `data.frame` of `vocab_size`, `n_tokens`,
#'     `loss_start`, `loss_end`, and `loss_delta`.
#'   - `sample`: Autoregressively generated continuation string.
#'   - `losses`: Numeric vector of per-step bigram cross-entropy losses.
#'   - `attn_weights`: `T x T` causal self-attention weight matrix.
#'   - `gpt_probs`: Next-token probability matrix from the Mini-GPT head.
#'   - `vocab`: Vocabulary object with `chars`, `vocab_size`, `stoi`, and
#'     `itos`.
#'
#' @seealso `build_vocab()`, `fit_bigram()`, `generate_bigram_text()`,
#'   `gpt_forward_probs()`, `wrangle_llm_output()`
#' @export
#' @examples
#' \dontrun{
#' res <- mini_llm("to be or not to be, that is the question. to be or not.")
#' res$summary
#' res$sample
#' }
mini_llm <- function(
    text,
    steps = 200L,
    lr = 1.0,
    d_model = 16L,
    d_ff = 32L,
    start_char = "t",
    gen_len = 30L,
    temperature = 0.8,
    seed = 42L,
    ...
) {
  # Capture optional extra arguments so legacy script callers get a clear warning.
  dots <- list(...)
  if (any(c("helpers_r", "helpers_cpp") %in% names(dots))) {
    warning(
      "Arguments 'helpers_r' and 'helpers_cpp' are deprecated in package 'tinytx' and ignored.",
      call. = FALSE
    )
  }
  # Validate that text is a non-empty single character string before tokenizing.
  stopifnot(is.character(text), length(text) == 1L, nzchar(text))
  
  # Seed the RNG before vocabulary/bigram steps for reproducible runs.
  set.seed(seed)
  # Build the deterministic character vocabulary and lookup tables.
  vocab <- build_vocab(text)
  # Encode the raw corpus into integer token IDs.
  ids <- encode_text(text, vocab)
  # Construct shifted (input, next-token target) pairs for bigram training.
  pairs <- make_bigram_pairs(ids)
  
  # Fit the character bigram baseline using SGD over the shifted pairs.
  bigram_fit <- fit_bigram(pairs, vocab$vocab_size, steps = steps, lr = lr)
  # Generate continuation text autoregressively from the learned bigram table.
  sample_text <- generate_bigram_text(
    W = bigram_fit$W,
    vocab = vocab,
    start_char = start_char,
    gen_len = gen_len,
    temperature = temperature
  )
  
  # Offset the RNG seed so Mini-GPT initialization does not reuse bigram draws.
  set.seed(seed + 1L)
  # Allocate parameters for a 1-block Mini-GPT forward pass.
  gpt_params <- init_gpt_params(vocab$vocab_size, length(ids), d_model = d_model, d_ff = d_ff)
  # Run embeddings, compiled C++ causal attention, MLP, and output probabilities.
  gpt_out <- gpt_forward_probs(ids, params = gpt_params)
  
  # Assemble summary metrics, sample text, losses, attention weights, and probs.
  wrangle_llm_output(
    vocab = vocab,
    ids = ids,
    bigram_fit = bigram_fit,
    sample_text = sample_text,
    gpt_out = gpt_out
  )
}

#' Build a Deterministic Character Vocabulary
#'
#' Role: Builds a vocabulary (the closed set of symbols the model knows) and
#' bidirectional lookup tables.
#'
#' Terminology & translation:
#' - Vocabulary (`vocab_size`): The model's dictionary of allowed units (here,
#'   unique characters).
#' - Lookup tables (`stoi`, `itos`): "String-to-integer" and
#'   "integer-to-string" dictionaries so text can be converted to numbers and
#'   back.
#'
#' Mini-lesson & why it matters: Neural networks only multiply numbers, not raw
#' text. Sorting unique characters makes IDs deterministic (reproducible across
#' runs), so saving weights doesn't scramble which ID means `"a"`.
#'
#' Watch-outs: Character vocabularies are tiny and easy to debug, but sequences
#' grow long; unseen characters at inference return `NA` unless you add an
#' `<UNK>` (unknown) token.
#'
#' Follow-up terms: Byte-Pair Encoding (BPE), SentencePiece,
#' out-of-vocabulary (OOV) handling, subword tokenization.
#'
#' @param text Character scalar training corpus.
#' @return A list with `chars`, `vocab_size`, `stoi`, and `itos`.
#' @noRd
build_vocab <- function(text) {
  # Split text into characters, deduplicate, and sort for deterministic 1..V IDs.
  chars <- sort(unique(strsplit(text, "", fixed = TRUE)[[1]]))
  # Return a structured vocabulary object so maps and size stay together.
  list(
    # Store the ordered character vector itself for inspection and debugging.
    chars = chars,
    # Vocabulary size (V): total number of distinct symbols the model can emit.
    vocab_size = length(chars),
    # String-to-integer dictionary: maps each character to its index in 1..V.
    stoi = stats::setNames(seq_along(chars), chars),
    # Integer-to-string dictionary: reverses an integer index back into a character.
    itos = stats::setNames(chars, seq_along(chars))
  )
}

#' Encode Text Into Integer Token IDs
#'
#' Role: Converts raw text into an integer vector of token IDs.
#'
#' Terminology & translation:
#' - Tokenization / encoding: Turning human-readable symbols into index
#'   numbers that select rows from an embedding or logit matrix.
#'
#' Mini-lesson & why it matters: Stripping names with `unname()` avoids
#' carrying bulky character names inside numeric vectors during matrix indexing.
#'
#' Watch-outs: Any character not present in `vocab$stoi` produces `NA`, which
#' will break downstream indexing or loss calculations.
#'
#' Follow-up terms: Context window, attention mask, padding tokens.
#'
#' @param text Character scalar input text.
#' @param vocab Vocabulary list produced by `build_vocab()`.
#' @return Unnamed integer vector of token IDs.
#' @noRd
encode_text <- function(text, vocab) {
  # Split text into characters, map via stoi, and drop names for lean indexing.
  unname(vocab$stoi[strsplit(text, "", fixed = TRUE)[[1]]])
}

#' Decode Integer Token IDs Back to Text
#'
#' Role: Converts predicted integer IDs back into a single character string.
#'
#' Terminology & translation:
#' - Detokenization: Reversing numeric token IDs back into human-readable text.
#'
#' Mini-lesson & why it matters: Always test
#' `decode_ids(encode_text(x, v), v) == x` as a round-trip invariant before
#' training; a silent off-by-one bug here looks like "bad model quality."
#'
#' Watch-outs: R's `[` lookup on named character vectors returns `NA` for
#' out-of-range IDs, which `paste0()` will silently turn into the literal
#' string `"NA"`.
#'
#' Follow-up terms: Canonicalization, byte-level decoding.
#'
#' @param ids Integer vector of token IDs.
#' @param vocab Vocabulary list produced by `build_vocab()`.
#' @return Character scalar reconstructed from `ids`.
#' @noRd
decode_ids <- function(ids, vocab) {
  # Cast IDs to character keys, map via itos, strip names, and join into text.
  paste0(unname(vocab$itos[as.character(ids)]), collapse = "")
}

#' Build Shifted Bigram (Input, Target) Pairs
#'
#' Role: Creates shifted (input, next-token target) pairs `(x, y)` for
#' next-symbol prediction.
#'
#' Terminology & translation:
#' - Autoregressive supervision / causal language modeling targets: Using the
#'   sequence itself as its own labels, shifted by one step.
#'
#' Mini-lesson & why it matters: At index `i`, `x[i]` is the observed character
#' and `y[i]` is what should come immediately after it—no manual labeling
#' required.
#'
#' Watch-outs: Requires `length(ids) >= 2`; on a 1-token input, `x` and `y`
#' become empty vectors.
#'
#' Follow-up terms: Teacher forcing, sliding-window blocks, next-token
#' prediction.
#'
#' @param ids Integer vector of encoded token IDs.
#' @return A list with elements `x` (inputs) and `y` (next-token targets).
#' @noRd
make_bigram_pairs <- function(ids) {
  # Total number of token IDs in the encoded sequence.
  n <- length(ids)
  # Drop the final token for x and the first for y so y[i] follows x[i].
  list(x = ids[-n], y = ids[-1])
}

#' Compute Row-Wise Softmax With Max Subtraction
#'
#' Role: Turns each row of raw scores (logits) into a probability distribution
#' summing to 1.
#'
#' Terminology & translation:
#' - Logits: Unnormalized model scores (can be negative, huge, or tiny).
#' - Log-sum-exp / max-subtraction trick: Subtracting each row's maximum before
#'   `exp()`—a numerical-stability guard against overflow.
#'
#' Mini-lesson & why it matters: Without subtracting the row max, `exp(1000)`
#' overflows to `Inf`, and `Inf / Inf` becomes `NaN`.
#'
#' Watch-outs: If an entire row is `-Inf`, `row_max` is `-Inf` and `shifted`
#' becomes `NaN`; guard inputs if all-masked rows can occur.
#'
#' Follow-up terms: Numerical stability, temperature scaling, log-softmax.
#'
#' @param M Numeric matrix of logits.
#' @return Numeric matrix of the same dimensions with rows summing to 1.
#' @noRd
softmax_rows <- function(M) {
  # Compute the largest logit per row to prevent exp() overflow into Inf/NaN.
  row_max <- apply(M, 1, max)
  # Subtract each row's maximum so the peak shifted logit is 0.
  shifted <- sweep(M, 1, row_max, "-")
  # Exponentiate shifted logits into non-negative unnormalized masses.
  ex <- exp(shifted)
  # Normalize each row by its sum so every row forms a probability distribution.
  sweep(ex, 1, rowSums(ex), "/")
}

#' Compute Mean Cross-Entropy Loss
#'
#' Role: Computes mean negative log-likelihood (NLL) over the true next-token
#' indices.
#'
#' Terminology & translation:
#' - Cross-entropy loss: A penalty score measuring how surprised the model is
#'   by the true answer; lower is better.
#'
#' Mini-lesson & why it matters: Adding `eps` inside `log()` avoids `-Inf` when
#' a model assigns 0 probability to a target early in training.
#'
#' Watch-outs: Assumes `targets` are valid `1..ncol(probs)` column indices; an
#' out-of-range target index will error or misalign.
#'
#' Follow-up terms: Perplexity, Kullback-Leibler (KL) divergence, label
#' smoothing.
#'
#' @param probs Matrix of predicted row probabilities.
#' @param targets Integer vector of target column indices.
#' @param eps Small positive floor added inside `log()`.
#' @return Scalar numeric loss.
#' @noRd
cross_entropy_loss <- function(probs, targets, eps = 1e-12) {
  # Construct (row, target_col) pairs to gather p_true for each example.
  idx <- cbind(seq_along(targets), targets)
  # Average -log(p_true); eps prevents -Inf when a target probability is 0.
  -mean(log(probs[idx] + eps))
}

#' Compute Fused Softmax + Cross-Entropy Gradient
#'
#' Role: Computes the gradient of cross-entropy-after-softmax with respect to
#' logits: `(probs - one_hot(targets)) / N`.
#'
#' Terminology & translation:
#' - Fused gradient: Combining two derivatives into one clean subtraction so
#'   you don't materialize a giant Jacobian matrix.
#'
#' Mini-lesson & why it matters: If the model gives 0.9 probability to the
#' right character, the error signal is small (-0.1); if 0.01, the push is
#' strong (-0.99).
#'
#' Watch-outs: Matches mean reduction in `cross_entropy_loss()`; if you switch
#' to summed loss, remove the division by `length(targets)`.
#'
#' Follow-up terms: Jacobian matrix, chain rule, gradient clipping.
#'
#' @param probs Matrix of predicted row probabilities.
#' @param targets Integer vector of true target column indices.
#' @return Gradient matrix matching `probs`.
#' @noRd
softmax_ce_grad <- function(probs, targets) {
  # Start from predicted probabilities as the "soft" part of probs - one_hot.
  dlogits <- probs
  # Pair each row index with its true target column index.
  idx <- cbind(seq_along(targets), targets)
  # Subtract 1 at target positions to apply the one-hot target indicator.
  dlogits[idx] <- dlogits[idx] - 1
  # Average across examples to match the mean cross-entropy loss.
  dlogits / length(targets)
}

#' Accumulate Row-Indexed Logit Gradients
#'
#' Role: Sums per-example logit gradients into a `vocab_size x vocab_size`
#' weight gradient matrix `dW` using `x_ids` as row indices.
#'
#' Terminology & translation:
#' - Sparse gradient accumulation / scatter-add: Adding updates into only the
#'   rows that were actually activated.
#'
#' Mini-lesson & why it matters: In R, a `for` loop is clear for learning,
#' though `rowsum()` or sparse matrices scale better on larger corpora.
#'
#' Watch-outs: `O(N * V)` memory/time if called repeatedly on huge
#' vocabularies; profile before scaling past toy corpora.
#'
#' Follow-up terms: Embedding gradients, scatter-add, sparse updates.
#'
#' @param vocab_size Integer vocabulary dimension.
#' @param x_ids Integer vector of input token IDs.
#' @param dlogits Matrix of per-example logit gradients.
#' @return Numeric matrix of accumulated weight gradients.
#' @noRd
accumulate_row_grads <- function(vocab_size, x_ids, dlogits) {
  # Allocate a zeroed V x V accumulator matching the bigram weight table.
  dW <- matrix(0, nrow = vocab_size, ncol = vocab_size)
  # Loop over examples (clear for learning; rowsum() scales better on large data).
  for (i in seq_along(x_ids)) {
    # Identify which row of W received the gradient for example i.
    r <- x_ids[i]
    # Scatter-add example i's logit gradient into row r of dW.
    dW[r, ] <- dW[r, ] + dlogits[i, ]
  }
  # Return the accumulated gradient matrix.
  dW
}

#' Apply One Stochastic Gradient Descent Step
#'
#' Role: Updates a parameter tensor via `param - lr * grad`.
#'
#' Terminology & translation:
#' - Stochastic Gradient Descent (SGD): Stepping downhill along the estimated
#'   slope.
#' - Learning rate (`lr`): Step size—too high causes oscillation/divergence;
#'   too low stalls learning.
#'
#' Mini-lesson & why it matters: Treating `sgd_step()` as a pure function keeps
#' parameter updates auditable and easy to unit-test.
#'
#' Watch-outs: Vanilla SGD has no momentum or adaptive scaling, so deep
#' multi-layer models often need warmup or AdamW.
#'
#' Follow-up terms: Momentum, Adam / AdamW, cosine learning-rate schedule.
#'
#' @param param Numeric parameter matrix or vector.
#' @param grad Gradient matching `param`.
#' @param lr Numeric learning rate.
#' @return Updated parameter object.
#' @noRd
sgd_step <- function(param, grad, lr) {
  # Pure update: subtract lr-scaled gradient from current parameters.
  param - lr * grad
}

#' Approximate GELU Activation
#'
#' Role: Applies the `tanh`-based Gaussian Error Linear Unit approximation
#' elementwise.
#'
#' Terminology & translation:
#' - Non-linear activation function: The bend that lets stacked linear layers
#'   approximate curved functions instead of collapsing into one matrix
#'   multiply.
#'
#' Mini-lesson & why it matters: Unlike hard ReLU (which zeroes negatives
#' abruptly), GELU smoothly weights inputs by their Gaussian cumulative
#' probability.
#'
#' Watch-outs: Cubic term `M^3` can amplify very large inputs if activations
#' are unnormalized.
#'
#' Follow-up terms: SwiGLU / SiLU, vanishing/exploding activations, universal
#' approximation.
#'
#' @param M Numeric matrix of pre-activations.
#' @return Numeric matrix after GELU gating.
#' @noRd
gelu_approx <- function(M) {
  # Smoothly gate M using the tanh approximation to Gaussian CDF weighting.
  0.5 * M * (1 + tanh(sqrt(2 / pi) * (M + 0.044715 * M^3)))
}

#' Run a Two-Layer Feed-Forward MLP Block
#'
#' Role: Runs a two-layer position-wise feed-forward network (`H -> W1 + b1 ->
#' GELU -> W2 + b2`).
#'
#' Terminology & translation:
#' - Feed-Forward Network (FFN) / Multilayer Perceptron (MLP): The per-token
#'   "memory/feature mixer" that complements attention's cross-token routing.
#'
#' Mini-lesson & why it matters: `sweep(..., 2, b, "+")` broadcasts bias
#' vectors across rows without manually replicating `b` into a matrix.
#'
#' Watch-outs: Dimension mismatch in `W1` (`d_model x d_ff`) or `W2`
#' (`d_ff x d_model`) will fail inside `%*%` before reaching `sweep()`.
#'
#' Follow-up terms: Expansion ratio (`d_ff / d_model`), Mixture-of-Experts
#' (MoE).
#'
#' @param H Hidden state matrix (`T x d_model`).
#' @param W1 Expansion weight matrix (`d_model x d_ff`).
#' @param b1 Expansion bias vector.
#' @param W2 Contraction weight matrix (`d_ff x d_model`).
#' @param b2 Contraction bias vector.
#' @return Output matrix (`T x d_model`).
#' @noRd
mlp_block <- function(H, W1, b1, W2, b2) {
  # Expand hidden states through W1 and broadcast bias b1 across columns.
  hidden <- sweep(H %*% W1, 2, b1, "+")
  # Apply non-linear GELU activation before contracting back down.
  act <- gelu_approx(hidden)
  # Project back to d_model and add output bias b2.
  sweep(act %*% W2, 2, b2, "+")
}

#' Generate Learned Positional Embeddings
#'
#' Role: Generates a learned `seq_len x d_model` position table.
#'
#' Terminology & translation:
#' - Positional embeddings: Location tags so attention knows order ("cat bites
#'   dog" vs. "dog bites cat"), since dot-product attention is otherwise
#'   permutation-invariant.
#'
#' Mini-lesson & why it matters: Learned tables are simple up to `seq_len`,
#' but cannot extrapolate past the longest training sequence.
#'
#' Watch-outs: Indexing past `nrow(pos_emb)` fails; slice to `seq_len(T)` for
#' shorter prompts.
#'
#' Follow-up terms: Sinusoidal encodings, Rotary Position Embeddings (RoPE),
#' ALiBi.
#'
#' @param seq_len Maximum sequence length.
#' @param d_model Embedding width.
#' @param scale Standard deviation of Gaussian initialization.
#' @return Numeric matrix of positional embeddings.
#' @noRd
make_pos_embeddings <- function(seq_len, d_model, scale = 0.02) {
  # Draw small Gaussian position vectors (fixed length; no extrapolation).
  matrix(stats::rnorm(seq_len * d_model, 0, scale), nrow = seq_len, ncol = d_model)
}

#' Initialize Bigram Weight Matrix
#'
#' Role: Allocates initial random weights for the bigram table.
#'
#' Terminology & translation:
#' - Parameter initialization / symmetry breaking: Small random draws prevent
#'   identical neurons or rows from learning identical gradients.
#'
#' Mini-lesson & why it matters: Scale matters—too large saturates
#' softmax/activations early; too small starves signal flow.
#'
#' Watch-outs: Always set a seed in the caller if you need reproducible runs.
#'
#' Follow-up terms: Xavier/Glorot init, Kaiming/He init, residual scaling.
#'
#' @param vocab_size Vocabulary size `V`.
#' @param scale Standard deviation of Gaussian draws.
#' @return Square `V x V` numeric matrix.
#' @noRd
init_bigram_weights <- function(vocab_size, scale = 0.1) {
  # Square V x V table mapping each current token ID to next-token logits.
  matrix(stats::rnorm(vocab_size^2, 0, scale), nrow = vocab_size)
}

#' Execute One Bigram Optimization Step
#'
#' Role: Executes one optimization step (forward -> loss -> grad -> update).
#'
#' Terminology & translation:
#' - Training step: One pass of scoring predictions, measuring error, computing
#'   gradients, and updating weights.
#'
#' Mini-lesson & why it matters: Isolating one step makes debugging loss spikes
#' or `NaN`s much easier than inspecting a monolithic loop.
#'
#' Watch-outs: Uses full-corpus pairs; no mini-batching or gradient clipping
#' here.
#'
#' Follow-up terms: Mini-batching, gradient accumulation, checkpointing.
#'
#' @param W Bigram weight matrix.
#' @param pairs List with `x` and `y` vectors from `make_bigram_pairs()`.
#' @param lr Learning rate.
#' @return List with updated `W` and scalar `loss`.
#' @noRd
bigram_step <- function(W, pairs, lr) {
  # Gather rows for inputs x and convert logits to next-token probabilities.
  probs <- softmax_rows(W[pairs$x, , drop = FALSE])
  # Compute scalar NLL loss against targets y.
  loss <- cross_entropy_loss(probs, pairs$y)
  # Compute fused softmax + cross-entropy gradient.
  dlogits <- softmax_ce_grad(probs, pairs$y)
  # Scatter-add gradients back into the corresponding rows of W.
  dW <- accumulate_row_grads(nrow(W), pairs$x, dlogits)
  # Return updated weights and this step's loss.
  list(W = sgd_step(W, dW, lr), loss = loss)
}

#' Fit a Character Bigram Baseline via Folded SGD
#'
#' Role: Folds `steps` iterations of `bigram_step()` while recording losses.
#'
#' Terminology & translation:
#' - Training loop / fold: Repeatedly measuring error and nudging weights.
#'
#' Mini-lesson & why it matters: `Reduce()` keeps `mini_llm()` strictly
#' declarative, though large corpora benefit from mini-batches,
#' pre-allocation, and checkpointing.
#'
#' Watch-outs: Appending to `losses` inside `Reduce()` is `O(steps^2)` for
#' very large step counts.
#'
#' Follow-up terms: Epochs vs. steps, overfitting, early stopping.
#'
#' @param pairs List with `x` and `y` vectors.
#' @param vocab_size Vocabulary size `V`.
#' @param steps Number of SGD updates.
#' @param lr Learning rate.
#' @return List containing `W` and `losses`.
#' @noRd
fit_bigram <- function(pairs, vocab_size, steps, lr) {
  # Initialize weights once before folding across training steps.
  W0 <- init_bigram_weights(vocab_size)
  # Fold bigram_step() over 1..steps so the top-level wrapper stays loop-free.
  state <- Reduce(
    function(acc, step_idx) {
      # Perform one SGD step on the current accumulator weights.
      out <- bigram_step(acc$W, pairs, lr)
      # Append step loss to history (fine for demos; pre-allocate for big runs).
      list(W = out$W, losses = c(acc$losses, out$loss))
    },
    # Step indices 1..steps.
    seq_len(steps),
    # Initial accumulator state.
    init = list(W = W0, losses = numeric(0))
  )
  # Return final weight matrix W and loss vector.
  state
}

#' Sample Next Token ID With Temperature
#'
#' Role: Scales log-probabilities by temperature and draws the next token ID.
#'
#' Terminology & translation:
#' - Temperature: A knob that sharpens (`< 1`, more deterministic) or flattens
#'   (`> 1`, more diverse) the probability distribution.
#'
#' Mini-lesson & why it matters: Low temperature reduces typos on tiny texts;
#' high temperature increases novelty at the cost of coherence.
#'
#' Watch-outs: `temperature <= 0` causes division by zero or `NaN`.
#'
#' Follow-up terms: Top-k sampling, nucleus (top-p) sampling, beam search, KV
#' caching.
#'
#' @param probs_row Numeric vector of next-token probabilities.
#' @param temperature Positive sampling temperature.
#' @return Scalar integer token ID.
#' @noRd
sample_next_id <- function(probs_row, temperature = 1.0) {
  # Recover clamped log-probs and scale by temperature to control sharpness.
  logits_scaled <- log(pmax(probs_row, 1e-12)) / temperature
  # Re-normalize into a valid probability row.
  p <- softmax_rows(matrix(logits_scaled, nrow = 1))[1, ]
  # Sample one token ID weighted by p.
  sample.int(length(p), size = 1, prob = p)
}

#' Generate Bigram Continuation Text
#'
#' Role: Autoregressively generates a continuation string from `start_char`.
#'
#' Terminology & translation:
#' - Autoregressive decoding: Feeding each generated token back in as input
#'   for the next step.
#'
#' Mini-lesson & why it matters: Verifies end-to-end usability beyond scalar
#' loss numbers.
#'
#' Watch-outs: Falls back to ID `1` if `start_char` is missing from
#' `vocab$stoi`.
#'
#' Follow-up terms: KV caching, speculative decoding, repetition penalties.
#'
#' @param W Trained bigram matrix.
#' @param vocab Vocabulary list.
#' @param start_char Initial character prompt.
#' @param gen_len Number of tokens to generate.
#' @param temperature Sampling temperature.
#' @return Character scalar continuation.
#' @noRd
generate_bigram_text <- function(W, vocab, start_char, gen_len, temperature) {
  # Map prompt char to ID, falling back to 1 if absent from the vocabulary.
  start_id <- if (start_char %in% names(vocab$stoi)) vocab$stoi[[start_char]] else 1L
  # Autoregressive fold: each step conditions on the last sampled token.
  ids <- Reduce(
    function(seq_ids, step_idx) {
      # Most recently sampled token ID.
      cur <- utils::tail(seq_ids, 1)
      # Next-token probabilities for cur.
      probs_step <- softmax_rows(W[cur, , drop = FALSE])[1, ]
      # Append newly sampled ID to the growing sequence.
      c(seq_ids, sample_next_id(probs_step, temperature = temperature))
    },
    # Number of continuation steps to generate.
    seq_len(gen_len),
    # Seed with starting ID.
    init = start_id
  )
  # Decode sampled IDs back into a character string.
  decode_ids(ids, vocab)
}

#' Initialize Parameters for a 1-Block Mini-GPT
#'
#' Role: Allocates parameter matrices and bias vectors for a 1-block Mini-GPT.
#'
#' Terminology & translation:
#' - Parameter dictionary / model state: Named collection of learnable weights
#'   for embeddings, projections, FFN, and output head.
#'
#' Mini-lesson & why it matters: Keeps shapes explicit and self-documenting
#' before adding multi-layer stacking or optimizers.
#'
#' Watch-outs: No weight tying between `tok_emb` and `W_head` in this minimal
#' setup.
#'
#' Follow-up terms: Weight tying, structured initialization, parameter counting.
#'
#' @param vocab_size Vocabulary size `V`.
#' @param seq_len Maximum sequence length `T`.
#' @param d_model Hidden/embedding dimension.
#' @param d_ff Feed-forward expansion dimension.
#' @return Named list of parameter matrices and bias vectors.
#' @noRd
init_gpt_params <- function(vocab_size, seq_len, d_model, d_ff) {
  # Return all learnable parameters in one structured list.
  list(
    # Token embedding table (V x d_model).
    tok_emb = matrix(stats::rnorm(vocab_size * d_model, 0, 0.05), vocab_size, d_model),
    # Learned positional embedding table (seq_len x d_model).
    pos_emb = make_pos_embeddings(seq_len, d_model, scale = 0.02),
    # Query projection weights.
    Wq = matrix(stats::rnorm(d_model * d_model, 0, 0.1), d_model, d_model),
    # Key projection weights.
    Wk = matrix(stats::rnorm(d_model * d_model, 0, 0.1), d_model, d_model),
    # Value projection weights.
    Wv = matrix(stats::rnorm(d_model * d_model, 0, 0.1), d_model, d_model),
    # FFN expansion projection (d_model -> d_ff).
    W1 = matrix(stats::rnorm(d_model * d_ff, 0, 0.1), d_model, d_ff),
    # FFN hidden bias vector.
    b1 = rep(0, d_ff),
    # FFN contraction projection (d_ff -> d_model).
    W2 = matrix(stats::rnorm(d_ff * d_model, 0, 0.1), d_ff, d_model),
    # FFN output bias vector.
    b2 = rep(0, d_model),
    # Language-model head / unembedding matrix.
    W_head = matrix(stats::rnorm(d_model * vocab_size, 0, 0.1), d_model, vocab_size)
  )
}

#' Run a 1-Block Mini-GPT Forward Pass
#'
#' Role: Runs one residual transformer block (embeddings -> causal attention +
#' residual -> MLP + residual -> unembedding -> probabilities).
#'
#' Terminology & translation:
#' - Residual (skip) connection (`H + sublayer(H)`): An expressway for
#'   gradients and identity features that stabilizes deep networks.
#' - Unembedding / LM head: Projecting hidden states back to `vocab_size`
#'   logits.
#'
#' Mini-lesson & why it matters: In a full LLM, you stack `L` of these blocks
#' and typically add LayerNorm or RMSNorm before or after each sublayer.
#'
#' Watch-outs: Forward-only here; no backpropagation or optimizer updates for
#' `gpt_params` yet.
#'
#' Follow-up terms: Pre-LN vs. Post-LN, RMSNorm, weight tying.
#'
#' @param ids Integer vector of token IDs.
#' @param params Parameter list from `init_gpt_params()`.
#' @return List with `probs` and `weights`.
#' @noRd
gpt_forward_probs <- function(ids, params) {
  # Sequence length T of input tokens.
  seq_len <- length(ids)
  # Combine token embeddings and positional embeddings for the active span.
  H <- params$tok_emb[ids, , drop = FALSE] + params$pos_emb[seq_len(seq_len), , drop = FALSE]
  # Invoke the compiled C++ Armadillo causal self-attention kernel.
  attn <- causal_attention_forward_with_weights(
    # Query matrix Q.
    H %*% params$Wq,
    # Key matrix K.
    H %*% params$Wk,
    # Value matrix V.
    H %*% params$Wv
  )
  # Residual skip connection after attention to stabilize gradient flow.
  H <- H + attn$context
  # Residual skip connection after the position-wise MLP block.
  H <- H + mlp_block(H, params$W1, params$b1, params$W2, params$b2)
  # Return next-token probabilities and attention weights for inspection.
  list(
    # Project hidden states to logits and convert rows to probabilities.
    probs = softmax_rows(H %*% params$W_head),
    # T x T attention weights for row-sum and causal-mask checks.
    weights = attn$weights
  )
}

#' Assemble Standardized Mini-LLM Output Bundle
#'
#' Role: Assembles metrics, sample text, loss curve, attention matrix, and
#' probability table into a tidy return list.
#'
#' Terminology & translation:
#' - Output serialization / telemetry wrangling: Separating raw diagnostics
#'   from orchestration logic.
#'
#' Mini-lesson & why it matters: Consistent output schemas make it easy to
#' attach S3 print/plot methods or compare runs.
#'
#' Watch-outs: Assumes `bigram_fit$losses` has at least one entry.
#'
#' Follow-up terms: Experiment tracking, S3/R6 classes, schema validation.
#'
#' @param vocab Vocabulary list.
#' @param ids Integer vector of encoded token IDs.
#' @param bigram_fit Output list from `fit_bigram()`.
#' @param sample_text Generated character scalar.
#' @param gpt_out Output list from `gpt_forward_probs()`.
#' @return Named list containing `summary`, `sample`, `losses`,
#'   `attn_weights`, `gpt_probs`, and `vocab`.
#' @noRd
wrangle_llm_output <- function(vocab, ids, bigram_fit, sample_text, gpt_out) {
  # Extract per-step training loss trajectory.
  losses <- bigram_fit$losses
  # Build a compact summary table of key run diagnostics.
  summary_tbl <- data.frame(
    # Diagnostic names.
    metric = c("vocab_size", "n_tokens", "loss_start", "loss_end", "loss_delta"),
    # Rounded numeric values for quick scanning.
    value = c(
      vocab$vocab_size,
      length(ids),
      round(losses[1], 4),
      round(utils::tail(losses, 1), 4),
      round(utils::tail(losses, 1) - losses[1], 4)
    ),
    # Keep metric names as plain character strings.
    stringsAsFactors = FALSE
  )
  
  # Return standardized run bundle.
  list(
    summary = summary_tbl,
    sample = sample_text,
    losses = losses,
    attn_weights = gpt_out$weights,
    gpt_probs = gpt_out$probs,
    vocab = vocab
  )
}
