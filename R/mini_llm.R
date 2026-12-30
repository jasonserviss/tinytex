#' Run the R + C++ Mini-LLM Course Pipeline
#'
#' Single-entry facade (a clean "front door" function) for the hybrid R and
#' `RcppArmadillo` mini-LLM course. It validates user text, loads the R and C++
#' helpers, trains and samples a character-level bigram baseline, runs a
#' 1-block Mini-GPT forward pass with causal self-attention, and wrangles the
#' results into a tidy list.
#'
#' @details
#' Earlier modules separated tokenization, bigram training, sampling, and C++
#' causal attention into individual helpers. `mini_llm()` keeps the top-level
#' body strictly declarative—guarding inputs, chaining helper calls, and
#' packaging diagnostics—so learners can experiment by passing text and
#' overriding defaults without rewriting internals.
#'
#' @param text Character scalar containing the raw training corpus. Lets the
#'   user supply input data without touching internal math or indexing code.
#' @param steps Integer number of bigram optimization steps controlling how
#'   long the baseline trains.
#' @param lr Numeric learning rate (step size) for stochastic gradient
#'   descent (SGD), balancing convergence speed against oscillation.
#' @param d_model Integer hidden and embedding width `d` for the Mini-GPT
#'   forward pass, trading model capacity against runtime.
#' @param d_ff Integer feed-forward expansion width controlling position-wise
#'   MLP capacity inside the transformer block.
#' @param start_char Character scalar used as the seed prompt for
#'   autoregressive bigram generation.
#' @param gen_len Integer number of continuation tokens to sample when
#'   testing end-to-end text generation.
#' @param temperature Numeric sampling temperature (`< 1` sharpens the
#'   distribution, `> 1` flattens it) controlling output randomness.
#' @param seed Integer base random-number-generator (RNG) seed for
#'   reproducibility across bigram training and Mini-GPT initialization.
#' @param helpers_r File path to the R helper script (`llm_helpers.R`),
#'   keeping orchestration decoupled from data and math helpers.
#' @param helpers_cpp File path to the C++ Armadillo source file
#'   (`attention_helpers.cpp`), isolating compiled kernels from R.
#'
#' @return A named list produced by [wrangle_llm_output()] containing:
#'   - `summary`: A compact `data.frame` of `vocab_size`, `n_tokens`,
#'     `loss_start`, `loss_end`, and `loss_delta`.
#'   - `sample`: Autoregressively generated continuation string.
#'   - `losses`: Numeric vector of per-step bigram cross-entropy losses.
#'   - `attn_weights`: `T x T` causal self-attention weight matrix.
#'   - `gpt_probs`: Next-token probability matrix from the Mini-GPT head.
#'   - `vocab`: Vocabulary object with `chars`, `vocab_size`, `stoi`, and
#'     `itos`.
#'
#' @seealso [build_vocab()], [fit_bigram()], [generate_bigram_text()],
#'   [gpt_forward_probs()], [wrangle_llm_output()]
#' @export
#' @examples
#' \dontrun{
#' res <- mini_llm("to be or not to be, that is the question. to be or not.")
#' res$summary
#' res$sample
#' }
mini_llm <- function(
  text,                                                         # Raw training corpus (overall goal: user provides input data without touching internals).
  steps = 200L,                                                 # Number of bigram optimization steps (controls how long the baseline trains).
  lr = 1.0,                                                     # Learning rate / step size for SGD (balances convergence speed vs. oscillation).
  d_model = 16L,                                                # Hidden/embedding width d for the Mini-GPT forward pass (capacity vs. speed).
  d_ff = 32L,                                                   # Feed-forward expansion width (position-wise MLP capacity in the transformer block).
  start_char = "t",                                             # Seed character for autoregressive decoding (prompts the bigram generator).
  gen_len = 30L,                                                # Number of continuation tokens to sample (tests end-to-end text output).
  temperature = 0.8,                                            # Sampling temperature (< 1 sharpens, > 1 flattens; controls output randomness).
  seed = 42L,                                                   # Base RNG seed for reproducibility (anchors both training and initial state).
  helpers_r = "llm_helpers.R",                                  # Path to R helper library (keeps orchestration decoupled from math/data helpers).
  helpers_cpp = "attention_helpers.cpp"                         # Path to C++ Armadillo attention source (isolates compiled kernels from R).
) {
  stopifnot(is.character(text), length(text) == 1L, nzchar(text)) # Input contract guard: fail fast on empty/non-string data before spending compile time.

  source(helpers_r, local = TRUE)                               # Load R helpers into this call's local environment (avoids polluting global workspace).
  Rcpp::sourceCpp(helpers_cpp)                                  # Compile & bind C++ attention kernels (bridges R orchestration to fast Armadillo math).

  set.seed(seed)                                                # Seed RNG so vocabulary-adjacent draws and bigram init are repeatable.
  vocab <- build_vocab(text)                                    # Build deterministic character dictionary & ID maps (translates text <-> numbers).
  ids <- encode_text(text, vocab)                               # Encode corpus into integer token IDs (prepares sequence for indexing).
  pairs <- make_bigram_pairs(ids)                               # Create shifted (x, y) next-token pairs (sets up self-supervised learning targets).

  bigram_fit <- fit_bigram(pairs, vocab$vocab_size, steps = steps, lr = lr) # Train baseline bigram model via folded SGD (proves loss decays before attention).
  sample_text <- generate_bigram_text(                          # Autoregressively sample a continuation string from the trained baseline.
    W = bigram_fit$W,                                           # Learned V x V transition/logit table from fit_bigram().
    vocab = vocab,                                              # Lookup tables needed to map start_char and decode sampled IDs.
    start_char = start_char,                                    # Prompt character anchoring generation.
    gen_len = gen_len,                                          # Target continuation length.
    temperature = temperature                                   # Sharpness/diversity knob for next-token sampling.
  )

  set.seed(seed + 1L)                                           # Offset seed so Mini-GPT parameter init doesn't collide with bigram RNG draws.
  gpt_params <- init_gpt_params(vocab$vocab_size, length(ids), d_model = d_model, d_ff = d_ff) # Allocate embeddings, Q/K/V, MLP, and LM head (sets up architecture).
  gpt_out <- gpt_forward_probs(ids, params = gpt_params)        # Run 1-block Mini-GPT forward pass using C++ attention (demonstrates full LLM wiring).

  wrangle_llm_output(                                           # Package diagnostics, sample, weights, and probabilities into one tidy result.
    vocab = vocab,                                              # Preserves dictionary for downstream inspection or S3 methods.
    ids = ids,                                                  # Supplies sequence length / token count for summary metrics.
    bigram_fit = bigram_fit,                                    # Supplies loss trajectory for start/end/delta reporting.
    sample_text = sample_text,                                  # Includes generated continuation text in the bundle.
    gpt_out = gpt_out                                           # Attaches causal attention weights and next-token probability matrix.
  )                                                             # Implicit return: hands the standardized list back to the caller.
}


# ==============================================================================
# Helper 1: build_vocab()
# Role: Builds a vocabulary (the closed set of symbols the model knows) and
#   bidirectional lookup tables.
# Terminology & translation:
#   - Vocabulary (vocab_size): The model's dictionary of allowed units (here,
#     unique characters).
#   - Lookup tables (stoi, itos): "String-to-integer" and "integer-to-string"
#     dictionaries so text can be converted to numbers and back.
# Mini-lesson & why it matters: Neural networks only multiply numbers, not raw
#   text. Sorting unique characters makes IDs deterministic (reproducible across
#   runs), so saving weights doesn't scramble which ID means "a".
# Watch-outs: Character vocabularies are tiny and easy to debug, but sequences
#   grow long; unseen characters at inference return NA unless you add an <UNK>
#   (unknown) token.
# Follow-up terms: Byte-Pair Encoding (BPE), SentencePiece, out-of-vocabulary
#   (OOV) handling, subword tokenization.
# ==============================================================================
build_vocab <- function(text) {
  chars <- sort(unique(strsplit(text, "", fixed = TRUE)[[1]])) # Split text into individual characters, deduplicate with unique(), and sort for deterministic 1..V IDs.
  list(                                                         # Return a structured vocabulary object so maps and size stay together.
    chars = chars,                                              # Store the ordered character vector itself for inspection and debugging.
    vocab_size = length(chars),                                 # Vocabulary size (V): total number of distinct symbols the model can represent or emit.
    stoi = stats::setNames(seq_along(chars), chars),            # String-to-integer dictionary: maps each character to its integer index in 1..V.
    itos = stats::setNames(chars, seq_along(chars))             # Integer-to-string dictionary: reverses an integer index back into its character.
  )
}

# ==============================================================================
# Helper 2: encode_text()
# Role: Converts raw text into an integer vector of token IDs.
# Terminology & translation:
#   - Tokenization / encoding: Turning human-readable symbols into index
#     numbers that select rows from an embedding or logit matrix.
# Mini-lesson & why it matters: Stripping names with unname() avoids carrying
#   bulky character names inside numeric vectors during matrix indexing.
# Watch-outs: Any character not present in vocab$stoi produces NA, which will
#   break downstream indexing or loss calculations.
# Follow-up terms: Context window, attention mask, padding tokens.
# ==============================================================================
encode_text <- function(text, vocab) {
  unname(vocab$stoi[strsplit(text, "", fixed = TRUE)[[1]]])    # Split text into characters, look up each ID via stoi, and drop names for lean indexing.
}

# ==============================================================================
# Helper 3: decode_ids()
# Role: Converts predicted integer IDs back into a single character string.
# Terminology & translation:
#   - Detokenization: Reversing numeric token IDs back into human-readable text.
# Mini-lesson & why it matters: Always test decode_ids(encode_text(x, v), v) == x
#   as a round-trip invariant before training; a silent off-by-one bug here looks
#   like "bad model quality."
# Watch-outs: R's `[` lookup on named character vectors returns NA for out-of-
#   range IDs, which paste0() will silently turn into the literal string "NA".
# Follow-up terms: Canonicalization, byte-level decoding.
# ==============================================================================
decode_ids <- function(ids, vocab) {
  paste0(unname(vocab$itos[as.character(ids)]), collapse = "")  # Cast IDs to character keys, look up via itos, drop names, and concatenate into one string.
}

# ==============================================================================
# Helper 4: make_bigram_pairs()
# Role: Creates shifted (input, next-token target) pairs (x, y) for next-symbol
#   prediction.
# Terminology & translation:
#   - Autoregressive supervision / causal language modeling targets: Using the
#     sequence itself as its own labels, shifted by one step.
# Mini-lesson & why it matters: At index i, x[i] is the observed character and
#   y[i] is what should come immediately after it—no manual labeling required.
# Watch-outs: Requires length(ids) >= 2; on a 1-token input, x and y become
#   empty vectors.
# Follow-up terms: Teacher forcing, sliding-window blocks, next-token prediction.
# ==============================================================================
make_bigram_pairs <- function(ids) {
  n <- length(ids)                                              # Total number of token IDs in the encoded sequence.
  list(x = ids[-n], y = ids[-1])                                # Inputs x drop the final token; targets y drop the first so y[i] is the true successor of x[i].
}

# ==============================================================================
# Helper 5: softmax_rows()
# Role: Turns each row of raw scores (logits) into a probability distribution
#   summing to 1.
# Terminology & translation:
#   - Logits: Unnormalized model scores (can be negative, huge, or tiny).
#   - Log-sum-exp / max-subtraction trick: Subtracting each row's maximum before
#     exp()—a numerical-stability guard against overflow.
# Mini-lesson & why it matters: Without subtracting the row max, exp(1000)
#   overflows to Inf, and Inf / Inf becomes NaN.
# Watch-outs: If an entire row is -Inf, row_max is -Inf and shifted becomes NaN;
#   guard inputs if all-masked rows can occur.
# Follow-up terms: Numerical stability, temperature scaling, log-softmax.
# ==============================================================================
softmax_rows <- function(M) {
  row_max <- apply(M, 1, max)                                   # Compute the largest logit per row (margin 1) to prevent exp() overflow -> Inf/NaN.
  shifted <- sweep(M, 1, row_max, "-")                          # Subtract each row's maximum (broadcasting across columns) so the peak shifted logit is 0.
  ex <- exp(shifted)                                            # Exponentiate shifted logits into non-negative unnormalized probability masses.
  sweep(ex, 1, rowSums(ex), "/")                                # Normalize each row by its sum so every row forms a valid probability distribution.
}

# ==============================================================================
# Helper 6: cross_entropy_loss()
# Role: Computes mean negative log-likelihood (NLL) over the true next-token
#   indices.
# Terminology & translation:
#   - Cross-entropy loss: A penalty score measuring how surprised the model is
#     by the true answer; lower is better.
# Mini-lesson & why it matters: Adding eps inside log() avoids -Inf when a
#   model assigns 0 probability to a target early in training.
# Watch-outs: Assumes targets are valid 1..ncol(probs) column indices; an out-
#   of-range target index will error or misalign.
# Follow-up terms: Perplexity, Kullback-Leibler (KL) divergence, label smoothing.
# ==============================================================================
cross_entropy_loss <- function(probs, targets, eps = 1e-12) {
  idx <- cbind(seq_along(targets), targets)                     # Construct (row, target_col) matrix indices to gather p_true for each example.
  -mean(log(probs[idx] + eps))                                  # Average -log(p_true); eps prevents -Inf if an untrained model assigns 0 probability.
}

# ==============================================================================
# Helper 7: softmax_ce_grad()
# Role: Computes the gradient of cross-entropy-after-softmax with respect to
#   logits: (probs - one_hot(targets)) / N.
# Terminology & translation:
#   - Fused gradient: Combining two derivatives into one clean subtraction so
#     you don't materialize a giant Jacobian matrix.
# Mini-lesson & why it matters: If the model gives 0.9 probability to the right
#   character, the error signal is small (-0.1); if 0.01, the push is strong
#   (-0.99).
# Watch-outs: Matches mean reduction in cross_entropy_loss(); if you switch to
#   summed loss, remove the division by length(targets).
# Follow-up terms: Jacobian matrix, chain rule, gradient clipping.
# ==============================================================================
softmax_ce_grad <- function(probs, targets) {
  dlogits <- probs                                              # Copy predicted probabilities as the "soft" term of (probs - one_hot(targets)).
  idx <- cbind(seq_along(targets), targets)                     # Pair each row index with its true target column index.
  dlogits[idx] <- dlogits[idx] - 1                              # Subtract 1 at the true target positions (equivalent to subtracting a one-hot matrix).
  dlogits / length(targets)                                     # Divide by batch/sequence length to match the mean cross-entropy loss gradient.
}

# ==============================================================================
# Helper 8: accumulate_row_grads()
# Role: Sums per-example logit gradients into a vocab_size x vocab_size weight
#   gradient matrix dW using x_ids as row indices.
# Terminology & translation:
#   - Sparse gradient accumulation / scatter-add: Adding updates into only the
#     rows that were actually activated.
# Mini-lesson & why it matters: In R, a for loop is clear for learning, though
#   rowsum() or sparse matrices scale better on larger corpora.
# Watch-outs: O(N * V) memory/time if called repeatedly on huge vocabularies;
#   profile before scaling past toy corpora.
# Follow-up terms: Embedding gradients, scatter-add, sparse updates.
# ==============================================================================
accumulate_row_grads <- function(vocab_size, x_ids, dlogits) {
  dW <- matrix(0, nrow = vocab_size, ncol = vocab_size)         # Allocate a zeroed V x V gradient accumulator matching the bigram weight table.
  for (i in seq_along(x_ids)) {                                 # Loop over examples (readable for learning; rowsum() scales better on large corpora).
    r <- x_ids[i]                                               # Input character ID for example i, identifying which row of W received the gradient.
    dW[r, ] <- dW[r, ] + dlogits[i, ]                           # Scatter-add example i's logit gradient into row r of dW.
  }
  dW                                                            # Return the accumulated gradient matrix.
}

# ==============================================================================
# Helper 9: sgd_step()
# Role: Updates a parameter tensor via param - lr * grad.
# Terminology & translation:
#   - Stochastic Gradient Descent (SGD): Stepping downhill along the estimated
#     slope.
#   - Learning rate (lr): Step size—too high causes oscillation/divergence; too
#     low stalls learning.
# Mini-lesson & why it matters: Treating sgd_step as a pure function keeps
#   parameter updates auditable and easy to unit-test.
# Watch-outs: Vanilla SGD has no momentum or adaptive scaling, so deep multi-
#   layer models often need warmup or AdamW.
# Follow-up terms: Momentum, Adam / AdamW, cosine learning-rate schedule.
# ==============================================================================
sgd_step <- function(param, grad, lr) {
  param - lr * grad                                             # Pure parameter update: subtract lr-scaled gradient from the current weights.
}

# ==============================================================================
# Helper 10: gelu_approx()
# Role: Applies the tanh-based Gaussian Error Linear Unit approximation
#   elementwise.
# Terminology & translation:
#   - Non-linear activation function: The bend that lets stacked linear layers
#     approximate curved functions instead of collapsing into one matrix multiply.
# Mini-lesson & why it matters: Unlike hard ReLU (which zeroes negatives
#   abruptly), GELU smoothly weights inputs by their Gaussian cumulative
#   probability.
# Watch-outs: Cubic term M^3 can amplify very large inputs if activations are
#   unnormalized.
# Follow-up terms: SwiGLU / SiLU, vanishing/exploding activations, universal
#   approximation.
# ==============================================================================
gelu_approx <- function(M) {
  0.5 * M * (1 + tanh(sqrt(2 / pi) * (M + 0.044715 * M^3)))    # Smoothly gates M using the tanh approximation to Gaussian CDF weighting.
}

# ==============================================================================
# Helper 11: mlp_block()
# Role: Runs a two-layer position-wise feed-forward network (H -> W1 + b1 ->
#   GELU -> W2 + b2).
# Terminology & translation:
#   - Feed-Forward Network (FFN) / Multilayer Perceptron (MLP): The per-token
#     "memory/feature mixer" that complements attention's cross-token routing.
# Mini-lesson & why it matters: sweep(..., 2, b, "+") broadcasts bias vectors
#   across rows without manually replicating b into a matrix.
# Watch-outs: Dimension mismatch in W1 (d_model x d_ff) or W2 (d_ff x d_model)
#   will fail inside %*% before reaching sweep().
# Follow-up terms: Expansion ratio (d_ff / d_model), Mixture-of-Experts (MoE).
# ==============================================================================
mlp_block <- function(H, W1, b1, W2, b2) {
  hidden <- sweep(H %*% W1, 2, b1, "+")                         # Linear expansion H * W1 plus bias b1 broadcast across columns (margin 2).
  act <- gelu_approx(hidden)                                    # Apply non-linear GELU activation so stacked projections don't collapse.
  sweep(act %*% W2, 2, b2, "+")                                 # Project back to d_model and add output bias b2.
}

# ==============================================================================
# Helper 12: make_pos_embeddings()
# Role: Generates a learned seq_len x d_model position table.
# Terminology & translation:
#   - Positional embeddings: Location tags so attention knows order ("cat bites
#     dog" vs. "dog bites cat"), since dot-product attention is otherwise
#     permutation-invariant.
# Mini-lesson & why it matters: Learned tables are simple up to seq_len, but
#   cannot extrapolate past the longest training sequence.
# Watch-outs: Indexing past nrow(pos_emb) fails; slice to seq_len(T) for
#   shorter prompts.
# Follow-up terms: Sinusoidal encodings, Rotary Position Embeddings (RoPE),
#   ALiBi.
# ==============================================================================
make_pos_embeddings <- function(seq_len, d_model, scale = 0.02) {
  matrix(stats::rnorm(seq_len * d_model, 0, scale), nrow = seq_len, ncol = d_model) # Small Gaussian draws per position (fixed max length; no extrapolation).
}

# ==============================================================================
# Helper 13a: init_bigram_weights()
# Role: Allocates initial random weights for the bigram table.
# Terminology & translation:
#   - Parameter initialization / symmetry breaking: Small random draws prevent
#     identical neurons or rows from learning identical gradients.
# Mini-lesson & why it matters: Scale matters—too large saturates softmax/
#   activations early; too small starves signal flow.
# Watch-outs: Always set a seed in the caller if you need reproducible runs.
# Follow-up terms: Xavier/Glorot init, Kaiming/He init, residual scaling.
# ==============================================================================
init_bigram_weights <- function(vocab_size, scale = 0.1) {
  matrix(stats::rnorm(vocab_size^2, 0, scale), nrow = vocab_size) # Square V x V table mapping each current token ID to next-token logits.
}

# ==============================================================================
# Helper 14a: bigram_step()
# Role: Executes one optimization step (forward -> loss -> grad -> update).
# Terminology & translation:
#   - Training step: One pass of scoring predictions, measuring error, computing
#     gradients, and updating weights.
# Mini-lesson & why it matters: Isolating one step makes debugging loss spikes
#   or NaNs much easier than inspecting a monolithic loop.
# Watch-outs: Uses full-corpus pairs; no mini-batching or gradient clipping here.
# Follow-up terms: Mini-batching, gradient accumulation, checkpointing.
# ==============================================================================
bigram_step <- function(W, pairs, lr) {
  probs <- softmax_rows(W[pairs$x, , drop = FALSE])             # Gather rows for inputs x and convert logits to next-token probabilities.
  loss <- cross_entropy_loss(probs, pairs$y)                    # Compute scalar NLL loss against targets y.
  dlogits <- softmax_ce_grad(probs, pairs$y)                    # Compute fused softmax + cross-entropy gradient.
  dW <- accumulate_row_grads(nrow(W), pairs$x, dlogits)         # Scatter-add gradients back into W's rows.
  list(W = sgd_step(W, dW, lr), loss = loss)                    # Return updated weights and this step's loss.
}

# ==============================================================================
# Helper 14b: fit_bigram()
# Role: Folds steps iterations of bigram_step() while recording losses.
# Terminology & translation:
#   - Training loop / fold: Repeatedly measuring error and nudging weights.
# Mini-lesson & why it matters: Reduce() keeps mini_llm() strictly declarative,
#   though large corpora benefit from mini-batches, pre-allocation, and
#   checkpointing.
# Watch-outs: Appending to losses inside Reduce() is O(steps^2) for very large
#   step counts.
# Follow-up terms: Epochs vs. steps, overfitting, early stopping.
# ==============================================================================
fit_bigram <- function(pairs, vocab_size, steps, lr) {
  W0 <- init_bigram_weights(vocab_size)                         # Initialize weights once before folding across training steps.
  state <- Reduce(                                              # Fold bigram_step() over 1..steps so the main wrapper stays loop-free.
    function(acc, step_idx) {
      out <- bigram_step(acc$W, pairs, lr)                      # Perform one SGD step on the current accumulator weights.
      list(W = out$W, losses = c(acc$losses, out$loss))          # Append step loss to history (fine for demos; pre-allocate for big runs).
    },
    seq_len(steps),                                             # Step indices 1..steps.
    init = list(W = W0, losses = numeric(0))                    # Initial accumulator state.
  )
  state                                                         # Return final weight matrix W and loss vector.
}

# ==============================================================================
# Helper 15a: sample_next_id()
# Role: Scales log-probabilities by temperature and draws the next token ID.
# Terminology & translation:
#   - Temperature: A knob that sharpens (< 1, more deterministic) or flattens
#     (> 1, more diverse) the probability distribution.
# Mini-lesson & why it matters: Low temperature reduces typos on tiny texts;
#   high temperature increases novelty at the cost of coherence.
# Watch-outs: temperature <= 0 causes division by zero or NaN.
# Follow-up terms: Top-k sampling, nucleus (top-p) sampling, beam search, KV
#   caching.
# ==============================================================================
sample_next_id <- function(probs_row, temperature = 1.0) {
  logits_scaled <- log(pmax(probs_row, 1e-12)) / temperature    # Recover clamped log-probs and scale by temperature to control sharpness.
  p <- softmax_rows(matrix(logits_scaled, nrow = 1))[1, ]       # Re-normalize into a valid probability row.
  sample.int(length(p), size = 1, prob = p)                     # Sample one token ID weighted by p.
}

# ==============================================================================
# Helper 15b: generate_bigram_text()
# Role: Autoregressively generates a continuation string from start_char.
# Terminology & translation:
#   - Autoregressive decoding: Feeding each generated token back in as input
#     for the next step.
# Mini-lesson & why it matters: Verifies end-to-end usability beyond scalar
#   loss numbers.
# Watch-outs: Falls back to ID 1 if start_char is missing from vocab$stoi.
# Follow-up terms: KV caching, speculative decoding, repetition penalties.
# ==============================================================================
generate_bigram_text <- function(W, vocab, start_char, gen_len, temperature) {
  start_id <- if (start_char %in% names(vocab$stoi)) vocab$stoi[[start_char]] else 1L # Map prompt char to ID, falling back to 1 if absent.
  ids <- Reduce(                                                # Autoregressive fold: each step conditions on the last sampled token.
    function(seq_ids, step_idx) {
      cur <- utils::tail(seq_ids, 1)                            # Most recently sampled token ID.
      probs_step <- softmax_rows(W[cur, , drop = FALSE])[1, ]     # Next-token probabilities for cur.
      c(seq_ids, sample_next_id(probs_step, temperature = temperature)) # Append newly sampled ID to sequence.
    },
    seq_len(gen_len),                                           # Number of continuation steps to generate.
    init = start_id                                             # Seed with starting ID.
  )
  decode_ids(ids, vocab)                                        # Decode sampled IDs back into a character string.
}

# ==============================================================================
# Helper 13b: init_gpt_params()
# Role: Allocates parameter matrices and bias vectors for a 1-block Mini-GPT.
# Terminology & translation:
#   - Parameter dictionary / model state: Named collection of learnable weights
#     for embeddings, projections, FFN, and output head.
# Mini-lesson & why it matters: Keeps shapes explicit and self-documenting
#   before adding multi-layer stacking or optimizers.
# Watch-outs: No weight tying between tok_emb and W_head in this minimal setup.
# Follow-up terms: Weight tying, structured initialization, parameter counting.
# ==============================================================================
init_gpt_params <- function(vocab_size, seq_len, d_model, d_ff) {
  list(                                                         # Return all learnable parameters in one structured list.
    tok_emb = matrix(stats::rnorm(vocab_size * d_model, 0, 0.05), vocab_size, d_model), # Token embedding table (V x d_model).
    pos_emb = make_pos_embeddings(seq_len, d_model, scale = 0.02), # Learned positional embedding table (seq_len x d_model).
    Wq = matrix(stats::rnorm(d_model * d_model, 0, 0.1), d_model, d_model), # Query projection weights.
    Wk = matrix(stats::rnorm(d_model * d_model, 0, 0.1), d_model, d_model), # Key projection weights.
    Wv = matrix(stats::rnorm(d_model * d_model, 0, 0.1), d_model, d_model), # Value projection weights.
    W1 = matrix(stats::rnorm(d_model * d_ff, 0, 0.1), d_model, d_ff), # FFN expansion projection (d_model -> d_ff).
    b1 = rep(0, d_ff),                                          # FFN hidden bias vector.
    W2 = matrix(stats::rnorm(d_ff * d_model, 0, 0.1), d_ff, d_model), # FFN contraction projection (d_ff -> d_model).
    b2 = rep(0, d_model),                                       # FFN output bias vector.
    W_head = matrix(stats::rnorm(d_model * vocab_size, 0, 0.1), d_model, vocab_size) # Language-model head / unembedding matrix.
  )
}

# ==============================================================================
# Helper 16: gpt_forward_probs()
# Role: Runs one residual transformer block (embeddings -> causal attention +
#   residual -> MLP + residual -> unembedding -> probabilities).
# Terminology & translation:
#   - Residual (skip) connection (H + sublayer(H)): An expressway for gradients
#     and identity features that stabilizes deep networks.
#   - Unembedding / LM head: Projecting hidden states back to vocab_size logits.
# Mini-lesson & why it matters: In a full LLM, you stack L of these blocks and
#   typically add LayerNorm or RMSNorm before or after each sublayer.
# Watch-outs: Forward-only here; no backpropagation or optimizer updates for
#   gpt_params yet.
# Follow-up terms: Pre-LN vs. Post-LN, RMSNorm, weight tying.
# ==============================================================================
gpt_forward_probs <- function(ids, params) {
  seq_len <- length(ids)                                        # Sequence length T of input tokens.
  H <- params$tok_emb[ids, , drop = FALSE] + params$pos_emb[seq_len(seq_len), , drop = FALSE] # Combine token content and position order.
  attn <- causal_attention_forward_with_weights(                # Invoke C++ Armadillo causal self-attention kernel.
    H %*% params$Wq,                                            # Query matrix Q.
    H %*% params$Wk,                                            # Key matrix K.
    H %*% params$Wv                                             # Value matrix V.
  )
  H <- H + attn$context                                         # Residual skip connection after attention (stabilizes gradients).
  H <- H + mlp_block(H, params$W1, params$b1, params$W2, params$b2) # Residual skip connection after position-wise FFN/MLP.
  list(                                                         # Return next-token probabilities and attention map for inspection.
    probs = softmax_rows(H %*% params$W_head),                  # Project hidden states to logits and convert rows to probabilities.
    weights = attn$weights                                      # T x T attention weights for row-sum and causal-mask checks.
  )
}

# ==============================================================================
# Helper 17: wrangle_llm_output()
# Role: Assembles metrics, sample text, loss curve, attention matrix, and
#   probability table into a tidy return list.
# Terminology & translation:
#   - Output serialization / telemetry wrangling: Separating raw diagnostics
#     from orchestration logic.
# Mini-lesson & why it matters: Consistent output schemas make it easy to
#   attach S3 print/plot methods or compare runs.
# Watch-outs: Assumes bigram_fit$losses has at least one entry.
# Follow-up terms: Experiment tracking, S3/R6 classes, schema validation.
# ==============================================================================
wrangle_llm_output <- function(vocab, ids, bigram_fit, sample_text, gpt_out) {
  losses <- bigram_fit$losses                                   # Extract per-step training loss trajectory.
  summary_tbl <- data.frame(                                    # Build compact summary table of key run diagnostics.
    metric = c("vocab_size", "n_tokens", "loss_start", "loss_end", "loss_delta"), # Diagnostic names.
    value = c(                                                  # Rounded numeric values for quick scanning.
      vocab$vocab_size,
      length(ids),
      round(losses[1], 4),
      round(utils::tail(losses, 1), 4),
      round(utils::tail(losses, 1) - losses[1], 4)
    ),
    stringsAsFactors = FALSE                                    # Keep metric names as plain character strings.
  )

  list(                                                         # Return standardized run bundle.
    summary = summary_tbl,
    sample = sample_text,
    losses = losses,
    attn_weights = gpt_out$weights,
    gpt_probs = gpt_out$probs,
    vocab = vocab
  )
}
