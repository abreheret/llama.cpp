// NemoChonk (Mistral 5 Nano) Metal decode engine.
// Replaces the ggml graph for single-token decode steps with ~10 fused kernels per layer, reading the weights,
// the KV cache, the recurrent states and the indexer cache of llama.cpp in place. Enabled with LLAMA_NEMO=1
// (LLAMA_NEMO=check also runs the graph and compares every layer).
#pragma once

struct llama_model;
struct llama_cparams;
struct llama_ubatch;
struct ggml_tensor;
struct llama_memory_context_i;

struct nemo_engine;

// NULL when LLAMA_NEMO is not set or the model / context is not supported
nemo_engine * nemo_engine_init(const llama_model & model, const llama_cparams & cparams);
void          nemo_engine_free(nemo_engine * eng);

bool nemo_engine_check_mode(const nemo_engine * eng);

// decode the 1 to 4 tokens of ubatch (one sequence), whose memory context is applied: write the logits of its output
// tokens in order, and with h_nextn the normalized head input of every token (n_embd floats each, MTP draft), or into
// the rows h_dev_rows of the device tensor h_dev.
// false: the step is not supported (the caller runs the graph instead), nothing was changed
// MTP draft context: h_in is the target h_nextn device buffer, read at the state rows of the batch
bool nemo_engine_decode(nemo_engine * eng, const llama_ubatch & ubatch, llama_memory_context_i * mctx, float * logits, float * h_nextn,
        const ggml_tensor * h_dev = nullptr, const int32_t * h_dev_rows = nullptr, const ggml_tensor * h_in = nullptr);
bool nemo_engine_is_mtp(const nemo_engine * eng);

// tokens processed by the context (any path): an MTP draft adds them to its reduced head
void nemo_engine_observe(nemo_engine * eng, const int32_t * tokens, int n);

// logits of output j of the last step (engine memory, valid until the next step)
const float * nemo_engine_logits_row(const nemo_engine * eng, int j);

// check mode: save the recurrent states, let the graph run (the eval callback keeps its layer outputs),
// restore the states, decode with the engine, compare
bool nemo_engine_snapshot (nemo_engine * eng, const llama_ubatch & ubatch, llama_memory_context_i * mctx);
void nemo_engine_restore  (nemo_engine * eng);
bool nemo_engine_eval_cb  (ggml_tensor * t, bool ask, void * user_data);
void nemo_engine_compare  (nemo_engine * eng, const float * ref_logits, int n_out);
