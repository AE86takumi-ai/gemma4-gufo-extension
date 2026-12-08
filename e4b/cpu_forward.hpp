#ifndef GUFO_MODELS_GEMMA4_E4B_CPU_FORWARD_HPP_
#define GUFO_MODELS_GEMMA4_E4B_CPU_FORWARD_HPP_

#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "e4b/config.hpp"

namespace gufo::models::gemma4::e4b {

/// Scalar CPU reference forward of the Gemma 4 (Nemotron 3.5 Bolt) graph:
/// per-head RMS q/k norms, un-scaled attention (Gemma scaling 1.0) with a
/// sliding window and KV-shared tail layers, gated MLPs and the per-layer
/// embedding (PLE) branch, ending in the tied lm_head with tanh softcapping.
///
/// Correctness oracle only; the HIP executor is the production path. Every
/// tensor is decoded row-by-row through the core GGML dequantizers, so this
/// reproduces the reference arithmetic without holding a dequantized copy
/// of the model.
class Gemma4CpuForward {
public:
  /// Binds all tensors the graph needs; fails when any required tensor or
  /// metadata invariant is missing.
  [[nodiscard]] static std::unique_ptr<Gemma4CpuForward> Create(
      const core::GgufReader& gguf, std::string* error);

  [[nodiscard]] const Gemma4Config& Config() const noexcept { return config_; }

  /// Number of positions already fed to the KV caches; the next Forward
  /// places its tokens at cache length, length + 1, ...
  [[nodiscard]] std::uint64_t Position() const noexcept { return cache_len_; }

  /// Advances the caches by `tokens.size()` positions. When `logits` is
  /// non-null it must hold `n_logits * vocab_size` floats and receives the
  /// softcapped logits of the last `n_logits` rows of this batch.
  void Forward(std::span<const std::int32_t> tokens, float* logits,
               std::size_t n_logits);

  /// Drops all cached KV so a new sequence can start at position 0.
  void Reset();

private:
  /// One bound tensor: contiguous rows of `row_bytes` in storage `type`.
  struct Tensor {
    const void* data{nullptr};
    core::GgmlType type{core::GgmlType::kF32};
    std::uint64_t rows{0};
    std::uint64_t cols{0};
    std::size_t row_bytes{0};

    [[nodiscard]] const void* row(std::uint64_t r) const noexcept {
      return static_cast<const char*>(data) + r * row_bytes;
    }
    [[nodiscard]] const float* floats() const noexcept {
      return static_cast<const float*>(data);
    }
  };

  struct Layer {
    Tensor attn_norm, wq, q_norm, wk, k_norm, wv, wo, attn_post_norm;
    Tensor ffn_norm, ffn_gate, ffn_up, ffn_down, ffn_post_norm;
    Tensor inp_gate, proj, post_norm, out_scale;
  };

  struct Cache {
    std::vector<float> k;  // len x (num_kv_heads * head_dim), post-rope
    std::vector<float> v;  // len x (num_kv_heads * head_dim), post-RMS
    std::uint64_t len{0};
  };

  Gemma4CpuForward() = default;

  static void Bind(const core::GgufReader& gguf, const std::string& name,
                   std::uint64_t rows, std::uint64_t cols, bool required,
                   Tensor* out, std::string* error, bool* ok);
  void RmsNorm(std::span<float> x, const float* weight, float eps) const;

  Gemma4Config config_;
  std::vector<Layer> layers_;
  std::vector<Cache> caches_;  // indexed by layer; only HasKv layers grow
  std::vector<float> inv_freq_full_;
  std::vector<float> inv_freq_swa_;
  Tensor token_embd_;
  Tensor output_norm_;
  Tensor ple_embd_;
  Tensor ple_proj_;
  Tensor ple_proj_norm_;
  std::uint64_t cache_len_{0};
};

}  // namespace gufo::models::gemma4::e4b

#endif  // GUFO_MODELS_GEMMA4_E4B_CPU_FORWARD_HPP_
