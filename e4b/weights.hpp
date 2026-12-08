#ifndef GUFO_MODELS_GEMMA4_E4B_WEIGHTS_HPP_
#define GUFO_MODELS_GEMMA4_E4B_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <optional>
#include <string_view>
#include <vector>

#include "e4b/config.hpp"

namespace gufo::models::gemma4::e4b {

/// Non-owning view of one GGUF tensor. `rows` x `cols` follows the GGUF
/// convention: cols (ne[0]) is the contiguous reduction dimension, rows
/// (ne[1]) the output dimension.
struct TensorRef {
  const void* data{nullptr};
  core::GgmlType type{core::GgmlType::kF32};
  std::uint64_t cols{0};
  std::uint64_t rows{1};
  std::uint64_t file_offset{0};  ///< Byte offset inside the owning shard.
  std::uint32_t shard{0};        ///< Mapped region index in the reader.
  std::string_view name;

  [[nodiscard]] bool empty() const noexcept { return data == nullptr; }
  [[nodiscard]] std::uint64_t ElementCount() const noexcept {
    return cols * rows;
  }
  /// Encoded bytes of one row (`cols` elements) in this format.
  [[nodiscard]] std::size_t RowBytes() const noexcept;
  [[nodiscard]] std::size_t SizeBytes() const noexcept {
    return RowBytes() * rows;
  }
};

/// Per-block tensors. Every layer carries the full set (the KV-shared tail
/// layers exist but alias another layer's cache at runtime), with the
/// head-dimension split between SWA and full layers resolved from config.
struct LayerWeights {
  TensorRef attn_norm;       ///< [hidden]
  TensorRef wq;              ///< [hidden -> num_heads * HeadDim(il)]
  TensorRef q_norm;          ///< [HeadDim(il)]
  TensorRef wk;              ///< [hidden -> num_kv_heads * HeadDim(il)]
  TensorRef k_norm;          ///< [HeadDim(il)]
  TensorRef wv;              ///< [hidden -> num_kv_heads * HeadDim(il)]
  TensorRef wo;              ///< [num_heads * HeadDim(il) -> hidden]
  TensorRef attn_post_norm;  ///< [hidden]

  TensorRef ffn_norm;       ///< [hidden]
  TensorRef ffn_gate;       ///< [hidden -> ffn_size]
  TensorRef ffn_up;         ///< [hidden -> ffn_size]
  TensorRef ffn_down;       ///< [ffn_size -> hidden]
  TensorRef ffn_post_norm;  ///< [hidden]

  TensorRef inp_gate;   ///< [hidden -> ple_dim] PLE gate projection
  TensorRef proj;       ///< [ple_dim -> hidden] PLE output projection
  TensorRef post_norm;  ///< [hidden] PLE output norm
  TensorRef out_scale;  ///< [1] per-layer residual scale, F32
};

/// Everything the forward needs from the artifact, bound to the mapped
/// file. The lm_head is tied: `output` aliases `token_embd`.
struct ModelWeights {
  Gemma4Config config;
  TensorRef token_embd;     ///< [hidden -> vocab]
  TensorRef output;         ///< Tied: aliases token_embd.
  TensorRef output_norm;    ///< [hidden]
  TensorRef ple_embd;       ///< [ple_dim * num_layers -> vocab]
  TensorRef ple_proj;       ///< [hidden -> ple_dim * num_layers]
  TensorRef ple_proj_norm;  ///< [ple_dim]
  TensorRef rope_freqs;     ///< [rope_dim_full / 2] frequency factors
  std::vector<LayerWeights> layers;

  /// Binds and validates the artifact. Tensor payloads stay mapped and
  /// untouched; only headers are read.
  [[nodiscard]] static std::optional<ModelWeights> Bind(
      const core::GgufReader& reader, std::string* error_msg = nullptr);
};

}  // namespace gufo::models::gemma4::e4b

#endif  // GUFO_MODELS_GEMMA4_E4B_WEIGHTS_HPP_
