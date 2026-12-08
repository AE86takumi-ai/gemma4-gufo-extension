#ifndef GUFO_MODELS_GEMMA4_E4B_CONFIG_HPP_
#define GUFO_MODELS_GEMMA4_E4B_CONFIG_HPP_

#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::gemma4::e4b {

/// Architecture parameters of a `gemma4` (Nemotron 3.5 Bolt) GGUF artifact.
/// Every value is read from the file; the helpers below encode the shape
/// rules the reference graph applies per layer type.
struct Gemma4Config {
  static constexpr std::string_view kArchitecture = "gemma4";

  std::uint32_t num_layers{0};   ///< block_count, 42 on E4B.
  std::uint32_t hidden_size{0};  ///< embedding_length, 2560.
  std::uint32_t vocab_size{0};
  std::uint32_t context_length{0};
  float rms_eps{1e-6F};

  std::uint32_t num_heads{0};      ///< attention.head_count, 8.
  std::uint32_t num_kv_heads{0};   ///< attention.head_count_kv, 2.
  std::uint32_t head_dim_full{0};  ///< attention.key_length, 512.
  std::uint32_t head_dim_swa{0};   ///< attention.key_length_swa, 256.
  std::uint32_t ffn_size{0};       ///< feed_forward_length, 10240.

  /// attention.sliding_window_pattern: true selects the short-window layer.
  std::vector<bool> is_swa;
  std::uint32_t window{0};         ///< attention.sliding_window, 512.
  std::uint32_t kv_from_start{0};  ///< num_layers - shared_kv_layers.

  std::uint32_t ple_dim{0};             ///< embedding_length_per_layer, 256.
  std::uint32_t rope_dim_full{0};       ///< rope.dimension_count, 512.
  std::uint32_t rope_dim_swa{0};        ///< rope.dimension_count_swa, 256.
  float rope_base{0.0F};                ///< rope.freq_base, 1e6.
  float rope_base_swa{0.0F};            ///< rope.freq_base_swa, 1e4.
  float final_logit_softcapping{0.0F};  ///< 30.

  [[nodiscard]] bool IsSwa(std::uint32_t il) const noexcept {
    return is_swa[il];
  }
  [[nodiscard]] std::uint32_t HeadDim(std::uint32_t il) const noexcept {
    return IsSwa(il) ? head_dim_swa : head_dim_full;
  }
  [[nodiscard]] std::uint32_t NumRot(std::uint32_t il) const noexcept {
    return IsSwa(il) ? rope_dim_swa : rope_dim_full;
  }
  [[nodiscard]] float RopeBase(std::uint32_t il) const noexcept {
    return IsSwa(il) ? rope_base_swa : rope_base;
  }
  /// Layers at or past kv_from_start hold no KV of their own and read the
  /// cache of the last own-KV layer with the same SWA type.
  [[nodiscard]] bool HasKv(std::uint32_t il) const noexcept {
    return il < kv_from_start;
  }
  [[nodiscard]] std::uint32_t KvSource(std::uint32_t il) const noexcept {
    return HasKv(il) ? il : kv_from_start - (IsSwa(il) ? 2U : 1U);
  }
  [[nodiscard]] std::uint32_t QDim(std::uint32_t il) const noexcept {
    return num_heads * HeadDim(il);
  }
  [[nodiscard]] std::uint32_t KDim(std::uint32_t il) const noexcept {
    return num_kv_heads * HeadDim(il);
  }

  /// Parses and validates the `gemma4.*` metadata. Returns nullopt with
  /// `error` set when the file deviates from the shapes the runtime was
  /// written for (head k != v, missing window pattern, KV sharing that
  /// leaves no source layer, rope wider than the head).
  [[nodiscard]] static std::optional<Gemma4Config> FromGguf(
      const core::GgufReader& gguf, std::string* error);
};

}  // namespace gufo::models::gemma4::e4b

#endif  // GUFO_MODELS_GEMMA4_E4B_CONFIG_HPP_
