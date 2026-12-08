#include "e4b/config.hpp"

#include <variant>

namespace gufo::models::gemma4::e4b {
namespace {

struct Reader {
  const core::GgufReader& gguf;
  std::string* error;
  bool ok{true};

  void Fail(std::string message) {
    if (ok && error != nullptr) {
      *error = std::move(message);
    }
    ok = false;
  }

  std::uint32_t U32(std::string_view key, std::uint32_t fallback = 0,
                    bool required = true) {
    const auto value = gguf.GetMetadataUint32(key);
    if (value.has_value()) {
      return *value;
    }
    if (required || gguf.FindMetadata(key) != nullptr) {
      Fail("missing or invalid GGUF integer " + std::string(key));
    }
    return fallback;
  }

  float F32(std::string_view key, float fallback, bool required = true) {
    const auto value = gguf.GetMetadataFloat32(key);
    if (!value.has_value() && (required || gguf.FindMetadata(key) != nullptr)) {
      Fail("missing or invalid GGUF float " + std::string(key));
      return fallback;
    }
    return value.value_or(fallback);
  }
};

}  // namespace

std::optional<Gemma4Config> Gemma4Config::FromGguf(const core::GgufReader& gguf,
                                                   std::string* error) {
  Reader r{gguf, error};
  if (gguf.GetMetadataString("general.architecture") != kArchitecture) {
    r.Fail("GGUF architecture is not gemma4");
    return std::nullopt;
  }
  const std::string p(kArchitecture);

  Gemma4Config c;
  c.num_layers = r.U32(p + ".block_count");
  c.hidden_size = r.U32(p + ".embedding_length");
  c.vocab_size = r.U32(p + ".vocab_size", 0, false);
  if (c.vocab_size == 0) {
    c.vocab_size = static_cast<std::uint32_t>(
        gguf.GetMetadataStringArray("tokenizer.ggml.tokens").size());
  }
  c.context_length = r.U32(p + ".context_length", 0, false);
  c.rms_eps = r.F32(p + ".attention.layer_norm_rms_epsilon", 1e-6F);

  c.num_heads = r.U32(p + ".attention.head_count");
  c.num_kv_heads = r.U32(p + ".attention.head_count_kv");
  c.head_dim_full = r.U32(p + ".attention.key_length");
  c.head_dim_swa = r.U32(p + ".attention.key_length_swa");
  // The reference requires value_length == key_length per layer type.
  if (r.U32(p + ".attention.value_length") != c.head_dim_full ||
      r.U32(p + ".attention.value_length_swa") != c.head_dim_swa) {
    r.Fail("gemma4 requires attention value_length == key_length");
  }
  c.ffn_size = r.U32(p + ".feed_forward_length");

  const auto* pattern =
      gguf.FindMetadata(p + ".attention.sliding_window_pattern");
  if (pattern == nullptr) {
    r.Fail("missing gemma4.attention.sliding_window_pattern");
  } else if (const auto* flags =
                 std::get_if<std::vector<std::uint64_t>>(&pattern->value)) {
    c.is_swa.reserve(flags->size());
    for (const auto flag : *flags) {
      c.is_swa.push_back(flag != 0);
    }
  } else {
    r.Fail("sliding_window_pattern must be an integer array");
  }
  if (c.is_swa.size() != c.num_layers) {
    r.Fail("sliding_window_pattern length differs from block_count");
  }

  c.window = r.U32(p + ".attention.sliding_window");
  const std::uint32_t shared_kv =
      r.U32(p + ".attention.shared_kv_layers", 0, false);
  if (shared_kv > 0 && (c.num_layers < 2 || shared_kv > c.num_layers - 2)) {
    r.Fail("KV sharing must leave at least two own-KV layers");
    return std::nullopt;
  }
  c.kv_from_start = c.num_layers - shared_kv;

  c.ple_dim = r.U32(p + ".embedding_length_per_layer_input", 0, false);
  c.rope_dim_full = r.U32(p + ".rope.dimension_count", c.head_dim_full);
  c.rope_dim_swa =
      r.U32(p + ".rope.dimension_count_swa", c.head_dim_swa, false);
  c.rope_base = r.F32(p + ".rope.freq_base", 0.0F);
  c.rope_base_swa = r.F32(p + ".rope.freq_base_swa", c.rope_base, false);
  c.final_logit_softcapping =
      r.F32(p + ".final_logit_softcapping", 0.0F, false);

  if (c.num_layers < 2 || c.hidden_size == 0 || c.vocab_size == 0 ||
      c.num_heads == 0 || c.num_kv_heads == 0 || c.ffn_size == 0) {
    r.Fail("gemma4 metadata carries a degenerate shape");
  }
  if (c.rope_dim_full > c.head_dim_full || c.rope_dim_swa > c.head_dim_swa ||
      c.rope_dim_full % 2 != 0 || c.rope_dim_swa % 2 != 0) {
    r.Fail("gemma4 rope dimensions exceed the head dimensions");
  }
  if (c.ple_dim == 0) {
    r.Fail("gemma4 requires embedding_length_per_layer");
  }
  if (r.ok) {
    return c;
  }
  return std::nullopt;
}

}  // namespace gufo::models::gemma4::e4b
