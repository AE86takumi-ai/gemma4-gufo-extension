#include "e4b/weights.hpp"

#include <initializer_list>
#include <string>

namespace gufo::models::gemma4::e4b {
namespace {

using core::GgmlType;

struct Format {
  std::uint32_t block;
  std::uint32_t bytes;
};

/// Storage geometry of the formats this runtime decodes. Unknown types get a
/// zero block, which every validation below rejects.
[[nodiscard]] Format FormatOf(GgmlType type) noexcept {
  switch (type) {
    case GgmlType::kF32:
      return {1, 4};
    case GgmlType::kF16:
    case GgmlType::kBF16:
      return {1, 2};
    case GgmlType::kQ8_0:
      return {32, 34};
    case GgmlType::kIQ4_NL:
      return {32, 18};
    case GgmlType::kQ4_K:
      return {256, 144};
    case GgmlType::kQ5_K:
      return {256, 176};
    case GgmlType::kQ6_K:
      return {256, 210};
    default:
      return {0, 0};
  }
}

struct Binder {
  const core::GgufReader& reader;
  std::string* error;
  bool ok{true};

  void Fail(const std::string& message) {
    if (ok && error != nullptr) {
      *error = message;
    }
    ok = false;
  }

  /// Binds `name` with the exact shape and one of the accepted formats.
  TensorRef Get(const std::string& name, std::uint64_t cols, std::uint64_t rows,
                std::initializer_list<GgmlType> types, bool required = true) {
    TensorRef t;
    const auto* info = reader.FindTensor(name);
    if (info == nullptr) {
      if (required) {
        Fail("missing tensor " + name);
      }
      return t;
    }
    const auto& d = info->dimensions;
    const std::uint64_t got_cols = d.size() > 0 ? d[0] : 1;
    const std::uint64_t got_rows = d.size() > 1 ? d[1] : 1;
    if (got_cols != cols || got_rows != rows || d.size() > 2) {
      Fail("tensor " + name + " has shape [" + std::to_string(got_cols) + ", " +
           std::to_string(got_rows) + "], expected [" + std::to_string(cols) +
           ", " + std::to_string(rows) + "]");
      return t;
    }
    bool type_ok = false;
    for (auto type : types) {
      type_ok = type_ok || info->type == type;
    }
    const Format format = FormatOf(info->type);
    if (!type_ok || format.block == 0 || cols % format.block != 0) {
      Fail("tensor " + name + " has unsupported format " +
           std::string(core::ToString(info->type)));
      return t;
    }
    t.data = info->data;
    t.type = info->type;
    t.cols = cols;
    t.rows = rows;
    t.name = info->name;
    // Locate the shard so disk readers can address the payload directly, and
    // so a payload running past its shard is caught here rather than as a
    // fault later.
    const auto regions = reader.GetMappedRegions();
    const auto address = reinterpret_cast<std::uintptr_t>(info->data);
    bool inside = false;
    for (std::uint32_t i = 0; i < regions.size(); ++i) {
      const auto base = reinterpret_cast<std::uintptr_t>(regions[i].data);
      if (address >= base && address < base + regions[i].size) {
        t.shard = i;
        t.file_offset = address - base;
        inside = t.SizeBytes() <= regions[i].size - t.file_offset;
        break;
      }
    }
    if (!inside) {
      Fail("tensor " + name + " is truncated");
      return TensorRef{};
    }
    return t;
  }

  LayerWeights Layer(std::uint32_t il, const Gemma4Config& c) {
    LayerWeights l;
    const std::string p = "blk." + std::to_string(il) + ".";
    const std::uint64_t hidden = c.hidden_size;
    const std::uint64_t q_dim = c.QDim(il);
    const std::uint64_t k_dim = c.KDim(il);
    const std::uint64_t head = c.HeadDim(il);
    const auto dense = {GgmlType::kQ4_K, GgmlType::kQ5_K, GgmlType::kQ6_K,
                        GgmlType::kQ8_0, GgmlType::kF16,  GgmlType::kBF16,
                        GgmlType::kF32};

    l.attn_norm = Get(p + "attn_norm.weight", hidden, 1, {GgmlType::kF32});
    l.wq = Get(p + "attn_q.weight", hidden, q_dim, dense);
    l.q_norm = Get(p + "attn_q_norm.weight", head, 1, {GgmlType::kF32});
    l.wk = Get(p + "attn_k.weight", hidden, k_dim, dense);
    l.k_norm = Get(p + "attn_k_norm.weight", head, 1, {GgmlType::kF32});
    l.wv = Get(p + "attn_v.weight", hidden, k_dim, dense);
    l.wo = Get(p + "attn_output.weight", q_dim, hidden, dense);
    l.attn_post_norm =
        Get(p + "post_attention_norm.weight", hidden, 1, {GgmlType::kF32});

    l.ffn_norm = Get(p + "ffn_norm.weight", hidden, 1, {GgmlType::kF32});
    l.ffn_gate = Get(p + "ffn_gate.weight", hidden, c.ffn_size, dense);
    l.ffn_up = Get(p + "ffn_up.weight", hidden, c.ffn_size, dense);
    l.ffn_down = Get(p + "ffn_down.weight", c.ffn_size, hidden, dense);
    l.ffn_post_norm =
        Get(p + "post_ffw_norm.weight", hidden, 1, {GgmlType::kF32});

    l.inp_gate = Get(p + "inp_gate.weight", hidden, c.ple_dim, dense);
    l.proj = Get(p + "proj.weight", c.ple_dim, hidden, dense);
    l.post_norm = Get(p + "post_norm.weight", hidden, 1, {GgmlType::kF32});
    l.out_scale = Get(p + "layer_output_scale.weight", 1, 1, {GgmlType::kF32});
    return l;
  }
};

}  // namespace

std::size_t TensorRef::RowBytes() const noexcept {
  const Format f = FormatOf(type);
  if (f.block == 0 || cols % f.block != 0) {
    return 0;
  }
  return static_cast<std::size_t>(cols / f.block) * f.bytes;
}

std::optional<ModelWeights> ModelWeights::Bind(const core::GgufReader& reader,
                                               std::string* error_msg) {
  auto config = Gemma4Config::FromGguf(reader, error_msg);
  if (!config.has_value()) {
    return std::nullopt;
  }
  Binder b{reader, error_msg};
  ModelWeights w;
  w.config = *config;
  const Gemma4Config& c = w.config;
  const auto dense = {GgmlType::kQ4_K, GgmlType::kQ5_K, GgmlType::kQ6_K,
                      GgmlType::kQ8_0, GgmlType::kF16,  GgmlType::kBF16,
                      GgmlType::kF32};

  w.token_embd = b.Get("token_embd.weight", c.hidden_size, c.vocab_size, dense);
  // The lm_head is tied; an untied output.weight is rejected because the
  // reference graph for this architecture never carries one.
  w.output = w.token_embd;
  w.output_norm =
      b.Get("output_norm.weight", c.hidden_size, 1, {GgmlType::kF32});

  // The PLE table may pad beyond the vocabulary; only the token-indexed
  // prefix must exist.
  const auto* ple_info = reader.FindTensor("per_layer_token_embd.weight");
  const std::uint64_t ple_rows =
      ple_info != nullptr && ple_info->dimensions.size() == 2
          ? ple_info->dimensions[1]
          : 0;
  if (ple_rows < c.vocab_size) {
    b.Fail(
        "per_layer_token_embd.weight is missing or shorter than the "
        "vocabulary");
  } else {
    w.ple_embd =
        b.Get("per_layer_token_embd.weight",
              static_cast<std::uint64_t>(c.ple_dim) * c.num_layers, ple_rows,
              {GgmlType::kIQ4_NL, GgmlType::kQ8_0, GgmlType::kBF16,
               GgmlType::kF16, GgmlType::kF32});
  }
  w.ple_proj =
      b.Get("per_layer_model_proj.weight", c.hidden_size,
            static_cast<std::uint64_t>(c.ple_dim) * c.num_layers, dense);
  w.ple_proj_norm =
      b.Get("per_layer_proj_norm.weight", c.ple_dim, 1, {GgmlType::kF32});
  w.rope_freqs = b.Get("rope_freqs.weight", c.rope_dim_full / 2, 1,
                       {GgmlType::kF32}, false);

  w.layers.reserve(c.num_layers);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    w.layers.push_back(b.Layer(il, c));
  }
  if (!b.ok) {
    return std::nullopt;
  }
  return w;
}

}  // namespace gufo::models::gemma4::e4b
