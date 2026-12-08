#include "e4b/cpu_forward.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <limits>

#include "hip/ggml/quant_layout.hpp"

// Reference forward for the gemma4 graph as built by llama.cpp
// src/models/gemma4.cpp: LLM_NORM_RMS is rms then multiply by the stored
// weight (the GGUF conversion folds any +1), attention runs with scale 1.0
// (Gemma "self.scaling"), per-head RMS q/k norms, an unweighted RMS on
// values, causal masks with a sliding window on SWA layers, and KV-shared
// tail layers reading the cache of the last own-KV layer of the same SWA
// type. The PLE branch mirrors project_per_layer_inputs() and the in-loop
// gate/proj residual; logits end in tanh(x/30)*30.

namespace gufo::models::gemma4::e4b {
namespace {

float Dot(const float* a, const float* b, std::size_t n) noexcept {
  float sum = 0.0F;
  for (std::size_t i = 0; i < n; ++i) {
    sum += a[i] * b[i];
  }
  return sum;
}

// llama.cpp builds FFN and PLE activations with ggml_gelu: the tanh
// approximation (GGML_UNARY_OP_GELU), exactly as ggml_vec_gelu_f32.
[[nodiscard]] float Gelu(float x) noexcept {
  constexpr float kSqrt2OverPi = 0.7978845608028654F;
  constexpr float kCoefA = 0.044715F;
  return 0.5F * x *
         (1.0F + std::tanh(kSqrt2OverPi * x * (1.0F + kCoefA * x * x)));
}

bool IsSupportedType(core::GgmlType type) noexcept {
  switch (type) {
    case core::GgmlType::kF32:
    case core::GgmlType::kBF16:
    case core::GgmlType::kQ4_K:
    case core::GgmlType::kQ5_K:
    case core::GgmlType::kQ6_K:
    case core::GgmlType::kQ8_0:
    case core::GgmlType::kIQ4_NL:
      return true;
    default:
      return false;
  }
}

std::size_t RowBytesOf(core::GgmlType type, std::uint64_t cols) noexcept {
  if (type == core::GgmlType::kF32) {
    return static_cast<std::size_t>(cols) * 4U;
  }
  if (type == core::GgmlType::kBF16) {
    return static_cast<std::size_t>(cols) * 2U;
  }
  return ggml::QuantLayoutRowBytes(type, cols);
}

}  // namespace

void Gemma4CpuForward::Bind(const core::GgufReader& gguf,
                            const std::string& name, std::uint64_t rows,
                            std::uint64_t cols, bool required,
                            Gemma4CpuForward::Tensor* out, std::string* error,
                            bool* ok) {
  out->data = nullptr;
  out->rows = rows;
  out->cols = cols;
  if (!*ok) {
    return;
  }
  const auto* info = gguf.FindTensor(name);
  if (info == nullptr) {
    if (required) {
      if (error != nullptr) {
        *error = "missing GGUF tensor " + name;
      }
      *ok = false;
    }
    return;
  }
  if (info->dimensions.size() == 2 &&
      (info->dimensions[0] != cols || info->dimensions[1] != rows)) {
    if (error != nullptr) {
      *error = "GGUF tensor " + name + " has shape " +
               std::to_string(info->dimensions[1]) + "x" +
               std::to_string(info->dimensions[0]) + ", expected " +
               std::to_string(rows) + "x" + std::to_string(cols);
    }
    *ok = false;
    return;
  }
  if (!IsSupportedType(info->type)) {
    if (error != nullptr) {
      *error = "unsupported storage type for " + name;
    }
    *ok = false;
    return;
  }
  const std::size_t row_bytes = RowBytesOf(info->type, cols);
  if (row_bytes == 0 || row_bytes * rows != info->size_bytes) {
    if (error != nullptr) {
      *error = "cannot size GGUF tensor " + name;
    }
    *ok = false;
    return;
  }
  out->data = info->data;
  out->type = info->type;
  out->row_bytes = row_bytes;
}

std::unique_ptr<Gemma4CpuForward> Gemma4CpuForward::Create(
    const core::GgufReader& gguf, std::string* error) {
  auto config = Gemma4Config::FromGguf(gguf, error);
  if (!config.has_value()) {
    return nullptr;
  }
  auto self = std::unique_ptr<Gemma4CpuForward>(new Gemma4CpuForward());
  self->config_ = *config;
  bool ok = true;
  const auto& c = self->config_;
  const std::uint64_t e = c.hidden_size;
  const std::uint64_t vocab = c.vocab_size;

  Bind(gguf, "token_embd.weight", vocab, e, true, &self->token_embd_, error,
       &ok);
  Bind(gguf, "output_norm.weight", 1, e, true, &self->output_norm_, error, &ok);
  Bind(gguf, "per_layer_token_embd.weight", vocab,
       static_cast<std::uint64_t>(c.ple_dim) * c.num_layers, true,
       &self->ple_embd_, error, &ok);
  Bind(gguf, "per_layer_model_proj.weight",
       static_cast<std::uint64_t>(c.ple_dim) * c.num_layers, e, true,
       &self->ple_proj_, error, &ok);
  Bind(gguf, "per_layer_proj_norm.weight", 1, c.ple_dim, true,
       &self->ple_proj_norm_, error, &ok);

  // Proportional rope: full layers divide their frequencies by rope_freqs
  // (head_dim_full/2 floats). SWA layers use plain freq_base_swa.
  Tensor rope_freqs;
  Bind(gguf, "rope_freqs.weight", 1, c.head_dim_full / 2, true, &rope_freqs,
       error, &ok);
  if (ok && c.rope_dim_full / 2 > c.head_dim_full / 2) {
    if (error != nullptr) {
      *error = "gemma4 rope_freqs shorter than the rope half-width";
    }
    ok = false;
  }
  if (ok) {
    self->inv_freq_full_.resize(c.rope_dim_full / 2);
    const float* factors = rope_freqs.floats();
    for (std::uint32_t i = 0; i < c.rope_dim_full / 2; ++i) {
      const float base = static_cast<float>(
          std::pow(static_cast<double>(c.rope_base),
                   -2.0 * static_cast<double>(i) /
                       static_cast<double>(c.rope_dim_full)));
      self->inv_freq_full_[i] = base / factors[i];
    }
    self->inv_freq_swa_.resize(c.rope_dim_swa / 2);
    for (std::uint32_t i = 0; i < c.rope_dim_swa / 2; ++i) {
      self->inv_freq_swa_[i] = static_cast<float>(std::pow(
          static_cast<double>(c.rope_base_swa),
          -2.0 * static_cast<double>(i) / static_cast<double>(c.rope_dim_swa)));
    }
  }

  self->layers_.resize(c.num_layers);
  self->caches_.resize(c.num_layers);
  for (std::uint32_t il = 0; il < c.num_layers && ok; ++il) {
    const std::string b = "blk." + std::to_string(il) + ".";
    Layer& layer = self->layers_[il];
    const bool has_kv = c.HasKv(il);
    const std::uint64_t q_dim = c.QDim(il);
    const std::uint64_t k_dim = c.KDim(il);
    Bind(gguf, b + "attn_norm.weight", 1, e, true, &layer.attn_norm, error,
         &ok);
    Bind(gguf, b + "attn_q.weight", q_dim, e, true, &layer.wq, error, &ok);
    Bind(gguf, b + "attn_q_norm.weight", 1, c.HeadDim(il), true, &layer.q_norm,
         error, &ok);
    Bind(gguf, b + "attn_k.weight", k_dim, e, has_kv, &layer.wk, error, &ok);
    Bind(gguf, b + "attn_k_norm.weight", 1, c.HeadDim(il), has_kv,
         &layer.k_norm, error, &ok);
    Bind(gguf, b + "attn_v.weight", k_dim, e, has_kv, &layer.wv, error, &ok);
    Bind(gguf, b + "attn_output.weight", e, q_dim, true, &layer.wo, error, &ok);
    Bind(gguf, b + "post_attention_norm.weight", 1, e, true,
         &layer.attn_post_norm, error, &ok);
    Bind(gguf, b + "ffn_norm.weight", 1, e, true, &layer.ffn_norm, error, &ok);
    Bind(gguf, b + "ffn_gate.weight", c.ffn_size, e, true, &layer.ffn_gate,
         error, &ok);
    Bind(gguf, b + "ffn_up.weight", c.ffn_size, e, true, &layer.ffn_up, error,
         &ok);
    Bind(gguf, b + "ffn_down.weight", e, c.ffn_size, true, &layer.ffn_down,
         error, &ok);
    Bind(gguf, b + "post_ffw_norm.weight", 1, e, true, &layer.ffn_post_norm,
         error, &ok);
    Bind(gguf, b + "inp_gate.weight", c.ple_dim, e, true, &layer.inp_gate,
         error, &ok);
    Bind(gguf, b + "proj.weight", e, c.ple_dim, true, &layer.proj, error, &ok);
    Bind(gguf, b + "post_norm.weight", 1, e, true, &layer.post_norm, error,
         &ok);
    Bind(gguf, b + "layer_output_scale.weight", 1, 1, true, &layer.out_scale,
         error, &ok);
  }
  if (!ok) {
    return nullptr;
  }
  return self;
}

void Gemma4CpuForward::Reset() {
  for (auto& cache : caches_) {
    cache.k.clear();
    cache.v.clear();
    cache.len = 0;
  }
  cache_len_ = 0;
}

void Gemma4CpuForward::RmsNorm(std::span<float> x, const float* weight,
                               float eps) const {
  double sum = 0.0;
  for (const float value : x) {
    sum += static_cast<double>(value) * value;
  }
  const float scale = static_cast<float>(1.0 / std::sqrt(sum / x.size() + eps));
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] *= scale * (weight != nullptr ? weight[i] : 1.0F);
  }
}

void Gemma4CpuForward::Forward(std::span<const std::int32_t> tokens,
                               float* logits, std::size_t n_logits) {
  const auto& c = config_;
  const std::size_t t_count = tokens.size();
  const std::uint64_t p0 = cache_len_;
  cache_len_ += t_count;
  const std::size_t e = c.hidden_size;
  const std::size_t vocab = c.vocab_size;
  const std::size_t ple_total =
      static_cast<std::size_t>(c.ple_dim) * c.num_layers;

  std::vector<float> row_scratch(c.ffn_size);  // widest row (ffn_down)
  auto dequant_row = [&](const Tensor& w, std::uint64_t row, float* dst) {
    // Bind() rejected every unsupported storage type, so this cannot fail.
    static_cast<void>(quant::DequantizeRow(w.type, w.row(row), dst, w.cols));
  };
  // y[t*w.rows + r] = dot(w.row(r), x[t*w.cols ..]).
  auto matvec = [&](const Tensor& w, const std::vector<float>& x_in,
                    std::vector<float>& y) {
    for (std::uint64_t r = 0; r < w.rows; ++r) {
      dequant_row(w, r, row_scratch.data());
      for (std::size_t t = 0; t < t_count; ++t) {
        y[t * w.rows + r] =
            Dot(row_scratch.data(), x_in.data() + t * w.cols, w.cols);
      }
    }
  };

  // 1. Token embeddings, scaled by sqrt(n_embd) like build_inp_embd.
  std::vector<float> x(t_count * e);
  const float emb_scale = std::sqrt(static_cast<float>(e));
  std::vector<float> tmp(e);
  for (std::size_t t = 0; t < t_count; ++t) {
    dequant_row(token_embd_, static_cast<std::uint64_t>(tokens[t]), tmp.data());
    for (std::size_t i = 0; i < e; ++i) {
      x[t * e + i] = tmp[i] * emb_scale;
    }
  }

  // 2. Per-layer inputs: projected, RMS-normalized (folded scales), then
  // added to the sqrt(ple_dim)/sqrt(2)-scaled raw per-layer embedding.
  std::vector<float> ple(t_count * ple_total);
  {
    std::vector<float> projected(t_count * ple_total);
    matvec(ple_proj_, x, projected);
    // The raw per-layer embedding row enters the slice scaled by
    // sqrt(ple_dim)/sqrt(2); the normalized projection carries
    // proj_norm/sqrt(2). Verified value-by-value against the reference
    // layer-0 slice (see tests/models/gemma4 notes).
    const float raw_scale =
        std::sqrt(static_cast<float>(c.ple_dim)) / std::sqrt(2.0F);
    const float proj_eps = c.rms_eps * static_cast<float>(c.hidden_size);
    const float* proj_norm = ple_proj_norm_.floats();
    const float inv_sqrt2 = 0.70710678118654752440F;
    for (std::size_t t = 0; t < t_count; ++t) {
      dequant_row(ple_embd_, static_cast<std::uint64_t>(tokens[t]),
                  ple.data() + t * ple_total);
      for (std::size_t i = 0; i < ple_total; ++i) {
        ple[t * ple_total + i] *= raw_scale;
      }
      for (std::uint32_t il = 0; il < c.num_layers; ++il) {
        float* slice = ple.data() + t * ple_total + il * c.ple_dim;
        float* proj_slice = projected.data() + t * ple_total + il * c.ple_dim;
        RmsNorm({proj_slice, c.ple_dim}, nullptr, proj_eps);
        for (std::uint32_t i = 0; i < c.ple_dim; ++i) {
          slice[i] += proj_slice[i] * (proj_norm[i] * inv_sqrt2);
        }
      }
    }
  }

  std::vector<float> h(t_count * e);
  std::vector<float> attn_res(t_count * e);
  std::vector<float> gate_buf(t_count * c.ffn_size);
  std::vector<float> up_buf(t_count * c.ffn_size);
  const std::size_t q_max =
      c.num_heads * std::max(c.head_dim_full, c.head_dim_swa);
  std::vector<float> q(q_max * t_count);
  std::vector<float> merged(q.size());
  std::vector<float> scores;
  std::vector<float> gated(c.ple_dim);
  std::vector<float> p(e);

  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    const Layer& layer = layers_[il];
    const bool swa = c.IsSwa(il);
    const std::size_t head_dim = c.HeadDim(il);
    const std::size_t q_dim = c.QDim(il);
    const std::size_t k_dim = c.KDim(il);
    const std::size_t n_rot = c.NumRot(il);
    const std::vector<float>& inv_freq = swa ? inv_freq_swa_ : inv_freq_full_;
    // NEOX rotation: pair (i, i + n_rot/2), remaining dims untouched.
    auto rope_head = [&](float* head, std::uint64_t pos) {
      for (std::size_t i = 0; i < n_rot / 2; ++i) {
        const double angle = static_cast<double>(pos) * inv_freq[i];
        const float cos_v = static_cast<float>(std::cos(angle));
        const float sin_v = static_cast<float>(std::sin(angle));
        const float a = head[i];
        const float b = head[i + n_rot / 2];
        head[i] = a * cos_v - b * sin_v;
        head[i + n_rot / 2] = b * cos_v + a * sin_v;
      }
    };

    // attn_norm.
    for (std::size_t t = 0; t < t_count; ++t) {
      std::memcpy(h.data() + t * e, x.data() + t * e, e * sizeof(float));
      RmsNorm({h.data() + t * e, e}, layer.attn_norm.floats(), c.rms_eps);
    }

    // Q: project, per-head RMS with q_norm, rope.
    matvec(layer.wq, h, q);
    for (std::size_t t = 0; t < t_count; ++t) {
      for (std::uint32_t hh = 0; hh < c.num_heads; ++hh) {
        float* head_q = q.data() + t * q_dim + hh * head_dim;
        RmsNorm({head_q, head_dim}, layer.q_norm.floats(), c.rms_eps);
        rope_head(head_q, p0 + t);
      }
    }

    // K/V on own layers: project, norm, rope (K), then append to the cache.
    Cache& cache = caches_[c.KvSource(il)];
    if (c.HasKv(il)) {
      std::vector<float> k(t_count * k_dim);
      matvec(layer.wk, h, k);
      for (std::size_t t = 0; t < t_count; ++t) {
        for (std::uint32_t hh = 0; hh < c.num_kv_heads; ++hh) {
          RmsNorm({k.data() + t * k_dim + hh * head_dim, head_dim},
                  layer.k_norm.floats(), c.rms_eps);
          rope_head(k.data() + t * k_dim + hh * head_dim, p0 + t);
        }
      }
      std::vector<float> v(t_count * k_dim);
      matvec(layer.wv, h, v);
      for (std::size_t t = 0; t < t_count; ++t) {
        for (std::uint32_t hh = 0; hh < c.num_kv_heads; ++hh) {
          // Values: RMS without weight.
          RmsNorm({v.data() + t * k_dim + hh * head_dim, head_dim}, nullptr,
                  c.rms_eps);
        }
      }
      cache.k.resize((cache.len + t_count) * k_dim);
      cache.v.resize((cache.len + t_count) * k_dim);
      std::memcpy(cache.k.data() + cache.len * k_dim, k.data(),
                  t_count * k_dim * sizeof(float));
      std::memcpy(cache.v.data() + cache.len * k_dim, v.data(),
                  t_count * k_dim * sizeof(float));
      cache.len += t_count;
    }
    const std::uint64_t keys = cache.len;

    // Attention: scale 1.0, causal by position, window on SWA layers.
    std::fill(merged.begin(), merged.begin() + t_count * q_dim, 0.0F);
    scores.resize(keys);
    for (std::size_t t = 0; t < t_count; ++t) {
      const std::uint64_t pos = p0 + t;
      for (std::uint32_t hh = 0; hh < c.num_heads; ++hh) {
        const float* q_head = q.data() + t * q_dim + hh * head_dim;
        // Grouped-query attention: query head h reads kv head h/(n_head/n_kv).
        const std::uint32_t kv_head = hh * c.num_kv_heads / c.num_heads;
        const std::uint64_t lo =
            swa && pos + 1 > c.window ? pos + 1 - c.window : 0;
        double max_score = -std::numeric_limits<double>::infinity();
        for (std::uint64_t j = lo; j <= pos; ++j) {
          const float s =
              Dot(q_head, cache.k.data() + j * k_dim + kv_head * head_dim,
                  head_dim);
          scores[j] = s;
          max_score = std::max(max_score, static_cast<double>(s));
        }
        double sum = 0.0;
        for (std::uint64_t j = lo; j <= pos; ++j) {
          const double w = std::exp(static_cast<double>(scores[j]) - max_score);
          scores[j] = static_cast<float>(w);
          sum += w;
        }
        const float inv = static_cast<float>(1.0 / sum);
        float* out_head = merged.data() + t * q_dim + hh * head_dim;
        for (std::uint64_t j = lo; j <= pos; ++j) {
          const float weight = scores[j] * inv;
          const float* v_head = cache.v.data() + j * k_dim + kv_head * head_dim;
          for (std::size_t i = 0; i < head_dim; ++i) {
            out_head[i] += weight * v_head[i];
          }
        }
      }
    }

    // wo, attn_post_norm, residual.
    matvec(layer.wo, merged, attn_res);
    for (std::size_t t = 0; t < t_count; ++t) {
      RmsNorm({attn_res.data() + t * e, e}, layer.attn_post_norm.floats(),
              c.rms_eps);
      for (std::size_t i = 0; i < e; ++i) {
        attn_res[t * e + i] += x[t * e + i];  // attn_out
      }
    }

    // FFN: down(gelu(gate·h) * (up·h)), post norm, attn_out residual.
    for (std::size_t t = 0; t < t_count; ++t) {
      std::memcpy(h.data() + t * e, attn_res.data() + t * e, e * sizeof(float));
      RmsNorm({h.data() + t * e, e}, layer.ffn_norm.floats(), c.rms_eps);
    }
    matvec(layer.ffn_gate, h, gate_buf);
    matvec(layer.ffn_up, h, up_buf);
    for (std::size_t i = 0; i < t_count * c.ffn_size; ++i) {
      gate_buf[i] = Gelu(gate_buf[i]) * up_buf[i];
    }
    matvec(layer.ffn_down, gate_buf, x);
    for (std::size_t t = 0; t < t_count; ++t) {
      RmsNorm({x.data() + t * e, e}, layer.ffn_post_norm.floats(), c.rms_eps);
      for (std::size_t i = 0; i < e; ++i) {
        x[t * e + i] += attn_res[t * e + i];  // pe_in
      }
    }

    // PLE branch: gelu(inp_gate·x) * slice -> proj -> norm -> residual,
    // then the per-layer output scale.
    const float out_scale = *layer.out_scale.floats();
    for (std::size_t t = 0; t < t_count; ++t) {
      for (std::uint32_t i = 0; i < c.ple_dim; ++i) {
        dequant_row(layer.inp_gate, i, row_scratch.data());
        gated[i] = Gelu(Dot(row_scratch.data(), x.data() + t * e, e)) *
                   ple[t * ple_total + il * c.ple_dim + i];
      }
      for (std::uint64_t r = 0; r < e; ++r) {
        dequant_row(layer.proj, r, row_scratch.data());
        p[r] = Dot(row_scratch.data(), gated.data(), c.ple_dim);
      }
      RmsNorm({p.data(), e}, layer.post_norm.floats(), c.rms_eps);
      for (std::size_t i = 0; i < e; ++i) {
        x[t * e + i] = (x[t * e + i] + p[i]) * out_scale;
      }
    }
  }

  // Output norm, tied lm_head (raw token_embd rows), softcap.
  for (std::size_t t = 0; t < t_count; ++t) {
    std::memcpy(h.data() + t * e, x.data() + t * e, e * sizeof(float));
    RmsNorm({h.data() + t * e, e}, output_norm_.floats(), c.rms_eps);
  }
  if (logits != nullptr) {
    const std::size_t first = t_count - n_logits;
    const float cap = c.final_logit_softcapping;
    for (std::size_t r = 0; r < n_logits * vocab; ++r) {
      logits[r] = 0.0F;
    }
    // One dequantized embedding row feeds every requested position.
    for (std::size_t j = 0; j < vocab; ++j) {
      dequant_row(token_embd_, j, tmp.data());
      for (std::size_t r = 0; r < n_logits; ++r) {
        const std::size_t t = first + r;
        logits[r * vocab + j] = Dot(tmp.data(), h.data() + t * e, e);
      }
    }
    if (cap > 0.0F) {
      for (std::size_t r = 0; r < n_logits * vocab; ++r) {
        logits[r] = std::tanh(logits[r] / cap) * cap;
      }
    }
  }
}

}  // namespace gufo::models::gemma4::e4b
