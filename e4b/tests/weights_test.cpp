#include "e4b/weights.hpp"

#include <cstdint>
#include <iostream>
#include <string>

#include "gufo/ext/gguf_reader.hpp"

// Binds the committed synthetic gemma4 (make_tiny_model.py) and pins the
// tensor-table contract: tied lm_head, per-layer-type attention shapes, PLE
// geometry and row-size computation. The same binder runs against the real
// E4B artifact at serve time.

#ifndef GUFO_GEMMA4_TINY_GGUF
#define GUFO_GEMMA4_TINY_GGUF ""
#endif

namespace {

using gufo::models::gemma4::e4b::ModelWeights;

int Fail(const std::string& msg) {
  std::cerr << "Assertion failed: " << msg << "\n";
  return 1;
}

#define EXPECT(cond)      \
  do {                    \
    if (!(cond)) {        \
      return Fail(#cond); \
    }                     \
  } while (false)

}  // namespace

int main() {
  std::string err;
  auto reader = gufo::core::GgufReader::OpenFile(GUFO_GEMMA4_TINY_GGUF, &err);
  if (reader == nullptr) {
    return Fail("tiny model open: " + err);
  }
  auto weights = ModelWeights::Bind(*reader, &err);
  if (!weights.has_value()) {
    return Fail("bind: " + err);
  }
  const auto& w = *weights;
  const auto& c = w.config;

  EXPECT(c.num_layers == 6);
  EXPECT(c.hidden_size == 64);
  EXPECT(c.vocab_size == 512);
  // lm_head is tied to the embedding.
  EXPECT(w.output.data == w.token_embd.data);
  EXPECT(w.token_embd.cols == 64 && w.token_embd.rows == 512);
  EXPECT(w.token_embd.type == gufo::core::GgmlType::kF32);
  EXPECT(w.token_embd.RowBytes() == 64 * 4);
  EXPECT(!w.output_norm.empty() && w.output_norm.cols == 64);
  EXPECT(!w.rope_freqs.empty() && w.rope_freqs.cols == 8);

  // PLE: one 32-wide slice per layer over the token-indexed table.
  EXPECT(w.ple_embd.cols == 32 * 6 && w.ple_embd.rows == 512);
  EXPECT(w.ple_proj.cols == 64 && w.ple_proj.rows == 192);
  EXPECT(!w.ple_proj_norm.empty() && w.ple_proj_norm.cols == 32);

  EXPECT(w.layers.size() == 6);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    const auto& l = w.layers[il];
    const std::uint64_t head = c.HeadDim(il);
    EXPECT(l.attn_norm.cols == 64);
    EXPECT(l.wq.cols == 64 && l.wq.rows == 4 * head);
    EXPECT(l.q_norm.cols == head);
    EXPECT(l.wk.rows == 2 * head && l.k_norm.cols == head);
    EXPECT(l.wv.rows == 2 * head);
    EXPECT(l.wo.cols == 4 * head && l.wo.rows == 64);
    EXPECT(l.ffn_gate.rows == 128 && l.ffn_down.cols == 128);
    EXPECT(l.inp_gate.rows == 32 && l.proj.cols == 32 && l.proj.rows == 64);
    EXPECT(l.out_scale.cols == 1 && l.out_scale.rows == 1);
    EXPECT(l.out_scale.type == gufo::core::GgmlType::kF32);
    EXPECT(!l.post_norm.empty() && !l.ffn_post_norm.empty());
  }
  // The fixture's SWA and full layers really do carry different widths.
  EXPECT(w.layers[0].wq.rows != w.layers[1].wq.rows);

  std::cout << "gemma4 weights bind passed (" << w.layers.size()
            << " layers)\n";
  return 0;
}
