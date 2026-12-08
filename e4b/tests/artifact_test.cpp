#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <gufo/ext/gguf_reader.hpp>
#include <string>

#include "e4b/config.hpp"
#include "e4b/weights.hpp"

// Artifact contract: the pinned Nemotron 3.5 Bolt E4B GGUF carries the E4B
// shape, its two per-layer-embedding tensors and the KV provenance the
// executor reads.

int main() {
  const char* env = std::getenv("GUFO_GEMMA4_GGUF");
  if (env == nullptr || env[0] == '\0') {
    std::fprintf(stderr, "GUFO_GEMMA4_GGUF unset\n");
    return 77;
  }
  std::string error;
  auto reader = gufo::core::GgufReader::OpenFile(env, &error);
  if (reader == nullptr) {
    std::fprintf(stderr, "open: %s\n", error.c_str());
    return 1;
  }
  auto config =
      gufo::models::gemma4::e4b::Gemma4Config::FromGguf(*reader, &error);
  if (!config.has_value()) {
    std::fprintf(stderr, "config: %s\n", error.c_str());
    return 1;
  }
  const auto& c = *config;
  bool ok = c.num_layers == 42 && c.kv_from_start == 24 && c.ple_dim == 256 &&
            c.KvSource(24) == 22 && c.KvSource(25) == 22 &&
            c.KvSource(29) == 23 && c.KvSource(41) == 23;
  if (!ok) {
    std::fprintf(stderr, "unexpected E4B config\n");
    return 1;
  }
  auto weights = gufo::models::gemma4::e4b::ModelWeights::Bind(*reader, &error);
  if (!weights.has_value()) {
    std::fprintf(stderr, "weights: %s\n", error.c_str());
    return 1;
  }
  const auto& w = *weights;
  ok = !w.ple_embd.empty() && !w.ple_proj.empty() && !w.ple_proj_norm.empty() &&
       w.layers.size() == 42 && !w.layers[0].inp_gate.empty() &&
       !w.layers[0].proj.empty() && !w.layers[0].post_norm.empty();
  if (!ok) {
    std::fprintf(stderr, "unexpected E4B tensor map\n");
    return 1;
  }
  std::printf("E4B artifact config and tensor map passed\n");
  return 0;
}
