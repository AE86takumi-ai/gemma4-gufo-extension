#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "e4b/cpu_forward.hpp"
#include "engine.hpp"
#include "gufo/ext/gguf_reader.hpp"

// The shared Gemma 4 executor must produce the scalar E4B oracle's logits on
// the same token history, including per-layer embeddings and KV-shared tail
// layers. The arithmetic is compared on the prefill frontier.

namespace {

int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (false)

std::vector<int> TopIds(std::span<const float> values, std::size_t count) {
  std::vector<int> ids(values.size());
  for (std::size_t i = 0; i < ids.size(); ++i) {
    ids[i] = static_cast<int>(i);
  }
  const std::size_t keep = std::min(count, ids.size());
  std::partial_sort(ids.begin(), ids.begin() + keep, ids.end(),
                    [&](int a, int b) { return values[a] > values[b]; });
  ids.resize(keep);
  return ids;
}

}  // namespace

int main() {
  const char* env = std::getenv("GUFO_GEMMA4_GGUF");
  if (env == nullptr || env[0] == '\0') {
    std::fprintf(stderr, "GUFO_GEMMA4_GGUF unset\n");
    return 77;
  }
  std::string error;
  auto reader = gufo::core::GgufReader::OpenFile(env, &error);
  if (!reader) {
    std::fprintf(stderr, "open: %s\n", error.c_str());
    return 1;
  }
  auto cpu =
      gufo::models::gemma4::e4b::Gemma4CpuForward::Create(*reader, &error);
  if (!cpu) {
    std::fprintf(stderr, "cpu: %s\n", error.c_str());
    return 1;
  }
  const auto& c = cpu->Config();
  const std::vector<std::int32_t> prompt = {
      1,    2271, 8803, 310,  279, 1562, 34454, 9851, 3291, 2746,
      8803, 264,  1199, 2746, 369, 5291, 27322, 310,  264,  67218};
  std::vector<float> cpu_logits(c.vocab_size);
  cpu->Forward(prompt, cpu_logits.data(), 1);

  gufo::models::gemma4::ModelOptions options;
  options.max_context = 4096;
  auto model = gufo::models::gemma4::Model::Load(env, options, &error);
  if (!model) {
    std::fprintf(stderr, "model: %s\n", error.c_str());
    return 1;
  }
  auto session = model->CreateSession(4096, &error);
  if (!session) {
    std::fprintf(stderr, "session: %s\n", error.c_str());
    return 1;
  }
  if (!session->Sync(prompt, &error)) {
    std::fprintf(stderr, "sync: %s\n", error.c_str());
    return 1;
  }
  const auto gpu_logits = session->Logits();
  CHECK(gpu_logits.size() == cpu_logits.size());
  if (gpu_logits.size() != cpu_logits.size()) {
    return 1;
  }
  double dot = 0.0;
  double na = 0.0;
  double nb = 0.0;
  for (std::size_t i = 0; i < cpu_logits.size(); ++i) {
    dot += static_cast<double>(gpu_logits[i]) * cpu_logits[i];
    na += static_cast<double>(gpu_logits[i]) * gpu_logits[i];
    nb += static_cast<double>(cpu_logits[i]) * cpu_logits[i];
  }
  const double cosine = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
  const auto cpu_top = TopIds(cpu_logits, 5);
  const auto gpu_top = TopIds(gpu_logits, 5);
  std::size_t overlap = 0;
  for (int a : cpu_top) {
    overlap += std::find(gpu_top.begin(), gpu_top.end(), a) != gpu_top.end();
  }
  const float cpu_margin = cpu_logits[cpu_top[0]] - cpu_logits[cpu_top[1]];
  std::printf("shared/cpu cosine %.5f top-5 %zu/5 margin %.4f\n", cosine,
              overlap, cpu_margin);
  // A token flip is acceptable only where the exact oracle itself is near a
  // tie; the vector agreement is the graph contract.
  CHECK(cosine > 0.99);
  CHECK(cpu_top[0] == gpu_top[0] || cpu_margin < 0.5F);
  CHECK(overlap >= 4);
  return g_failures == 0 ? 0 : 1;
}
