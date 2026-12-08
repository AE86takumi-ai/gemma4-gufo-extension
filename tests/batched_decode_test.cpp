#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "engine.hpp"
#include "tests/check.hpp"

namespace {
namespace g4 = gufo::models::gemma4;
using gemma4_test::Require;

g4::TokenId Greedy(g4::Session& session) {
  const auto logits = session.Logits();
  return static_cast<g4::TokenId>(
      std::max_element(logits.begin(), logits.end()) - logits.begin());
}

void CheckDecode(const char* path) {
  constexpr std::uint32_t context = 4096;
  std::string error;
  g4::ModelOptions options;
  options.max_context = context;
  const auto model = g4::Model::Load(path, options, &error);
  Require(model && model->config().HasPle(), "load E4B: " + error);
  const auto ring = model->SessionRingSlots();
  const std::array<std::size_t, 4> lengths{ring - 2, ring + 17, 2022, 7};
  const std::array<std::size_t, 4> steps{12, 10, 8, 6};
  constexpr std::array<g4::TokenId, 12> seed{2271, 8803, 310,  279, 1562, 34454,
                                             9851, 3291, 2746, 264, 1199, 369};

  std::array<std::unique_ptr<g4::Session>, 4> sessions;
  std::array<std::vector<g4::TokenId>, 4> serial_tokens;
  for (std::size_t lane = 0; lane < sessions.size(); ++lane) {
    std::vector<g4::TokenId> prompt(lengths[lane], 1);
    for (std::size_t pos = 1; pos < prompt.size(); ++pos) {
      prompt[pos] = seed[(pos + lane) % seed.size()];
    }
    auto serial = model->CreateSession(context, &error);
    sessions[lane] = model->CreateSession(context, &error);
    Require(serial && sessions[lane], "create sessions: " + error);
    Require(serial->Sync(prompt, &error), "serial prefill: " + error);
    if (lane == 1) {
      // Round-trip a live sliding ring plus the shared-tail KV aliases.
      const auto snapshot = serial->SaveSnapshot(&error);
      Require(snapshot && snapshot->SizeBytes() == serial->SnapshotBytes(),
              "snapshot size: " + error);
      std::vector<std::uint8_t> payload(snapshot->SizeBytes());
      Require(snapshot->CopyTo(payload), "serialize snapshot");
      Require(sessions[lane]->RestoreSnapshot(payload, &error),
              "restore snapshot: " + error);
      Require(std::ranges::equal(serial->Logits(), sessions[lane]->Logits()),
              "restored frontier logits differ");
    } else {
      Require(sessions[lane]->Sync(prompt, &error),
              "batched prefill: " + error);
    }
    for (std::size_t step = 0; step < steps[lane]; ++step) {
      const auto token = Greedy(*serial);
      serial_tokens[lane].push_back(token);
      Require(serial->Evaluate(token, &error), "serial advance: " + error);
    }
  }

  // The HTTP runner samples each session, then hands the selected tokens to
  // EvaluateBatch. As lanes finish, widths 4, 3, 2 and 1 share the same state.
  for (std::size_t step = 0; step < steps.front(); ++step) {
    std::vector<g4::Session*> active;
    std::vector<g4::TokenId> selected;
    for (std::size_t lane = 0; lane < sessions.size(); ++lane) {
      if (step >= steps[lane]) {
        continue;
      }
      auto& session = *sessions[lane];
      const auto token = Greedy(session);
      Require(token == serial_tokens[lane][step],
              "greedy token differs at lane " + std::to_string(lane) +
                  ", step " + std::to_string(step));
      selected.push_back(token);
      active.push_back(&session);
    }
    if (active.size() == 1) {
      Require(active.front()->Evaluate(selected.front(), &error),
              "single remaining lane: " + error);
    } else {
      Require(g4::Session::EvaluateBatch(active, selected, &error),
              "batch advance: " + error);
    }
  }
}
}  // namespace

int main() {
  const char* path = std::getenv("GUFO_GEMMA4_GGUF");
  if (!path || !*path) {
    std::fprintf(stderr, "GUFO_GEMMA4_GGUF unset\n");
    return 77;
  }
  return gemma4_test::Run([&] { CheckDecode(path); });
}
