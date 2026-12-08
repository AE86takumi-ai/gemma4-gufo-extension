#include "e4b/chat_template.hpp"

#include <cstdlib>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// Replays the reference jinja renders (transformers environment flags) of
// the pinned Nemotron GGUF chat template. The fixture records the template
// SHA-256; its case inputs are plain OpenAI chat shapes.

#ifndef GUFO_GEMMA4_CHAT_GOLDENS
#define GUFO_GEMMA4_CHAT_GOLDENS ""
#endif

namespace {

using gufo::models::gemma4::e4b::ChatMessage;
using gufo::models::gemma4::e4b::ChatTemplateOptions;
using gufo::models::gemma4::e4b::ChatTool;
using gufo::models::gemma4::e4b::ChatToolCall;

int Fail(const std::string& msg) {
  std::cerr << "Assertion failed: " << msg << "\n";
  return 1;
}

std::string Dump(const gufo::json::Value& value) {
  return value.dump();
}

std::vector<ChatMessage> ParseMessages(const gufo::json::Value& array) {
  std::vector<ChatMessage> messages;
  for (const auto& item : array.items()) {
    ChatMessage message;
    message.role = item.member_str("role");
    if (const auto* content = item.find("content");
        content != nullptr && content->is_string()) {
      message.content = content->str();
    }
    message.reasoning_content = item.member_str("reasoning_content");
    message.tool_call_id = item.member_str("tool_call_id");
    message.name = item.member_str("name");
    if (const auto* calls = item.find("tool_calls");
        calls != nullptr && calls->is_array()) {
      for (const auto& call : calls->items()) {
        ChatToolCall parsed;
        parsed.id = call.member_str("id");
        if (const auto* function = call.find("function"); function != nullptr) {
          parsed.name = function->member_str("name");
          if (const auto* arguments = function->find("arguments");
              arguments != nullptr) {
            if (arguments->is_string()) {
              parsed.arguments_is_json_object = false;
              parsed.arguments_json = arguments->str();
            } else if (!arguments->is_null()) {
              parsed.arguments_json = Dump(*arguments);
            }
          }
        }
        message.tool_calls.push_back(std::move(parsed));
      }
    }
    messages.push_back(std::move(message));
  }
  return messages;
}

std::vector<ChatTool> ParseTools(const gufo::json::Value& array) {
  std::vector<ChatTool> tools;
  for (const auto& item : array.items()) {
    tools.push_back(ChatTool{.definition_json = Dump(item)});
  }
  return tools;
}

}  // namespace

int main() {
  std::ifstream input(GUFO_GEMMA4_CHAT_GOLDENS, std::ios::binary);
  if (!input.good()) {
    return Fail("golden fixture opens");
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  const auto fixture = gufo::json::parse(buffer.str());

  if (const auto* sha = fixture.find("template_sha256");
      sha == nullptr ||
      sha->str() != gufo::models::gemma4::e4b::kArtifactTemplateSha256) {
    return Fail("fixture template hash matches the pinned constant");
  }
  if (gufo::models::gemma4::e4b::TemplateMatchesArtifact("other template")) {
    return Fail("a foreign template does not match the pinned hash");
  }

  const auto* cases = fixture.find("cases");
  if (cases == nullptr || !cases->is_array()) {
    return Fail("fixture carries a cases array");
  }

  for (const auto& test_case : cases->items()) {
    const std::string id = test_case.member_str("id");
    const auto* messages = test_case.find("messages");
    if (messages == nullptr || !messages->is_array()) {
      return Fail("case " + id + " has messages");
    }
    std::vector<ChatTool> tools;
    if (const auto* tool_array = test_case.find("tools");
        tool_array != nullptr && tool_array->is_array()) {
      tools = ParseTools(*tool_array);
    }
    ChatTemplateOptions resolved;
    resolved.enable_thinking = test_case.find("enable_thinking") != nullptr &&
                               test_case.find("enable_thinking")->as_bool();
    resolved.preserve_thinking =
        test_case.find("preserve_thinking") != nullptr &&
        test_case.find("preserve_thinking")->as_bool();
    const bool add_generation_prompt =
        test_case.find("add_generation_prompt") != nullptr &&
        test_case.find("add_generation_prompt")->as_bool();

    std::string error;
    const auto rendered = gufo::models::gemma4::e4b::RenderGemma4Chat(
        ParseMessages(*messages), tools, resolved, add_generation_prompt,
        &error);

    if (test_case.find("expect_error") != nullptr) {
      if (rendered.has_value()) {
        return Fail("case " + id +
                    " expected an error, rendered: " + *rendered);
      }
      continue;
    }
    const auto* expected = test_case.find("expected");
    if (expected == nullptr || !expected->is_string()) {
      return Fail("case " + id + " has an expected string");
    }
    if (!rendered.has_value()) {
      return Fail("case " + id + " rendered unexpectedly failed: " + error);
    }
    if (*rendered != expected->str()) {
      std::cerr << "case " << id << "\n  got:    " << *rendered
                << "\n  want:   " << expected->str() << "\n";
      return Fail("case " + id + " rendered bytes match the golden");
    }
  }

  std::cout << "gemma4 chat template goldens passed (" << cases->size()
            << " cases)\n";
  return 0;
}
