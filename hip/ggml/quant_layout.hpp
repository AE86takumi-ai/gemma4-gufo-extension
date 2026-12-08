// Quantized row geometry used by the extension's host-side sizing and kernel
// dispatch. Kept local so the extension does not depend on where Gufo places
// its GGUF layout helpers between releases.
#ifndef GUFO_MODELS_GEMMA4_HIP_GGML_QUANT_LAYOUT_HPP_
#define GUFO_MODELS_GEMMA4_HIP_GGML_QUANT_LAYOUT_HPP_

#include <cstddef>
#include <gufo/ext/gguf_reader.hpp>

namespace gufo::models::gemma4::ggml {

/// Logical elements represented by one block of `type`, or zero when the
/// extension does not dispatch that storage type.
[[nodiscard]] constexpr std::size_t QuantLayoutBlockElements(
    core::GgmlType type) noexcept {
  switch (type) {
    case core::GgmlType::kQ4_0:
    case core::GgmlType::kQ4_1:
    case core::GgmlType::kQ5_0:
    case core::GgmlType::kQ5_1:
    case core::GgmlType::kQ8_0:
    case core::GgmlType::kQ8_1:
    case core::GgmlType::kIQ4_NL:
      return 32;
    case core::GgmlType::kQ2_K:
    case core::GgmlType::kQ3_K:
    case core::GgmlType::kQ4_K:
    case core::GgmlType::kQ5_K:
    case core::GgmlType::kQ6_K:
    case core::GgmlType::kQ8_K:
      return 256;
    default:
      return 0;
  }
}

/// Encoded bytes in one block of `type`, or zero when unsupported.
[[nodiscard]] constexpr std::size_t QuantLayoutBlockBytes(
    core::GgmlType type) noexcept {
  switch (type) {
    case core::GgmlType::kQ4_0:
      return 18;
    case core::GgmlType::kQ4_1:
      return 20;
    case core::GgmlType::kQ5_0:
      return 22;
    case core::GgmlType::kQ5_1:
      return 24;
    case core::GgmlType::kQ8_0:
      return 34;
    case core::GgmlType::kQ8_1:
      return 36;
    case core::GgmlType::kIQ4_NL:
      return 18;
    case core::GgmlType::kQ2_K:
      return 84;
    case core::GgmlType::kQ3_K:
      return 110;
    case core::GgmlType::kQ4_K:
      return 144;
    case core::GgmlType::kQ5_K:
      return 176;
    case core::GgmlType::kQ6_K:
      return 210;
    case core::GgmlType::kQ8_K:
      return 292;
    default:
      return 0;
  }
}

/// Bytes in one logical row of `elements` values, or zero when the type is
/// unsupported or the row is not block aligned.
[[nodiscard]] inline std::size_t QuantLayoutRowBytes(
    core::GgmlType type, std::size_t elements) noexcept {
  const std::size_t block = QuantLayoutBlockElements(type);
  if (block == 0 || elements % block != 0) {
    return 0;
  }
  return (elements / block) * QuantLayoutBlockBytes(type);
}

}  // namespace gufo::models::gemma4::ggml

#endif  // GUFO_MODELS_GEMMA4_HIP_GGML_QUANT_LAYOUT_HPP_
