# Synthetic tiny gemma4 GGUF (all-F32 weights) for tight reference testing.
# Fixed seed; the generated file is deterministic. Arrays are given in math
# shape [rows, cols]; gguf-py emits GGUF dims in ggml order [cols, rows] with
# row-major bytes (ne0 = cols).
#
# Regenerate with (after `uv sync`-style availability of gguf + numpy):
#   uv run --with gguf --with numpy python3 make_tiny_model.py [out.gguf]
# The logits goldens in synth_logits_goldens.json were then produced by
# feeding the token list below through llama.cpp (CPU backend, one token per
# llama_decode call); see that file's "source".
import sys
from pathlib import Path

import numpy as np
from gguf import GGUFWriter

L = 6
E = 64
FFN = 128
NH, NKV = 4, 2
HD_FULL, HD_SWA = 16, 8
PLE = 32
VOCAB = 512
PATTERN = [False, True, True, False, True, False]  # swa flags; last 2 share kv
RNG = np.random.default_rng(20261110)


def main():
    path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else str(Path(__file__).parent / "gemma4-tiny-f32.gguf")
    )
    g = GGUFWriter(path, arch="gemma4", use_temp_file=False)
    g.add_string("general.name", "Gemma4 Tiny Synthetic")
    g.add_uint32("general.file_type", 0)
    g.add_uint32("gemma4.block_count", L)
    g.add_uint32("gemma4.embedding_length", E)
    g.add_uint32("gemma4.feed_forward_length", FFN)
    g.add_uint32("gemma4.attention.head_count", NH)
    g.add_uint32("gemma4.attention.head_count_kv", NKV)
    g.add_uint32("gemma4.attention.key_length", HD_FULL)
    g.add_uint32("gemma4.attention.value_length", HD_FULL)
    g.add_uint32("gemma4.attention.key_length_swa", HD_SWA)
    g.add_uint32("gemma4.attention.value_length_swa", HD_SWA)
    g.add_float32("gemma4.attention.layer_norm_rms_epsilon", 1e-6)
    g.add_uint32("gemma4.attention.sliding_window", 32)
    g.add_array("gemma4.attention.sliding_window_pattern", PATTERN)
    g.add_uint32("gemma4.attention.shared_kv_layers", 2)
    g.add_uint32("gemma4.embedding_length_per_layer_input", PLE)
    g.add_uint32("gemma4.rope.dimension_count", HD_FULL)
    g.add_uint32("gemma4.rope.dimension_count_swa", HD_SWA)
    g.add_float32("gemma4.rope.freq_base", 10000.0)
    g.add_float32("gemma4.rope.freq_base_swa", 1000.0)
    g.add_float32("gemma4.final_logit_softcapping", 30.0)
    g.add_uint32("gemma4.context_length", 128)
    toks = ["<pad>", "</s>", "<s>", "<unk>"] + [f"t{i}" for i in range(VOCAB - 4)]
    g.add_string("tokenizer.ggml.model", "gemma4")
    g.add_array("tokenizer.ggml.tokens", toks)
    g.add_array("tokenizer.ggml.scores", [0.0] * VOCAB)
    g.add_array("tokenizer.ggml.token_type", [3, 3, 3, 3] + [1] * (VOCAB - 4))
    # llama's vocab loader requires the key to exist even when unused.
    g.add_array("tokenizer.ggml.merges", ["a b"])
    g.add_uint32("tokenizer.ggml.padding_token_id", 0)
    g.add_uint32("tokenizer.ggml.eos_token_id", 1)
    g.add_uint32("tokenizer.ggml.bos_token_id", 2)
    g.add_uint32("tokenizer.ggml.unknown_token_id", 3)
    g.add_bool("tokenizer.ggml.add_bos_token", True)

    def normal(*shape, scale=0.02):
        return RNG.normal(0.0, scale, size=shape).astype(np.float32)

    def normw(n):
        return (1.0 + normal(n, scale=0.05)).astype(np.float32)

    tensors = {}
    tensors["token_embd.weight"] = normal(VOCAB, E, scale=0.05)
    tensors["output_norm.weight"] = normw(E)
    tensors["per_layer_token_embd.weight"] = normal(VOCAB, PLE * L, scale=0.01)
    tensors["per_layer_model_proj.weight"] = normal(PLE * L, E, scale=0.02)
    tensors["per_layer_proj_norm.weight"] = normw(PLE)
    tensors["rope_freqs.weight"] = (1.0 + 0.1 * np.arange(HD_FULL // 2)).astype(
        np.float32
    )
    for il in range(L):
        hd = HD_SWA if PATTERN[il] else HD_FULL
        q, kv = NH * hd, NKV * hd
        b = f"blk.{il}."
        tensors[b + "attn_norm.weight"] = normw(E)
        tensors[b + "attn_q.weight"] = normal(q, E)
        tensors[b + "attn_q_norm.weight"] = normw(hd)
        tensors[b + "attn_k.weight"] = normal(kv, E)
        tensors[b + "attn_k_norm.weight"] = normw(hd)
        tensors[b + "attn_v.weight"] = normal(kv, E)
        tensors[b + "attn_output.weight"] = normal(E, q)
        tensors[b + "post_attention_norm.weight"] = normw(E)
        tensors[b + "ffn_norm.weight"] = normw(E)
        tensors[b + "ffn_gate.weight"] = normal(FFN, E)
        tensors[b + "ffn_up.weight"] = normal(FFN, E)
        tensors[b + "ffn_down.weight"] = normal(E, FFN)
        tensors[b + "post_ffw_norm.weight"] = normw(E)
        tensors[b + "inp_gate.weight"] = normal(PLE, E)
        tensors[b + "proj.weight"] = normal(E, PLE)
        tensors[b + "post_norm.weight"] = normw(E)
        # GGUF tensors must be at least 1-D; keep the scalar as a length-1
        # vector (the real checkpoint stores it the same way).
        tensors[b + "layer_output_scale.weight"] = np.array(
            [0.5 + 0.05 * il], dtype=np.float32
        )
    for name, arr in tensors.items():
        g.add_tensor(name, arr)
    g.write_header_to_file()
    g.write_kv_data_to_file()
    g.write_tensors_to_file()
    g.close()
    print("wrote", path)


if __name__ == "__main__":
    main()
