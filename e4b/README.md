# Nemotron 3.5 Bolt E4B reference

This directory holds the Nemotron prompt renderer and E4B reference tests.
The shared Gemma 4 runtime uses the renderer; the CPU oracle and tensor map
are built for tests.

| Path | Contents |
| --- | --- |
| `chat_template.*` | Pinned Nemotron chat-template renderer and SHA-256 |
| `cpu_forward.*` | Scalar graph oracle used by the shared forward test |
| `config.*`, `weights.*` | Reference tensor map for the oracle and artifact tests |
| `tests/` | Chat-template, tensor-map and artifact contracts |

The serving path is the shared `gemma4` engine: `config.cpp` binds the
per-layer embeddings and KV provenance, `hip/executor.cpp` runs the PLE and
shared-tail layers, and `runner.cpp` serves text and batched decode. The
renderer and its Jinja goldens come from Gufo `ca93a70c`; the reference
model and tensor map come from Gufo `c5c926b9` (`feat/gemma4-support`).

The oracle decodes every weight on the fly and keeps `-O2`; it is a test
target, not shipped code.
