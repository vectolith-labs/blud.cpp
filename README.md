# blud.cpp

Native C++20 agent runtime and inference engine for BLUD.

Version 0.4.0 adds a dependency-free GGUF reader and scalar CPU tensor kernels to the agent runtime. The inference layer is implemented in C++20 and does not call Python, PyTorch, llama.cpp, or an inference server.

## Build

Requires CMake 3.20+ and a C++20 compiler.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
cmake --install build --prefix install

# Run a local GGUF Llama model
./build/examples/blud_infer /path/to/model.gguf "Explain the architecture"
```

## Native inference foundation

- GGUF v2/v3 header, metadata and tensor descriptor parsing.
- Scalar metadata and typed metadata arrays, including tokenizer vocabulary arrays.
- Tensor bounds/alignment validation and supported tensor decoding: F32, F16, Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0.
- SentencePiece/llama vocabulary tokenizer with GGUF metadata loading, unigram Viterbi segmentation, byte-fallback support and decoding.
- Token sampling with temperature, top-k, nucleus/top-p filtering, repeat penalty and seeded randomness.
- A native Llama-family CPU decoder: RMSNorm, RoPE, grouped-query attention, per-layer KV cache, SwiGLU feed-forward blocks and tied/untied output embeddings.
- A concrete `LlamaCpuProvider` implementation of the runtime `ModelProvider` contract.
- Dependency-free CPU kernels: matrix multiplication, RMSNorm, softmax, SiLU, elementwise add/multiply, rotary position embedding and argmax.
- Provider-neutral runtime interface remains independent of inference implementation.

This is the foundation, not yet a complete text-generation engine. The current reader loads the GGUF file into process memory. Streaming generation, GPT-2 BPE tokenization, model families beyond Llama and quantized formats beyond the listed set are still being implemented. The current CPU backend uses scalar kernels and expands supported quantized weights to float during model loading. It is a functional pure-C++ reference implementation and is not yet performance- or memory-equivalent to llama.cpp. The current SentencePiece tokenizer intentionally rejects unsupported tokenizer families rather than silently producing incorrect token IDs. The current scalar kernels prioritize correctness and portability over throughput; SIMD and accelerator backends are subsequent optimizations.

## Durable agent state

`FileMemoryStore` and `FileTaskStore` preserve session transcripts and task state across process restarts. They are single-process stores; do not share their directories across multiple processes.

## Runtime security

Tool arguments are untrusted and must be validated by each tool. Approval-required tools are denied unless an application-supplied policy authorizes them. Run untrusted tools in an OS-level sandbox outside this core library.
