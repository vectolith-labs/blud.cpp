# blud.cpp

Native C++20 agent runtime and inference engine for BLUD.

Version 0.5.0 contains BLUD's native C++20 agent runtime and an in-process Llama-family CPU inference path. The runtime, model loading, tokenizer, sampler, tensor operations, task execution, memory and tool policy belong to BLUD; this repository does not wrap or delegate inference to Python, PyTorch, llama.cpp, or a model server.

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

The implementation is not yet production-complete or performance-equivalent to mature inference engines. GGUF files are currently read into process memory; supported quantized tensors are expanded to float during model initialization; the CPU kernels are scalar and single-threaded; generation is non-streaming; the tokenizer supports SentencePiece/llama vocabularies but not GPT-2 BPE; and only the Llama architecture is implemented. The CI model is a deterministic synthetic GGUF fixture, not a real pretrained checkpoint. These are explicit engineering limitations, not silently claimed capabilities. A real-checkpoint compatibility suite, memory-mapped tensor storage, direct quantized execution, broader GGML quantization, model-specific chat templates, cancellation-aware streaming, SIMD/threaded kernels and additional BLUD-owned architectures remain required before a production-readiness claim.

## Durable agent state

`FileMemoryStore` and `FileTaskStore` preserve session transcripts and task state across process restarts. They are single-process stores; do not share their directories across multiple processes.

## Runtime security

Tool arguments are untrusted and must be validated by each tool. Approval-required tools are denied unless an application-supplied policy authorizes them. Run untrusted tools in an OS-level sandbox outside this core library.
