# blud.cpp

Native C++20 agent runtime and inference engine for BLUD.

Version 0.8.0 contains BLUD's native C++20 agent runtime and an in-process Llama-family CPU inference path. The runtime, model loading, tokenizer, sampler, tensor operations, task execution, memory and tool policy belong to BLUD; this repository does not wrap or delegate inference to Python, PyTorch, llama.cpp, or a model server.

## Build

Requires CMake 3.20+ and a C++20 compiler.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
cmake --install build --prefix install

# Run a local GGUF Llama model
./build/examples/blud_infer /path/to/model.gguf "Explain the architecture"

# Measure load latency, time to first token and decode throughput
./build/examples/blud_bench /path/to/model.gguf "Explain the architecture" 128 4
```

`blud_bench` reports model-load time, time to first token, total generation time, generated token count, and decode tokens per second. It benchmarks BLUD's own C++ provider; it does not delegate execution to an external runtime.

## Native inference foundation

- GGUF v2/v3 header, metadata and tensor descriptor parsing over read-only OS memory mappings (POSIX `mmap` and Windows file mappings), without copying the model file into heap memory.
- Scalar metadata and typed metadata arrays, including tokenizer vocabulary arrays.
- Tensor bounds/alignment validation and native F32/F16/BF16/IQ3_XXS/IQ3_S/IQ4_NL/IQ4_XS/TQ1_0/TQ2_0/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_K/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K decoding, including direct quantized embedding-row and matrix-vector operations without expanding model matrices to FP32.
- GGUF tokenizer with native SentencePiece unigram segmentation, byte fallback, and GPT-2 byte-level BPE merge-rank encoding/decoding.
- Token sampling with temperature, top-k, nucleus/top-p filtering, repeat penalty and seeded randomness.
- A native Llama/Mistral CPU decoder with grouped-query attention, Mistral sliding-window support, RMSNorm, RoPE, per-layer KV cache, SwiGLU feed-forward blocks and tied/untied output embeddings.
- A concrete `LlamaCpuProvider` implementation of the runtime `ModelProvider` contract, with token-by-token partial output callbacks and cancellation checks during prompt prefill and decoding.
- Dependency-free CPU kernels: matrix multiplication, RMSNorm, softmax, SiLU, elementwise add/multiply, rotary position embedding and argmax.
- Provider-neutral runtime interface remains independent of inference implementation.

The implementation is still under active development and is not yet production-complete. The regular unit suite tests deterministic kernels and sampling without generating fake model files. A separate Ubuntu CI job downloads an immutable, MIT-licensed real TinyLlama 15M Q4_0 GGUF checkpoint and exercises GGUF parsing, tokenizer initialization, weight loading and native C++ generation; its checksum is retained as a CI artifact. The model is a small TinyStories integration fixture, not BLUD's production assistant model. Current limitations include scalar CPU kernels with bounded row-parallel matrix-vector execution; SIMD acceleration and GPU backends remain pending; arbitrary Jinja templates and template families beyond ChatML, Llama 3 and Mistral `[INST]` remain pending. Architecture code paths cover Llama and Mistral, but only Llama currently has a licensed real-checkpoint inference fixture in CI; a licensed Mistral checkpoint is still needed to validate the Mistral path end to end. GPT-2 byte-level BPE and ChatML formatting are exercised against real SmolLM2-135M base and instruct checkpoints; K-quant decoding is exercised against real MIT-licensed BF16, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0 and Q2_K through Q6_K GGUF fixtures. The streaming callback currently publishes cumulative decoded text; a chunk-optimized decoder is still needed to avoid repeated prefix decoding. IQ2 and IQ1 importance-matrix formats, a real Q8_K fixture, GPU acceleration, and additional architectures remain outstanding. Real-checkpoint compatibility must expand across model families and quantization formats, and memory use, numerical parity, throughput and cancellation behavior must be measured before production readiness is claimed.

## Durable agent state

`FileMemoryStore` and `FileTaskStore` preserve session transcripts and task state across process restarts. They are single-process stores; do not share their directories across multiple processes.

## Runtime security

Tool arguments are untrusted and must be validated by each tool. Approval-required tools are denied unless an application-supplied policy authorizes them. Run untrusted tools in an OS-level sandbox outside this core library.

## License

MIT. See [LICENSE](LICENSE). Third-party attributions are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
