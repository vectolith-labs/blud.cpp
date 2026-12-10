# Real inference checkpoint

The real-model integration test downloads an immutable GGUF checkpoint at test time; model binaries are not stored in this source repository.

- Model: [nickypro/tinyllama-15M](https://huggingface.co/nickypro/tinyllama-15M)
- GGUF quantizations: Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0
- GGUF distribution: [RichardErkhov/nickypro_-_tinyllama-15M-gguf](https://huggingface.co/RichardErkhov/nickypro_-_tinyllama-15M-gguf)
- Immutable distribution revision: `a63941ae7ab6b208d6d5de1ba562cec95a355584`
- Files: `tinyllama-15M.Q4_0.gguf`, `tinyllama-15M.Q4_1.gguf`, `tinyllama-15M.Q5_0.gguf`, `tinyllama-15M.Q5_1.gguf` and `tinyllama-15M.Q8_0.gguf`
- License: MIT (as declared by the original model and GGUF distribution)
- Architecture: Llama 2 family; 15.2M parameters
- Intended use here: actual GGUF parsing, tensor decoding, tokenizer initialization, model loading and end-to-end CPU generation.

This is a small integration fixture, not BLUD's production assistant model. It was trained on TinyStories and is not a general-purpose or production-quality assistant. The integration test must never use llama.cpp, Python, PyTorch, an inference server, or any other external runtime to execute the checkpoint: only BLUD's own C++ implementation is under test.

CI pins the distribution commit rather than downloading mutable `main`. It exercises each listed quantization with BLUD's own tensor row, matrix-vector and generation paths, and records every downloaded file's SHA-256 in the workflow artifact for reproducibility and audit.
