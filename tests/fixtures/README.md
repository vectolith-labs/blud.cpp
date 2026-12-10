# Real inference checkpoint

The real-model integration test downloads immutable GGUF checkpoints at test time; model binaries are not stored in this source repository.

- Model: [nickypro/tinyllama-15M](https://huggingface.co/nickypro/tinyllama-15M)
- GGUF quantizations: Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0
- GGUF distribution: [RichardErkhov/nickypro_-_tinyllama-15M-gguf](https://huggingface.co/RichardErkhov/nickypro_-_tinyllama-15M-gguf)
- Immutable distribution revision: `a63941ae7ab6b208d6d5de1ba562cec95a355584`
- Files: `tinyllama-15M.Q4_0.gguf`, `tinyllama-15M.Q4_1.gguf`, `tinyllama-15M.Q5_0.gguf`, `tinyllama-15M.Q5_1.gguf` and `tinyllama-15M.Q8_0.gguf`
- License: MIT (as declared by the original model and GGUF distribution)
- Architecture: Llama 2 family; 15.2M parameters
- Intended use here: actual GGUF parsing, tensor decoding, tokenizer initialization, model loading and end-to-end CPU generation.

This is a small integration fixture, not BLUD's production assistant model. It was trained on TinyStories and is not a general-purpose or production-quality assistant. A second fixture exercises GPT-2 byte-level BPE using SmolLM2-135M:

- Model: [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
- GGUF distribution: [QuantFactory/SmolLM2-135M-GGUF](https://huggingface.co/QuantFactory/SmolLM2-135M-GGUF)
- Immutable distribution revision: `d948db3614be18259a175aafd7689a70f1cb4e2f`
- File: `SmolLM2-135M.Q4_0.gguf`
- License: Apache-2.0
- Architecture: Llama-family, 135M parameters; GPT-2 byte-level BPE tokenizer.

A third fixture validates the model-provided ChatML template using SmolLM2-135M-Instruct:

- Model: [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
- GGUF distribution: [tensorblock/SmolLM2-135M-Instruct-GGUF](https://huggingface.co/tensorblock/SmolLM2-135M-Instruct-GGUF)
- Immutable distribution revision: `6def8eee21b3e712605f9eb83d05903385d2c556`
- File: `SmolLM2-135M-Instruct-Q4_0.gguf`
- License: Apache-2.0
- Architecture: Llama-family, 135M parameters; GPT-2 byte-level BPE; ChatML message template.

The integration test must never use llama.cpp, Python, PyTorch, an inference server, or any other external runtime to execute any checkpoint: only BLUD's own C++ implementation is under test.

A fourth fixture suite validates K-quant decoding against real, MIT-licensed files from [shibatch/tinybpe1m](https://huggingface.co/shibatch/tinybpe1m). The repository explicitly provides these GGUF variants as a compact inference-engine validation suite: `tinybpe1m.BF16.gguf`, `tinybpe1m.IQ3_XXS.gguf`, `tinybpe1m.IQ3_S.gguf`, `tinybpe1m.IQ4_NL.gguf`, `tinybpe1m.IQ4_XS.gguf`, `tinybpe1m.TQ1_0.gguf`, `tinybpe1m.TQ2_0.gguf`, `tinybpe1m.Q2_K.gguf`, `tinybpe1m.Q3_K_L.gguf`, `tinybpe1m.Q3_K_M.gguf`, `tinybpe1m.Q3_K_S.gguf`, `tinybpe1m.Q4_K_M.gguf`, `tinybpe1m.Q4_K_S.gguf`, `tinybpe1m.Q5_K_M.gguf`, `tinybpe1m.Q5_K_S.gguf`, and `tinybpe1m.Q6_K.gguf`. Its model card identifies the MIT license and documents the K-quant formats.

CI pins all distribution commits rather than downloading mutable `main`. It exercises each TinyLlama quantization, SmolLM2 BPE, SmolLM2-Instruct ChatML, and the real K-quant fixtures using BLUD's own tensor row, matrix-vector, tokenizer round-trip, prompt formatting and generation paths, and records every downloaded file's SHA-256 in the workflow artifact for reproducibility and audit.
