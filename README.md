# blud.cpp

Native C++20 runtime and CPU inference engine for BLUD. It loads supported GGUF models directly, tokenizes prompts, samples generated tokens, and exposes a provider-neutral runtime API.

BLUD owns the GGUF parser, tokenizer, CPU kernels, sampler, and transformer execution path. It does not require Python, PyTorch, llama.cpp, or a separate model server. Llama and Mistral names below describe GGUF model architectures only; they are compatibility metadata, not runtime dependencies.

## Build

Requirements: CMake 3.20+ and a C++20 compiler.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
cmake --install build --prefix install
```

On multi-configuration generators such as Visual Studio, executables are under `build/examples/Release/`.

## Run a local model

`blud_infer` accepts a GGUF model path followed by the prompt. It uses a tensor-driven generic decoder path for Llama-like GGUF architectures, including Llama, Mistral, Qwen2, and Qwen3.

Linux/macOS:

```sh
./build/examples/blud_infer /path/to/model.gguf "Explain the architecture"
```

Windows PowerShell:

```powershell
.\build\examples\Release\blud_infer.exe "C:\models\model.gguf" "Explain the architecture"
```

Useful options:

```text
--max-tokens N       Maximum generated tokens (default 128)
--temperature F      0 for greedy decoding (default 0.7)
--top-k N            Top-k filtering (default 40)
--top-p F            Nucleus threshold (default 0.95)
--repeat-penalty F   Repetition penalty (default 1.0)
--seed N             Deterministic sampling seed
--threads N          Native CPU worker count (default: hardware concurrency)
--stop TEXT          Stop before TEXT; may be repeated
--system TEXT        Optional system message
```

Example:

```sh
./build/examples/blud_infer --max-tokens 256 --temperature 0.2 \
  --system "You are a concise coding assistant." \
  /path/to/model.gguf "Write a C++20 hello world program"
```

Model files must be supplied separately. Vectolith Labs model releases are maintained in [ash-prime-GGUF](https://github.com/vectolith-labs/ash-prime-GGUF).

## C++ runtime quickstart

```cpp
#include <blud/blud.hpp>

int main() {
    blud::Runtime runtime({.instance_name = "my-blud-runtime"});
    if (!runtime.start()) return 1;
    // Attach an Agent with a ModelProvider before calling runtime.run().
    runtime.stop();
}
```

For direct inference, use `blud::inference::BludCpuProvider::load()` and pass a `GenerationRequest` containing user/system messages, token limits, sampling temperature, stop sequences, cancellation, and an optional streaming callback.

## Tests

The default test suite covers runtime contracts, GGUF-independent kernels, sampler behavior including masked/NaN/infinite logits, persistence, task execution, and cancellation. Real-model tests are opt-in and require local Vectolith-controlled GGUF paths; see `tests/fixtures/README.md`.

## Current limitations

- CPU inference only; GPU backends and SIMD acceleration are not included yet.
- The generic decoder path requires the standard decoder tensor layout; vision/multimodal, MoE, recurrent, encoder-only, and other distinct graphs require dedicated operators.
- The CLI is a local one-shot process; an HTTP server, chat session loop, and model download manager are not included.
- Template support covers common Mistral, ChatML, and Llama 3 forms; arbitrary Jinja templates are not interpreted.
- The implementation remains under active development and should be benchmarked for the target model before production use.

## License

MIT. See [LICENSE](LICENSE). Third-party attributions are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
