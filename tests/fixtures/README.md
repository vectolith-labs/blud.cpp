## Real inference checkpoint fixtures

Real-model integration is opt-in. Model binaries are not stored in this source repository, and the default Vectolith Labs workflow does not download checkpoints from outside organizations.

Provide local GGUF paths through the existing CMake test options:

- `BLUD_REAL_MODEL_PATHS` for standard real-model fixtures.
- `BLUD_REAL_QUANT_MODEL_PATHS` for K-quant coverage.

Approved release material is maintained under [Vectolith Labs model releases](https://github.com/vectolith-labs/ash-prime-GGUF), which is intentionally kept as its own release repository. Keep local fixture manifests pinned to immutable files and record SHA-256 values before running integration tests.

The integration tests validate GGUF parsing, tensor decoding, tokenizer round-trips, prompt formatting, sampling, and end-to-end CPU generation using BLUD's own C++ implementation. They must not invoke another inference runtime, Python, PyTorch, or a model server.

The default CI path runs the repository's checked-in unit and sampler regression tests. Optional real-model coverage should be run only with Vectolith-controlled artifacts and documented provenance.
