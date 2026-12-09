# blud.cpp

Native C++20 agent runtime for BLUD.

Version 0.3.0 adds dependency-free durable local memory and task stores to the existing agent loop, permission-gated tool execution, task executor, runtime lifecycle, and cooperative cancellation.

## Build

Requires CMake 3.20+ and a C++20 compiler.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
cmake --install build --prefix install
```

## Durable stores

Use FileMemoryStore and FileTaskStore to preserve conversations and task state across process restarts:

```cpp
auto memory = std::make_shared<blud::FileMemoryStore>("data/memory");
auto tasks = std::make_shared<blud::FileTaskStore>("data/tasks");
```

The stores use versioned text records, encode identifiers before using them as filenames, validate records when reading, and replace files through a temporary file. They are thread-safe within one process only. Do not share a store directory between multiple processes; cross-process locking and fsync-level crash durability are not provided. Use a transactional database for multi-instance production deployments.

## Runtime boundaries

The core exposes a provider-neutral ModelProvider interface but does not yet include a concrete llama.cpp/GGUF or remote inference adapter. Network transports, streaming generation, PostgreSQL integration, and OS-level tool sandboxing are not implemented. Tool arguments remain untrusted input and must be validated by each tool. Approval-required tools are denied unless an application-supplied policy authorizes them.

The project intentionally keeps provider SDKs, database drivers, and platform APIs behind adapters.
