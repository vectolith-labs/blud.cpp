# blud.cpp

**The native C++ agent runtime for BLUD.**

blud.cpp is a portable, modular C++20 runtime for model-driven agents. The core owns agent-turn orchestration, structured tool dispatch, permission checks, conversation-memory contracts, task-state contracts, and cancellation. Inference engines, provider APIs, persistent databases, and platform-specific capabilities are adapters—not mandatory dependencies of the core.

> **Status: 0.2.0 foundation.** The agent loop and in-memory development adapters are implemented. Production persistence, concrete model backends, streaming transports, and OS sandboxing are not yet included.

## Features

- C++20 library with a CMake build.
- Provider-neutral `ModelProvider` interface.
- Agent loop with structured tool calls and bounded steps.
- Explicit tool registry and deny-by-default approval policy.
- Session memory interface and thread-safe in-memory implementation.
- Task store interface with guarded state transitions.
- Cooperative cancellation token.
- No mandatory paid APIs, hosted services, or third-party runtime dependencies.

## Build and test

Requirements: CMake 3.20+ and a C++20 compiler.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

## Quickstart

Implement `blud::ModelProvider` for your inference engine, create a memory store, register tools, and supply an explicit permission policy. Then construct `blud::Agent` and call `run(session_id, input)`. See [runtime contracts](docs/runtime.md) and [the quickstart example](examples/quickstart.cpp).

## Project boundaries

The core does not parse arbitrary model text into executable tool calls. Providers must return structured `ToolCall` values. Tool implementations must validate their own arguments. The core does not execute shell commands, access the filesystem, or create network connections implicitly.

The included in-memory stores are for development and tests only; they do not survive process restarts. Supply persistent adapters for production.

## Planned adapters

Local inference (including GGUF-compatible engines), remote model providers, PostgreSQL storage, streaming APIs, platform bindings, and isolated tool execution will be added behind stable interfaces and validated independently.
