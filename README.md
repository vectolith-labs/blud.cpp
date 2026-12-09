# blud.cpp

**The native C++ agent runtime for BLUD.**

blud.cpp is a portable, modular C++20 runtime for model-driven agents. It owns runtime lifecycle and agent dispatch, structured model-provider requests, bounded agent turns, permission-gated tool execution, session-memory contracts, task-state management, task execution, and cooperative cancellation.

> **Status: 0.2.0 core runtime.** The native agent loop, runtime dispatcher, task executor, in-memory development stores, and cross-platform build are implemented and tested. Concrete model inference adapters, durable database adapters, network transports, and OS-level tool sandboxing remain separate integration work.

## Implemented

- C++20 library with CMake build and install/export targets.
- Runtime lifecycle with explicit agent attachment and turn dispatch.
- Provider-neutral `ModelProvider` interface.
- Bounded agent loop with structured tool-call dispatch.
- Tool registry and explicit permission policy; approval-required tools are denied by the default policy.
- Persisted conversation transcript contract, including structured assistant tool calls.
- Thread-safe in-memory conversation store.
- Task store contract, guarded task-state transitions, and synchronous task executor.
- Cooperative cancellation checks between model and tool operations.
- Provider, permission-policy, and tool exceptions converted to typed errors.
- Ubuntu, macOS, and Windows CI build/test matrix.

## Build, test and install

Requirements: CMake 3.20+ and a C++20 compiler.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
cmake --install build --prefix install
```

## Core usage

Implement `blud::ModelProvider` for your inference engine, create a memory store, register tools, and supply an explicit permission policy. Construct an `blud::Agent`, attach it to `blud::Runtime`, start the runtime, and dispatch turns through `Runtime::run`. For queued work, use `TaskExecutor` with a `TaskStore`.

See [runtime contracts](docs/runtime.md), [public headers](include/blud/), and [the quickstart executable](examples/quickstart.cpp).

## Security boundaries

The core does not parse arbitrary model text into executable tool calls. Providers must return structured `ToolCall` values. Tool arguments are untrusted and must be validated by each tool implementation. Tools requiring approval are denied unless an application-supplied policy authorizes them. Run untrusted tools in an OS-level sandbox outside this core library.

## Adapter status

The in-memory stores are for development and tests only; they do not survive process restarts. Production deployments must provide persistent `MemoryStore` and `TaskStore` implementations. Local inference (including GGUF-compatible engines), remote model providers, PostgreSQL persistence, streaming APIs, platform bindings, and isolated tool execution are planned adapters, not included capabilities yet.

## Design constraints

- Keep the core dependency-light and embeddable.
- Keep provider SDKs, database drivers, and platform APIs behind adapters.
- Make task state transitions explicit and testable.
- Never advertise an adapter as available until its implementation and tests exist.
