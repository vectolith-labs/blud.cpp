# blud.cpp

**The native C++ runtime for BLUD.**

blud.cpp is a portable, modular agent runtime written in modern C++. It brings together model inference, agent orchestration, tools, memory, durable task execution, and application interfaces behind a native core.

> Status: early foundation. Interfaces and capabilities are being established; planned integrations are not yet implemented.

## Design goals

- Native C++20 core with a CMake build.
- Modular runtime: inference is a subsystem, not the entire product.
- Provider-neutral model interfaces, with local inference as a first-class path.
- Explicit tool registration and permission boundaries.
- Durable task and conversation state behind replaceable storage adapters.
- Portable core with optional platform-specific backends.
- No mandatory paid APIs, hosted services, or proprietary runtime dependency.

## Architecture

| Module | Responsibility |
| --- | --- |
| runtime | Lifecycle, configuration, execution context |
| agent | Agent loop, turn orchestration, delegation |
| inference | Model requests, streaming, generation contracts |
| providers | Local and remote model-provider adapters |
| tools | Tool registry, schemas, permission checks |
| memory | Conversation and long-term memory interfaces |
| storage | Durable state and storage adapters |
| scheduler | Task lifecycle, retries, cancellation |
| transport | Embeddable API and service interfaces |

## Repository layout

```text
include/blud/       Public C++ headers
src/                Runtime implementation
tests/              Unit and integration tests
examples/           Minimal embedding examples
docs/               Architecture and development docs
```

## Build

Requirements: CMake 3.20+, a C++20 compiler, and Git.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Enable the quickstart example:

```bash
cmake -S . -B build -DBLUD_BUILD_EXAMPLES=ON
cmake --build build --parallel
./build/examples/blud_quickstart
```

## Current scope

The initial foundation defines runtime lifecycle, configuration, a result/error model, and a small executable example. Model backends, persistent storage, tools, and scheduling will be added as independently testable modules.

## Development principles

1. Keep the core dependency-light and usable as a library.
2. Keep provider SDKs and platform APIs behind adapters.
3. Make task state transitions explicit and testable.
4. Never claim a capability is available until an implementation and tests exist.
5. Preserve a clear distinction between interfaces, experimental adapters, and production-ready components.

## License

No license has been selected yet. All rights remain with the repository owner until a license is added.
