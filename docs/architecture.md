# Architecture

## Runtime boundary

The runtime owns lifecycle and shared execution configuration. It should not own provider-specific SDK objects, database connections, or platform handles directly. Those belong in adapters with explicit lifetimes.

## Module boundaries

- Agent orchestration coordinates a turn but does not implement inference.
- Inference defines model request/response and streaming contracts.
- Providers translate those contracts to concrete backends.
- Tools are registered capabilities with schemas and permission checks.
- Memory exposes retrieval and persistence contracts.
- Storage owns durable records and transaction boundaries.
- Scheduler owns task state transitions, cancellation, and retry policy.
- Transport exposes the runtime without coupling the core to a web framework.

## Compatibility policy

Public headers are under `include/blud`. Avoid leaking third-party types into public interfaces. Keep the core buildable without network access and without optional provider SDKs.
