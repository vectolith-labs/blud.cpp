# Runtime contracts

## Agent turn lifecycle

A turn loads the session transcript, persists the incoming user message, requests a structured generation from the configured provider, and processes returned tool calls. Every tool call must resolve to a registered tool and pass the configured permission policy. Tool results are appended as tool-role messages and become context for the next provider request.

## Provider contract

Implement `ModelProvider::generate` to connect a local inference engine or remote API. The core does not assume a wire protocol, tokenizer, model format, or vendor SDK. Provider adapters are responsible for converting native provider tool-call formats into structured `ToolCall` values.

## Persistence

`MemoryStore` and `TaskStore` are interfaces. The included in-memory implementations are useful for tests and development, but are not durable across process restarts. Production deployments must provide persistent adapters and define retention, encryption, and migration policies.

## Tool security

Tools requiring approval are denied unless the application supplies a policy that authorizes them. Model-generated arguments are untrusted input and must be validated by each tool implementation. Run untrusted tools in an OS-level sandbox outside this core library.

## Cancellation and limits

Cancellation is propagated from `Runtime` through `Agent` into `GenerationRequest`; the native Llama provider checks it during prompt prefill and between generated tokens. `GenerationRequest::on_partial` and the optional callback on `Runtime::run`/`Agent::run` receive cumulative decoded partial text as tokens are produced. Cancellation callbacks and stream callbacks are exception-guarded. Agent step and token limits bound a single synchronous run.
