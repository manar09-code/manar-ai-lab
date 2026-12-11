# Experiment 021: Explicit API Model Warm-Up

**Date:** 2026-12-11

## Objective

Provide an authenticated way to initialize the AI agent before routing normal
inference traffic, addressing the lazy-initialization limitation in Experiment 020.

## Implementation

Added `POST /warmup`, protected by the existing API-key dependency.

The endpoint calls `get_agent()`, reusing the shared agent instance and
initialization lock.

Successful initialization returns HTTP 200 and marks the agent as ready.
Repeated calls reuse the existing instance.

If initialization fails, the exception is logged server-side and the endpoint
returns HTTP 503 with a generic error message. The lifecycle state remains
`failed`, allowing a later request to retry.

Missing or incorrect API keys are rejected. Missing API-key configuration
fails closed. Authentication failures do not initialize the agent.

## Deployment Usage

1. Start the API.
2. Call `POST /warmup` with the `X-API-Key` header.
3. Wait for HTTP 200.
4. Check `GET /ready`.
5. Route inference traffic once readiness is established.

Application startup remains lazy by default.

## Validation

Seven tests cover successful warm-up, repeated calls, initialization failure,
retry after failure, concurrent warm-up requests, missing API keys, and missing
API-key configuration.

- API tests: 20 passed.
- Full test suite: 157 passed.
- Tests use mocked agent construction and require no Qwen inference or GPU.

## Limitations

Warm-up is synchronous and waits for agent construction. It verifies successful
agent construction, not a complete inference. Each Uvicorn worker has its own
agent instance and must be warmed up independently.

## Conclusion

The API now supports explicit, authenticated model initialization while
preserving lazy initialization by default. Deployments can warm up the agent
before routing normal traffic and then verify readiness through `/ready`.
