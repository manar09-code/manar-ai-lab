# Experiment 020: API Health and Readiness Management

**Date:** 2026-12-11

## Objective

Separate API liveness from agent readiness so deployment tooling can distinguish
a running API process from one whose agent has initialized successfully.

## Problem

The existing `/health` endpoint always returned HTTP 200. It confirmed that the
API process could respond, but did not indicate whether the lazily initialized
`QwenAgent` was available.

There was no dedicated readiness endpoint or visible agent initialization state.

## Implementation

### Agent lifecycle state

Added a process-local `_agent_state` with four possible values:

- `not_initialized`: no agent instance has been created.
- `initializing`: agent construction is in progress.
- `ready`: agent construction completed successfully.
- `failed`: agent construction raised an exception.

The existing initialization lock protects agent creation. The state is updated
during initialization, and initialization failures are re-raised after recording
the failed state. A later request can retry initialization.

### Liveness endpoint

Kept `/health` unchanged. It returns HTTP 200 when the API can respond, without
claiming that the model or agent is ready.

### Readiness endpoint

Added `/ready`.

It returns:

- HTTP 200 when the state is `ready` and an agent instance exists.
- HTTP 503 for all other lifecycle states.

The endpoint reads the current state without acquiring the agent initialization
lock. It therefore remains responsive while model initialization is in progress.

## Validation

Added tests for:

1. Readiness before initialization.
2. Readiness after successful initialization.
3. Readiness after failed initialization.
4. Non-blocking readiness checks during initialization.

The existing concurrent-initialization test also continues to verify that
concurrent callers create only one agent instance.

**Results:** 150 tests passed in the complete unittest suite.

The tests use controlled agent construction and do not require Qwen inference.

## Operational considerations and limitations

- `/health` measures API process responsiveness, not model availability.
- `/ready` indicates successful `QwenAgent` construction. It does not guarantee
  that a subsequent inference will succeed or that every external dependency is
  healthy.
- Agent initialization remains lazy. Consequently, `/ready` remains HTTP 503
  until an `/agent` or `/generate` request triggers initialization.
- `/ready` is observational and does not trigger model loading.
- A deployment that withholds all traffic from unready instances needs a
  separate startup or warm-up mechanism before using `/ready` as a routing gate.
- Lifecycle state and locks are process-local. Multiple Uvicorn workers would
  maintain independent agent instances and readiness states.
- No Docker `HEALTHCHECK` was added. The Dockerfile currently starts Uvicorn
  directly; deployment-specific liveness and warm-up policies remain separate.

## Conclusion

The API now exposes distinct liveness and readiness signals, tracks agent
initialization outcomes, and keeps readiness checks responsive during model
initialization. The implementation preserves lazy initialization while making
its operational consequences explicit.
