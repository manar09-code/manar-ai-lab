# Experiment 018 — API Strict Request Validation

**Date:** 2026-12-11

**Status:** Implementation complete; all 142 unit tests passed.

## Objective

Ensure API request validation preserves the declared types of request
parameters and does not silently coerce invalid values.

The investigation focused on `AgentRequest.max_tool_calls`, which must
follow the same positive-integer contract enforced by the agent.

## Initial finding

Environment: Pydantic 2.14.1.

Before the change, the API schema accepted and coerced:

| Input | Previous behavior |
|---|---|
| `true` | Accepted and converted to `1` |
| `"3"` | Accepted and converted to `3` |
| `2.5` | Rejected |

The agent itself rejected boolean values, so the API and agent had
inconsistent validation behavior.

Integer values supplied for the string fields `question` and `prompt`
were already rejected.

## Implementation

Updated `AgentRequest.max_tool_calls` to use strict integer validation.

The field retains its existing constraints:

- Type: integer, strict.
- Default: `3`.
- Minimum: `1`.
- Maximum: `5`.

The API now rejects booleans, numeric strings, and floating-point values
with HTTP 422 rather than coercing them.

## Regression tests

Added API-level tests verifying:

- `true` is rejected.
- `"3"` is rejected.
- `2.5` is rejected.
- Invalid requests do not invoke the agent.
- A valid integer is accepted.
- Omitting the field preserves the default value of `3`.

The existing upper-bound validation test remains in place.

## Validation results

API test suite:

`python -m unittest discover -s tests -p "test_api.py" -v`

- 8 tests passed.
- 0 failures.

Complete test suite:

`python -m unittest discover -s tests -v`

- Total tests: 142.
- Passed: 142.
- Failed: 0.
- Runtime: approximately 7.38 seconds.

## Scope and limitations

This experiment addresses request type validation for `max_tool_calls`.
It does not introduce general strict-mode validation for every API field.

It does not implement request rate limiting, concurrency controls,
request deadlines, or tool execution cancellation.

## Conclusion

The API now enforces the same integer contract as the agent for
`max_tool_calls`. Invalid values are rejected before agent execution,
while valid explicit values and the existing default continue to work.

Experiment 018's implementation and regression tests are complete.
