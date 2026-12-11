# Experiment 017 — Agent Runtime Reliability Hardening

**Date:** 2026-12-11

**Status:** Completed; all 140 unit tests passed.

## Objective

Improve the reliability and safety of the tool-using agent by addressing
incorrect tool selection, invalid execution limits, repeated tool calls,
and malformed retrieval evidence.

## Completed improvements

### 1. Calculator policy false positives

Removed unconditional calculator selection for generic software-development
instructions containing words such as "add".

Explicit numeric addition requests continue to require calculator execution.

Commit: `190f2a2`

### 2. Validate maximum tool-call limits

Reject boolean values for `max_tool_calls`.

Although Python treats booleans as integers, accepting `True` as a tool-call
limit would be misleading. The agent now requires a positive integer that
is not a boolean.

Commit: `85d0945`

### 3. Prevent repeated identical tool calls

The agent records each executed tool name and its canonicalized arguments.

An identical subsequent call is rejected rather than executed again.
The previous result or error remains available in tool history.

This prevents uncontrolled repeated execution. Automatic retries require
a separate retry and idempotency policy.

Commit: `943dbc5`

### 4. Validate RAG evidence

Introduced a shared evidence validator at:

`agents/core/rag_evidence.py`

Each evidence record must contain:

- A positive integer rank.
- A finite numeric similarity score.
- A non-empty source filename.
- A non-negative integer chunk ID.
- Non-empty source text.

The RAG search tool validates retriever output, and the agent validates
the payload again at its boundary.

Malformed evidence is rejected. Empty retrieval results and retrieval
execution errors cause the agent to abstain. A failed or unsupported
retrieval cannot proceed to a dependent calculator call.

Commit: `8d5b316`

## Tool execution timeout decision

A hard tool-execution timeout was investigated but not implemented.

The current agent invokes tools synchronously through `ToolRegistry`.
A timeout implemented using a waiting thread would not reliably terminate
the underlying tool operation.

The current tools also have existing resource safeguards:

- Calculator expression length and AST complexity limits.
- Calculator exponent and numeric magnitude limits.
- RAG top-k limit of five.
- Agent maximum tool-call limit.
- Fail-closed handling of RAG errors and malformed evidence.

A reliable hard timeout should be introduced alongside controlled process
isolation or a supervised worker architecture that can terminate the
underlying operation. This is deferred rather than represented as a
timeout capability that the current implementation cannot guarantee.

## Validation

The complete unittest suite passed:

`python -m unittest discover -s tests -v`

Result:

- Total tests: 140
- Passed: 140
- Failed: 0

Runtime: approximately 4.2 seconds.

`git diff --check` reported no whitespace errors before the RAG validation
commit.

## Commits

| Commit | Improvement |
|---|---|
| `190f2a2` | Fix calculator policy for software addition requests |
| `85d0945` | Reject boolean tool call limits |
| `943dbc5` | Prevent repeated identical tool calls |
| `8d5b316` | Validate RAG evidence before agent use |

## Limitations and future work

- Hard execution cancellation remains unimplemented.
- The current RAG corpus and retrieval model remain local.
- Model-level answer quality still requires separate evaluation.
- Future tools that modify external state will need explicit idempotency
  and retry policies.

## Conclusion

The agent now has stronger tool-selection safeguards, stricter execution
input validation, duplicate-call prevention, and validated evidence
boundaries.

All 140 automated tests pass. The four reliability improvements are
committed on branch `experiment/evaluation-checker-fix`.

Experiment 017 is complete. Hard tool execution timeouts remain future work.
