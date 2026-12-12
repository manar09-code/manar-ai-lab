# Experiment 023: Optional API QLoRA Adapter Configuration

**Date:** 2026-12-12

## Objective

Allow the FastAPI application to load an optional PEFT/LoRA adapter through
environment configuration while preserving base-model loading as the default.

## Implementation

Added `QWEN_ADAPTER_PATH` support to `api/main.py`.

When the variable is unset or empty, the API initializes `QwenAgent()`
without an adapter, preserving existing behaviour.

When configured, the API validates that the adapter directory exists and
contains `adapter_config.json` and either `adapter_model.safetensors` or
`adapter_model.bin`. The resolved absolute path is passed to
`QwenAgent(adapter_path=...)`.

Invalid or incomplete adapter paths fail initialization. The application
does not silently fall back to the base model when an adapter was explicitly
configured.

## Configuration

Example:

```bash
export QWEN_ADAPTER_PATH="/path/to/adapter-checkpoint"
```

The directory must contain the PEFT adapter configuration and weights.

## Validation

Added `tests/test_api_adapter_config.py` with three tests covering:

- Base-model initialization when no adapter path is configured.
- Adapter initialization using a valid directory.
- Fail-closed behaviour for a missing directory, missing configuration file,
  and missing adapter weights.

Full test suite: 162 tests passed.

All new tests mock model construction and require no GPU or Qwen3 inference.

## Limitations

The validation checks adapter directory structure and required file presence.
It does not load the model or verify compatibility between the adapter and
the base model.

Real Qwen3-8B inference and recovered-adapter performance remain unvalidated
pending compatible GPU access.

## Conclusion

The API now supports optional adapter selection through an environment
variable without changing the default base-model behaviour. Invalid adapter
configuration is rejected during initialization instead of being silently
ignored.
