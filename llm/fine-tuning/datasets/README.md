# Qwen3-8B Agent Tool-Use SFT Dataset

This dataset is a controlled, synthetic supervised fine-tuning set for this repository's custom JSON tool protocol.

## Files

- `agent_tool_use_train.jsonl`: training split.
- `agent_tool_use_validation.jsonl`: held-out prompt split.

Each JSONL row includes `id`, `category`, and a full `messages` conversation. The fine-tuning script converts the conversations with the Qwen tokenizer's chat template while setting `enable_thinking=False`, matching the inference agent's formatting.

## Categories

- `direct_answer`: general questions that should not invoke tools.
- `calculator`: arithmetic requests that should invoke the calculator.
- `rag_grounded`: answerable internal-knowledge questions; search before answering.
- `rag_unknown`: unsupported internal-knowledge questions; search and explicitly abstain when no result is found.
- `multi_step`: retrieve a supported fact, call the calculator, then provide a final answer.

## Split and limitations

The split is deterministic: every fifth example goes to validation. It contains 64 training and 16 validation conversations from 80 total examples.

This is an initial engineering dataset, not a benchmark. Some examples are synthetic and the RAG tool responses are controlled fixtures based on the Markdown corpus. The validation prompts are held out from training rows, but they share the same small source corpus. We will evaluate tool sequence, answer checks, and refusal behavior separately before deciding whether to keep the adapter.

Do not claim this fine-tuning improves performance unless the base and adapter models are compared on a separate held-out evaluation set.
