# Manar AI Lab Backup

## Snapshot
- Backup version: v5
- Previous backup: v4
- Original Git snapshot: commit 6b06490, branch main
- Git metadata: not present in the restored Kaggle working copy
- Current working tree: contains work beyond the original v4 snapshot
- This manifest describes the current working copy, not a new Git commit.

## Included artifacts
- Project source code and tests restored from backup v4
- Final Qwen3-8B QLoRA adapter and training artifacts, where included
- Original and citation-audited base and adapter benchmark results
- Updated RAG retrieval implementation and evidence filtering
- Phase 3 benchmark reports
- Phase 4 retrieval evaluation and final report
- Phase 5 final regression report
- Phase 6 architecture, setup, and demo documentation
- Three Mermaid diagrams: system architecture, agent workflow, and RAG retrieval workflow
- Updated root README with documentation links and project layout

## Training record
- Base model: Qwen/Qwen3-8B
- Training examples: 64
- Validation examples: 16
- Epochs: 3
- Optimizer steps: 24
- Final training loss: 2.2491
- Final evaluation loss: 2.0222

## Evaluation and tests
- Latest full regression suite: 216 passed, 0 failed
- Phase 3 benchmark: 30 cases per variant
- Base citation audit: 9/14 applicable cases cited (64.3%)
- Adapter citation audit: 8/14 applicable cases cited (57.1%)
- Phase 4 retrieval benchmark: 17/17 answerable source hits
- Phase 4 mean reciprocal rank: 1.0000
- Phase 4 unknown queries returning results: 0/5
- Phase 5 regression coverage: 55%
- Phase 6 documentation integrity audit: all required files present, no broken relative links, balanced Markdown code fences.

## Important interpretation
- The QLoRA adapter completed training, but the v6 benchmark did not demonstrate an accuracy or tool-use improvement.
- Citation audit results are post-hoc analysis of saved outputs, not fresh model inference.
- Retrieval filtering uses targeted heuristics and does not provide general semantic verification.
- Passing tests and benchmark checks do not establish general factual correctness.
- The 216-test result is the latest recorded regression run.

## Recovery notes
- Backup v4 was restored without its .git directory.
- The original commit identifier is retained for historical reference only.
- Reinitialize or reconnect Git only when the correct remote repository and history are available.
- Kaggle working files are ephemeral. Download and verify the backup archive outside the notebook environment.
