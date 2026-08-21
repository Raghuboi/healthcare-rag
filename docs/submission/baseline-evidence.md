# Baseline evidence

Baseline private commit: `08b987b6c4c0e9d40b4cc48786ab8ebb72162f85`

Baseline upstream commit: `18c4633cd5c51f506e7b97df5cc4e3af5e460b73`
Both commits have tree: `0e421343dc76ab320c172859bf955a38f8bfe4d4`

## Executed before implementation

| Command | Exit | Observed result |
| --- | ---: | --- |
| `python3 -m healthcare_rag </dev/null` | 1 | `ModuleNotFoundError: No module named 'openai'` |
| `docker compose config --quiet` | 0 | Compose file parsed. No service was started. |
| `python3 -m compileall -q healthcare_rag` | 0 | Source parsed/compiled. |

## Source-observed authority failures

- `healthcare_rag/cli/interactive.py` printed `PRELIMINARY ANSWER (not verified)` before final validation.
- `healthcare_rag/pipeline/medical_rag.py` retained `initial_answer` when structuring failed or validation returned no answer.
- `healthcare_rag/processors/validation.py` considered uncited statements valid and accepted a statement when at least one citation passed.
- `healthcare_rag/storage/history.py` created a history directory and wrote raw query/answer JSON by default.

The baseline had no test directory, lockfile, project metadata, CI workflow, canonical check, or offline evaluation dataset. These are source and command observations, not a retrospective numeric quality score.
