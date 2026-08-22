# Pydantic Evals spike decision input

- Decision: reject
- Result parity: True
- Canonical report parity: True
- YAML round trip: True
- Schema generated: True
- Framework-specific logical lines: 225
- Deleted custom-runner lines: 0
- Cold import median: 322.74 ms
- Custom wall: 51.69 ms
- Framework serial wall: 1505.94 ms
- Framework bounded wall: 1466.76 ms
- Dependency delta packages: 11
- Reason: Adapter preserves results/reports but adds orchestration and dependency surface, deletes zero custom-runner lines, and is materially slower in this direct mapping.
