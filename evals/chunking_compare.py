"""Deterministic comparison of isolated chunking experiment artifacts."""

from __future__ import annotations

import json
from pathlib import Path


def _load_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _retrieval(report: dict[str, object]) -> dict[str, float]:
    metrics = report.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("report missing metrics")
    retrieval = metrics.get("retrieval")
    if not isinstance(retrieval, dict):
        raise ValueError("report missing retrieval metrics")
    keys = (
        "hit_at_1",
        "hit_at_3",
        "hit_at_5",
        "recall_at_5",
        "recall_at_10",
        "reciprocal_rank",
        "ndcg_at_5",
        "ndcg_at_10",
        "duplicate_evidence_rate",
        "missing_critical_evidence",
    )
    result: dict[str, float] = {}
    for key in keys:
        value = retrieval.get(key)
        if not isinstance(value, (int, float)):
            raise ValueError(f"retrieval metric {key} is missing")
        result[key] = float(value)
    return result


def compare_chunking(experiments: Path) -> dict[str, object]:
    """Compare every candidate to legacy with reviewed non-inferiority gates."""
    rows: dict[str, dict[str, object]] = {}
    for directory in sorted(path for path in experiments.iterdir() if path.is_dir()):
        report_path = directory / "retrieval-report.json"
        stats_path = directory / "chunk-stats.json"
        config_path = directory / "config.json"
        if not (report_path.is_file() and stats_path.is_file() and config_path.is_file()):
            continue
        report = _load_json(report_path)
        hard = report.get("hard_gates")
        if not isinstance(hard, dict):
            raise ValueError(f"{directory.name}: report missing hard_gates")
        rows[directory.name] = {
            "metrics": _retrieval(report),
            "hard_gates_passed": hard.get("passed") is True,
            "stats": _load_json(stats_path),
            "config": _load_json(config_path),
        }
    if "legacy" not in rows:
        raise ValueError("chunking experiments must include the legacy baseline")
    baseline = rows["legacy"]["metrics"]
    if not isinstance(baseline, dict):
        raise ValueError("legacy metrics malformed")

    promotable: list[str] = []
    candidates: list[dict[str, object]] = []
    for config_id in sorted(rows):
        row = rows[config_id]
        metrics = row["metrics"]
        if not isinstance(metrics, dict):
            raise ValueError(f"{config_id}: metrics malformed")
        deltas = {key: float(metrics[key]) - float(baseline[key]) for key in baseline}
        non_inferior = (
            row["hard_gates_passed"] is True
            and float(metrics["missing_critical_evidence"])
            <= float(baseline["missing_critical_evidence"])
            and float(metrics["hit_at_5"]) >= float(baseline["hit_at_5"])
            and float(metrics["reciprocal_rank"]) >= float(baseline["reciprocal_rank"])
            and float(metrics["ndcg_at_5"]) >= float(baseline["ndcg_at_5"])
            and float(metrics["duplicate_evidence_rate"])
            <= float(baseline["duplicate_evidence_rate"])
        )
        if config_id != "legacy" and non_inferior:
            promotable.append(config_id)
        candidates.append(
            {
                "id": config_id,
                "hard_gates_passed": row["hard_gates_passed"],
                "non_inferior": non_inferior,
                "metrics": metrics,
                "deltas_vs_legacy": deltas,
                "chunk_count": row["stats"].get("chunk_count")
                if isinstance(row["stats"], dict)
                else None,
                "config_fingerprint": row["stats"].get("config_fingerprint")
                if isinstance(row["stats"], dict)
                else None,
            }
        )

    def score(item: str) -> tuple[float, float, float, str]:
        metrics = rows[item]["metrics"]
        if not isinstance(metrics, dict):
            raise ValueError(f"{item}: metrics malformed")
        return (
            float(metrics["ndcg_at_5"]),
            float(metrics["reciprocal_rank"]),
            float(metrics["hit_at_5"]),
            item,
        )

    winner = max(promotable, key=score, default=None)
    return {
        "schema_version": 1,
        "baseline": "legacy",
        "decision": "promote" if winner else "retain_legacy",
        "winner": winner,
        "criteria": {
            "hard_gates": "pass",
            "missing_critical_evidence": "<= legacy",
            "hit_at_5": ">= legacy",
            "reciprocal_rank": ">= legacy",
            "ndcg_at_5": ">= legacy",
            "duplicate_evidence_rate": "<= legacy",
        },
        "candidates": candidates,
    }


def write_comparison(report: dict[str, object], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    lines = [
        "# Chunking experiment comparison",
        "",
        f"- Decision: {report['decision']}",
        f"- Winner: {report['winner']}",
        "",
        "| candidate | hard gates | non-inferior | hit@5 | MRR | nDCG@5 | chunks |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    candidates = report.get("candidates")
    if isinstance(candidates, list):
        for item in candidates:
            if not isinstance(item, dict):
                continue
            metrics = item.get("metrics")
            if not isinstance(metrics, dict):
                continue
            lines.append(
                f"| {item.get('id')} | {item.get('hard_gates_passed')} | "
                f"{item.get('non_inferior')} | {metrics.get('hit_at_5')} | "
                f"{metrics.get('reciprocal_rank')} | {metrics.get('ndcg_at_5')} | "
                f"{item.get('chunk_count')} |"
            )
    (output / "report.md").write_text("\n".join(lines) + "\n")
