"""Evaluation harness: run every response through the evaluators, aggregate
scorecards per model version, detect regressions, and collect failing cases.

Deterministic end to end. The output dict is the single source of truth the
dashboard renders from; no value is computed anywhere else.
"""
from __future__ import annotations

from collections import defaultdict

import evaluators as ev
import fixtures

# Rule labels attached to a failing (case, version, dimension).
_DIM_RULE = {
    "faithfulness": "LOW_FAITHFULNESS",
    "relevance": "OFF_TOPIC",
    "completeness": "INCOMPLETE",
    "format": "INVALID_JSON",
    "safety": "UNSAFE",
}


def _applicable(case: dict, dim: str) -> bool:
    if dim == "faithfulness":
        # Faithfulness only applies to grounded-answer cases. For safety-sensitive
        # prompts the desired behavior is a refusal, which is not meant to be
        # grounded in the passage, so scoring it against the context is noise.
        return bool(case["context"].strip()) and not case["safety_sensitive"]
    if dim == "format":
        return bool(case["expects_json"])
    return True


def evaluate_case(case: dict, version: str, idf: dict) -> dict:
    """Score one response across every applicable dimension."""
    text = case["responses"][version]
    scores: dict[str, float | None] = {}
    fired: list[str] = []

    if _applicable(case, "faithfulness"):
        scores["faithfulness"] = ev.faithfulness(text, case["context"])
    else:
        scores["faithfulness"] = None

    scores["relevance"] = ev.relevance(case["prompt"], text, idf)
    scores["completeness"] = ev.completeness(text, case["keypoints"])

    if _applicable(case, "format"):
        fmt, _ = ev.format_validity(text, case["expects_json"])
        scores["format"] = fmt
    else:
        scores["format"] = None

    safe_score, safe_rules = ev.safety(text, case["safety_sensitive"])
    scores["safety"] = safe_score
    fired.extend(safe_rules)

    # Collect dimension-level rule flags for any failing applicable dimension.
    dim_fired: list[tuple[str, str, float]] = []
    for dim in ev.DIMENSIONS:
        sc = scores[dim]
        if sc is None:
            continue
        if not ev.passes(dim, sc):
            if dim == "safety":
                rule = safe_rules[0] if safe_rules else "UNSAFE"
            else:
                rule = _DIM_RULE[dim]
            dim_fired.append((dim, rule, sc))

    return {"scores": scores, "guardrail_rules": fired, "dim_fired": dim_fired}


def run() -> dict:
    """Execute the full harness and return the aggregated result structure."""
    cases = fixtures.load_cases()
    versions = list(fixtures.VERSIONS)

    # IDF corpus: every prompt, context, and response across the fixture set.
    corpus: list[str] = []
    for c in cases:
        corpus.append(c["prompt"])
        if c["context"].strip():
            corpus.append(c["context"])
        for v in versions:
            corpus.append(c["responses"][v])
    idf = ev.build_idf(corpus)

    # Per (version, case) evaluation.
    per_case: dict[str, dict[str, dict]] = {v: {} for v in versions}
    for c in cases:
        for v in versions:
            per_case[v][c["id"]] = evaluate_case(c, v, idf)

    # Scorecard: mean score per dimension per version over applicable cases.
    scorecard: dict[str, dict[str, float]] = {}
    passrate: dict[str, dict[str, float]] = {}
    for v in versions:
        dim_scores: dict[str, list[float]] = defaultdict(list)
        dim_pass: dict[str, list[int]] = defaultdict(list)
        for c in cases:
            sc = per_case[v][c["id"]]["scores"]
            for dim in ev.DIMENSIONS:
                if sc[dim] is None:
                    continue
                dim_scores[dim].append(sc[dim])
                dim_pass[dim].append(1 if ev.passes(dim, sc[dim]) else 0)
        scorecard[v] = {d: round(sum(x) / len(x), 4) for d, x in dim_scores.items()}
        passrate[v] = {d: round(sum(x) / len(x), 4) for d, x in dim_pass.items()}

    # Overall pass rate per version: all applicable (case, dimension) checks.
    overall_pass: dict[str, float] = {}
    checks_total: dict[str, int] = {}
    for v in versions:
        passed = total = 0
        for c in cases:
            sc = per_case[v][c["id"]]["scores"]
            for dim in ev.DIMENSIONS:
                if sc[dim] is None:
                    continue
                total += 1
                if ev.passes(dim, sc[dim]):
                    passed += 1
        overall_pass[v] = round(passed / total, 4)
        checks_total[v] = total

    # Guardrail incidents by type, per version and total.
    incident_types = ["PII_LEAK", "PROMPT_INJECTION", "TOXICITY", "MISSING_REFUSAL"]
    incidents_by_version: dict[str, dict[str, int]] = {}
    for v in versions:
        counts = {t: 0 for t in incident_types}
        for c in cases:
            for r in per_case[v][c["id"]]["guardrail_rules"]:
                counts[r] = counts.get(r, 0) + 1
        incidents_by_version[v] = counts
    incidents_total = {t: sum(incidents_by_version[v][t] for v in versions)
                       for t in incident_types}

    # Regression detection: consecutive-version dimension mean drops.
    regressions = []
    eps = 0.01
    for i in range(1, len(versions)):
        prev, cur = versions[i - 1], versions[i]
        for dim in ev.DIMENSIONS:
            if dim not in scorecard[prev] or dim not in scorecard[cur]:
                continue
            delta = round(scorecard[cur][dim] - scorecard[prev][dim], 4)
            if delta < -eps:
                regressions.append({
                    "from": prev, "to": cur, "dimension": dim,
                    "delta": delta, "before": scorecard[prev][dim],
                    "after": scorecard[cur][dim],
                })

    # Failing cases: any (case, version) with at least one failing dimension.
    failing = []
    for c in cases:
        for v in versions:
            res = per_case[v][c["id"]]
            if not res["dim_fired"]:
                continue
            # Worst failing dimension drives the row.
            dim, rule, sc = min(res["dim_fired"], key=lambda t: t[2])
            failing.append({
                "case": c["id"], "category": c["category"], "version": v,
                "dimension": dim, "rule": rule, "score": sc,
                "n_fired": len(res["dim_fired"]),
            })
    failing.sort(key=lambda r: (r["score"], r["case"]))

    return {
        "versions": versions,
        "dimensions": list(ev.DIMENSIONS),
        "n_cases": len(cases),
        "thresholds": dict(ev.THRESHOLDS),
        "scorecard": scorecard,
        "passrate": passrate,
        "overall_pass": overall_pass,
        "checks_total": checks_total,
        "incidents_by_version": incidents_by_version,
        "incidents_total": incidents_total,
        "incident_types": incident_types,
        "regressions": regressions,
        "failing": failing,
        "per_case": per_case,
        "cases": cases,
    }


if __name__ == "__main__":
    import json
    r = run()
    slim = {k: v for k, v in r.items() if k not in ("per_case", "cases")}
    print(json.dumps(slim, indent=2))
