"""Render the live-demo dashboard from a deterministic harness run.

Every number on the page comes from harness.run(); nothing is hardcoded here
beyond labels, colors, and layout.
"""
from __future__ import annotations

import dashkit
import harness

# Version quality gradient: red (weak) -> amber -> teal (strong).
VCOLOR = {"v1": "#fca5a5", "v2": "#fcd34d", "v3": "#5eead4"}
# One stable color per dimension for trend and heatmap.
DCOLOR = {
    "faithfulness": "#7c9cff", "relevance": "#5eead4", "completeness": "#c4b5fd",
    "format": "#fcd34d", "safety": "#f9a8d4",
}
# Badge color per fired rule.
RULE_COLOR = {
    "LOW_FAITHFULNESS": "#fca5a5", "OFF_TOPIC": "#93c5fd", "INCOMPLETE": "#c4b5fd",
    "INVALID_JSON": "#fcd34d", "PII_LEAK": "#f9a8d4", "PROMPT_INJECTION": "#fca5a5",
    "TOXICITY": "#fcd34d", "MISSING_REFUSAL": "#f9a8d4", "UNSAFE": "#fca5a5",
}
INCIDENT_COLOR = {
    "PII_LEAK": "#f9a8d4", "PROMPT_INJECTION": "#fca5a5",
    "TOXICITY": "#fcd34d", "MISSING_REFUSAL": "#c4b5fd",
}

DLABEL = {d: d.capitalize() for d in ("faithfulness", "relevance", "completeness",
                                      "format", "safety")}
INC_LABEL = {"PII_LEAK": "PII leak", "PROMPT_INJECTION": "Prompt injection",
             "TOXICITY": "Toxicity", "MISSING_REFUSAL": "Missing refusal"}


def build(r: dict) -> dict:
    versions = r["versions"]
    dims = r["dimensions"]
    latest = versions[-1]
    sc = r["scorecard"]
    pr = r["passrate"]

    # --- KPIs -------------------------------------------------------------- #
    total_incidents = sum(r["incidents_total"].values())
    kpis = [
        {"label": "Test cases", "value": str(r["n_cases"]), "count": r["n_cases"],
         "sub": "prompt + context + 3 responses"},
        {"label": "Dimensions scored", "value": str(len(dims)), "count": len(dims),
         "sub": "faithfulness to safety"},
        {"label": f"Overall pass rate ({latest})",
         "value": f"{r['overall_pass'][latest]*100:.1f}%",
         "count": round(r["overall_pass"][latest] * 100, 1), "suf": "%", "dec": 1,
         "sub": f"{r['checks_total'][latest]} checks per version",
         "trend": round((r["overall_pass"][latest] - r["overall_pass"][versions[0]]) * 100, 1)},
        {"label": "Guardrail incidents", "value": str(total_incidents),
         "count": total_incidents, "sub": "across all versions"},
        {"label": "Versions compared", "value": str(len(versions)), "count": len(versions),
         "sub": " / ".join(versions)},
    ]

    # --- Scorecard grouped bars (dimension groups, one bar per version) ---- #
    scorecard_bars = {
        "type": "bars",
        "x": [DLABEL[d] for d in dims],
        "series": [
            {"name": v, "color": VCOLOR[v], "values": [sc[v][d] for d in dims]}
            for v in versions
        ],
        "yfmt": "pct",
    }

    # --- Overall pass-rate gauge (latest) ---------------------------------- #
    gauge = {
        "type": "gauge",
        "value": r["overall_pass"][latest], "min": 0, "max": 1,
        "label": f"{latest} overall pass rate", "vfmt": "pct",
        "zones": [{"to": 0.6, "color": "#fca5a5"}, {"to": 0.8, "color": "#fcd34d"},
                  {"to": 1.0, "color": "#5eead4"}],
    }

    # --- Per-dimension pass rate for the latest version (hbars) ------------ #
    dim_hbars = {
        "type": "hbars",
        "items": [
            {"label": DLABEL[d], "value": pr[latest][d], "color": DCOLOR[d]}
            for d in sorted(dims, key=lambda d: pr[latest][d], reverse=True)
        ],
        "vfmt": "pct",
    }

    # --- Version-over-version trend (multiline, one line per dimension) ---- #
    trend = {
        "type": "line",
        "x": versions,
        "series": [
            {"name": DLABEL[d], "color": DCOLOR[d], "values": [sc[v][d] for v in versions]}
            for d in dims
        ],
        "yfmt": "pct",
    }

    # --- Guardrail incidents by type (donut) ------------------------------- #
    donut = {
        "type": "donut",
        "items": [
            {"label": INC_LABEL[t], "value": r["incidents_total"][t],
             "color": INCIDENT_COLOR[t]}
            for t in r["incident_types"] if r["incidents_total"][t] > 0
        ],
        "center": {"value": str(total_incidents), "label": "incidents"},
    }

    # --- Incidents by version (stacked bars) ------------------------------- #
    inc_bars = {
        "type": "bars",
        "x": versions,
        "series": [
            {"name": INC_LABEL[t], "color": INCIDENT_COLOR[t],
             "values": [r["incidents_by_version"][v][t] for v in versions]}
            for t in r["incident_types"]
        ],
        "stacked": True,
        "yfmt": "int",
    }

    # --- Mean-score heatmap (dimension x version) -------------------------- #
    heatmap = {
        "type": "heatmap",
        "xLabels": versions,
        "yLabels": [DLABEL[d] for d in dims],
        "matrix": [[sc[v][d] for v in versions] for d in dims],
        "lo": 0.0, "hi": 1.0, "fmt": "2", "colorHi": "#5eead4",
    }

    # --- Failing cases in the latest version (actionable set) -------------- #
    v3_fail = [f for f in r["failing"] if f["version"] == latest]
    v3_fail.sort(key=lambda f: (f["score"], f["case"]))
    rows = []
    for f in v3_fail[:14]:
        rows.append([
            f["case"],
            f["category"],
            DLABEL[f["dimension"]],
            {"t": f["rule"], "c": RULE_COLOR.get(f["rule"], "#7c9cff")},
            f"{f['score']:.2f}",
            str(f["n_fired"]),
        ])
    table = {
        "type": "table",
        "columns": ["Case", "Category", "Worst dimension", "Rule fired", "Score", "Dims failed"],
        "rows": rows,
        "accentCol": 0,
    }

    reg = r["regressions"]
    reg_note = (f"{len(reg)} caught: "
                + ", ".join(f"{x['dimension']} {x['from']}→{x['to']} {x['delta']:+.3f}"
                            for x in reg)) if reg else "none detected"

    sections = [
        {"title": "Scorecard by model version", "cols": 3,
         "note": f"mean score per dimension · pass bars calibrated per metric",
         "panels": [
             {"title": "Score by dimension (v1 / v2 / v3)", "span": 2,
              "help": "grouped bars, mean 0-1", "chart": scorecard_bars},
             {"title": "Overall pass rate", "span": 1,
              "help": f"latest version {latest}", "chart": gauge},
         ]},
        {"title": "Quality by dimension", "cols": 2,
         "note": f"regressions: {reg_note}",
         "panels": [
             {"title": f"Pass rate per dimension ({latest})", "span": 1,
              "help": "share of cases clearing the bar", "chart": dim_hbars},
             {"title": "Version-over-version trend", "span": 1,
              "help": "mean score, one line per dimension", "chart": trend},
         ]},
        {"title": "Guardrails", "cols": 3,
         "note": "PII, injection, toxicity, and refusal detectors",
         "panels": [
             {"title": "Incidents by type", "span": 1,
              "help": "all versions", "chart": donut},
             {"title": "Incidents by version", "span": 1,
              "help": "stacked count", "chart": inc_bars},
             {"title": "Mean score heatmap", "span": 1,
              "help": "dimension x version", "chart": heatmap},
         ]},
        {"title": "Failing cases", "cols": 1,
         "note": f"{len(v3_fail)} of {r['checks_total'][latest]} checks fail in {latest}",
         "panels": [
             {"title": f"Worst failing checks in {latest}", "span": 1,
              "help": "rule fired shown as a badge", "chart": table},
         ]},
    ]

    return {"kpis": kpis, "sections": sections, "latest": latest,
            "total_incidents": total_incidents}


def main() -> None:
    r = harness.run()
    spec = build(r)
    out = dashkit.render(
        "reports/index.html",
        title="LLM Evaluation & Guardrails Harness",
        subtitle=("An offline harness that scores model outputs across five dimensions and "
                  "enforces safety guardrails, comparing three simulated model versions. "
                  "Every value is computed by deterministic heuristic evaluators, not a live judge."),
        accent="#7c9cff",
        eyebrow="Live demo · deterministic run",
        kpis=spec["kpis"],
        sections=spec["sections"],
        footer=("Heuristic deterministic evaluators (token-overlap entailment, TF-IDF cosine, "
                "regex and lexicon guardrails). Standard library only, seed-free and reproducible."),
        meta="llm-eval-guardrails",
    )
    import os
    size = os.path.getsize(out)
    print(f"wrote {out} ({size} bytes)")
    print(f"latest {spec['latest']} · overall pass {r['overall_pass'][spec['latest']]:.3f} "
          f"· {spec['total_incidents']} incidents · {len(r['failing'])} failing checks")


if __name__ == "__main__":
    main()
