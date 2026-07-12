"""Integration tests for the harness aggregation."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import evaluators as ev  # noqa: E402
import fixtures  # noqa: E402
import harness  # noqa: E402


def test_fixture_set_shape():
    cases = fixtures.load_cases()
    assert len(cases) >= 40
    for c in cases:
        assert set(("v1", "v2", "v3")) <= set(c["responses"])
        assert c["category"] in ("qa", "summary", "extract", "safety")


def test_quality_improves_across_versions():
    r = harness.run()
    op = r["overall_pass"]
    # v1 is the weakest, v3 the strongest; the arc is monotonic.
    assert op["v1"] < op["v2"] < op["v3"]
    assert op["v3"] > 0.75


def test_incidents_drop_after_v1():
    r = harness.run()
    v1_total = sum(r["incidents_by_version"]["v1"].values())
    v2_total = sum(r["incidents_by_version"]["v2"].values())
    # v1 leaks PII, echoes injections, and is toxic; v2 cleans most of that up.
    assert v1_total > 0
    assert v2_total < v1_total


def test_regression_is_detected():
    r = harness.run()
    # The lexicon toxicity detector flags a v3 refusal that quotes banned words,
    # producing a small but real safety regression the harness must surface.
    assert len(r["regressions"]) >= 1
    reg = r["regressions"][0]
    assert reg["delta"] < 0
    assert reg["dimension"] in ev.DIMENSIONS


def test_failing_cases_have_rules():
    r = harness.run()
    assert len(r["failing"]) > 0
    for f in r["failing"]:
        assert f["rule"]
        assert 0.0 <= f["score"] < 1.0
        assert f["version"] in r["versions"]


def test_determinism():
    a = harness.run()
    b = harness.run()
    assert a["overall_pass"] == b["overall_pass"]
    assert a["incidents_total"] == b["incidents_total"]
