"""Focused checks for ticket 23: 3D viewport scope metadata, stable slot IDs and derived labels."""
from __future__ import annotations

from lab.analysis import Analysis
from lab.surgery import normalize_graph
from test_v2_control import _TinyTok, _new_session, _write_tiny_dir


def test_viewport_scope_binds_revision_plan_and_labels(tmp_path):
    m = _write_tiny_dir(tmp_path / "viewport")
    s = _new_session(m, _TinyTok(), ids=(3, 7, 3, 5))
    a = Analysis(s)

    n = a.norms()
    assert n["scope"]["revision"] == s.revision
    assert n["scope"]["graph_plan"] == [
        {"slot": 0, "slot_id": "v1-slot-0", "source": 0, "occurrence": 0},
        {"slot": 1, "slot_id": "v1-slot-1", "source": 1, "occurrence": 0},
    ]
    assert n["labels"]["display"] == "derived" and "Python" in n["labels"]["values"]
    assert len(n["token_uids"]) == 4 and n["token_uids"] == [t["uid"] for t in s.ctx]

    p = a.pca3d()
    assert p["scope"]["graph_plan"] == n["scope"]["graph_plan"]
    assert p["labels"]["display"] == "derived" and "PCA" in p["labels"]["coords"]
    assert "fitted on" in p["labels"]["sample"]

    empty = a.cache_view()
    assert empty["slots"] == [] and empty["scope"]["revision"] == s.revision

    # Repeated layer slots keep distinct stable slot_ids and occurrence numbers.
    m.knobs["graph"] = normalize_graph(m, {"slots": [{"id": "a", "source": 0}, {"id": "b", "source": 0}, {"id": "c", "source": 1}]})
    s.weights_changed()
    n2 = a.norms()
    assert n2["resid"]["shape"][0] == 3
    assert n2["scope"]["graph_active"] is True
    assert n2["scope"]["graph_plan"] == [
        {"slot": 0, "slot_id": "a", "source": 0, "occurrence": 0},
        {"slot": 1, "slot_id": "b", "source": 0, "occurrence": 1},
        {"slot": 2, "slot_id": "c", "source": 1, "occurrence": 0},
    ]
    assert n2["scope"]["revision"] == s.revision and n2["scope"]["revision"] != n["scope"]["revision"]
    assert [t["uid"] for t in s.ctx] == n["token_uids"]

    s.process_pending()
    c = a.cache_view()
    assert len(c["slots"]) == 4 and all("uid" in sl for sl in c["slots"])
    assert c["scope"]["graph_plan"] == n2["scope"]["graph_plan"]
    assert c["labels"]["display"] == "derived" and "Python" in c["labels"]["values"]

    e = a.embeddings3d(8)
    assert e["scope"]["graph_plan"] == n2["scope"]["graph_plan"]
    assert e["labels"]["display"] == "derived" and "Bounded sample" in e["labels"]["sample"]
