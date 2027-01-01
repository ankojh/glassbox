"""Glassbox stays open when busy: memory is given back, places are reused, and nothing unsaved is lost."""
import gc
import threading
import time

import pytest
import torch
from fastapi.testclient import TestClient

import server
from lab import memory

NEW = {"x-lab-new-workspace": "1"}


class Visitor:
    def __init__(self):
        self.http = TestClient(server.app)
        self.opened = self.http.post("/api/workspace/open", headers=NEW)
        self.token = self.opened.json().get("workspace_id")

    @property
    def ws(self):
        return server._WORKSPACES.get(self.token)

    def get(self, path):
        return self.http.get("/api" + path, headers={"x-lab-workspace": self.token})

    def post(self, path, body=None):
        return self.http.post("/api" + path, json=body or {}, headers={"x-lab-workspace": self.token})

    def leave_for(self, seconds):
        self.ws.last_used -= seconds


@pytest.fixture
def places(monkeypatch):
    """An empty server with two places."""
    for ws in list(server._WORKSPACES.values()):
        server._WORKSPACES.pop(ws.id)
        ws.closed = True
        server._cleanup_workspace(ws)
    monkeypatch.setattr(server, "MAX_WORKSPACES", 2)
    monkeypatch.setattr(server, "MAX_KEPT_WORKSPACES", 1)
    monkeypatch.setattr(server.MEMMOD, "free_bytes", lambda: None)
    yield monkeypatch
    for ws in list(server._WORKSPACES.values()):
        server._WORKSPACES.pop(ws.id)
        ws.closed = True
        server._cleanup_workspace(ws)


def tensors(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randn(3000, 3000, generator=g).to(torch.bfloat16), "b": torch.randn(3000, 100, generator=g).to(torch.bfloat16)}


# ------------------------------------------------------------------ shared weights
def test_shared_weights_equal_plain_copies_and_no_write_reaches_another_model():
    stored = tensors()
    original, live, keep = memory.model_weights(stored)
    other_original, other_live, other_keep = memory.model_weights({k: v.clone() for k, v in stored.items()})
    if keep is None:
        pytest.skip("no sealed files on this system")
    assert other_keep is keep
    for k, v in stored.items():
        assert original[k].dtype == v.dtype and torch.equal(original[k], v)
        assert live[k].dtype == torch.float32 and torch.equal(live[k], v.float())
    # Every way the code writes: item, slice, whole, through a view, through numpy.
    live["a"][5, 7] = 99.0
    live["a"][10:12] *= 2
    live["b"].copy_(torch.zeros_like(live["b"]))
    live["a"].T[3].add_(1)
    live["a"].numpy()[2999, 2999] = -7
    original["a"][0].fill_(3)
    third_original, third_live, _ = memory.model_weights(stored)
    for o, w in ((other_original, other_live), (third_original, third_live)):
        for k, v in stored.items():
            assert torch.equal(o[k], v) and torch.equal(w[k], v.float())
    assert live["a"][5, 7] == 99 and live["a"][2999, 2999] == -7 and not live["b"].any()


def test_the_shared_file_itself_cannot_be_changed():
    import mmap
    import os

    keep = memory.model_weights(tensors())[2]
    if keep is None:
        pytest.skip("no sealed files on this system")
    with pytest.raises(OSError):
        os.pwrite(keep.fd, b"x", 0)
    with pytest.raises(OSError):
        os.ftruncate(keep.fd, 0)
    with pytest.raises(OSError):
        mmap.mmap(keep.fd, 4096, flags=mmap.MAP_SHARED, prot=mmap.PROT_WRITE)


def test_only_identical_bytes_are_shared():
    stored = tensors()
    keep = memory.model_weights(stored)[2]
    changed = {k: v.clone() for k, v in stored.items()}
    changed["b"][-1, -1] += 1
    _, live, other = memory.model_weights(changed)
    assert keep is None or other is not keep
    assert torch.equal(live["b"], changed["b"].float())


def test_copies_where_sealed_files_are_missing(monkeypatch):
    monkeypatch.delattr(memory.os, "memfd_create", raising=False)
    stored = tensors()
    original, live, keep = memory.model_weights(stored)
    assert keep is None
    original["a"][0, 0] = 5
    live["a"][0, 0] = 6
    assert torch.equal(memory.model_weights(stored)[0]["a"], stored["a"])


# ------------------------------------------------------------------ handing memory back
def test_memory_is_handed_back_on_its_own_thread():
    seen = []
    done = threading.Event()
    t = memory.Trimmer(settle=0.01, every=60, trim=lambda: (seen.append(threading.current_thread().name), done.set()))
    t.start()
    t.released(lambda: seen.append("closed on " + threading.current_thread().name))
    assert done.wait(5)
    assert seen == ["closed on memory-trimmer", "memory-trimmer"]


def test_no_malloc_trim_and_a_failing_close_do_no_harm(monkeypatch):
    class NoTrim:
        def __init__(self, *_):
            pass
    monkeypatch.setattr(memory.ctypes, "CDLL", NoTrim)
    assert memory._find_malloc_trim() is None
    t = memory.Trimmer()
    ran = []
    t.released(lambda: 1 / 0)
    t.released(lambda: ran.append(1))
    t.run_once()
    assert ran == [1]


def test_a_closed_workspace_is_really_let_go(places):
    import weakref

    v = Visitor()
    v.get("/flow/walk?slot=3&head=6")
    gone = weakref.ref(v.ws.runtime.model)
    assert v.post("/workspace/delete").json()["deleted"] is True
    server.TRIMMER.run_once()
    for _ in range(50):  # The server's own thread may hold the last step.
        gc.collect()
        if gone() is None:
            break
        time.sleep(0.1)
    assert gone() is None


# ------------------------------------------------------------------ places
def test_the_next_visitor_gets_the_place_of_the_one_silent_longest(places):
    a, b = Visitor(), Visitor()
    a.leave_for(400)
    b.leave_for(900)
    c = Visitor()
    assert c.opened.status_code == 200
    assert b.ws is None and a.ws is not None and c.ws is not None


def test_full_when_everybody_is_active_and_waiting_leaves_nothing_on_disk(places):
    a, b = Visitor(), Visitor()
    owners = lambda: sorted(p.name for p in server.OWNERS_ROOT.iterdir())
    before = owners()
    for _ in range(3):
        r = TestClient(server.app).post("/api/workspace/open", headers=NEW)
        assert r.status_code == 429 and r.json()["detail"].startswith("Glassbox is full right now")
        assert r.json()["error"]["details"]["reason"] == "workspace_quota_exceeded"
        assert int(r.headers["retry-after"]) > 0
        assert TestClient(server.app).get("/api/state").status_code == 429
    assert owners() == before
    assert a.ws and b.ws


def test_a_page_that_still_calls_keeps_its_place(places):
    a, b = Visitor(), Visitor()
    a.leave_for(400)
    b.leave_for(400)
    a.get("/info")
    c = Visitor()
    assert a.ws and not b.ws and c.ws


def test_a_goodbye_gives_up_its_place_after_the_grace_and_not_before(places):
    a, b = Visitor(), Visitor()
    places.setattr(server, "WORKSPACE_SILENCE", 300.0)
    places.setattr(server, "WORKSPACE_LEAVE_GRACE", 30.0)
    before = a.ws.last_used
    assert a.post("/workspace/leave").status_code == 200
    assert a.ws.left_at is not None and a.ws.last_used == before and not a.ws.unsaved

    def age(seconds):
        with a.ws.use_lock:
            a.ws.last_used -= seconds
            a.ws.left_at -= seconds

    age(29)
    assert Visitor().opened.status_code == 429
    assert a.ws is not None
    age(2)
    c = Visitor()
    assert c.opened.status_code == 200
    assert a.ws is None and b.ws is not None and c.ws is not None
    # If the old silence is shorter than the grace, the old silence still wins.
    places.setattr(server, "WORKSPACE_SILENCE", 5.0)
    assert b.post("/workspace/leave").status_code == 200
    with b.ws.use_lock:
        b.ws.last_used -= 6
        b.ws.left_at -= 6
    d = Visitor()
    assert d.opened.status_code == 200 and b.ws is None and c.ws is not None and d.ws is not None


def test_a_request_after_the_goodbye_keeps_the_place(places):
    a, b = Visitor(), Visitor()
    places.setattr(server, "WORKSPACE_SILENCE", 300.0)
    places.setattr(server, "WORKSPACE_LEAVE_GRACE", 30.0)
    assert a.post("/workspace/leave").status_code == 200
    assert a.ws.left_at is not None
    assert a.get("/info").status_code == 200
    assert a.ws.left_at is None
    a.leave_for(31)
    assert Visitor().opened.status_code == 429
    assert a.ws is not None
    a.leave_for(300)
    c = Visitor()
    assert c.opened.status_code == 200 and a.ws is None and b.ws is not None and c.ws is not None


def test_unsaved_work_survives_a_goodbye_when_its_place_is_given_away(places):
    a, b = Visitor(), Visitor()
    places.setattr(server, "WORKSPACE_SILENCE", 300.0)
    places.setattr(server, "WORKSPACE_LEAVE_GRACE", 30.0)
    name = "model.layers.0.mlp.down_proj.weight"
    assert a.post("/pick", {"id": 1000}).status_code == 200
    assert a.post("/weights/edit", {"op": "set", "names": [name], "cells": [[1, 2, 0.5]]}).status_code == 200
    state = a.get("/state").json()
    weight = a.ws.runtime.model.W[name].clone()
    assert a.ws.unsaved
    assert a.post("/workspace/leave").status_code == 200
    with a.ws.use_lock:
        a.ws.last_used -= 31
        a.ws.left_at -= 31
    c = Visitor()
    assert c.opened.status_code == 200
    assert a.ws is not None and b.ws is not None and c.ws is not None
    assert a.ws.unsaved and not a.ws.closed
    assert torch.equal(a.ws.runtime.model.W[name], weight)
    assert a.get("/state").json() == state


def test_a_goodbye_for_unknown_or_closed_workspace_opens_nothing_and_another_owners_is_refused(places):
    a, b = Visitor(), Visitor()
    before_workspaces = set(server._WORKSPACES)
    before_owners = sorted(p.name for p in server.OWNERS_ROOT.iterdir())
    unknown = "ws-" + "A" * 16
    r = TestClient(server.app).post("/api/workspace/leave", headers={"x-lab-workspace": unknown})
    assert r.status_code == 200
    assert set(server._WORKSPACES) == before_workspaces
    assert sorted(p.name for p in server.OWNERS_ROOT.iterdir()) == before_owners
    # The workspace cookie is not used: only the header token says goodbye.
    assert a.http.post("/api/workspace/leave").status_code == 200
    assert a.ws.left_at is None
    # Somebody else's workspace is refused.
    r = b.http.post("/api/workspace/leave", headers={"x-lab-workspace": a.token})
    assert r.status_code == 403
    assert a.ws.left_at is None
    # A closed workspace stays closed, and nothing new is created for its goodbye.
    assert a.post("/workspace/delete").status_code == 200
    assert a.ws is None
    before_owners = sorted(p.name for p in server.OWNERS_ROOT.iterdir())
    r = a.http.post("/api/workspace/leave", headers={"x-lab-workspace": a.token})
    assert r.status_code == 200
    assert a.ws is None and a.token not in server._WORKSPACES
    assert sorted(p.name for p in server.OWNERS_ROOT.iterdir()) == before_owners


def test_short_of_memory_refuses_even_with_places_left(places):
    a = Visitor()
    places.setattr(server.MEMMOD, "free_bytes", lambda: 1)
    assert Visitor().opened.status_code == 429
    assert a.ws
    places.setattr(server.MEMMOD, "free_bytes", lambda: server.LEAST_FREE_BYTES)
    assert Visitor().opened.status_code == 200


@pytest.mark.parametrize("how", ["delete", "expire"])
def test_a_closing_workspace_is_counted_before_its_place_is_free(places, how):
    a = Visitor()
    taken = []

    class Watched(memory.Trimmer):
        def released(self, close=None):
            taken.append(server._WORKSPACES_LOCK._is_owned())
            super().released(close)

    places.setattr(server, "TRIMMER", Watched(trim=lambda: None))
    if how == "delete":
        a.post("/workspace/delete")
    else:
        a.leave_for(server.WORKSPACE_TTL + 1)
        server._expire_stale_workspaces()
    assert not server._WORKSPACES and taken == [True] and server.TRIMMER.closing()
    server.TRIMMER.run_once()


def test_the_last_one_closed_counts_until_its_memory_is_back(places):
    a = Visitor()
    trimmer = memory.Trimmer(trim=lambda: None)  # Its thread is not started, so nothing is cleaned up by itself.
    places.setattr(server, "TRIMMER", trimmer)
    places.setattr(server.MEMMOD, "free_bytes", lambda: 1)
    assert a.post("/workspace/delete").status_code == 200
    assert not server._WORKSPACES and trimmer.closing()
    asked = time.monotonic()
    assert Visitor().opened.status_code == 429
    assert trimmer.closing() and time.monotonic() - asked < 2  # refused at once, without cleaning up itself
    trimmer.run_once()
    assert not trimmer.closing()
    assert Visitor().opened.status_code == 200  # the first one always gets in


def test_losing_the_last_place_to_another_visitor_leaves_no_record(places):
    _a, _b = Visitor(), Visitor()
    before = sorted(p.name for p in server.OWNERS_ROOT.iterdir())
    places.setattr(server, "_check_room", lambda: None)  # It was free a moment ago.
    assert TestClient(server.app).post("/api/workspace/open", headers=NEW).status_code == 429
    assert TestClient(server.app).get("/api/state").status_code == 429
    assert sorted(p.name for p in server.OWNERS_ROOT.iterdir()) == before


def test_a_late_second_close_leaves_the_reopened_workspace_alone(places):
    a = Visitor()
    old = a.ws
    assert a.post("/workspace/delete").status_code == 200
    a.get("/state")
    assert a.ws is not None and a.ws is not old
    places.setattr(server, "current_workspace", lambda: old)
    assert server.workspace_delete().status_code == 200
    assert a.ws is not None and not a.ws.closed


def test_the_first_visitors_model_is_let_go_after_an_unload(places):
    import weakref

    v = Visitor()
    places.setattr(server, "_DEFAULT_RUNTIME", v.ws.runtime)
    gone = weakref.ref(v.ws.runtime.model)
    assert v.post("/model/unload").status_code == 200
    for _ in range(50):
        gc.collect()
        if gone() is None:
            break
        time.sleep(0.1)
    assert gone() is None


def test_a_request_being_answered_keeps_the_place(places):
    a, b = Visitor(), Visitor()
    assert a.ws.enter()
    a.leave_for(900)
    assert Visitor().opened.status_code == 429
    a.ws.leave()
    a.leave_for(900)
    assert Visitor().opened.status_code == 200 and a.ws is None and b.ws


def test_unsaved_changes_stay_when_the_place_is_given_away(places):
    a, b = Visitor(), Visitor()
    name = "model.layers.0.mlp.down_proj.weight"
    assert a.post("/pick", {"id": 1000}).status_code == 200
    assert a.post("/weights/edit", {"op": "set", "names": [name], "cells": [[1, 2, 0.5]]}).status_code == 200
    state = a.get("/state").json()
    weight = a.ws.runtime.model.W[name].clone()
    assert weight[1, 2] == 0.5
    a.leave_for(3000)
    c = Visitor()
    assert c.opened.status_code == 200 and a.ws and b.ws
    # The page comes back and goes on where it was.
    assert a.get("/state").json() == state
    assert torch.equal(a.ws.runtime.model.W[name], weight)
    assert c.ws.runtime.model.W[name][1, 2] != 0.5
    # No room beyond that: the newcomer waits, the changes stay.
    a.leave_for(3000)
    b.post("/pick", {"id": 10})
    b.leave_for(3000)
    assert Visitor().opened.status_code == 429
    assert a.ws and b.ws and c.ws


def test_unsaved_changes_are_not_kept_beside_the_places_when_memory_is_short(places):
    a, _b = Visitor(), Visitor()
    a.post("/pick", {"id": 10})
    a.leave_for(3000)
    places.setattr(server.MEMMOD, "free_bytes", lambda: 1)
    assert Visitor().opened.status_code == 429
    assert a.ws


def test_a_released_page_comes_back_by_itself_with_its_files_and_model(places):
    a = Visitor()
    saved = a.http.post("/api/files", headers={"x-lab-workspace": a.token, "x-file-name": "note.txt", "content-type": "text/plain"}, content=b"keep me")
    assert saved.status_code == 200, saved.text
    state = a.get("/state").json()
    b = Visitor()
    a.leave_for(900)
    b.leave_for(400)
    Visitor()
    assert a.ws is None and b.ws
    back = a.get("/state")  # b, silent and unchanged, makes room.
    assert back.status_code == 200 and a.ws and b.ws is None
    assert back.json()["tokens"] == state["tokens"] and back.json()["model_revision"] == state["model_revision"]
    assert [f["name"] for f in a.get("/files").json()["files"]] == ["note.txt"]


def test_two_requests_of_a_returning_page_open_one_workspace(places):
    a = Visitor()
    ws = a.ws
    server._WORKSPACES.pop(ws.id)
    ws.closed = True
    first = server._create_workspace(ws.owner_hash, ws.owner_dir, workspace_id=ws.id)
    assert server._create_workspace(ws.owner_hash, ws.owner_dir, workspace_id=ws.id) is first


# ------------------------------------------------------------------ what counts as unsaved
def test_reading_leaves_nothing_unsaved_and_changes_nothing(places):
    a = Visitor()
    before = a.get("/state").json()
    for path in ("/info", "/flow", "/flow/walk?slot=3&head=6", "/surgery", "/weights", "/cache", "/lessons/state", "/text/workspace"):
        a.get(path)
    assert a.get("/state").json()["revision"] == before["revision"]
    before = a.get("/state").json()  # Reading fills the cache once.
    version = (a.ws.runtime.S.revision, a.ws.runtime.model.version, a.ws.runtime.S.cache.version)
    for path in sorted(server._KEEPS_NOTHING):
        body = {"/api/compose/preview": {"mode": "raw", "raw": "Hello there"}, "/api/tokenize": {"text": "Hello there"},
                "/api/bpe": {"text": "Hello there"}, "/api/text/inspect": {"text": "Hello there"},
                "/api/neighbors": {"expr": "sea"}}.get(path, {"token_id": 1000} if path.startswith("/api/embeddings") else {})
        r = a.post(path.removeprefix("/api"), body)
        assert r.status_code == 200 or path == "/api/positions/table", path  # GPT-2 only
    assert a.ws.unsaved is False
    assert version == (a.ws.runtime.S.revision, a.ws.runtime.model.version, a.ws.runtime.S.cache.version)
    assert a.get("/state").json() == before


def test_peek_is_read_only_for_get_and_post(places):
    a = Visitor()
    before = a.get("/state").json()
    for r in (a.get("/peek"), a.post("/peek")):
        assert r.status_code == 200
    assert a.get("/state").json() == before
    assert a.ws.unsaved is False


def test_every_other_writing_route_counts_as_unsaved():
    routes = [(m, r.path) for r in server.app.routes for m in (getattr(r, "methods", None) or ())
              if r.path.startswith("/api") and m not in ("GET", "HEAD", "OPTIONS")]
    assert server._KEEPS_NOTHING <= {p for _, p in routes}
    kept = {p for m, p in routes if not server._may_leave_unsaved(m, p)} - server._KEEPS_NOTHING
    assert kept and all(p.startswith(("/api/files", "/api/workspace/files")) for p in kept)
    for path in ("/api/generate", "/api/context", "/api/weights/edit", "/api/cache/edit", "/api/surgery/apply",
                 "/api/interventions", "/api/branch/fork", "/api/control/start", "/api/lessons/start", "/api/fit/start"):
        assert server._may_leave_unsaved("POST", path)
