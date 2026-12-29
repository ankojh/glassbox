"""Restoring weights must copy the original: a float32 original shared with the live tensor gets written over."""
from types import SimpleNamespace

import pytest
import torch

from lab.lessons import LessonsManager
from test_v2_weights import _ws

EDITED = "model.layers.0.self_attn.q_proj.weight"
EARLIER = "model.layers.1.self_attn.o_proj.weight"


def _setup(tmp_path):
    m, tok, s, W = _ws(tmp_path / "model")
    # Independent copy taken before any edit: model.original itself is what the fault overwrote.
    loaded = {n: t.clone() for n, t in m.original.items()}
    assert all(t.dtype == torch.float32 for t in loaded.values())
    return m, s, W, loaded


def _add(W, name, value=1.0):
    W.edit({"op": "add", "names": [name], "value": value})


def _train(W):
    out = W.train("abcabc", steps=2, lr=1e-2, scope="mlp")
    assert "error" not in out, out


def _assert_originals_unchanged(m, loaded):
    for n, t in loaded.items():
        assert torch.equal(m.original[n], t), f"original of {n} was written over"


def _assert_restored(m, loaded, names):
    for n in names:
        live = m.W[n]
        assert torch.equal(live, loaded[n]), f"{n} did not get its loaded values back"
        assert live.dtype == torch.float32 and live.is_contiguous()
        assert live.untyped_storage().data_ptr() != m.original[n].untyped_storage().data_ptr()
    _assert_originals_unchanged(m, loaded)


def test_reset_all_restores_manual_edit_and_training_every_time(tmp_path):
    m, s, W, loaded = _setup(tmp_path)
    for _ in range(3):
        _add(W, EDITED)  # in place, on the tensor the previous round restored
        _train(W)
        changed = sorted(m.modified)
        assert EDITED in changed and any(".mlp." in n for n in changed)
        assert all(not torch.equal(m.W[n], loaded[n]) for n in changed)
        _assert_originals_unchanged(m, loaded)

        assert sorted(W.edit({"op": "reset_all"})["touched"]) == changed
        assert not m.modified
        _assert_restored(m, loaded, loaded)


def test_reset_one_tensor_restores_every_time_and_leaves_the_other_edit(tmp_path):
    m, s, W, loaded = _setup(tmp_path)
    _add(W, EARLIER, 0.5)
    other = m.W[EARLIER].clone()
    for _ in range(3):
        _add(W, EDITED)
        assert not torch.equal(m.W[EDITED], loaded[EDITED])
        _assert_originals_unchanged(m, loaded)

        W.edit({"op": "reset", "names": [EDITED]})
        assert m.modified == {EARLIER}
        assert torch.equal(m.W[EARLIER], other)
        _assert_restored(m, loaded, [EDITED])


@pytest.mark.parametrize("earlier_edit", [False, True], ids=["clean_start", "with_earlier_edit"])
def test_lesson_restore_returns_the_weights_from_before_the_lesson_every_time(tmp_path, earlier_edit):
    m, s, W, loaded = _setup(tmp_path)
    if earlier_edit:
        _add(W, EARLIER, 0.5)
    before = {n: t.clone() for n, t in m.W.items()}
    modified_before = set(m.modified)
    runtime = SimpleNamespace(model=m, tok=s.tok, S=s, model_revision=1, model_id="tiny", model_state="loaded")
    ws = SimpleNamespace(id="ws", runtime=runtime)
    lessons = LessonsManager(ws)

    for _ in range(3):
        lessons.start(ws, {"lesson_id": "break-teach"})
        _add(W, EDITED)
        _train(W)
        if earlier_edit:
            _add(W, EARLIER)
        _assert_originals_unchanged(m, loaded)

        lessons.escape(ws)
        assert m.modified == modified_before
        for n, t in before.items():
            assert torch.equal(m.W[n], t), f"{n} is not as it was before the lesson"
        _assert_restored(m, loaded, [n for n in loaded if n not in modified_before])
        for n in modified_before:
            assert m.W[n].dtype == torch.float32 and m.W[n].is_contiguous()
            assert m.W[n].untyped_storage().data_ptr() != m.original[n].untyped_storage().data_ptr()
