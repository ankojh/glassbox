"""LLM Lab API server. Run:  .venv/bin/python backend/server.py"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, str(Path(__file__).parent))
from lab.analysis import Analysis  # noqa: E402
from lab.model import ACTIVATIONS, Model  # noqa: E402
from lab.sampler import DEFAULT_SAMPLER, STAGES  # noqa: E402
from lab.session import Session  # noqa: E402
from lab.tokenizer import Tok  # noqa: E402
from lab.weights import Weights  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.environ.get("LAB_MODEL", ROOT / "models" / "SmolLM2-135M-Instruct"))
torch.set_num_threads(int(os.environ.get("LAB_THREADS", "4")))

model = Model(MODEL_DIR)
tok = Tok(MODEL_DIR)
S = Session(model, tok)
A = Analysis(S)
Wt = Weights(S)

app = FastAPI(title="LLM Lab")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def locked(fn):
    with S.lock:
        return fn()


# ------------------------------------------------------------------ basics
@app.get("/api/state")
def state():
    return S.state()


@app.get("/api/info")
def info():
    return {
        "arch": model.architecture(), "activations": list(ACTIVATIONS), "stages": STAGES,
        "default_sampler": DEFAULT_SAMPLER, "special": tok.special, "eos": tok.eos_id,
        "threads": torch.get_num_threads(), "template": tok.template,
    }


@app.post("/api/trace")
def trace():
    def go():
        tr = S.ensure_trace()
        return {"ms": tr.ms if tr else 0}
    res = locked(go)
    return {**res, "state": S.state()}


# ----------------------------------------------------------------- context
@app.post("/api/compose")
def compose(body: dict = Body(...)):
    def go():
        S.compose.update({k: v for k, v in body.items() if k in ("mode", "messages", "raw", "template")})
        S.apply_compose()
    locked(go)
    return S.state()


@app.post("/api/compose/preview")
def compose_preview(body: dict = Body(...)):
    c = {**S.compose, **body}
    text = c["raw"] if c["mode"] == "raw" else tok.render_chat(c["messages"], c.get("template"))
    ids = tok.encode(text)
    return {"text": text, "tokens": [tok.info(i) for i in ids]}


@app.post("/api/context")
def context_op(body: dict = Body(...)):
    try:
        locked(lambda: S.context_op(body))
    except (ValueError, IndexError, KeyError) as e:
        raise HTTPException(400, str(e))
    return S.state()


@app.post("/api/policy")
def set_policy(body: dict = Body(...)):
    def go():
        S.policy = body["policy"]
        if S.policy == "truncate":
            S.commit(list(S.ctx))
    locked(go)
    return S.state()


@app.post("/api/branch/fork")
def fork(body: dict = Body(...)):
    locked(lambda: S.fork(int(body["at"]), body.get("name")))
    return S.state()


@app.post("/api/branch/checkout")
def checkout(body: dict = Body(...)):
    locked(lambda: S.checkout(int(body["id"])))
    return S.state()


@app.post("/api/branch/rename")
def rename(body: dict = Body(...)):
    S.branches[int(body["id"])]["name"] = body["name"]
    return S.state()


@app.post("/api/branch/delete")
def delete_branch(body: dict = Body(...)):
    bid = int(body["id"])
    if bid != S.branch and len(S.branches) > 1:
        S.branches.pop(bid, None)
    return S.state()


# --------------------------------------------------------------- tokenizer
@app.post("/api/tokenize")
def tokenize(body: dict = Body(...)):
    ids = tok.encode(body.get("text", ""))
    return {"tokens": [tok.info(i) for i in ids], "chars": len(body.get("text", ""))}


@app.post("/api/bpe")
def bpe(body: dict = Body(...)):
    return tok.bpe_trace(body.get("text", ""))


@app.get("/api/vocab")
def vocab(q: str = "", limit: int = 60, start: int | None = None):
    if start is not None:
        return {"tokens": [tok.info(i) for i in range(start, min(tok.size, start + limit))], "size": tok.size}
    return {"tokens": tok.search(q, limit), "size": tok.size}


# -------------------------------------------------------------- generation
@app.post("/api/generate")
def generate(body: dict = Body(...)):
    n = int(body.get("n", 32))
    if body.get("reseed", True):
        S.sampler.reseed()

    def stream():
        for rec in S.generate(n):
            yield json.dumps(rec) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.get("/api/last_step")
def last_step():
    return {"step": S.last_step, "log": S.gen_log[-120:]}


@app.post("/api/stop")
def stop():
    S.stop_flag = True
    return {"ok": True}


@app.post("/api/peek")
def peek():
    return S.peek()


@app.post("/api/pick")
def pick(body: dict = Body(...)):
    S.append_token(int(body["id"]), "manual")
    return S.state()


@app.post("/api/sampler")
def sampler(body: dict = Body(...)):
    S.sampler.cfg.update(body)
    if "seed" in body or "mirostat_tau" in body:
        S.sampler.reseed()
    return S.state()


@app.post("/api/sampler/reset")
def sampler_reset():
    S.sampler.cfg = dict(DEFAULT_SAMPLER)
    S.sampler.cfg["order"] = list(STAGES)
    S.sampler.reseed()
    return S.state()


@app.post("/api/samples")
def samples(body: dict = Body(...)):
    return locked(lambda: A.samples(int(body.get("n", 6)), int(body.get("length", 24))))


@app.post("/api/beam")
def beam(body: dict = Body(...)):
    return locked(lambda: A.beam(int(body.get("beams", 3)), int(body.get("depth", 6))))


# ----------------------------------------------------------- interventions
@app.post("/api/interventions")
def add_iv(body: dict = Body(...)):
    iv = locked(lambda: S.add_intervention(body))
    return {"state": S.state(), "created": iv}


@app.post("/api/interventions/{iid}")
def update_iv(iid: int, body: dict = Body(...)):
    locked(lambda: S.update_intervention(iid, body))
    return S.state()


@app.delete("/api/interventions/{iid}")
def delete_iv(iid: int):
    locked(lambda: S.remove_intervention(iid))
    return S.state()


@app.post("/api/interventions_clear")
def clear_iv():
    def go():
        S.interventions = []
        S._iv_changed()
    locked(go)
    return S.state()


@app.post("/api/vectors")
def make_vector(body: dict = Body(...)):
    v = locked(lambda: A.make_vector(body))
    return {"vector": v, "state": S.state()}


@app.delete("/api/vectors/{name}")
def delete_vector(name: str):
    S.vectors.pop(name, None)
    return S.state()


@app.post("/api/knobs")
def knobs(body: dict = Body(...)):
    if "layer_order" in body and body["layer_order"] is not None:
        lo = body["layer_order"]
        if not isinstance(lo, list) or len(lo) == 0:
            raise HTTPException(400, "layer_order must be a non-empty list of layer indices (or null for default)")
        if any(not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= model.L for i in lo):
            raise HTTPException(400, f"layer_order entries must be integers in 0..{model.L - 1}")

    def go():
        for k, v in body.items():
            if k in model.knobs:
                model.knobs[k] = v
        S.weights_changed()
    locked(go)
    return S.state()


@app.post("/api/knobs/reset")
def knobs_reset():
    def go():
        model.knobs = dict(model.default_knobs)
        S.weights_changed()
    locked(go)
    return S.state()


@app.post("/api/compare")
def compare(body: dict = Body(...)):
    return locked(lambda: A.compare(body.get("exclude", ["interventions", "knobs", "weights"]), int(body.get("n", 24))))


# ---------------------------------------------------------------- analysis
@app.get("/api/flow")
def flow():
    return locked(A.flow)


@app.get("/api/norms")
def norms():
    return locked(A.norms)


@app.get("/api/lens")
def lens(start: int | None = None, end: int | None = None, k: int = 3):
    return locked(lambda: A.lens(start, end, k))


@app.get("/api/attention")
def attention(slot: int, head: int | None = None):
    return locked(lambda: A.attention(slot, head))


@app.get("/api/heads")
def heads():
    return locked(A.head_stats)


@app.post("/api/induction")
def induction(body: dict = Body(default={})):
    return locked(lambda: A.induction_test(int(body.get("n", 24)), int(body.get("seed", 0))))


@app.get("/api/qk")
def qk(slot: int, head: int, pos: int):
    return locked(lambda: A.qk_detail(slot, head, pos))


@app.get("/api/dla")
def dla(pos: int, target: int | None = None, alt: int | None = None):
    return locked(lambda: A.dla(pos, target, alt))


@app.get("/api/pca")
def pca(normalize: bool = True, skip_first: bool = True):
    return locked(lambda: A.pca3d(normalize, skip_first))


@app.get("/api/neurons")
def neurons(slot: int, pos: int, k: int = 24):
    return locked(lambda: A.neurons_top(slot, pos, k))


@app.get("/api/neuron")
def neuron(layer: int, n: int):
    return locked(lambda: A.neuron(layer, n))


@app.get("/api/embeddings")
def embeddings(n: int = 2500):
    return locked(lambda: A.embeddings3d(n))


@app.post("/api/neighbors")
def neighbors(body: dict = Body(...)):
    return locked(lambda: A.neighbors(body["expr"], int(body.get("k", 20))))


@app.post("/api/attribution")
def attribution(body: dict = Body(...)):
    return locked(lambda: A.attribution(body.get("target"), body.get("method", "grad")))


@app.post("/api/patching")
def patching(body: dict = Body(...)):
    return locked(lambda: A.patching(body["clean"], body["corrupt"], body["answer"], body["wrong"], body.get("what", "resid")))


@app.get("/api/rope")
def rope(positions: int = 64):
    inv = model.inv_freq()
    p = torch.arange(positions).float() / model.knobs["rope_scale"]
    ang = p[:, None] * inv[None]
    return {"freqs": inv.tolist(), "angles": ang.tolist(), "theta": model.knobs["rope_theta"], "scale": model.knobs["rope_scale"]}


# ------------------------------------------------------------------- cache
@app.get("/api/cache")
def cache():
    return locked(A.cache_view)


@app.get("/api/cache/cell")
def cache_cell(slot: int, layer: int, head: int):
    return locked(lambda: A.cache_cell(slot, layer, head))


@app.get("/api/cache/diff")
def cache_diff():
    return locked(A.cache_diff)


@app.post("/api/cache/edit")
def cache_edit(body: dict = Body(...)):
    return {"cache": locked(lambda: A.cache_edit(body)), "state": S.state()}


@app.post("/api/cache/process")
def cache_process():
    locked(S.process_pending)
    return S.state()


# ----------------------------------------------------------------- weights
@app.get("/api/weights")
def weights_list():
    return {"tensors": Wt.list()}


@app.get("/api/weights/stats")
def weights_stats(name: str):
    return locked(lambda: Wt.stats(name))


@app.get("/api/weights/view")
def weights_view(name: str, mode: str = "overview", r0: int = 0, c0: int = 0, rows: int = 32, cols: int = 32, diff: bool = False):
    return locked(lambda: Wt.view(name, r0, c0, rows, cols, mode=mode, diff=diff))


@app.get("/api/weights/svd")
def weights_svd(name: str):
    return locked(lambda: Wt.svd(name))


@app.post("/api/weights/edit")
def weights_edit(body: dict = Body(...)):
    res = locked(lambda: Wt.edit(body))
    return {**res, "state": S.state()}


@app.post("/api/train")
def train(body: dict = Body(...)):
    res = locked(lambda: Wt.train(
        body["text"], int(body.get("steps", 10)), float(body.get("lr", 1e-4)), body.get("scope", "all"),
        body.get("layer"), body.get("optimizer", "adam"), bool(body.get("only_last", False)), body.get("prompt"),
    ))
    return {**res, "state": S.state()}


@app.post("/api/loss")
def loss(body: dict = Body(...)):
    ids = tok.encode(body["text"])
    if len(ids) < 2:
        return {"error": "need at least 2 tokens"}
    l = locked(lambda: Wt.token_losses(ids))
    return {"tokens": [tok.text(i) for i in ids], "losses": l, "mean": sum(l) / len(l)}


# ---------------------------------------------------------------- frontend
DIST = ROOT / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = DIST / path
        if path and f.is_file():
            return FileResponse(f)
        return FileResponse(DIST / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("LAB_HOST", "0.0.0.0"), port=int(os.environ.get("LAB_PORT", "8800")))
