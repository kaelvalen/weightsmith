"""Weightsmith daemon: HTTP + WebSocket API over the core, codegen and job manager.

The canvas only talks to this API. A remote GPU box runs the same daemon behind
an SSH tunnel; nothing in the protocol assumes a local path.
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.background import BackgroundTask
from trainscope.ui.server import make_router as make_scope_router

from weightsmith_codegen import project as codegen
from weightsmith_codegen.emit import CodegenError, compile_graph
from weightsmith_core import diff as ir_diff
from weightsmith_core import ir, pynode, registry, validate

from .jobs import JobManager, export_hf, export_zip
from .store import Store

PROTOCOL = 1


class GraphBody(BaseModel):
    graph: dict[str, Any]


class PreviewBody(BaseModel):
    data: dict[str, Any]
    graph: dict[str, Any] | None = None


class EstimateBody(BaseModel):
    graph: dict[str, Any]
    data: dict[str, Any] = {}
    train: dict[str, Any] = {}
    dims: dict[str, int] | None = None  # sizes for symbolic dims (B defaults to the batch size, T to data.length)


class DiffBody(BaseModel):
    a: dict[str, Any]
    b: dict[str, Any]


class RunBody(BaseModel):
    graph: dict[str, Any]
    data: dict[str, Any] = {}
    train: dict[str, Any] = {}
    init: dict[str, Any] = {}  # {"weights": path} to start from pretrained weights
    project: str | None = None
    variant: str | None = None
    name: str | None = None
    rerun: bool = False


class SweepBody(RunBody):
    grid: dict[str, list[Any]]  # path -> values; see sweep.py


class ControlBody(BaseModel):
    cmd: str


class AblateBody(BaseModel):
    nodes: list[str] = []
    adapt: list[dict[str, Any]] = []


class ImportBody(BaseModel):
    source: str  # Hub repo id or local directory
    dtype: str | None = "bf16"
    name: str | None = None


class GenerateBody(BaseModel):
    prompt: str
    system: str | None = None
    adapters: bool = True
    max_new_tokens: int = 32


class RunPatch(BaseModel):
    note: str | None = None
    name: str | None = None


class PythonBody(BaseModel):
    params: dict[str, Any]
    inputs: dict[str, Any] | None = None


def _thumb(g: dict[str, Any]) -> list[list[float]]:
    """Node positions for a project card: the saved layout, else a simple layered one."""
    lay = g.get("layout") or {}
    nodes = g.get("nodes", [])
    if nodes and all(n["id"] in lay for n in nodes):
        return [[lay[n["id"]]["x"], lay[n["id"]]["y"]] for n in nodes][:400]
    preds: dict[str, list[str]] = {n["id"]: [] for n in nodes}
    for src, dst in g.get("edges", []):
        s, d = src.rsplit(".", 1)[0], dst.rsplit(".", 1)[0]
        if s in preds and d in preds:
            preds[d].append(s)
    depth: dict[str, int] = {}

    def level(nid: str, seen: frozenset = frozenset()) -> int:
        if nid not in depth:
            depth[nid] = 1 + max((level(p, seen | {nid}) for p in preds[nid] if p not in seen), default=-1)
        return depth[nid]

    rows: dict[int, int] = {}
    out = []
    for n in nodes:
        lv = level(n["id"])
        out.append([rows.get(lv, 0) * 216, lv * 104])
        rows[lv] = rows.get(lv, 0) + 1
    return out[:400]


LOOPBACK_ORIGIN = r"https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?"
LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


def extra_origins() -> list[str]:
    return [o.strip().rstrip("/") for o in os.environ.get("WEIGHTSMITH_ALLOW_ORIGINS", "").split(",") if o.strip()]


def _host_ok(host: str) -> bool:
    """A loopback name or an IP literal: DNS rebinding needs a domain name that resolves to this machine."""
    name = host.rsplit(":", 1)[0] if host.count(":") == 1 or host.startswith("[") else host
    name = name.strip("[]")
    if name in LOOPBACK_HOSTS:
        return True
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return False


class OriginGuard:
    """Refuse browser requests from other sites, over HTTP and WebSocket alike.

    The daemon runs training code (Python nodes, file paths in jobs), so a page on another site must not be
    able to drive it: CORS alone only hides responses, it does not stop a request from being acted on.
    Requests without an Origin (the CLI, scripts, same-origin GETs) pass; check_host adds DNS-rebinding protection.
    """

    def __init__(self, app, check_host: bool = False):
        self.app, self.check_host = app, check_host
        self.loopback = re.compile(LOOPBACK_ORIGIN)

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}
            host, origin = headers.get("host", ""), headers.get("origin")
            if self.check_host and not _host_ok(host):
                return await self._refuse(scope, receive, send, f"host {host!r} is not allowed")
            if origin is not None and not self._origin_ok(origin.rstrip("/"), host, scope):
                return await self._refuse(scope, receive, send, f"origin {origin!r} is not allowed")
        await self.app(scope, receive, send)

    def _origin_ok(self, origin: str, host: str, scope) -> bool:
        scheme = "https" if scope.get("scheme") in ("https", "wss") else "http"
        return bool(self.loopback.fullmatch(origin)) or origin == f"{scheme}://{host}" or origin in extra_origins()

    @staticmethod
    async def _refuse(scope, receive, send, why: str):
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008, "reason": why})
            return
        await PlainTextResponse(why, status_code=403)(scope, receive, send)


def create_app(root: Path | None = None, web_dist: Path | None = None, check_host: bool = False) -> FastAPI:
    store = Store(root)
    bridge = pynode.SandboxBridge()
    jobs: JobManager | None = None

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal jobs
        jobs = JobManager(store, bridge)
        jobs.start()
        app.state.jobs = jobs
        yield
        await jobs.shutdown()
        bridge.close()

    app = FastAPI(title="Weightsmith daemon", version="0.1.0", lifespan=lifespan)
    app.state.store = store
    # cross-origin reads only for a canvas on this machine (a remote GPU daemon, F6) or the listed origins
    app.add_middleware(CORSMiddleware, allow_origin_regex=LOOPBACK_ORIGIN, allow_origins=extra_origins(),
                       allow_methods=["*"], allow_headers=["*"])
    app.add_middleware(OriginGuard, check_host=check_host)

    def jm() -> JobManager:
        assert jobs is not None
        return jobs

    def analyze(graph: dict[str, Any]) -> validate.Analysis:
        try:
            g = ir.migrate(graph)
        except ValueError as e:
            raise HTTPException(400, str(e))
        return validate.analyze(g, bridge)

    # ------------------------------------------------------------- graph

    @app.get("/api/health")
    def health():
        home = Path.home()
        return {"ok": True, "protocol": PROTOCOL, "schema": ir.SCHEMA_VERSION, "workspace": str(store.root),
                # where runs land, as the interface shows it; a temp or deleted workspace is how runs "vanish"
                "workspace_label": str(store.root).replace(str(home), "~", 1),
                "workspace_default": store.root.resolve() == (home / ".weightsmith").resolve(),
                "workspace_exists": store.root.is_dir()}

    @app.get("/api/catalog")
    def catalog():
        return {"schema": ir.SCHEMA_VERSION, "types": registry.catalog()}

    @app.post("/api/validate")
    def validate_graph(body: GraphBody):
        a = analyze(body.graph)
        out = a.to_json()
        out["hash"] = ir.content_hash(body.graph) if not any(i.code == "schema" for i in a.issues) else None
        return out

    @app.post("/api/compile")
    def compile_endpoint(body: GraphBody):
        a = analyze(body.graph)
        if not a.ok:
            return {"ok": False, "analysis": a.to_json()}
        try:
            c = compile_graph(body.graph, a, bridge)
        except CodegenError as e:
            return {"ok": False, "analysis": e.analysis.to_json()}
        with tempfile.TemporaryDirectory() as tmp:
            try:
                smoke = codegen.smoke_test(c.model_py, c, ir.migrate(body.graph), Path(tmp) / "smoke")
            except Exception as e:  # generated code failed on the meta device
                smoke = {"ok": False, "issues": [{"node": None, "message": f"{type(e).__name__}: {e}"}]}
        return {"ok": True, "model_py": c.model_py, "line_map": c.line_map, "hash": c.graph_hash, "smoke": smoke, "analysis": a.to_json()}

    @app.post("/api/estimate")
    async def estimate_endpoint(body: EstimateBody):
        """FLOPs and memory of one training step, measured on the meta device."""
        if not analyze(body.graph).ok:
            return {"ok": False, "error": "the graph has errors"}

        def run():
            with tempfile.TemporaryDirectory() as tmp:
                return codegen.estimate({"graph": body.graph, "data": body.data, "train": body.train}, Path(tmp) / "est", body.dims)

        return await asyncio.to_thread(run)

    @app.post("/api/data/preview")
    async def data_preview(body: PreviewBody):
        from .preview import preview

        return await asyncio.to_thread(preview, body.data, body.graph)

    @app.post("/api/diff")
    def diff_endpoint(body: DiffBody):
        return ir_diff.diff(body.a, body.b)

    @app.post("/api/python/analyze")
    def python_analyze(body: PythonBody):
        return bridge.analyze(body.params, body.inputs)

    # ---------------------------------------------------------- projects

    @app.get("/api/projects")
    def list_projects():
        """Project cards: description, the active variant's size and a thumbnail of its layout."""
        out = []
        runs_by_project: dict[str, int] = {}
        for r in store.list_runs():
            runs_by_project[r.get("project") or ""] = runs_by_project.get(r.get("project") or "", 0) + 1
        for meta in store.list_projects():
            p = store.load_project(meta["slug"]) or {}
            card = {**meta, "description": p.get("description"), "active": p.get("active"), "runs": runs_by_project.get(meta["slug"], 0)}
            v = (p.get("variants") or {}).get(p.get("active")) or next(iter((p.get("variants") or {}).values()), None)
            if v:
                g = v["graph"]
                try:
                    t = validate.analyze(ir.migrate(g)).totals
                    card |= {"params": t.total, "trainable": t.trainable}
                except Exception:
                    pass
                card["nodes"] = len(g.get("nodes", []))
                card["thumb"] = _thumb(g)
            out.append(card)
        return out

    @app.get("/api/projects/{slug}")
    def get_project(slug: str):
        p = store.load_project(slug)
        if p is None:
            raise HTTPException(404, "no such project")
        return p

    @app.put("/api/projects/{slug}")
    def put_project(slug: str, project: dict[str, Any]):
        project.setdefault("name", slug)
        project["slug"] = slug
        for v in project.get("variants", {}).values():
            v["graph"] = ir.migrate(v["graph"])
        return {"slug": store.save_project(project)}

    @app.post("/api/import/hf")
    async def import_hf(body: ImportBody):
        """Download (if needed) and convert a Hugging Face model into a new project."""
        from .importing import import_to_project
        from weightsmith_importers.hf import ImportError_

        try:
            return await asyncio.to_thread(import_to_project, store, body.source, body.dtype, body.name)
        except ImportError_ as e:
            raise HTTPException(422, str(e))
        except Exception as e:  # download or conversion failure, shown to the user as is
            raise HTTPException(502, f"{type(e).__name__}: {e}")

    @app.delete("/api/projects/{slug}")
    def delete_project(slug: str):
        store.delete_project(slug)
        return {"ok": True}

    # -------------------------------------------------------------- runs

    @app.get("/api/runs")
    def list_runs(project: str | None = None):
        return store.list_runs(project)

    @app.post("/api/runs")
    async def create_run(body: RunBody):
        a = analyze(body.graph)
        if not a.ok:
            raise HTTPException(422, {"message": "graph does not validate", "analysis": a.to_json()})
        if not a.losses:
            raise HTTPException(422, {"message": "graph has no active loss node", "analysis": a.to_json()})
        try:
            return await jm().submit(
                {"graph": body.graph, "data": body.data, "train": body.train, "init": body.init},
                body.project, body.variant, body.name, rerun=body.rerun,
            )
        except (RuntimeError, ValueError, KeyError, OSError) as e:
            raise HTTPException(409, str(e))

    @app.post("/api/sweep")
    async def create_sweep(body: SweepBody):
        """One run per combination of the grid; every graph is validated before any run is queued."""
        from .sweep import expand

        base = {"graph": body.graph, "data": body.data, "train": body.train, "init": body.init}
        try:
            jobs = expand(base, body.grid)
        except ValueError as e:
            raise HTTPException(422, {"message": str(e)})
        for name, job in jobs:
            a = analyze(job["graph"])
            if not a.ok or not a.losses:
                first = next((i.message for i in a.errors), "no active loss node")
                raise HTTPException(422, {"message": f"{name}: {first}", "analysis": a.to_json()})
        out = []
        for name, job in jobs:
            try:
                out.append(await jm().submit(job, body.project, body.variant, f"{body.name or 'sweep'} · {name}", rerun=body.rerun))
            except (RuntimeError, ValueError, KeyError, OSError) as e:
                raise HTTPException(409, f"{name}: {e}")
        return out

    def _run_or_404(rid: str) -> dict[str, Any]:
        rec = store.get_run(rid)
        if rec is None:
            raise HTTPException(404, "no such run")
        return rec

    @app.get("/api/runs/{rid}")
    def get_run(rid: str):
        rec = _run_or_404(rid)
        job_path = store.run_dir(rid) / "job.json"
        rec["job"] = json.loads(job_path.read_text()) if job_path.exists() else None
        rec["children"] = [r["id"] for r in store.list_runs(rec.get("project")) if r.get("parent") == rid]
        return rec

    @app.patch("/api/runs/{rid}")
    def patch_run(rid: str, body: RunPatch):
        """A run's note and name: what was tried, and why."""
        _run_or_404(rid)
        if body.note is not None:
            store.update_run(rid, summary={"note": body.note})
        if body.name is not None:
            store.rename_run(rid, body.name)
        return store.get_run(rid)

    @app.delete("/api/runs/{rid}")
    async def delete_run(rid: str):
        rec = _run_or_404(rid)
        if rec["status"] in ("running", "paused", "preparing"):
            raise HTTPException(409, "stop the run first")
        store.delete_run(rid)
        return {"ok": True}

    @app.get("/api/runs/{rid}/events")
    def run_events(rid: str, since: int = 0, types: str | None = None):
        _run_or_404(rid)
        return store.events(rid, since, set(types.split(",")) if types else None)

    @app.post("/api/runs/{rid}/control")
    async def control(rid: str, body: ControlBody):
        try:
            return await jm().control(rid, body.cmd)
        except KeyError:
            raise HTTPException(404, "no such run")
        except ValueError as e:
            raise HTTPException(409, str(e))

    @app.post("/api/runs/{rid}/ablate")
    async def ablate(rid: str, body: AblateBody):
        _run_or_404(rid)
        if not body.nodes and not body.adapt:
            raise HTTPException(400, "nothing to disable")
        try:
            return await jm().ablate(rid, body.nodes, body.adapt)
        except KeyError as e:
            raise HTTPException(404, f"no such node {e}")
        except CodegenError as e:
            raise HTTPException(422, {"message": str(e), "analysis": e.analysis.to_json()})

    @app.post("/api/runs/{rid}/generate")
    async def generate(rid: str, body: GenerateBody):
        """Greedy answer from a trained language model, adapters on or off."""
        from .playground import generate as gen

        rec = _run_or_404(rid)
        if rec["status"] not in ("completed", "rejected", "stopped"):
            raise HTTPException(409, "the run has no final weights yet")
        if not (store.run_dir(rid) / "model.pt").exists():
            raise HTTPException(404, "this run saved no weights")
        try:
            return await asyncio.to_thread(gen, store.run_dir(rid), body.prompt, body.system, body.adapters, min(body.max_new_tokens, 256))
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.get("/api/runs/{rid}/files/{name}")
    def run_file(rid: str, name: str):
        _run_or_404(rid)
        allowed = {"model.py", "train.py", "data.py", "config.yaml", "graph.json", "job.json", "README.md", "module_map.json"}
        if name not in allowed:
            raise HTTPException(404)
        return PlainTextResponse((store.run_dir(rid) / name).read_text())

    @app.get("/api/runs/{rid}/export")
    async def export(rid: str, merge: bool = False):
        _run_or_404(rid)
        tmp = Path(tempfile.mkdtemp())
        path = await asyncio.to_thread(export_zip, store, rid, tmp / f"weightsmith-{rid}.zip", merge)
        import shutil

        return FileResponse(path, filename=path.name, background=BackgroundTask(shutil.rmtree, tmp, True))

    @app.get("/api/runs/{rid}/export-hf")
    async def export_hf_endpoint(rid: str, source: str | None = None):
        """A Hugging Face checkpoint of the run (config, tokenizer, model.safetensors), for from_pretrained."""
        _run_or_404(rid)
        tmp = Path(tempfile.mkdtemp())
        try:
            path = await asyncio.to_thread(export_hf, store, rid, tmp / f"{rid}-hf.zip", source)
        except (ValueError, FileNotFoundError) as e:  # hf.ImportError_ is a ValueError
            import shutil

            shutil.rmtree(tmp, True)
            raise HTTPException(400, str(e))
        import shutil

        return FileResponse(path, filename=path.name, background=BackgroundTask(shutil.rmtree, tmp, True))

    # --------------------------------------------------------- websockets

    async def until_closed(ws: WebSocket, q: asyncio.Queue, send) -> None:
        """Forward queue items until the client leaves. Waiting on the queue alone never notices a
        closed page while nothing is sent, and uvicorn's shutdown waits on that handler forever."""
        closed = asyncio.ensure_future(ws.receive())
        try:
            while True:
                item = asyncio.ensure_future(q.get())
                done, _ = await asyncio.wait({item, closed}, return_when=asyncio.FIRST_COMPLETED)
                if item not in done:
                    item.cancel()
                if closed in done:
                    if closed.result()["type"] == "websocket.disconnect":
                        return
                    closed = asyncio.ensure_future(ws.receive())  # a client message: ignored
                if item in done:
                    await send(item.result())
        finally:
            closed.cancel()

    @app.websocket("/ws/runs/{rid}")
    async def ws_run(ws: WebSocket, rid: str, since: int = Query(0)):
        await ws.accept()
        if store.get_run(rid) is None:
            await ws.close(code=4404)
            return
        q = jm().subscribe(rid)
        try:
            last = since
            for ev in store.events(rid, since):  # replay what the client missed
                await ws.send_json(ev)
                last = ev["seq"]

            async def send(ev: dict) -> None:
                nonlocal last
                if ev["seq"] > last:
                    await ws.send_json(ev)
                    last = ev["seq"]

            await until_closed(ws, q, send)
        except WebSocketDisconnect:
            pass
        finally:
            jm().unsubscribe(rid, q)

    @app.websocket("/ws/status")
    async def ws_status(ws: WebSocket):
        await ws.accept()
        q: asyncio.Queue = asyncio.Queue(maxsize=1000)
        jm().status_subs.add(q)
        try:
            await until_closed(ws, q, ws.send_json)
        except WebSocketDisconnect:
            pass
        finally:
            jm().status_subs.discard(q)

    # ------------------------------------------------------------ trainscope

    def scope_of(rid: str) -> Path | None:
        # only ids the store knows: the key comes from the URL
        if store.get_run(rid) is None:
            return None
        d = store.run_dir(rid) / "scope"
        return d if d.is_dir() else None

    def scope_runs() -> list[tuple[str, Path]]:
        found = ((r["id"], scope_of(r["id"])) for r in reversed(store.list_runs()))  # oldest first
        return [(rid, d) for rid, d in found if d is not None]

    app.include_router(make_scope_router(scope_of, scope_runs), prefix="/api/scope")

    # ------------------------------------------------------------ the canvas

    dist = web_dist or Path(__file__).resolve().parents[2] / "web" / "dist"
    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="web")

    return app


app = None


def get_app() -> FastAPI:
    global app
    if app is None:
        app = create_app()
    return app
