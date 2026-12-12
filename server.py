"""Local server for the viewer: serves this folder, takes a CT upload, and recomputes explanations on demand.

Run with the xai-totalsegmentator interpreter (it has torch, captum, nibabel and the weights):
    <repo>\\.venv\\Scripts\\python.exe server.py [path-to-xai-totalsegmentator]
Then open http://127.0.0.1:8765/index.html. Listens on 127.0.0.1 only; other Host headers are refused and every
POST needs the X-XAI-Local header, which a web page on another origin cannot send.
Everything stays on this machine: uploads are written under ./uploads/<id>/ and can be deleted from the page.
One GPU job at a time (a lock); the model loads on first use. XAI_DEVICE=cpu keeps the GPU free.

Upload flow: NIfTI -> 3 mm canonical resampling + nnU-Net normalisation (as TotalSegmentator does) -> sliding-window
segmentation of the whole scan to find each organ -> one 112x112x128 patch around it -> the predicted organ mask on
that patch (one forward pass, as in the audit). Explanations then run on that patch like on the stored cases.
"""
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
from scipy.ndimage import distance_transform_edt

import build  # REPO, norm, crop_slices, u8: the same normalisation and crop as the stored maps

REPO, HERE = build.REPO, build.HERE
sys.path.insert(0, str(REPO / "src"))
PORT = int(os.environ.get("XAI_PORT", "8765"))
UPLOADS = HERE / "uploads"
MAX_UPLOAD_BYTES, MAX_VOXELS, MIN_ORGAN_VOXELS = 1_500_000_000, 12_000_000, 50
ORGANS = ("liver", "pancreas", "kidney_right", "kidney_left")  # same ids as xai_ts.model.CLASS_IDS
METHODS = {m["id"]: m for m in json.loads((HERE / "methods.json").read_text(encoding="utf-8"))}
LIVE = {i: m for i, m in METHODS.items() if "live" in m}
LAYERS = {o["key"].split("|")[1] for m in LIVE.values() if m["live"]["kind"] == "cam" for o in m["param"]["options"]}
RUN_RE, ID_RE = re.compile(r"^s\d+_(liver|pancreas)$"), re.compile(r"^[0-9a-f]{32}$")
LOCK, STATE, JOBS = threading.Lock(), {}, {}


class BadRequest(ValueError):
    pass


def model():
    if "p" not in STATE:
        import torch

        from xai_ts.model import load_predictor  # sets TOTALSEG_HOME_DIR; must come before nnunet imports

        device = os.environ.get("XAI_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        STATE.update(p=load_predictor(device), device=device)
    return STATE["p"]


def load_case(q: dict):
    """(x patch, organ mask, class id, stored-maps folder or None) for a stored run or an uploaded organ."""
    if q.get("upload"):
        uid, organ = q["upload"], q.get("organ")
        if not ID_RE.match(uid) or organ not in ORGANS:
            raise BadRequest("unknown upload or organ")
        f = UPLOADS / uid / f"{organ}.npz"
        if not f.exists():
            raise BadRequest("organ not found in this upload")
        d = np.load(f)
        return d["x"], d["mask"].astype(bool), int(d["class_id"]), None
    run = q.get("run")
    if not RUN_RE.match(run or ""):
        raise BadRequest("unknown run")
    folder = REPO / "runs" / run
    if not (folder / "maps.npz").exists():
        raise BadRequest("run not found")
    d = np.load(folder / "maps.npz")
    return d["x"].astype(np.float32), d["mask"].astype(bool), json.loads((folder / "results.json").read_text())["class_id"], folder


def stored_map(folder, method: dict, layer: str | None) -> np.ndarray | None:
    if folder is None:
        return None
    live = method["live"]
    file, key = (("extra_maps.npz", f"{live['mode']}|{layer}") if live["kind"] == "cam" else ("maps.npz", method["key"]))
    if not (folder / file).exists():
        return None
    npz = np.load(folder / file)
    return npz[key] if key in npz.files else None


def explain(q: dict, method_id: str, layer: str | None, value: int | None) -> dict:
    import torch
    from scipy.ndimage import gaussian_filter

    from xai_ts.attribution import OrganScore, grad_cams, integrated_gradients, occlusion

    method = LIVE.get(method_id)
    if not method:
        raise BadRequest("unknown method")
    live = method["live"]
    if live["kind"] == "cam" and layer not in LAYERS:
        raise BadRequest("unknown layer")
    if "param" in live and value not in live["param"]["options"]:
        raise BadRequest("parameter out of range")
    x, mask, class_id, folder = load_case(q)

    t0 = time.time()
    net, device = model().network, STATE["device"]
    score = OrganScore(net, class_id, mask)
    xt = torch.from_numpy(x)[None, None].to(device)
    if live["kind"] == "cam":
        raw = grad_cams(score, dict(net.named_modules())[layer], xt, (live["mode"],))[live["mode"]]
    elif live["kind"] == "ig":
        base = torch.from_numpy(gaussian_filter(x, 5).astype(np.float32))[None, None].to(device)  # blurred baseline, as in the audit
        raw, _ = integrated_gradients(score, xt, base, value)
    else:  # occlusion: box = organ bbox + half a cube, cubes of `value` voxels, mean-intensity fill
        lo, hi = np.argwhere(mask).min(0), np.argwhere(mask).max(0)
        box = tuple(slice(max(0, a - value // 2), min(n, b + 1 + value // 2)) for a, b, n in zip(lo, hi, x.shape))
        raw = occlusion(score, xt, box, value, 0.0)
    if device == "cuda":
        torch.cuda.empty_cache()

    signed = bool(method.get("signed"))
    m = build.norm(raw, signed)
    stored = stored_map(folder, method, layer)
    a, b = (np.abs(raw), np.abs(stored)) if stored is not None and signed else (raw, stored)
    corr = None if stored is None or raw.std() == 0 or stored.std() == 0 else float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    zi, yy, xx = build.crop_slices(mask)
    return {"map": build.u8(m[zi][:, yy, xx] * 255), "shape": [len(zi), int(yy.stop - yy.start), int(xx.stop - xx.start)],
            "seconds": round(time.time() - t0, 2), "device": device, "stored_corr": corr,
            "inside_mass": float((m[mask] ** 2).sum() / max((m**2).sum(), 1e-12))}


def segment_job(uid: str, path) -> None:
    """Find the organs of an uploaded CT and store one explanation patch per organ found."""
    job = JOBS[uid]
    try:
        with LOCK:
            import nibabel as nib
            import torch

            job.update(state="running", step="Loading the segmentation model")
            from xai_ts.model import CLASS_IDS, _resample
            from xai_ts.volume import crop, patch_around

            assert set(CLASS_IDS) == set(ORGANS), "organ list out of sync with xai_ts"
            p = model()
            job["step"] = "Resampling to 3 mm and normalising"
            ct = nib.load(path)
            if ct.ndim != 3:
                raise BadRequest("the file must be a single 3D CT volume")
            with tempfile.TemporaryDirectory() as tmp:
                nib.save(_resample(ct, order=1, dtype=np.int32), f"{tmp}/img_0000.nii.gz")
                pre = p.configuration_manager.preprocessor_class(verbose=False)
                data, _, _ = pre.run_case([f"{tmp}/img_0000.nii.gz"], None, p.plans_manager, p.configuration_manager, p.dataset_json)
            x = data.astype(np.float32)
            if int(np.prod(x.shape[1:])) > MAX_VOXELS:
                raise BadRequest("the volume is too large for a local run (over 12 million voxels at 3 mm)")
            job["step"] = "Segmenting the whole scan to locate organs"
            with torch.no_grad():
                labels = p.predict_sliding_window_return_logits(torch.from_numpy(x)).argmax(0).cpu().numpy()
            patch, net, device = tuple(p.configuration_manager.patch_size), p.network, STATE["device"]
            lo, hi = np.percentile(x, [1, 99.5])
            for organ, c in CLASS_IDS.items():
                job["step"] = f"Preparing the {organ.replace('_', ' ')}"
                where = np.argwhere(labels == c)
                if len(where) < MIN_ORGAN_VOXELS:
                    continue
                sl = patch_around(labels.shape, where.mean(0), patch)
                xp = crop(x, sl)[0]
                with torch.no_grad():
                    mask = net(torch.from_numpy(xp)[None, None].to(device))[0].argmax(0).cpu().numpy() == c
                if mask.sum() < MIN_ORGAN_VOXELS:
                    continue
                np.savez(UPLOADS / uid / f"{organ}.npz", x=xp, mask=mask, class_id=c)
                zi, yy, xx = build.crop_slices(mask)
                crop3 = lambda v: v[zi][:, yy, xx]  # noqa: E731
                ref = build.norm(1.0 / (1.0 + distance_transform_edt(~mask)), signed=False)
                job["organs"][organ] = {
                    "voxels": int(mask.sum()), "shape": [len(zi), int(yy.stop - yy.start), int(xx.stop - xx.start)],
                    "ct": build.u8(crop3(np.clip((xp - lo) / (hi - lo), 0, 1)) * 255), "mask": build.u8(crop3(mask) * 255),
                    "maps": {"distance": build.u8(crop3(ref) * 255)}}
            if device == "cuda":
                torch.cuda.empty_cache()
        job.update(state="done", step="Done")
    except BadRequest as e:
        job.update(state="error", error=str(e))
    except Exception:  # noqa: BLE001 - keep the server alive; details stay in the server log
        traceback.print_exc()
        job.update(state="error", error="segmentation failed, see the server log")


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(HERE), **k)

    def reply(self, code: int, body: dict) -> None:
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def host_ok(self) -> bool:
        return self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")

    def do_GET(self):
        if not self.host_ok():
            return self.send_error(403)
        u, q = urlparse(self.path), {}
        q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
        if u.path == "/api/status":
            return self.reply(200, {"live": sorted(LIVE), "device": STATE.get("device"), "loaded": "p" in STATE})
        if u.path == "/api/job":
            job = JOBS.get(q.get("id", ""))
            return self.reply(200, job) if job else self.reply(404, {"error": "unknown upload"})
        if u.path != "/api/explain":
            return super().do_GET()
        try:
            value = int(q["value"]) if "value" in q else None
            with LOCK:
                return self.reply(200, explain(q, q.get("method"), q.get("layer"), value))
        except (BadRequest, ValueError) as e:
            return self.reply(400, {"error": str(e)})
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            return self.reply(500, {"error": "recompute failed, see the server log"})

    def do_POST(self):
        if not self.host_ok() or self.headers.get("X-XAI-Local") != "1":
            return self.send_error(403)
        u, q = urlparse(self.path), {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
        if u.path == "/api/upload/delete":
            uid = q.get("id", "")
            if not ID_RE.match(uid):
                return self.reply(400, {"error": "bad id"})
            JOBS.pop(uid, None)
            shutil.rmtree(UPLOADS / uid, ignore_errors=True)
            return self.reply(200, {"deleted": True})
        if u.path != "/api/upload":
            return self.send_error(404)
        name = q.get("filename", "").lower()
        if not name.endswith((".nii", ".nii.gz")):
            return self.reply(400, {"error": "upload a NIfTI file (.nii or .nii.gz)"})
        size = int(self.headers.get("Content-Length") or 0)
        if size <= 0 or size > MAX_UPLOAD_BYTES:
            return self.reply(413, {"error": "file is empty or larger than 1.5 GB"})
        uid = uuid.uuid4().hex
        folder = UPLOADS / uid
        folder.mkdir(parents=True)
        dest = folder / ("ct.nii.gz" if name.endswith(".gz") else "ct.nii")
        with open(dest, "wb") as f:
            left = size
            while left:
                chunk = self.rfile.read(min(1 << 20, left))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        if left:
            shutil.rmtree(folder, ignore_errors=True)
            return self.reply(400, {"error": "upload was cut short"})
        JOBS[uid] = {"state": "queued", "step": "Uploaded, waiting for the model", "organs": {}}
        threading.Thread(target=segment_job, args=(uid, dest), daemon=True).start()
        return self.reply(202, {"id": uid})


if __name__ == "__main__":
    UPLOADS.mkdir(exist_ok=True)
    print(f"http://127.0.0.1:{PORT}/index.html  (repo {REPO}, device {os.environ.get('XAI_DEVICE') or 'auto'})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
