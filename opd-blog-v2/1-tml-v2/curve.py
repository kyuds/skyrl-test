"""1-tml-v2's eval curve: every export of the training run, scored on other nodes, logged to W&B by training step.

Two roles in one file. The hub needs wandb (run it with SkyRL's uv environment); the worker needs only the standard
library (it runs 0-evals/run.sh for the scoring itself).

  hub    On the training node. 1-tml-v2/opd.sh starts it, detached, before training, and it outlives the training job.
         Over HTTP on the node's internal address it hands out one step at a time to the workers, serves that step's
         model files, and takes back its scores. It logs the scores to one W&B run in step order, the step axis
         being the training run's, and deletes an export once it is scored unless it is kept (every --keep-every
         steps, and the last). Step 0 is the starting model (1a), served from its own folder and never deleted.
  work   On an eval node (1-tml-v2/eval.sh, teacher_and_eval.sh). Asks the hub for a step, downloads its model, scores
         it with 0-evals/run.sh on its GPUs, posts the scores, deletes the model and asks again, until the hub says
         every step is scored.

    uv run --isolated --extra fsdp python skyrl-test/opd-blog-v2/1-tml-v2/curve.py hub --help
    python3 skyrl-test/opd-blog-v2/1-tml-v2/curve.py work --help

What the hub keeps in --state, so a restart (a preemption, then the job run again) carries on where it stopped:
claims.json (which worker has which step, and when it last said so), results/step_<N>.json (each step's scores),
logged.json (the steps sent to W&B), missing.json (steps whose export a preemption cut off), wandb_id.

A worker holds a step while it sends a heartbeat every 5 minutes. A step whose worker has been silent for 30 minutes
goes to the next worker that asks, so a preempted eval node only delays its step. A worker that restarts gets its own
unfinished step back first, and 0-evals/run.sh resumes from whatever part of that eval had finished.

An export counts as complete when its model.safetensors (or every shard of its index) is as long as its own header
says, and the folder has not changed for a minute. A preemption can cut an export off halfway: SkyRL saves the
checkpoint of a step before its export, so the resumed run starts after that step and never writes its export again.
Such a step is marked missing once a later export is complete and 30 minutes old, and the curve skips it.
"""

import argparse
import json
import os
import random
import shutil
import string
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Timings, in seconds. The environment can shorten them for a test on one machine (CURVE_<NAME>=...).
HEARTBEAT_S = int(os.environ.get("CURVE_HEARTBEAT_S", 300))
CLAIM_TTL_S = int(os.environ.get("CURVE_CLAIM_TTL_S", 1800))
STABLE_S = int(os.environ.get("CURVE_STABLE_S", 60))
MISSING_AFTER_S = int(os.environ.get("CURVE_MISSING_AFTER_S", 1800))
LOG_EVERY_S = int(os.environ.get("CURVE_LOG_EVERY_S", 30))
IDLE_S = int(os.environ.get("CURVE_IDLE_S", 60))


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: str, value) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(value, f)
    os.replace(tmp, path)


def read_json(path: str, default):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_status(path: str, text: str) -> None:
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(f"{path}.tmp", "w") as f:
            f.write(text + "\n")
        os.replace(f"{path}.tmp", path)


def safetensors_complete(path: str) -> bool:
    """Whether a safetensors file is as long as its header says: 8 bytes of header length, the JSON header, then the
    tensors, the last of which ends at the largest data_offsets end."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            if n <= 0 or 8 + n > size:
                return False
            header = json.loads(f.read(n))
    except (OSError, ValueError, struct.error):
        return False
    ends = [v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"]
    return bool(ends) and size == 8 + n + max(ends)


# --------------------------------------------------------------------------------------------------------------
# hub
# --------------------------------------------------------------------------------------------------------------


class Hub:
    def __init__(self, args):
        self.args = args
        self.steps = list(range(0, args.last + 1, args.every))
        if self.steps[-1] != args.last:
            raise SystemExit(f"--last {args.last} is not a multiple of --every {args.every}")
        self.state = args.state
        os.makedirs(os.path.join(self.state, "results"), exist_ok=True)
        self.lock = threading.Lock()
        self.claims = {int(k): v for k, v in read_json(self._p("claims.json"), {}).items()}
        self.missing = set(read_json(self._p("missing.json"), []))
        self.seen = {}  # step -> (file sizes, when first seen with them)
        self.complete_since = {}  # step -> when it was first seen complete
        self.finished_at = None

    def _p(self, name: str) -> str:
        return os.path.join(self.state, name)

    def model_dir(self, step: int) -> str:
        if step == 0:
            return self.args.step0
        return os.path.join(self.args.exports, f"global_step_{step}", "policy")

    def files(self, step: int):
        d = self.model_dir(step)
        try:
            names = sorted(n for n in os.listdir(d) if not n.startswith(".") and os.path.isfile(os.path.join(d, n)))
        except FileNotFoundError:
            return []
        return [{"name": n, "size": os.path.getsize(os.path.join(d, n))} for n in names]

    def complete(self, step: int) -> bool:
        d = self.model_dir(step)
        files = self.files(step)
        names = {f["name"] for f in files}
        if not {"config.json", "tokenizer_config.json"} <= names:
            return False
        if "model.safetensors.index.json" in names:
            shards = set(read_json(os.path.join(d, "model.safetensors.index.json"), {}).get("weight_map", {}).values())
            if not shards or not shards <= names:
                return False
        elif "model.safetensors" in names:
            shards = {"model.safetensors"}
        else:
            return False
        sizes = tuple((f["name"], f["size"]) for f in files)
        now = time.time()
        if step != 0:
            seen = self.seen.get(step)
            if seen is None or seen[0] != sizes:
                self.seen[step] = (sizes, now)
                return False
            if now - seen[1] < STABLE_S:
                return False
        if not all(safetensors_complete(os.path.join(d, s)) for s in shards):
            return False
        self.complete_since.setdefault(step, now)
        return True

    def done(self):
        return {int(n[5:-5]) for n in os.listdir(self._p("results")) if n.startswith("step_") and n.endswith(".json")}

    def mark_missing(self, done) -> None:
        """A step not complete while a later one has been complete for MISSING_AFTER_S was cut off by a preemption."""
        now = time.time()
        later = [s for s, t in self.complete_since.items() if now - t >= MISSING_AFTER_S]
        if not later:
            return
        newest = max(later)
        for s in self.steps:
            if 0 < s < newest and s not in done and s not in self.missing and not self.complete(s):
                self.missing.add(s)
                print(f"{now_utc()} step {s}: its export is incomplete and step {newest}'s is not; skipping it", flush=True)
        write_json(self._p("missing.json"), sorted(self.missing))

    def save_claims(self) -> None:
        write_json(self._p("claims.json"), {str(k): v for k, v in self.claims.items()})

    def finished(self, done) -> bool:
        return all(s in done or s in self.missing for s in self.steps)

    def claim(self, worker: str):
        with self.lock:
            done = self.done()
            self.mark_missing(done)
            if self.finished(done):
                return {"step": None, "finished": True}
            now = time.time()
            mine = [s for s, c in self.claims.items() if c["worker"] == worker and s not in done]
            if mine:
                step = min(mine)
                self.claims[step]["at"] = now
                self.save_claims()
                return {"step": step, "files": self.files(step), "again": True}
            for step in self.steps:
                if step in done or step in self.missing:
                    continue
                held = self.claims.get(step)
                if held and now - held["at"] < CLAIM_TTL_S:
                    continue
                if not self.complete(step):
                    continue
                if held:
                    print(f"{now_utc()} step {step}: {held['worker']} went silent; giving it to {worker}", flush=True)
                self.claims[step] = {"worker": worker, "at": now}
                self.save_claims()
                print(f"{now_utc()} step {step} -> {worker}", flush=True)
                return {"step": step, "files": self.files(step)}
            return {"step": None, "finished": False}

    def heartbeat(self, worker: str, step: int) -> bool:
        with self.lock:
            held = self.claims.get(step)
            if not held or held["worker"] != worker:
                return False
            held["at"] = time.time()
            self.save_claims()
            return True

    def result(self, worker: str, step: int, body) -> None:
        with self.lock:
            write_json(self._p(f"results/step_{step:03d}.json"), dict(body, worker=worker, received=now_utc()))
            self.claims.pop(step, None)
            self.save_claims()
            print(f"{now_utc()} step {step}: scores from {worker}: {body.get('scores')}", flush=True)
            keep = step == 0 or step == self.args.last or step % self.args.keep_every == 0
            if not keep:
                shutil.rmtree(os.path.join(self.args.exports, f"global_step_{step}"), ignore_errors=True)

    def status(self):
        with self.lock:
            done = self.done()
            return {
                "steps": self.steps,
                "done": sorted(done),
                "missing": sorted(self.missing),
                "claims": {str(k): v for k, v in self.claims.items()},
                "logged": read_json(self._p("logged.json"), []),
                "finished": self.finished(done),
            }

    # ---- W&B ----
    def log_loop(self) -> None:
        import wandb

        run = None
        logged = read_json(self._p("logged.json"), [])
        while True:
            with self.lock:
                done = self.done()
            todo = [s for s in self.steps if s not in logged and s not in self.missing]
            if not todo:
                break
            step = todo[0]
            if step not in done:
                time.sleep(LOG_EVERY_S)
                continue
            try:
                run = self.log_step(wandb, run, step)
            except Exception as e:  # W&B down for a while: the scores are on disk, so try again later
                print(f"{now_utc()} could not log step {step} to W&B ({type(e).__name__}: {e}); again in 60s", flush=True)
                time.sleep(60)
                continue
            logged.append(step)
            write_json(self._p("logged.json"), logged)
        if run is not None:
            run.finish()
        print(f"{now_utc()} every step is logged ({len(logged)}; missing {sorted(self.missing)})", flush=True)
        self.finished_at = time.time()

    def log_step(self, wandb, run, step: int):
        """Sends one step's scores to the curve's W&B run (started, or resumed, on first use); returns the run."""
        body = read_json(self._p(f"results/step_{step:03d}.json"), {})
        scores = body.get("scores", {})
        metrics = {}
        means = []
        for bench, key in (("aime24", "aime-2024"), ("aime25", "aime-2025")):
            s = scores.get(bench)
            if not s:
                continue
            metrics[f"eval/{key}/avg_score"] = s["score"] / 100
            metrics[f"eval/{key}/cut_rate"] = s.get("cut_rate", 0) / 100
            metrics[f"eval/{key}/mean_response_tokens"] = s.get("mean_tokens", 0)
            means.append(s["score"] / 100)
        if means:
            metrics["eval/all/avg_score"] = sum(means) / len(means)
        if "seconds" in body:
            metrics["curve/eval_minutes"] = body["seconds"] / 60
        if run is None:
            wandb_id = open(self._p("wandb_id")).read().strip() if os.path.exists(self._p("wandb_id")) else None
            if wandb_id is None:
                wandb_id = "".join(random.choices(string.ascii_lowercase + string.digits, k=8))
                with open(self._p("wandb_id"), "w") as f:
                    f.write(wandb_id)
            run = wandb.init(
                project=self.args.project,
                name=self.args.name,
                id=wandb_id,
                resume="allow",
                job_type="eval",
                tags=[t for t in self.args.tags.split(",") if t],
                config=json.loads(self.args.config or "{}"),
            )
        run.log(metrics, step=step)
        print(f"{now_utc()} logged step {step} to W&B: {metrics}", flush=True)
        return run


def make_handler(hub: Hub):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # one line per request is too much: the claims and results print their own
            pass

        def _json(self, value, code=200):
            data = json.dumps(value).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _query(self):
            url = urllib.parse.urlparse(self.path)
            return url.path, dict(urllib.parse.parse_qsl(url.query))

        def do_GET(self):
            path, _ = self._query()
            if path == "/status":
                return self._json(hub.status())
            parts = path.strip("/").split("/")
            if len(parts) == 3 and parts[0] == "file" and parts[1].isdigit():
                step, name = int(parts[1]), parts[2]
                if step not in hub.steps or name not in {f["name"] for f in hub.files(step)}:
                    return self._json({"error": "no such file"}, 404)
                full = os.path.join(hub.model_dir(step), name)
                size = os.path.getsize(full)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(size))
                self.end_headers()
                self.wfile.flush()
                with open(full, "rb") as f:
                    try:
                        sent = 0
                        while sent < size:
                            n = os.sendfile(self.connection.fileno(), f.fileno(), sent, min(1 << 30, size - sent))
                            if n == 0:
                                break
                            sent += n
                    except (AttributeError, OSError) as e:
                        if sent:  # part of the file is on the wire: the client sees a short file and retries
                            raise
                        print(f"{now_utc()} sendfile unavailable ({e}); copying instead", flush=True)
                        shutil.copyfileobj(f, self.wfile, 16 << 20)
                return None
            return self._json({"error": "unknown path"}, 404)

        def do_POST(self):
            path, q = self._query()
            worker = q.get("worker", "")
            if not worker:
                return self._json({"error": "worker= is required"}, 400)
            if path == "/claim":
                return self._json(hub.claim(worker))
            parts = path.strip("/").split("/")
            if len(parts) == 2 and parts[1].isdigit() and parts[0] in ("heartbeat", "result"):
                step = int(parts[1])
                if parts[0] == "heartbeat":
                    return self._json({"held": hub.heartbeat(worker, step)})
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                hub.result(worker, step, body)
                return self._json({"ok": True})
            return self._json({"error": "unknown path"}, 404)

    return Handler


def run_hub(args) -> None:
    hub = Hub(args)
    server = ThreadingHTTPServer((args.bind, args.port), make_handler(hub))
    server.daemon_threads = True
    print(
        f"{now_utc()} hub at http://{args.bind}:{args.port}: steps {hub.steps[0]} to {hub.steps[-1]} every "
        f"{args.every}, step 0 from {args.step0}, exports under {args.exports}, state in {args.state}",
        flush=True,
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    logger = threading.Thread(target=hub.log_loop, daemon=True)
    logger.start()
    while True:
        st = hub.status()
        write_status(
            args.status_file,
            f"{len(st['done'])} of {len(st['steps'])} steps scored, {len(st['logged'])} logged, "
            f"{len(st['claims'])} in progress{', missing ' + str(st['missing']) if st['missing'] else ''} "
            f"({datetime.now(timezone.utc).strftime('%H:%MZ')})",
        )
        if not logger.is_alive():
            if hub.finished_at is None:
                raise SystemExit("the W&B logger stopped before every step was logged; see the error above")
            if time.time() - hub.finished_at >= args.grace:
                print(f"{now_utc()} done; the hub stops", flush=True)
                return
        time.sleep(min(30, LOG_EVERY_S))


# --------------------------------------------------------------------------------------------------------------
# worker
# --------------------------------------------------------------------------------------------------------------


class Worker:
    def __init__(self, args):
        self.args = args
        self.hub = args.hub.rstrip("/")
        self.q = urllib.parse.urlencode({"worker": args.name})
        os.makedirs(args.work, exist_ok=True)
        self.phase = "starting"
        self.step = None
        self.since = time.time()

    def status(self, phase: str, step=None) -> None:
        self.phase, self.step, self.since = phase, step, time.time()
        self.write_status()

    def write_status(self) -> None:
        mins = int((time.time() - self.since) // 60)
        text = self.phase if self.step is None else f"step {self.step}: {self.phase}"
        if self.step is not None and self.phase == "scoring":
            d = self.eval_dir(self.step)
            shards = len([n for n in os.listdir(d) if n.startswith("responses.jsonl.shard") and n[-1].isdigit()]) if os.path.isdir(d) else 0
            if os.path.exists(os.path.join(d, "responses.jsonl")):
                text += ", grading"
            else:
                text += f", sampling on {len(self.gpu_ids())} GPUs, {shards} done"
        write_status(self.args.status_file, f"{text} ({mins}m)")

    def gpu_ids(self):
        return [x for x in self.args.gpu_ids.split(",") if x]

    def eval_dir(self, step: int) -> str:
        return os.path.join(self.args.work, f"step_{step:03d}")

    def model_dir(self, step: int) -> str:
        return os.path.join(self.args.work, "models", f"step_{step:03d}")

    def call(self, method: str, path: str, body=None, timeout=60):
        """One request to the hub, retried with backoff for up to --patience hours (the hub's node may be preempted)."""
        data = json.dumps(body).encode() if body is not None else None
        deadline = time.time() + self.args.patience * 3600
        wait = 10
        while True:
            try:
                req = urllib.request.Request(f"{self.hub}{path}", data=data, method=method)
                if data is not None:
                    req.add_header("Content-Type", "application/json")
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return json.loads(r.read())
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
                if time.time() > deadline:
                    raise SystemExit(f"the hub at {self.hub} has not answered for {self.args.patience} hours: {e}")
                print(f"{now_utc()} the hub did not answer {method} {path} ({e}); again in {wait}s", flush=True)
                time.sleep(wait)
                wait = min(wait * 2, 300)

    def download(self, step: int, files) -> None:
        d = self.model_dir(step)
        os.makedirs(d, exist_ok=True)
        for f in files:
            dest = os.path.join(d, f["name"])
            if os.path.exists(dest) and os.path.getsize(dest) == f["size"]:
                continue
            for attempt in range(1, 6):
                start = time.time()
                try:
                    url = f"{self.hub}/file/{step}/{urllib.parse.quote(f['name'])}"
                    with urllib.request.urlopen(url, timeout=600) as r, open(dest + ".part", "wb") as out:
                        shutil.copyfileobj(r, out, 16 << 20)
                    got = os.path.getsize(dest + ".part")
                    if got != f["size"]:
                        raise OSError(f"got {got} bytes of {f['size']}")
                    os.replace(dest + ".part", dest)
                    secs = time.time() - start
                    print(f"{now_utc()} step {step}: {f['name']} ({f['size'] / 1e9:.1f} GB) in {secs:.0f}s", flush=True)
                    break
                except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
                    print(f"{now_utc()} step {step}: downloading {f['name']} failed ({e}), attempt {attempt} of 5", flush=True)
                    if attempt == 5:
                        raise
                    time.sleep(30)

    def score(self, step: int):
        """0-evals/run.sh on this step's model: the requests, sampling on our GPUs, grading. No W&B run of its own."""
        d = self.eval_dir(step)
        os.makedirs(d, exist_ok=True)
        env = dict(
            os.environ,
            V2_EVAL_DIR=d,
            V2_EVAL_SAMPLES=str(self.args.samples),
            V2_EVAL_GPU_IDS=self.args.gpu_ids,
            V2_EVAL_WANDB="0",
        )
        cmd = ["bash", self.args.run_sh, f"{self.args.job_prefix}_step_{step:03d}", self.model_dir(step),
               self.args.preset, "math"] + (["--smoke"] if self.args.smoke else [])
        for attempt in (1, 2):  # run.sh resumes what finished, so a second try only redoes what failed
            with open(os.path.join(d, "eval.log"), "a") as log:
                log.write(f"=== {now_utc()} attempt {attempt}: {' '.join(cmd)}\n")
                log.flush()
                rc = subprocess.call(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            if rc == 0:
                return read_json(os.path.join(d, "scores.json"), None)
            print(f"{now_utc()} step {step}: 0-evals/run.sh failed with exit {rc} (attempt {attempt}); see {d}/eval.log", flush=True)
            time.sleep(60)
        raise SystemExit(f"step {step}: 0-evals/run.sh failed twice; see {d}/eval.log")

    def heartbeat_loop(self, step: int, stop: threading.Event) -> None:
        tick = min(60, HEARTBEAT_S)
        ticks = 0
        while not stop.wait(tick):
            self.write_status()
            ticks += 1
            if ticks % max(1, HEARTBEAT_S // tick) == 0:
                try:
                    req = urllib.request.Request(f"{self.hub}/heartbeat/{step}?{self.q}", data=b"{}", method="POST")
                    urllib.request.urlopen(req, timeout=30).read()
                except Exception as e:  # a missed heartbeat only matters after 30 minutes of them
                    print(f"{now_utc()} heartbeat for step {step} failed: {e}", flush=True)

    def run(self) -> None:
        print(f"{now_utc()} worker {self.args.name}: GPUs {self.args.gpu_ids}, hub {self.hub}, work {self.args.work}", flush=True)
        while True:
            self.status("asking the hub for a step")
            r = self.call("POST", f"/claim?{self.q}", {})
            if r.get("step") is None:
                if r.get("finished"):
                    self.status("finished: every step is scored")
                    print(f"{now_utc()} every step is scored; worker {self.args.name} stops", flush=True)
                    return
                self.status("waiting for the next export")
                time.sleep(IDLE_S)
                continue
            step = r["step"]
            print(f"{now_utc()} step {step}: claimed{' again' if r.get('again') else ''}", flush=True)
            stop = threading.Event()
            beat = threading.Thread(target=self.heartbeat_loop, args=(step, stop), daemon=True)
            beat.start()
            try:
                start = time.time()
                if not os.path.exists(os.path.join(self.eval_dir(step), "responses.jsonl")):
                    self.status("downloading", step)
                    self.download(step, r["files"])
                self.status("scoring", step)
                scores = self.score(step)
                if not scores:
                    raise SystemExit(f"step {step}: no scores.json after 0-evals/run.sh")
                body = {"scores": scores, "seconds": time.time() - start, "gpus": self.args.gpu_ids}
                self.status("posting the scores", step)
                self.call("POST", f"/result/{step}?{self.q}", body)
                print(f"{now_utc()} step {step}: posted {scores}", flush=True)
            finally:
                stop.set()
            shutil.rmtree(self.model_dir(step), ignore_errors=True)


# --------------------------------------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="role", required=True)
    h = sub.add_parser("hub", help="serve the exports and log the scores (the training node)")
    h.add_argument("--exports", required=True, help="the training run's export folder (SkyRL's trainer.export_path)")
    h.add_argument("--step0", required=True, help="the starting model's folder, scored as step 0")
    h.add_argument("--last", type=int, required=True, help="the last step (the run's max_training_steps)")
    h.add_argument("--every", type=int, required=True, help="steps between two exports (trainer.hf_save_interval)")
    h.add_argument("--keep-every", type=int, required=True, help="exports kept after scoring: every N steps, and the last")
    h.add_argument("--state", required=True)
    h.add_argument("--bind", required=True, help="the node's internal address")
    h.add_argument("--port", type=int, required=True)
    h.add_argument("--project", required=True, help="W&B project")
    h.add_argument("--name", required=True, help="W&B run name")
    h.add_argument("--tags", default="")
    h.add_argument("--config", default="{}", help="W&B config, as JSON")
    h.add_argument("--status-file", default="")
    h.add_argument("--grace", type=int, default=1800, help="seconds the hub keeps answering after the last log")
    w = sub.add_parser("work", help="score steps (an eval node)")
    w.add_argument("--hub", required=True, help="http://<hub address>:<port>")
    w.add_argument("--name", required=True, help="this worker's name, e.g. its node")
    w.add_argument("--gpu-ids", required=True, help="comma-separated GPUs to sample on")
    w.add_argument("--work", required=True, help="folder for the downloaded models and the evals")
    w.add_argument("--run-sh", required=True, help="0-evals/run.sh")
    w.add_argument("--job-prefix", required=True, help="names each step's eval <prefix>_step_<N>")
    w.add_argument("--preset", required=True, help="0-evals/run.sh's preset")
    w.add_argument("--samples", type=int, required=True, help="samples per problem")
    w.add_argument("--smoke", action="store_true", help="0-evals/run.sh --smoke: 2 samples, 512 tokens")
    w.add_argument("--status-file", default="")
    w.add_argument(
        "--patience", type=float, default=3,
        help="hours to keep retrying a hub that does not answer; then the worker fails, and its job, run again, "
        "reads the hub's address anew (a node recreated elsewhere gets a new one)",
    )
    args = parser.parse_args()
    if args.role == "hub":
        run_hub(args)
    else:
        Worker(args).run()


if __name__ == "__main__":
    sys.exit(main())
