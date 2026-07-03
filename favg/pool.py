"""WorkerPool: owns the lifecycle of every model worker.

A worker is a child process running `python -m favg.host <module>` with the
python interpreter of its conda env. Spawned on first use, reused across
calls (and across captures in batch mode), killed at pool shutdown or when
the GPU policy demands it.

GPU policy: workers marked gpu_heavy never coexist — asking for one stops
the others first. This replaces the old hand-managed "shut down molmopoint
before TAPIP3D" dance.
"""

import atexit
import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass

from favg import config, log


@dataclass(frozen=True)
class WorkerSpec:
    env: str            # conda env name
    module: str         # favg.models.<x>, loaded by favg.host inside that env
    gpu_heavy: bool     # never resident together with another gpu_heavy worker
    ready_timeout: int  # seconds to wait for model load


WORKERS = {
    "molmopoint": WorkerSpec("molmopoint", "favg.models.molmopoint", True, 600),
    "sam2":       WorkerSpec("sam2", "favg.models.sam2", False, 300),
    "gripper":    WorkerSpec("gripper_det", "favg.models.gripper", False, 300),
    "tapip3d":    WorkerSpec("tapip3d", "favg.models.tapip3d", True, 600),
    "sam_audio":  WorkerSpec("sam-audio", "favg.models.sam_audio", True, 600),
}


class Worker:
    def __init__(self, name, spec, python):
        self.name = name
        self.spec = spec
        log(f"[{name}] starting worker (env={spec.env}) ...")
        t0 = time.time()
        # Approximate `conda activate <env>` for the child: some models
        # (megasam) spawn their own `python` subprocesses, which must resolve
        # inside the worker's env, not the pipeline's.
        env = os.environ.copy()
        env["PATH"] = f"{python.parent}{os.pathsep}{env.get('PATH', '')}"
        env["CONDA_PREFIX"] = str(python.parent.parent)
        env["CONDA_DEFAULT_ENV"] = spec.env
        self.proc = subprocess.Popen(
            [str(python), "-u", "-m", "favg.host", spec.module],
            cwd=str(config.REPO_DIR), env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1,
        )
        # Stream the worker's stderr (model logs) with a [name] prefix.
        threading.Thread(target=self._pump_stderr, daemon=True).start()
        self._wait_ready(spec.ready_timeout)
        log(f"[{name}] ready in {time.time() - t0:.1f}s")

    def _pump_stderr(self):
        for line in self.proc.stderr:
            print(f"  [{self.name}] {line.rstrip()}", flush=True)

    def _wait_ready(self, timeout):
        deadline = time.time() + timeout
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"{self.name} worker died during load "
                    f"(exit {self.proc.returncode})")
            line = self.proc.stdout.readline()
            if not line:
                if time.time() > deadline:
                    raise TimeoutError(f"{self.name} worker not ready in {timeout}s")
                continue
            msg = json.loads(line)
            if msg.get("status") == "ready":
                return
            raise RuntimeError(f"{self.name}: unexpected startup message {msg}")

    def call(self, method, **params):
        self.proc.stdin.write(json.dumps({"method": method, "params": params}) + "\n")
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"{self.name} worker died mid-request "
                               f"(exit {self.proc.poll()})")
        resp = json.loads(line)
        if "error" in resp:
            raise RuntimeError(
                f"{self.name}.{method} failed: {resp['error']}\n{resp.get('traceback', '')}")
        return resp["result"]

    def stop(self):
        if self.proc.poll() is not None:
            return
        log(f"[{self.name}] stopping worker")
        try:
            self.proc.stdin.close()      # EOF -> clean exit
            self.proc.wait(timeout=15)
        except Exception:
            self.proc.kill()


class WorkerPool:
    def __init__(self):
        self.workers = {}
        self.envs_root = config.resolve_envs_root()
        atexit.register(self.stop_all)

    def _python_for(self, spec):
        python = self.envs_root / spec.env / "bin" / "python"
        if not python.is_file():
            raise FileNotFoundError(
                f"conda env '{spec.env}' not found at {python} — create it "
                f"(see README) or point ENVS_ROOT at your conda envs dir")
        return python

    def get(self, name):
        """Return a live worker, spawning it (and evicting GPU-heavy peers) as needed."""
        w = self.workers.get(name)
        if w is not None and w.proc.poll() is None:
            return w
        spec = WORKERS[name]
        if spec.gpu_heavy:
            for other_name, other in list(self.workers.items()):
                if WORKERS[other_name].gpu_heavy:
                    other.stop()
                    del self.workers[other_name]
        w = Worker(name, spec, self._python_for(spec))
        self.workers[name] = w
        return w

    def call(self, name, method, **params):
        return self.get(name).call(method, **params)

    def stop(self, name):
        w = self.workers.pop(name, None)
        if w:
            w.stop()

    def stop_all(self):
        for name in list(self.workers):
            self.stop(name)
