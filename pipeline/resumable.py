"""Resume-anywhere helper for training scripts (Kaggle, Colab, laptop).

    from resumable import Run
    run = Run()
    st = run.load()                      # None on the very first start
    for step in range(st["step"] if st else 0, N):
        ...
        if run.should_save(): run.save({"step": step + 1, "model": model.state_dict(), ...})
        if run.out_of_time():  run.pause({"step": step + 1, ...})     # saves, then exits cleanly
    run.finish()

Finished units (folds, experiments): if not run.is_done("fold0"): ...; run.mark_done("fold0").
Put every file worth keeping (OOF, test predictions) in run.dir: the whole folder moves with the job.
"""
import glob, json, os, pickle, random, shutil, subprocess, sys, threading, time

START = float(os.environ.get("RUN_START", time.time()))
WHERE = os.environ.get("RUN_WHERE") or ("kaggle" if os.path.isdir("/kaggle/working") else "colab" if os.path.isdir("/content") else "laptop")
DEFAULT_DIR = {"kaggle": "/kaggle/working/run", "colab": "/content/run", "laptop": "run"}[WHERE]


def _torch():
    return sys.modules.get("torch")


LAST = None  # the active Run, so the launcher can rescue it after a crash


def data(name):
    """Folder of a competition or dataset, wherever we are running."""
    roots = [os.environ.get("RUN_DATA", ""), "/kaggle/input", "/kaggle/input/competitions", "/content/data", "data"]
    for root in roots:
        if root and os.path.isdir(os.path.join(root, name)):
            return os.path.join(root, name)
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if hits:
        return hits[0]
    raise FileNotFoundError(f"data '{name}' not found in {roots}")


def read_state(folder):
    try:
        with open(os.path.join(folder, "state.json"), encoding="utf-8") as f:
            s = json.load(f)
        ck = s.get("ckpt")
        return s if (not ck or os.path.exists(os.path.join(folder, ck))) else None
    except (OSError, ValueError):
        return None


class Run:
    def __init__(self, folder=None, save_every_min=None, budget_s=None):
        self.dir = os.path.abspath(folder or os.environ.get("RUN_DIR") or DEFAULT_DIR)
        os.makedirs(self.dir, exist_ok=True)
        self.save_every = 60 * float(save_every_min or os.environ.get("RUN_SAVE_MIN", 10))
        self.deadline = START + float(budget_s or os.environ.get("RUN_BUDGET_S", 8 * 3600))
        self.sync_every = 60 * float(os.environ.get("RUN_SYNC_MIN", 30))
        self.dataset = os.environ.get("RUN_SYNC_DATASET")  # private dataset, set only where needed (Colab)
        self._last_save, self._last_sync, self._thread = time.time(), time.time(), None
        self.synced = True
        global LAST
        LAST = self
        self._restore()
        self.state = read_state(self.dir) or {"progress": 0, "finished": False, "done": []}
        self.state.pop("error", None)
        need = int(os.environ.get("RUN_MIN_PROGRESS", 0))
        if self.state["progress"] < need:   # never silently repeat finished work
            raise RuntimeError(f"checkpoint missing: expected progress {need}, found {self.state['progress']}; refusing to start from zero")
        print(f"[run] {WHERE}: progress={self.state['progress']} done={self.state['done']} finished={self.state['finished']}", flush=True)

    # ---- finding the newest checkpoint -------------------------------------------------
    def _restore(self):
        roots = [p for p in os.environ.get("RUN_RESUME_FROM", "").split(os.pathsep) if p]
        if WHERE == "kaggle":
            roots.append("/kaggle/input")
        found = [os.path.dirname(p) for r in roots for p in glob.glob(os.path.join(r, "**", "state.json"), recursive=True)]
        job, best, here = os.environ.get("RUN_JOB"), None, read_state(self.dir)
        for d in found:
            s = read_state(d)
            if s and s.get("job") == job and (best is None or s["progress"] > best[0]):
                best = (s["progress"], d)
        if best and best[0] > (here["progress"] if here else -1):
            shutil.copytree(best[1], self.dir, dirs_exist_ok=True)
            print(f"[run] restored checkpoint from {best[1]}", flush=True)

    # ---- saving ------------------------------------------------------------------------
    def _write_state(self, **kw):
        self.state.update(kw, job=os.environ.get("RUN_JOB"), where=WHERE, saved_at=time.time())
        self.state["progress"] += 1
        tmp = os.path.join(self.dir, "state.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.state, f)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp, os.path.join(self.dir, "state.json"))

    def save(self, obj):
        t, rng = _torch(), {"py": random.getstate()}
        if "numpy" in sys.modules:
            rng["np"] = sys.modules["numpy"].random.get_state()
        if t:
            rng["torch"] = t.get_rng_state()
            if t.cuda.is_available():
                rng["cuda"] = t.cuda.get_rng_state()
        name = f"ckpt_{self.state['progress'] + 1}.pt"
        tmp = os.path.join(self.dir, name + ".tmp")
        with open(tmp, "wb") as f:
            (t.save if t else pickle.dump)({"obj": obj, "rng": rng}, f)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp, os.path.join(self.dir, name))          # a killed session can never leave a half file
        old = self.state.get("ckpt")
        self._write_state(ckpt=name)
        for p in glob.glob(os.path.join(self.dir, "ckpt_*")):  # keep the newest two
            if os.path.basename(p) not in (name, old):
                os.remove(p)
        self._last_save = time.time()
        if self.dataset and time.time() - self._last_sync > self.sync_every:
            self.sync()

    def load(self):
        name = self.state.get("ckpt")
        if not name:
            return None
        t = _torch()
        with open(os.path.join(self.dir, name), "rb") as f:    # our own file, so full unpickling is fine
            d = t.load(f, map_location="cpu", weights_only=False) if t else pickle.load(f)
        r = d["rng"]
        random.setstate(r["py"])
        if "np" in r and "numpy" in sys.modules:
            sys.modules["numpy"].random.set_state(r["np"])
        if t and "torch" in r:
            t.set_rng_state(r["torch"])
            if "cuda" in r and t.cuda.is_available():
                t.cuda.set_rng_state(r["cuda"])
        return d["obj"]

    def clear_ckpt(self):
        """Call after a unit is finished, so the next unit starts fresh."""
        self._write_state(ckpt=None)

    def should_save(self):
        return time.time() - self._last_save > self.save_every

    def out_of_time(self):
        return time.time() > self.deadline

    def pause(self, obj):
        self.save(obj)
        self.sync(wait=True)
        print("[run] PAUSED: time budget used, checkpoint saved", flush=True)
        sys.exit(0)

    def is_done(self, unit):
        return unit in self.state["done"]

    def mark_done(self, unit):
        self._write_state(done=self.state["done"] + [unit], ckpt=None)
        for p in glob.glob(os.path.join(self.dir, "ckpt_*")):  # the unit is finished, its checkpoints only take space
            os.remove(p)
        if self.dataset:
            self.sync()

    def finish(self):
        self._write_state(finished=True)
        self.sync(wait=True)
        print("[run] FINISHED", flush=True)

    # ---- copy the run folder out of a machine that will be deleted ------------------------
    def sync(self, wait=False):
        if not self.dataset:
            return
        if self._thread and self._thread.is_alive():
            if not wait:
                return
            self._thread.join()
        snap = self.dir + "_sync"
        shutil.rmtree(snap, ignore_errors=True)
        shutil.copytree(self.dir, snap, ignore=shutil.ignore_patterns("*.tmp"))
        with open(os.path.join(snap, "dataset-metadata.json"), "w") as f:
            json.dump({"id": self.dataset, "title": self.dataset.split("/")[1], "licenses": [{"name": "other"}]}, f)
        self.synced = False
        self._last_sync, msg = time.time(), f"progress {self.state['progress']}"

        def up():
            for i in range(3):
                r = subprocess.run([sys.executable, "-m", "kaggle", "datasets", "version", "-p", snap, "-m", msg, "-t", "-r", "zip", "-d", "-q"],
                                   capture_output=True, text=True)
                if r.returncode == 0 and "error" not in (r.stdout + r.stderr).lower():
                    self.synced = True
                    print(f"[run] synced {msg}", flush=True)
                    return
                time.sleep(20 * (i + 1))
            print("[run] WARNING: sync failed:", (r.stdout + r.stderr)[-300:], flush=True)

        self._thread = threading.Thread(target=up, daemon=False)
        self._thread.start()
        if wait:
            self._thread.join()
