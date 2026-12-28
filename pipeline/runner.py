"""Runs a job on Kaggle -> Colab -> laptop, always continuing from the newest checkpoint.

  python runner.py quota              GPU hours left on Kaggle
  python runner.py step  JOB          do whatever is next: start, check, continue, switch machine, or collect results
  python runner.py watch JOB [min]    repeat 'step' until the job is finished
  python runner.py start JOB kaggle|colab|laptop      force a machine
  python runner.py queue LIST [min]   work through a list of jobs in order, as machines become free, see queue()
  python runner.py news  LIST         wait until a job of the list finishes or fails, and say which
JOB is a folder inside G:/VSC_NEW/Kaggle holding job.json and train.py, one folder per competition,
e.g. playground-series-s6e12/jobs/lgbm-baseline. Competition submissions are never made from here.
Optional job.json keys: files (shared code to send along), kernels (other jobs whose output is an input), models (Kaggle models, only for runs on Kaggle), notebook, public, about,
tpu (true for a Kaggle TPU, which has its own weekly hours), colab_tpu (e.g. "V5E1", free on Colab), places (machines to try, in order), resume (false for submission notebooks), collect (pattern of files to download; model weights stay on Kaggle by default).
"""
import json, os, shutil, subprocess, sys, tempfile, time
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KPY = Path(os.environ["APPDATA"]) / "uv/tools/kaggle/Scripts/python.exe"
COLAB = "/home/praya/colab-cli/bin/colab"
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}

REFUSED = {}  # when Colab last had no machine of a kind; every question wakes up Linux on the laptop
RUN_CODE = '''import resumable
try:
    runpy.run_path(os.path.join(code, "train.py"), run_name="__main__")
except SystemExit as x:
    if x.code: raise
except BaseException:
    if resumable.LAST:
        resumable.LAST._write_state(error=traceback.format_exc()[-1500:])
        resumable.LAST.sync(wait=True)
    traceback.print_exc()
    # Kaggle only passes on the files of a version that did not fail, so a job with checkpoints ends normally
    # here and the runner reads the error from state.json. Submission notebooks must fail visibly.
    if not (resumable.LAST and os.environ.get("RUN_KEEP_OUTPUT") == "1"): raise
'''


# Colab can answer "refused" after a long wait although the TPU was created. It then runs without a name and has to be adopted.
ADOPT = '''import sys
from colab_cli.common import state
from colab_cli.state import SessionState
name, kind = sys.argv[1:]
known = {s.endpoint for s in state.store.list().values()}
new = [a for a in state.client.list_assignments() if kind.lower() in a.endpoint and a.endpoint not in known and a.runtime_proxy_info]
if new:
    a, i = new[0], new[0].runtime_proxy_info
    state.store.add(SessionState(name=name, token=i.token, url=i.url, endpoint=a.endpoint, token_expires_at=i.expires_at(), variant="TPU", accelerator=kind, machine_shape="STANDARD"))
print("adopted" if new else "nothing to adopt")
'''


def sh(args, timeout=300, check=True, **kw):
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, env=ENV, **kw)
    if check and r.returncode:
        raise RuntimeError(f"{args[1:5]} failed: {(r.stdout + r.stderr)[-800:]}")
    return r.stdout + ("" if check else r.stderr)


RENEW = "from kagglesdk import KaggleClient as C; from kagglesdk.kaggle_creds import KaggleCredentials as K; K.load(client=C()).refresh_access_token()"


def kag(*a, **kw):
    try:
        return sh([KPY, "-m", "kaggle", *a], **kw)
    except RuntimeError as x:  # the sign-in lasts a few hours and does not always renew itself
        if not any(s in str(x) for s in ("Authentication required", "was denied", "401")):
            raise
        sh([KPY, "-c", RENEW], check=False)
        return sh([KPY, "-m", "kaggle", *a], **kw)


def wsl(*a, **kw): return sh(["wsl", "-d", "Ubuntu", "-e", *a], **kw)  # -e: no extra shell, so quoting stays intact
def wpath(p): p = Path(p).resolve(); return f"/mnt/{p.drive[0].lower()}{p.as_posix()[2:]}"


@lru_cache
def user():
    return next(l.split(":")[1].strip() for l in kag("config", "view").splitlines() if "username" in l)


def hours_left(kind="GPU"):
    for row in json.loads(kag("quota", "--format", "json")):
        if row["resource"] == kind:
            return float(str(row["remaining"]).rstrip("h"))
    raise RuntimeError(f"no {kind} row in quota")


class Job:
    def __init__(self, name):
        self.dir = ROOT.parent / name
        if not (self.dir / "job.json").exists():
            sys.exit(f"no job.json in {self.dir}")
        self.cfg = json.loads((self.dir / "job.json").read_text(encoding="utf-8"))
        self.slug, self.user = self.cfg["slug"], user()
        self.kernel, self.hub = f"{self.user}/{self.slug}", f"{self.user}/{self.slug}-ckpt"
        self.sf, self.out = self.dir / ".state.json", self.dir / "out"
        self.st = json.loads(self.sf.read_text()) if self.sf.exists() else {"where": None, "log": []}

    def note(self, msg, **kw):
        self.st.update(kw)
        self.st["log"].append(f"{time.strftime('%Y-%m-%d %H:%M')} {msg}")
        self.sf.write_text(json.dumps(self.st, indent=1))
        print(msg, flush=True)

    # ---- one self-contained file that carries the helper, the training code and the settings ----
    def parts(self, **env):
        prog, _, s = self.newest() if self.cfg.get("resume", True) else (0, None, None)
        prog = prog if s and (s.get("ckpt") or s.get("done")) else 0  # a run that failed before its first checkpoint has nothing to lose
        e = {"RUN_JOB": self.slug, "RUN_MIN_PROGRESS": prog, "RUN_KEEP_OUTPUT": int(self.cfg.get("resume", True)), **self.cfg.get("env", {}), **env}
        files = [ROOT / "resumable.py", ROOT / "pacing.py", *[ROOT.parent / f for f in self.cfg.get("files", [])], self.dir / "train.py"]
        return {k: str(v) for k, v in e.items()}, {f.name: f.read_text(encoding="utf-8") for f in files}

    def bundle(self, dest, **env):
        e, src = self.parts(**env)
        dest.write_text(f'''import os, sys, runpy, tempfile, time, traceback
os.environ.update({e!r}); os.environ["RUN_START"] = str(time.time())
code = tempfile.mkdtemp()
for name, text in {src!r}.items():
    open(os.path.join(code, name), "w", encoding="utf-8").write(text)
sys.path.insert(0, code)
{RUN_CODE}''', encoding="utf-8")

    def notebook(self, dest, **env):
        """The same thing as a readable notebook, for jobs that are public or used for a submission."""
        e, src = self.parts(**env)
        code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
        cells = [{"cell_type": "markdown", "metadata": {}, "source": self.cfg.get("about", self.slug)},
                 code(f"import os, sys, runpy, time, traceback\ncode = '/tmp/code'\nos.makedirs(code, exist_ok=True)\nsys.path.insert(0, code)\n"
                      f"os.environ.update({e!r})\nos.environ['RUN_START'] = str(time.time())")]
        cells += [code(f"%%writefile /tmp/code/{n}\n{s}") for n, s in src.items()] + [code(RUN_CODE)]
        dest.write_text(json.dumps({"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
                                    "nbformat": 4, "nbformat_minor": 4}), encoding="utf-8")

    # ---- where is the newest checkpoint? -------------------------------------------------------
    def remote_state(self, src):
        with tempfile.TemporaryDirectory() as d:
            if src == "kernel":
                kag("kernels", "output", self.kernel, "-p", d, "-o", "-q", "--file-pattern", r"state\.json$", check=False)
            else:
                kag("datasets", "download", self.hub, "-f", "state.json", "-p", d, "-o", "-q", "--unzip", check=False)
            for p in Path(d).rglob("state.json"):
                return json.loads(p.read_text())
        return None

    def newest(self):
        c = [(s["progress"], src, s) for src in ("kernel", "hub") if (s := self.remote_state(src))]
        return max(c, key=lambda x: x[0]) if c else (0, None, None)

    # ---- Kaggle -------------------------------------------------------------------------------
    def start_kaggle(self):
        tpu = self.cfg.get("tpu", False)
        gpu, budget = self.cfg.get("gpu", True) and not tpu, self.cfg.get("kaggle_hours", 8.5)
        if gpu or tpu:
            kind = "TPU" if tpu else "GPU"; budget = min(budget, hours_left(kind) - 0.5)
            if budget < 0.5:
                raise RuntimeError(f"Kaggle {kind} hours are used up")
        secs = int(self.cfg.get("budget_s") or budget * 3600)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            nb = self.cfg.get("notebook", False)
            (self.notebook if nb else self.bundle)(d / ("main.ipynb" if nb else "main.py"), RUN_BUDGET_S=secs)
            (d / "kernel-metadata.json").write_text(json.dumps({
                "id": self.kernel, "title": self.slug, "code_file": "main.ipynb" if nb else "main.py", "language": "python", "kernel_type": "notebook" if nb else "script",
                "is_private": not self.cfg.get("public", False), "enable_gpu": gpu, "enable_tpu": tpu, "enable_internet": self.cfg.get("internet", False),
                "competition_sources": [self.cfg["competition"]] if self.cfg.get("competition") else [],
                "dataset_sources": self.cfg.get("datasets", []) + ([self.hub] if self.remote_state("hub") else []),
                "model_sources": self.cfg.get("models", []),
                "kernel_sources": self.cfg.get("kernels", []) + ([self.kernel] if self.cfg.get("resume", True) and self.remote_state("kernel") else [])}))
            a = ["--accelerator", self.cfg.get("tpu_type", "TpuV5E8") if tpu else "NvidiaTeslaT4"] if gpu or tpu else []
            push = lambda: kag("kernels", "push", "-p", d, "-t", max(secs + 1200, 1800), *a)
            try:
                r = push()
            except RuntimeError as x:  # Kaggle lets only some public notebooks start per day, private ones are not counted
                if "rate limited" not in str(x) or not self.cfg.get("public"):
                    raise
                m = d / "kernel-metadata.json"; m.write_text(json.dumps({**json.loads(m.read_text()), "is_private": True})); r = push()
                self.note("the daily limit for public notebooks is reached, so this run is private; make it public later")
            sent = json.loads((d / "kernel-metadata.json").read_text())
        if "error" in r.lower():
            raise RuntimeError(r[-500:])
        self.note(f"started on Kaggle ({'TPU' if tpu else 'GPU' if gpu else 'CPU'}, stops itself after {secs / 3600:.2f} h)", where="kaggle", t=time.time())
        if gone := self.dropped(sent):
            self.note(f"WARNING: Kaggle dropped these inputs of the run: {gone}")

    def dropped(self, sent):
        """Kaggle leaves out an input it does not accept without a word, for example an old version of a model. sent: the settings that went up."""
        with tempfile.TemporaryDirectory() as d:
            kag("kernels", "pull", self.kernel, "-p", d, "-m", check=False)
            if not (p := Path(d, "kernel-metadata.json")).exists():
                return []
            there = json.loads(p.read_text(encoding="utf-8"))
        return [x for k in ("competition_sources", "dataset_sources", "model_sources", "kernel_sources") for x in sent[k] if x.lower() not in {str(y).lower() for y in there.get(k) or []}]

    def kaggle_status(self):
        r = kag("kernels", "status", self.kernel).lower()
        return next((s for s in ("complete", "error", "cancel", "running", "queued") if s in r), r.strip())

    # ---- Colab --------------------------------------------------------------------------------
    def temp_token(self, hours):
        code = ("import sys;from datetime import timedelta;from kaggle.api.kaggle_api_extended import KaggleApi;from kagglesdk.kaggle_creds import KaggleCredentials\n"
                f"a=KaggleApi();a.authenticate()\nwith a.build_kaggle_client() as k: sys.stdout.write(KaggleCredentials.load(client=k).generate_access_token(timedelta(hours={hours})).token)")
        return sh([KPY, "-c", code]).strip().splitlines()[-1]

    def ensure_hub(self):
        if "404" not in (r := kag("datasets", "status", self.hub, check=False)) and "ready" in r.lower():
            return
        with tempfile.TemporaryDirectory() as d:
            Path(d, "readme.txt").write_text("private checkpoints")
            Path(d, "dataset-metadata.json").write_text(json.dumps({"id": self.hub, "title": f"{self.slug}-ckpt", "licenses": [{"name": "other"}]}))
            kag("datasets", "create", "-p", d, "-q")        # private unless --public is given
        for _ in range(12):
            if "ready" in kag("datasets", "status", self.hub, check=False).lower():
                return
            time.sleep(5)

    def start_colab(self):
        kind = "TPU" if self.cfg.get("colab_tpu") else "GPU"
        if time.time() - REFUSED.get(kind, 0) < 1800:
            raise RuntimeError(f"Colab had no {kind} less than half an hour ago")
        self.ensure_hub()
        hours, tmp = self.cfg.get("colab_hours", 11), self.dir / ".colab"
        tmp.mkdir(exist_ok=True)
        secs = int(self.cfg.get("budget_s") or hours * 3600)
        self.bundle(tmp / "main.py", RUN_BUDGET_S=secs, RUN_WHERE="colab", RUN_DATA="/content/data", RUN_SYNC_DATASET=self.hub,
                    RUN_RESUME_FROM="/content/resume", RUN_SYNC_MIN=self.cfg.get("sync_min", 30))
        (tmp / "boot.py").write_text(f'''import os, subprocess, sys
print("BOOT-OK", flush=True)
def k(*a): return subprocess.run([sys.executable, "-m", "kaggle", *a], capture_output=True, text=True)
os.makedirs("/root/.kaggle", exist_ok=True); os.replace("/content/kt", "/root/.kaggle/access_token"); os.chmod("/root/.kaggle/access_token", 0o600)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle>=2.2.6", *{self.cfg.get("pip", [])!r}], check=True)
r = k("config", "view"); print("kaggle sign-in:", "ok" if "username" in r.stdout and r.returncode == 0 else "FAILED " + (r.stdout + r.stderr)[-300:], flush=True)
c = {self.cfg.get("competition")!r}
if c:
    os.makedirs("/content/data/" + c, exist_ok=True); r = k("competitions", "download", "-c", c, "-p", "/content/data/" + c)
    if r.returncode: raise SystemExit("data download failed: " + r.stdout + r.stderr)
    subprocess.run(f"cd /content/data/{{c}} && unzip -oq '*.zip' && rm -f *.zip", shell=True)
for d in {self.cfg.get("datasets", [])!r}:
    r = k("datasets", "download", d, "-p", "/content/data/" + d.split("/")[1], "--unzip")
    if r.returncode: raise SystemExit("data download failed: " + r.stdout + r.stderr)
for n in {self.cfg.get("kernels", [])!r}:
    r = k("kernels", "output", n, "-p", "/content/data/" + n.split("/")[1])
    if r.returncode: raise SystemExit("input download failed: " + r.stdout + r.stderr)
for a in (["datasets", "download", {self.hub!r}, "-p", "/content/resume/hub", "--unzip"], ["kernels", "output", {self.kernel!r}, "-p", "/content/resume/kernel"]):
    r = k(*a); print("fetch", a[2], "ok" if r.returncode == 0 else "failed: " + (r.stdout + r.stderr)[-300:], flush=True)
rc = subprocess.Popen([sys.executable, "-u", "/content/main.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in rc.stdout: print(line, end="", flush=True)
print("EXIT", rc.wait(), flush=True)
from google.colab import runtime; runtime.unassign()      # give the machine back as soon as the job ends
''', encoding="utf-8")
        s, tpu = self.slug, self.cfg.get("colab_tpu"); gpu = self.cfg.get("gpu", True) and not tpu
        if tpu:
            r = wsl("env", "COLAB_CLI_REQUEST_TIMEOUT=540", COLAB, "new", "-s", s, "--tpu", tpu, timeout=1500, check=False)
            if s not in wsl(COLAB, "sessions", check=False):
                r += wsl(COLAB.replace("bin/colab", "bin/python3"), "-c", ADOPT, s, tpu, check=False)
        else:
            r = wsl(COLAB, "new", "-s", s, *(["--gpu", "T4"] if gpu else []), timeout=400, check=False)
        if s not in wsl(COLAB, "sessions", check=False):
            REFUSED[kind] = time.time()
            raise RuntimeError("Colab gave no machine: " + r[-400:])
        try:
            tok = Path(tempfile.gettempdir()) / f"kt_{os.getpid()}"
            try:
                tok.write_text(self.temp_token(hours + 2))
                wsl(COLAB, "upload", "-s", s, wpath(tok), "/content/kt")
            finally:
                tok.unlink(missing_ok=True)
            wsl(COLAB, "upload", "-s", s, wpath(tmp / "main.py"), "/content/main.py")
            log = wpath(tmp / "colab.log")
            wsl("bash", "-c", f"cd {wpath(tmp)} && rm -f colab.log && (setsid nohup {COLAB} exec -s {s} -f boot.py --timeout 0 > colab.log 2>&1 &) ; for i in $(seq 60); do grep -q BOOT-OK {log} && exit 0; sleep 1; done; exit 1")
        except Exception:
            wsl(COLAB, "stop", "-s", s, check=False)
            raise
        self.note(f"started on Colab ({tpu + ' TPU' if tpu else 'T4 GPU' if gpu else 'CPU'}, up to {secs / 3600:.2f} h); laptop is no longer needed", where="colab", t=time.time())

    # ---- laptop -------------------------------------------------------------------------------
    def start_laptop(self):
        need, free = self.cfg.get("data_gb", 0) * 2 + 1, shutil.disk_usage(self.dir).free / 1e9
        if self.cfg.get("gpu", True) and self.cfg.get("vram_gb", 99) > 3.5:
            raise RuntimeError("this model does not fit in the laptop's 4 GB GPU")
        if free < need:
            raise RuntimeError(f"laptop has {free:.1f} GB free, needs about {need:.1f} GB")
        w = self.dir / "laptop"
        src = self.newest()[1]
        if src:
            kag(*(["kernels", "output", self.kernel] if src == "kernel" else ["datasets", "download", self.hub, "--unzip"]), "-p", w / "resume", "-o")
        w.mkdir(exist_ok=True)
        if (c := self.cfg.get("competition")) and not (w / "data" / c).exists():
            kag("competitions", "download", "-c", c, "-p", w / "data" / c, timeout=7200)
            for z in (w / "data" / c).glob("*.zip"):
                shutil.unpack_archive(z, w / "data" / c); z.unlink()
        for ds in self.cfg.get("datasets", []):
            if not (w / "data" / ds.split("/")[1]).exists():
                kag("datasets", "download", ds, "-p", w / "data" / ds.split("/")[1], "--unzip", timeout=7200)
        self.bundle(w / "main.py", RUN_WHERE="laptop", RUN_DIR=w / "run", RUN_DATA=w / "data", RUN_RESUME_FROM=w / "resume", RUN_BUDGET_S=10**7)
        p = subprocess.Popen([shutil.which("python"), "-u", "main.py"], cwd=w, stdout=open(w / "log.txt", "a"), stderr=subprocess.STDOUT,
                             creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS)
        self.note(f"started on the laptop (process {p.pid})", where="laptop", t=time.time(), pid=p.pid)

    # ---- the decision ---------------------------------------------------------------------------
    def launch(self, skip=()):
        for place in self.cfg.get("places") or (("kaggle",) if self.cfg.get("tpu") else ("kaggle", "colab", "laptop")):  # TPU code does not run on a GPU
            if place in skip:
                continue
            try:
                return getattr(self, "start_" + place)()
            except Exception as x:
                self.note(f"{place} not possible: {x}")
        self.note("no machine is available now; the checkpoint is safe, run 'step' again later", where="waiting")

    def collect(self, src):
        self.out.mkdir(exist_ok=True)
        if src == "kernel":  # results only: weights are large and stay on Kaggle
            kag("kernels", "output", self.kernel, "-p", self.out, "-o", "--file-pattern", self.cfg.get("collect", r"^(?!.*\.(pt|pth|bin|safetensors)$).*$"), timeout=3600)
        else:
            for f in json.loads(kag("datasets", "files", self.hub, "--format", "json")):
                if not f["name"].endswith((".pt", ".pth", ".bin", ".safetensors")):
                    kag("datasets", "download", self.hub, "-f", f["name"], "-p", self.out, "-o", "--unzip", timeout=3600)
        self.note(f"FINISHED, results are in {self.out}", where="finished")

    def step(self):
        w = self.st["where"]
        if w == "finished":
            return print("already finished:", self.out)
        if w == "failed":
            return print("stopped after an error; fix the code, then use 'start'")
        if w == "kaggle":
            s = self.kaggle_status()
            if s in ("running", "queued"):
                return print(f"Kaggle: {s}")
            if s == "error":
                return self.note("Kaggle run ended with an error, see: kaggle kernels logs " + self.kernel, where="failed")
        elif w == "colab":
            if self.slug in wsl(COLAB, "sessions", check=False):
                s = self.remote_state("hub")
                return print("Colab: running, last synced progress", s["progress"] if s else "none yet")
        elif w == "laptop":
            if str(self.st["pid"]) in sh(["tasklist", "/FI", f"PID eq {self.st['pid']}", "/NH"]):
                return print("laptop: running")
            f = self.dir / "laptop/run/state.json"
            s = json.loads(f.read_text()) if f.exists() else {"error": "crashed before starting, see laptop/log.txt", "finished": False}
            if s.get("error"):
                return self.note("CODE ERROR on the laptop: " + s["error"][-400:], where="failed")
            if s["finished"]:
                shutil.copytree(self.dir / "laptop/run", self.out, dirs_exist_ok=True)
                return self.note(f"FINISHED, results are in {self.out}", where="finished")
            return self.start_laptop()
        prog, src, s = self.newest()
        if not s and (w == "kaggle" or self.st.get("prog", 0) > 0):  # a full disk or a short outage; starting again would throw away a finished run
            raise RuntimeError("this job has run already, but its state could not be read; asking again later")
        if s and s["finished"]:
            return self.collect(src)
        if s and s.get("error") and w:
            return self.note("CODE ERROR: " + s["error"][-400:], where="failed", prog=prog)
        stuck = w == "colab" and prog <= self.st.get("prog", 0)
        self.note(f"next leg from progress {prog}" + (" (Colab made no progress, skipping it)" if stuck else ""), prog=prog)
        self.launch(skip=("colab",) if stuck else ())


class Ready(Job):
    """A notebook folder that is complete already, for example a submission notebook. It is pushed once and then watched. Nothing is submitted.
    hours: 0 for a notebook that will be submitted, in case Kaggle applies the limit of the check run to the scored run too."""

    def __init__(self, name, hours=2):
        self.dir, self.hours = ROOT.parent / name, hours; meta = json.loads((self.dir / "kernel-metadata.json").read_text(encoding="utf-8"))
        self.cfg, self.kernel, self.sf = {"places": ["kaggle"], "gpu": meta.get("enable_gpu", False)}, meta["id"], self.dir / ".state.json"
        self.st = json.loads(self.sf.read_text()) if self.sf.exists() else {"where": None, "log": []}

    def start_kaggle(self):
        r = kag("kernels", "push", "-p", self.dir, *(["-t", int(self.hours * 3600)] if self.hours else []), *(["--accelerator", "NvidiaTeslaT4"] if self.cfg["gpu"] else []))
        if "error" in r.lower():
            raise RuntimeError(r[-500:])
        self.note(f"started on Kaggle {f'for at most {self.hours} h' if self.hours else 'without a time limit of its own'}: {r.strip()[-300:]}", where="kaggle", t=time.time())

    def step(self):
        if self.st["where"] != "kaggle":
            return self.launch()
        s = self.kaggle_status()
        if s in ("running", "queued"):
            return print(f"Kaggle: {s}")
        self.note(f"Kaggle run ended: {s}", where="finished" if s == "complete" else "failed")


def queue(file, minutes):
    """Works through a list of jobs in order. The list is read again in every round, so it can be changed at any time. An entry is
    {"job": folder} or {"notebook": folder, "hours": 2}. It can name its machines ("places") and wait: "from": "2026-12-26 05:31",
    "after": [jobs that must have finished], "file": a file that must exist."""
    import msvcrt
    lock = open((ROOT.parent / file).with_suffix(".lock"), "w")
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)  # given back by Windows when this process ends, however it ends
    except OSError:
        sys.exit("a queue for this list is running already")
    while True:
        full, left, now = set(), 0, time.strftime("%Y-%m-%d %H:%M")
        for e in json.loads((ROOT.parent / file).read_text(encoding="utf-8")):
            name = e.get("job") or e["notebook"]
            try:
                j = Job(name) if "job" in e else Ready(name, e.get("hours", 2)); j.cfg.update({k: e[k] for k in ("places",) if k in e})
                if j.st["where"] in ("finished", "failed"):
                    continue
                left += 1; kind = (j.cfg.get("places") or ["kaggle"])[0], "tpu" if j.cfg.get("tpu") or j.cfg.get("colab_tpu") else "gpu" if j.cfg.get("gpu", True) else "cpu"
                if j.st["where"] in (None, "waiting") and (kind in full or now < e.get("from", "") or not (ROOT.parent / e.get("file", "")).exists() or any(Job(a).st["where"] != "finished" for a in e.get("after", []))):
                    continue
                print(now, name, end=": ", flush=True); j.step()
                if j.st["where"] == "waiting":
                    full.add(kind)  # no machine of this kind is free now, so the later jobs do not ask
            except (Exception, SystemExit) as x:  # a short outage must not end the queue
                print(now, name, "could not be checked:", str(x)[-200:], flush=True)
        if not left:
            return print("all jobs of the list have ended")
        time.sleep(60 * minutes)


def news(file):
    def look():
        folders = [ROOT.parent / (e.get("job") or e["notebook"]) for e in json.loads((ROOT.parent / file).read_text(encoding="utf-8"))]
        return {f.name: json.loads((f / ".state.json").read_text())["where"] for f in folders if (f / ".state.json").exists()}
    old = look()
    while True:
        time.sleep(30)
        try:
            new = look()
        except ValueError:  # a file that is being written at this moment
            continue
        if ended := {k: w for k, w in new.items() if w in ("finished", "failed") and old.get(k) != w}:
            return print(ended)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["quota"]:
        print(f"Kaggle hours left: GPU {hours_left():.2f}, TPU {hours_left('TPU'):.2f}")
    elif len(a) >= 2 and a[0] == "step":
        Job(a[1]).step()
    elif len(a) >= 2 and a[0] == "watch":
        misses = 0
        while True:
            try:
                j = Job(a[1]); j.step(); misses = 0
                if j.st["where"] in ("finished", "failed"):
                    break
            except Exception as x:  # a short outage must not end the watch; the job itself runs elsewhere
                misses += 1; print(f"could not check ({misses}):", str(x)[-200:], flush=True)
                if misses >= 12:
                    raise
            time.sleep(60 * float(a[2] if len(a) > 2 else 10))
    elif len(a) >= 2 and a[0] == "queue":
        queue(a[1], float(a[2] if len(a) > 2 else 10))
    elif len(a) == 2 and a[0] == "news":
        news(a[1])
    elif len(a) == 3 and a[0] == "start" and a[2] in ("kaggle", "colab", "laptop"):
        getattr(Job(a[1]), "start_" + a[2])()
    else:
        print(__doc__)
