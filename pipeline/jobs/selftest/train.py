"""Tiny job that proves stop/resume gives exactly the same result as one uninterrupted run."""
import os, time, hashlib, torch
from resumable import Run
N, NAP = int(os.environ.get("T_STEPS", 60)), float(os.environ.get("T_NAP", 1))
torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(16, 1))
o = torch.optim.AdamW(m.parameters(), 1e-2); sch = torch.optim.lr_scheduler.StepLR(o, 20, 0.5)
run = Run(save_every_min=0.05)
st, start = run.load(), 0
if st:
    m.load_state_dict(st["m"]); o.load_state_dict(st["o"]); sch.load_state_dict(st["s"]); start = st["step"]
print("device", dev, "starting at step", start, flush=True)
pack = lambda k: {"step": k, "m": m.state_dict(), "o": o.state_dict(), "s": sch.state_dict()}
for k in range(start, N):
    x = torch.randn(32, 8); loss = ((m(x) - x.sum(1, keepdim=True)) ** 2).mean()
    o.zero_grad(); loss.backward(); o.step(); sch.step(); time.sleep(NAP)
    if run.should_save(): run.save(pack(k + 1))
    if run.out_of_time() and k + 1 < N: run.pause(pack(k + 1))
h = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in m.parameters())).hexdigest()[:16]
open(os.path.join(run.dir, "result.txt"), "w").write(f"{h} loss={loss.item():.6f}")
print("RESULT", h, f"{loss.item():.6f}", flush=True)
run.finish()
