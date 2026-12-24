"""What does a Kaggle TPU session offer, and how fast does it train a text encoder of ModernBERT-base size?"""
import importlib.metadata as md, os, shutil, time

import resumable

run = resumable.Run()
for n in ("jax", "flax", "optax", "torch", "torch_xla", "transformers", "tunix", "google-tunix", "qwix", "keras", "keras-hub", "bitsandbytes", "peft"):
    try: print(n, md.version(n))
    except md.PackageNotFoundError: print(n, "-")
print("CPU cores", os.cpu_count(), "| RAM GB", round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9), "| disk free GB", round(shutil.disk_usage("/tmp").free / 1e9), flush=True)
import jax, jax.numpy as jnp, optax
print(jax.devices()); print({k: round(v / 1e9, 1) for k, v in (jax.devices()[0].memory_stats() or {}).items() if "limit" in k}, flush=True)

if jax.default_backend() != "tpu":
    raise RuntimeError("Kaggle gave this session no TPU")
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
D, H, L, F, VOC, T = 768, 12, 22, 3072, 50000, 160
mesh = Mesh(jax.devices(), ("d",)); rep, shard = NamedSharding(mesh, P()), NamedSharding(mesh, P("d"))


def init(key):
    k = iter(jax.random.split(key, 6 * L + 2)); g = lambda *s: jax.random.normal(next(k), s) * 0.02
    return {"emb": g(VOC, D), "out": g(D, 18), "blocks": [{"qkv": g(D, 3 * D), "o": g(D, D), "a": g(D, F), "b": g(F, D)} for _ in range(L)]}


def loss(p, x, y):
    p = jax.tree.map(lambda a: a.astype(jnp.bfloat16), p); h = p["emb"][x]; n = lambda v: v / (jnp.sqrt(jnp.mean(v * v, -1, keepdims=True)) + 1e-3)

    @jax.checkpoint
    def block(h, b):
        q, k, v = jnp.split((n(h) @ b["qkv"]).reshape(*h.shape[:2], H, -1), 3, -1)
        h = h + jax.nn.dot_product_attention(q, k, v).reshape(h.shape) @ b["o"]
        return h + jax.nn.gelu(n(h) @ b["a"]) @ b["b"]
    for b in p["blocks"]: h = block(h, b)
    return optax.softmax_cross_entropy_with_integer_labels((h.mean(1) @ p["out"]).astype(jnp.float32), y).mean()


tx = optax.adamw(5e-5); params = jax.device_put(init(jax.random.key(0)), rep); st = jax.device_put(tx.init(params), rep)


@jax.jit
def step(p, s, x, y):
    l, g = jax.value_and_grad(loss)(p, x, y); u, s = tx.update(g, s, p); return optax.apply_updates(p, u), s, l


for bs in (64, 256, 1024):
    x = jax.device_put(jax.random.randint(jax.random.key(1), (bs, T), 0, VOC), shard); y = jax.device_put(jnp.zeros(bs, jnp.int32), shard)
    t = time.time(); params, st, l = step(params, st, x, y); float(l); c = time.time() - t; t = time.time()
    for _ in range(20): params, st, l = step(params, st, x, y)
    float(l); s = (time.time() - t) / 20; print(f"batch {bs}: {s:.3f} s/step, {bs / s:.0f} passages/s (first step with compiling {c:.0f}s)", flush=True)
run.finish()
