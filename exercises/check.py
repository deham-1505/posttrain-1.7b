"""Check your exercise solutions against the expected numbers, and against the library.

    uv run python exercises/check.py
"""
import importlib
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def check(name, got, want, tol=1e-3):
    ok = all(abs(g - w) < tol for g, w in zip(got, want)) if isinstance(want, list) else abs(got - want) < tol
    print(f"{'PASS' if ok else 'FAIL'}  {name}: got {got}, want {want}")


def try_import(mod):
    try:
        return importlib.import_module(mod)
    except (ImportError, NotImplementedError) as e:
        print(f"SKIP  {mod}: {e}")


m = try_import("masked_ce")
if m:
    check("masked CE", m.masked_cross_entropy(
        [[2.0, 1.0, 0.1], [0.5, 2.5, 0.0], [1.0, 1.0, 1.0], [0.0, 0.2, 3.0]], [0, 1, 2, 2], [0, 0, 1, 1]), 0.6018)

d = try_import("dpo_loss")
if d:
    check("DPO loss", d.dpo_loss(-10, -12, -11, -11, 0.1), 0.5981)
    # the library's dpo_loss on the same toy input
    import mlx.core as mx
    from mlx_lm_lora.trainer.dpo_trainer import dpo_loss as lib
    one = mx.ones((1, 3))
    loss, *_ = lib(mx.array([-10.0]), mx.array([-12.0]), mx.array([-11.0]), mx.array([-11.0]),
                   one, one, beta=0.1, delta=50.0)
    check("DPO loss (mlx-lm-lora)", loss.item(), 0.5981)

g = try_import("grpo")
if g:
    check("GRPO advantages", list(g.group_advantages([1, 0, 0, 1])), [1.0, -1.0, -1.0, 1.0])
    check("clip (+)", g.clipped_term(1.3, 1.0), 1.2)
    check("clip (-)", g.clipped_term(0.7, -1.0), -0.8)
print("expected loss of an untrained DPO policy:", round(math.log(2), 4))
