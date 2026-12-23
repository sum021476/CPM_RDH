"""Standalone smoke/edge tests: python tests/smoke_test.py (after prepare_images.py)."""
import os, pickle, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "comparison"))
import cpmrd_rdh as R
import cpm_rdh  # wrapper must expose the manuscript encoder
assert cpm_rdh.best_embed is R.best_embed
from run_comparison import message

with open(os.path.join(ROOT, "comparison", "images.pkl"), "rb") as f:
    imgs = pickle.load(f)

def check(cover, msg, label):
    psnr, stego = R.best_embed(cover, msg)[:2]
    rc, mm = R.extract(stego)
    ok = bool(np.array_equal(rc, cover) and list(mm) == list(msg))
    print(f"{label}: PSNR {psnr:.2f} dB reversible={ok}")
    assert ok, label
    return psnr

for name in ("Barbara", "Lena"):
    for payload in (5000, 10000, 20000):
        check(imgs[name], message(name, payload, 0), f"{name} {payload}")
# manuscript anchor: Barbara 10k, 5-seed mean = 66.12 dB
vals = [check(imgs["Barbara"], message("Barbara", 10000, s), f"Barbara 10k seed{s}")
        for s in range(5)]
print(f"Barbara 10k mean {np.mean(vals):.2f} dB (manuscript 66.12)")
assert abs(np.mean(vals) - 66.12) < 0.05
# edge cases: tiny payload; saturated-pixel image
check(imgs["Lena"], np.random.default_rng(1).integers(0, 2, 100), "Lena 100 bits")
sat = imgs["House"].copy(); sat[:128, :] = 255; sat[128:192, :] = 0
check(sat, np.random.default_rng(2).integers(0, 2, 2000), "saturated House 2000 bits")
print("ALL TESTS PASSED")
