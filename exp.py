"""Command-line entry point for CPM-RDH experiments.

Usage:
  python prepare_images.py        # once: download + verify test images
  python exp.py smoke             # quick bit-exact round-trip check
  python exp.py fixed             # proposed vs Nguyen, 10k/20k bits, 10 images
  python exp.py analyse           # summarise comparison/results_net.csv
No result caching is used, so stale numbers can never be reused silently.
"""
import argparse, os, pickle, sys
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "comparison"))

def load_images():
    pkl = os.path.join(ROOT, "comparison", "images.pkl")
    if not os.path.exists(pkl):
        sys.exit("images.pkl missing: run `python prepare_images.py` first.")
    with open(pkl, "rb") as f:
        return pickle.load(f)

def smoke():
    import cpmrd_rdh as R
    imgs = load_images()
    for name in ("Barbara", "Lena"):
        for payload in (5000, 10000, 20000):
            from run_comparison import message
            msg = message(name, payload, 0)
            psnr, stego = R.best_embed(imgs[name], msg)[:2]
            rc, mm = R.extract(stego)
            ok = bool(np.array_equal(rc, imgs[name]) and list(mm) == list(msg))
            print(f"{name} {payload} bits: PSNR {psnr:.2f} dB, reversible={ok}")
            assert ok
    print("SMOKE OK")

def fixed():
    import experiments as E
    df = E.exp_fixed_payload(load_images())
    out = os.path.join(ROOT, "results", "fixed_payload.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print("wrote", out)

def analyse():
    import runpy
    runpy.run_path(os.path.join(ROOT, "comparison", "analyse.py"), run_name="__main__")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["smoke", "fixed", "analyse"])
    args = ap.parse_args()
    {"smoke": smoke, "fixed": fixed, "analyse": analyse}[args.command]()
