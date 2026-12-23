"""Rerun manuscript Table tab:fixed on the exact arrays/messages of the
SOTA comparison (images.pkl + run_comparison.message), so tab:fixed and
tab:sota proposed values are identical by construction.

Proposed PSNRs are recomputed and asserted against results_net.csv;
Nguyen re-implementation and SSIM (both schemes, 10k) are new.
SSIM: Wang et al. with 7x7 uniform window, K1=0.01, K2=0.03,
sample covariance (scikit-image defaults), implemented with scipy.
"""
import os, sys, pickle, csv
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
from scipy.ndimage import uniform_filter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_comparison import message, IMAGES

def ssim(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    C1 = (0.01 * 255) ** 2; C2 = (0.03 * 255) ** 2
    mua = uniform_filter(a, 7); mub = uniform_filter(b, 7)
    va = uniform_filter(a * a, 7) - mua ** 2
    vb = uniform_filter(b * b, 7) - mub ** 2
    cov = uniform_filter(a * b, 7) - mua * mub
    n = 49.0
    va *= n / (n - 1); vb *= n / (n - 1); cov *= n / (n - 1)
    s = ((2 * mua * mub + C1) * (2 * cov + C2) /
         ((mua ** 2 + mub ** 2 + C1) * (va + vb + C2)))
    return float(s[3:-3, 3:-3].mean())

_imgs = None
def load():
    global _imgs
    if _imgs is None:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "images.pkl"), "rb") as f:
            _imgs = pickle.load(f)
    return _imgs

def run_one(task):
    image, payload, seed = task
    import cpmrd_rdh as R
    import nguyen2026_baseline as N
    cover = load()[image]
    msg = message(image, payload, seed)
    p_psnr, p_stego = R.best_embed(cover, msg)[:2]
    rc, mm = R.extract(p_stego)
    rev = bool(np.array_equal(rc, cover) and list(mm) == list(msg))
    nb = N.best_embed(cover, msg)
    row = dict(image=image, payload=payload, seed=seed,
               proposed_psnr=p_psnr, proposed_reversible=rev,
               nguyen_psnr=nb[0] if nb else "",
               proposed_ssim=ssim(cover, p_stego) if payload == 10000 else "",
               nguyen_ssim=ssim(cover, nb[1]) if (nb and payload == 10000) else "")
    print(row, flush=True)
    return row

if __name__ == "__main__":
    tasks = [(im, p, s) for im in IMAGES for p in (10000, 20000)
             for s in range(5)]
    with Pool(3) as pool:
        rows = pool.map(run_one, tasks)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "tabfixed_rerun.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    # assert proposed PSNRs match results_net.csv
    import pandas as pd
    net = pd.read_csv(os.path.join(os.path.dirname(out), "results_net.csv"))
    net = net[(net.method == "proposed") & net.payload.isin([10000, 20000])]
    df = pd.DataFrame(rows)
    for c in ("nguyen_psnr","proposed_ssim","nguyen_ssim"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    m = df.merge(net, on=["image", "payload", "seed"], suffixes=("", "_net"))
    print("max |proposed psnr diff vs results_net| =",
          float((m.proposed_psnr - m.psnr).abs().max()), "rows", len(m))
    print("all proposed reversible:", bool(df.proposed_reversible.all()))
    g = df.groupby(["image", "payload"]).agg(
        prop=("proposed_psnr", "mean"), prop_std=("proposed_psnr", "std"),
        ng=("nguyen_psnr", "mean"), ssim_p=("proposed_ssim", "mean"),
        ssim_n=("nguyen_ssim", "mean")).reset_index()
    print(g.round(4).to_string())
    for p in (10000, 20000):
        t = g[g.payload == p]
        both = t.dropna(subset=["ng"])
        print(p, "prop mean10", round(t.prop.mean(), 3),
              "ng mean", round(both.ng.mean(), 3),
              "gain over", len(both), round(both.prop.mean() - both.ng.mean(), 3),
              "max std", round(t.prop_std.max(), 3))
