"""
Experiment driver: proposed CPM-RDH vs. re-implemented Nguyen (DSP 2026).
All functions return pandas DataFrames and save CSV/PNG into OUT_DIR.
"""
import os, time, subprocess, urllib.request, zipfile
import numpy as np
import pandas as pd
from PIL import Image

import cpmrd_rdh as R
import nguyen2026_baseline as N

OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)

# Numbers printed in the attached paper (for reference columns only).
PAPER_10K = {"Airplane": 58.6154, "Barbara": 54.9190, "Boat": 54.9571,
             "Cameraman": 61.4391, "Elaine": 57.0971, "Goldhill": 57.7339,
             "House": 65.3300, "Lake": 54.3864, "Lena": 57.0704,
             "Mandrill": 49.9603, "Peppers": 54.8322, "F16": 56.9704,
             "Aerial": 54.6583}
PAPER_MAXEC = {"Airplane": (92031, 48.9718), "Barbara": (47310, 48.5396),
               "Boat": (31988, 48.4049), "Cameraman": (103750, 49.0972),
               "Elaine": (51107, 48.5750), "Goldhill": (35691, 48.4366),
               "House": (128568, 49.3522), "Lake": (34357, 48.4247),
               "Lena": (50186, 48.5664), "Mandrill": (15888, 48.2654),
               "Peppers": (41015, 48.4826), "Pirate": (48832, 48.5534)}

# ------------------------------------------------------------- datasets --
def _gray(path):
    im = Image.open(path)
    if im.mode in ("RGB", "RGBA", "P", "CMYK"):
        im = im.convert("RGB").convert("L")     # ITU-R BT.601 luma
    elif im.mode != "L":
        im = im.convert("L")
    a = np.array(im)
    return a


def _gray_any(path):
    try:
        return _gray(path)
    except Exception:
        import tifffile
        a = tifffile.imread(path)
        if a.ndim == 3:
            a = a[..., 0] if a.shape[-1] == 2 else np.array(
                Image.fromarray(a[..., :3]).convert("L"))
        return a.astype(np.uint8)


def load_sipi(root="data"):
    """SIPI 'misc' volume + a public mirror of classic gray images for the
    images SIPI no longer distributes (Lena, Barbara, Lake, Cameraman...)."""
    os.makedirs(root, exist_ok=True)
    sipi = os.path.join(root, "misc")
    if not os.path.isdir(sipi):
        try:
            z = os.path.join(root, "misc.zip")
            urllib.request.urlretrieve(
                "https://sipi.usc.edu/database/misc.zip", z)
            zipfile.ZipFile(z).extractall(root)
        except Exception as e:
            print("SIPI download failed:", e)
    rep = os.path.join(root, "std")
    if not os.path.isdir(rep):
        subprocess.run(["git", "clone", "--depth", "1",
                        "https://github.com/mohammadimtiazz/"
                        "standard-test-images-for-Image-Processing.git", rep],
                       check=False)
    std = os.path.join(rep, "standard_test_images")
    # name: list of candidate files (first existing wins)
    table = {
        "Airplane": [f"{sipi}/4.2.05.tiff", f"{std}/jetplane.tif"],
        "Mandrill": [f"{sipi}/4.2.03.tiff", f"{std}/baboon.png"],
        "Peppers":  [f"{sipi}/4.2.07.tiff", f"{std}/peppers_gray.tif"],
        "Boat":     [f"{sipi}/boat.512.tiff", f"{std}/boat.png"],
        "Elaine":   [f"{sipi}/elaine.512.tiff"],
        "House":    [f"{sipi}/house.tiff", f"{std}/house.tif"],
        "Aerial":   [f"{sipi}/5.2.09.tiff"],
        "Lena":     [f"{std}/lena_gray_512.tif"],
        "Barbara":  [f"{std}/barbara.bmp"],
        "Lake":     [f"{std}/lake.tif"],
        "Cameraman": [f"{std}/cameraman.tif"],
        "Pirate":   [f"{std}/pirate.tif"],
    }
    imgs, src = {}, {}
    for name, cands in table.items():
        for p in cands:
            if os.path.exists(p):
                a = _gray_any(p)
                if a.shape == (512, 512):
                    imgs[name], src[name] = a, p
                    break
    print(pd.DataFrame({"source": src}))
    return imgs



# ---------------------------------------------------------- metrics -----
def ssim(a, b):
    """SSIM, 7x7 uniform window, K1=0.01, K2=0.03, sample covariance
    (scikit-image defaults), via scipy to avoid the skimage dependency."""
    from scipy.ndimage import uniform_filter
    a = a.astype(np.float64); b = b.astype(np.float64)
    C1 = (0.01 * 255) ** 2; C2 = (0.03 * 255) ** 2
    mua = uniform_filter(a, 7); mub = uniform_filter(b, 7)
    va = uniform_filter(a * a, 7) - mua ** 2
    vb = uniform_filter(b * b, 7) - mub ** 2
    cov = uniform_filter(a * b, 7) - mua * mub
    n = 49.0
    va *= n / (n - 1); vb *= n / (n - 1); cov *= n / (n - 1)
    smap = ((2 * mua * mub + C1) * (2 * cov + C2) /
            ((mua ** 2 + mub ** 2 + C1) * (va + vb + C2)))
    return float(smap[3:-3, 3:-3].mean())


def _check(cover, stego, msg):
    rc, mm = R.extract(stego)
    return bool(np.array_equal(rc, cover) and list(mm) == list(msg))


def ours_embed(cover, msg):
    """Proposed method with its encoder-side mode search."""
    return R.best_embed(cover, msg)


def ours_max_ec(cover, step=500, seed=0):
    rng = np.random.default_rng(seed)
    lo, hi = 1000, int(cover.size * 0.95)
    while hi - lo > step:
        mid = (lo + hi) // 2
        try:
            R.embed(cover, rng.integers(0, 2, mid)); lo = mid
        except ValueError:
            hi = mid
    for back in (0, 300, 1000, 3000):
        m = rng.integers(0, 2, lo - back)
        try:
            st = R.embed(cover, m)
            return lo - back, R.psnr(cover, st), st, m
        except ValueError:
            pass
    raise RuntimeError("max EC search failed")


# ------------------------------------------------------- experiments ----
def exp_fixed_payload(imgs, payloads=(10000, 20000), seed=7, paper=None):
    rows = []
    rng = np.random.default_rng(seed)
    for name, c in imgs.items():
        for P in payloads:
            m = rng.integers(0, 2, P)
            t0 = time.time(); best = ours_embed(c, m); te = time.time() - t0
            t0 = time.time(); ok = _check(c, best[1], m); td = time.time() - t0
            nb = N.best_embed(c, m)
            rows.append(dict(
                image=name, payload=P, ours_psnr=best[0],
                ours_ssim=ssim(c, best[1]), ours_pairwise=best[4],
                nguyen_reimpl_psnr=nb[0] if nb else np.nan,
                nguyen_reimpl_ssim=ssim(c, nb[1]) if nb else np.nan,
                nguyen_paper_psnr=(paper or {}).get(name, np.nan)
                if P == 10000 else np.nan,
                gain_db=best[0] - (nb[0] if nb else np.nan),
                reversible=ok, t_embed_s=te, t_extract_s=td))
            print(rows[-1])
    df = pd.DataFrame(rows)
    return df


def exp_max_ec(imgs, paper=None):
    rows = []
    for name, c in imgs.items():
        u, p, _ = N.max_ec(c)
        rng = np.random.default_rng(1)
        m = rng.integers(0, 2, u)
        try:
            b = ours_embed(c, m)
            same = b[0]; ok_same = _check(c, b[1], m)
        except ValueError:
            same, ok_same = np.nan, None
        mx, pm, st, mm = ours_max_ec(c)
        ok = _check(c, st, mm)
        pp = (paper or {}).get(name, (np.nan, np.nan))
        rows.append(dict(image=name,
                         nguyen_reimpl_maxEC=u, nguyen_reimpl_psnr=p,
                         nguyen_paper_maxEC=pp[0], nguyen_paper_psnr=pp[1],
                         ours_psnr_at_nguyen_maxEC=same,
                         ours_maxEC=mx, ours_psnr_at_maxEC=pm,
                         ec_ratio=mx / u, reversible=bool(ok and ok_same)))
        print(rows[-1])
    return pd.DataFrame(rows)


def exp_curves(imgs, payloads=None, seed=3):
    payloads = payloads or [5000, 10000, 20000, 30000, 40000, 50000,
                            60000, 80000, 100000]
    rows = []
    rng = np.random.default_rng(seed)
    for name, c in imgs.items():
        for P in payloads:
            m = rng.integers(0, 2, P)
            try:
                o = ours_embed(c, m)[0]
            except ValueError:
                o = np.nan
            nb = N.best_embed(c, m)
            rows.append(dict(image=name, payload=P, ours=o,
                             nguyen=nb[0] if nb else np.nan))
    return pd.DataFrame(rows)


def plot_curves(df, path=os.path.join(OUT_DIR, "ec_psnr_curves.png")):
    import matplotlib.pyplot as plt
    names = list(dict.fromkeys(df.image))
    cols = 4
    rows = int(np.ceil(len(names) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(4 * cols, 3.2 * rows),
                            squeeze=False)
    for ax, n in zip(axs.ravel(), names):
        d = df[df.image == n]
        ax.plot(d.payload / 1000, d.ours, "o-", label="Proposed")
        ax.plot(d.payload / 1000, d.nguyen, "s--", label="Nguyen 2026")
        ax.set_title(n); ax.set_xlabel("Payload (kbits)")
        ax.set_ylabel("PSNR (dB)"); ax.grid(alpha=.3)
    for ax in axs.ravel()[len(names):]:
        ax.axis("off")
    axs[0, 0].legend()
    fig.tight_layout(); fig.savefig(path, dpi=200)
    return path


def exp_ablation(imgs, payload=10000, seed=11):
    m = np.random.default_rng(seed).integers(0, 2, payload)
    cfgs = [
        ("Full method", True, None, None, ((False, False), (True, True))),
        ("w/o pairwise prefix coding", True, None, None, ((False, False),)),
        ("w/o class-wise LS predictors", False, None, None,
         ((False, False), (True, True))),
        ("w/o adaptive complexity", True, [0], None,
         ((False, False), (True, True))),
        ("w/o RD-optimal bins (a=-1,b=0)", True, None, (-1, 0),
         ((False, False),)),
        ("Plain rhombus + sorting", False, [2], (-1, 0), ((False, False),)),
    ]
    rows = []
    for label, ls, cm, fb, pairs in cfgs:
        R.USE_LS, R.CMODES, R.FIXED_BINS = ls, cm, fb
        r = {"config": label}
        for n, c in imgs.items():
            try:
                r[n] = R.best_embed(c, m, pairs=pairs)[0]
            except ValueError:
                r[n] = np.nan
        r["average"] = np.nanmean([r[n] for n in imgs])
        rows.append(r); print(r)
    R.USE_LS, R.CMODES, R.FIXED_BINS = True, None, None
    return pd.DataFrame(rows)
