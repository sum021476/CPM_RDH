"""
Identical-input comparison: proposed CPM-RDH vs re-implemented
Li et al. 2015 MHM (symmetric bins) and Shen et al. 2023 dual-predictor
2D-DPEH+MHM, net-payload accounting (all side information charged and
carried in the marked image), plus gross-accounting validation runs
(auxiliary information neither charged nor written) that reproduce the
accounting behind Shen et al.'s published tables.

Protocol: same image files (data/, loaded by the original experiments.py
loader), same random message for every method at a given
(image, payload, seed), 5 seeds.  Every net run is verified bit-exact
(extracted payload and recovered cover).  Results are checkpointed to
results_net.csv / results_gross.csv; completed keys are skipped on rerun.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import csv
import hashlib
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root: cpmrd_rdh.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

IMAGES = ["Airplane", "Mandrill", "Peppers", "Boat", "House",
          "Lena", "Barbara", "Lake", "Cameraman", "Pirate"]
GROSS_IMAGES = ["Lena", "Mandrill", "Barbara", "Boat", "Airplane", "Peppers"]
PAYLOADS = [5000, 10000, 20000, 30000]
SEEDS = list(range(5))

_imgs = None


def load_images():
    global _imgs
    if _imgs is None:
        here = os.path.dirname(os.path.abspath(__file__))
        pkl = os.path.join(here, "images.pkl")
        if not os.path.exists(pkl):
            raise SystemExit("images.pkl missing: run `python prepare_images.py` "
                             "from the repository root first.")
        with open(pkl, "rb") as f:
            _imgs = pickle.load(f)
    return _imgs


def message(image, payload, seed):
    idx = IMAGES.index(image)
    rng = np.random.default_rng(
        np.random.SeedSequence([20261221, idx, payload, seed]))
    return rng.integers(0, 2, payload)


def run_one(task):
    method, image, payload, seed = task
    cover = load_images()[image]
    msg = message(image, payload, seed)
    t0 = time.time()
    row = dict(method=method, image=image, payload=payload, seed=seed,
               psnr="", reversible="", aux_bits="", error="")
    try:
        if method == "proposed":
            import cpmrd_rdh as R
            psnr, stego = R.best_embed(cover, msg)[:2]
            rc, mm = R.extract(stego)
            row["psnr"] = psnr
            row["reversible"] = bool(np.array_equal(rc, cover)
                                     and list(mm) == list(msg))
        elif method in ("mhm", "shen", "mhm_gross", "shen_gross"):
            import baselines as B
            dual = method.startswith("shen")
            gross = method.endswith("_gross")
            stego, info = B.embed(
                cover, msg, dual=dual, symmetric=not dual,
                charge_aux=not gross, write_aux=not gross,
                penalty_ed2=40 if (dual and not gross) else 0)
            row["psnr"] = B.psnr(cover, stego)
            row["aux_bits"] = (info["layer1"]["aux_bits"]
                               + info["layer2"]["aux_bits"])
            if gross:
                row["reversible"] = "n/a (aux not carried)"
            else:
                rc, mm = B.extract(stego, payload, dual=dual)
                row["reversible"] = bool(np.array_equal(rc, cover)
                                         and list(mm) == list(msg))
        else:
            raise ValueError(method)
    except Exception as e:                      # capacity failures etc.
        row["error"] = f"{type(e).__name__}: {e}"
    row["seconds"] = round(time.time() - t0, 2)
    return row


def run(tasks, outfile):
    done = set()
    if os.path.exists(outfile):
        with open(outfile) as f:
            for r in csv.DictReader(f):
                done.add((r["method"], r["image"], int(r["payload"]),
                          int(r["seed"])))
    todo = [t for t in tasks if t not in done]
    print(f"{outfile}: {len(done)} done, {len(todo)} to run", flush=True)
    fields = ["method", "image", "payload", "seed", "psnr", "reversible",
              "aux_bits", "error", "seconds"]
    mode = "a" if os.path.exists(outfile) else "w"
    with open(outfile, mode, newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if mode == "w":
            w.writeheader()
        with Pool(3) as pool:
            for i, row in enumerate(pool.imap_unordered(run_one, todo)):
                w.writerow(row)
                f.flush()
                print(i + 1, row, flush=True)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    imgs = load_images()
    with open(os.path.join(here, "image_hashes.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "md5_of_pixels", "shape"])
        for name in IMAGES:
            a = imgs[name]
            w.writerow([name, hashlib.md5(a.tobytes()).hexdigest(),
                        f"{a.shape[0]}x{a.shape[1]}"])
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "net"):
        tasks = [(m, im, p, s) for m in ("proposed", "mhm", "shen")
                 for im in IMAGES for p in PAYLOADS for s in SEEDS]
        run(tasks, os.path.join(here, "results_net.csv"))
    if which in ("all", "gross"):
        tasks = [(m, im, p, s) for m in ("mhm_gross", "shen_gross")
                 for im in GROSS_IMAGES for p in (10000, 20000)
                 for s in SEEDS]
        run(tasks, os.path.join(here, "results_gross.csv"))
    print("ALL DONE")
