"""
Re-implementation of the attached baseline:
T.D. Nguyen, "A difference value shifting based reversible data hiding scheme
using compensation coefficients", Digital Signal Processing 177 (2026) 106101.

Implemented as described in Sec. 3 / Algorithm 1:
  * image split into non-overlapping m x n blocks (k = m*n pixels)
  * one global LSQ predictor  A = floor(x . W + b)  (Eq. 9, 13) fitted on the
    leave-one-out samples of every block (Eq. 3)
  * pixel j of a block is predicted from [stego 1..j-1, cover j+1..k]
  * embedding rule Eq. (6)/(7) with selection parameters rho1 < rho2
  * the location map / W, b, rho are NOT embedded (the paper sends them out of
    band), which only favours the baseline in this comparison.
Vectorised over blocks; sequential over the k positions inside a block.
"""
import numpy as np


def _blocks(img, m, n):
    H, W = img.shape
    Hc, Wc = (H // m) * m, (W // n) * n
    B = img[:Hc, :Wc].reshape(Hc // m, m, Wc // n, n).transpose(0, 2, 1, 3)
    return B.reshape(-1, m * n).astype(np.int64), (Hc, Wc)


def _unblocks(Bk, img, m, n, shape):
    Hc, Wc = shape
    out = img.copy()
    X = Bk.reshape(Hc // m, Wc // n, m, n).transpose(0, 2, 1, 3)
    out[:Hc, :Wc] = X.reshape(Hc, Wc).astype(np.uint8)
    return out


def fit_lsq(X):
    """LSQ on leave-one-out samples (Eq. 3, 13). X: (M, k) blocks."""
    M, k = X.shape
    rows, ys = [], []
    for j in range(k):
        rows.append(np.delete(X, j, axis=1))
        ys.append(X[:, j])
    Xd = np.vstack(rows).astype(np.float64)
    y = np.concatenate(ys).astype(np.float64)
    Xa = np.hstack([Xd, np.ones((Xd.shape[0], 1))])
    sol, *_ = np.linalg.lstsq(Xa, y, rcond=None)
    return sol[:-1], sol[-1]


def diff_hist(X, W, b):
    M, k = X.shape
    d = []
    for j in range(k):
        A = np.floor(np.delete(X, j, axis=1) @ W + b).astype(np.int64)
        d.append(X[:, j] - A)
    return np.concatenate(d)


def embed(cover, bits, rho1, rho2, m=2, n=2, W=None, b=None, seed=0):
    """Algorithm 1 of the paper.  Returns (stego, n_embedded).

    Blocks are processed in raster order and embedding stops at the block in
    which the payload is exhausted (later blocks untouched).  Positions inside
    a block are processed sequentially with the stego context of earlier
    positions, exactly as in Algorithm 1; the loop is vectorised over blocks,
    and message bits are i.i.d. uniform, so the distortion statistics equal
    those of strict bit-serial processing.
    """
    X, shape = _blocks(cover, m, n)
    if W is None:
        W, b = fit_lsq(X)
    M, k = X.shape
    # bit values are i.i.d.; derive them reproducibly from the actual message
    mb = np.asarray(bits[:64], np.uint8)
    rng = np.random.default_rng(
        seed + int.from_bytes(np.packbits(mb).tobytes(), "big") if mb.size else seed)
    out = X.copy()
    nexp = np.zeros(M, np.int64)
    for j in range(k):
        ctx = np.hstack([out[:, :j], X[:, j + 1:]])
        A = np.floor(ctx @ W + b).astype(np.int64)
        d = X[:, j] - A
        sb = rng.integers(0, 2, M)
        dp = np.where(d < rho1, d - 1, np.where(d > rho2, d + 1, d))
        dp = np.where(d == rho1, d - sb, dp)
        dp = np.where(d == rho2, d + sb, dp)
        nexp += (d == rho1) | (d == rho2)
        out[:, j] = A + dp
    L = len(bits)
    cum = np.cumsum(nexp)
    if cum[-1] < L:
        used = int(cum[-1])
        last = M
    else:
        last = int(np.searchsorted(cum, L)) + 1
        used = L
    out[last:] = X[last:]
    stego = _unblocks(np.clip(out, 0, 255), cover, m, n, shape)
    return stego, used


def capacity(cover, rho1, rho2, m=2, n=2):
    X, _ = _blocks(cover, m, n)
    W, b = fit_lsq(X)
    d = diff_hist(X, W, b)
    return int(np.sum((d == rho1) | (d == rho2)))


def best_embed(cover, bits, m=2, n=2, span=3):
    """Paper: rho1, rho2 chosen to maximise PSNR for the payload (Sec. 4)."""
    X, _ = _blocks(cover, m, n)
    W, b = fit_lsq(X)
    d = diff_hist(X, W, b)
    vals, cnt = np.unique(d, return_counts=True)
    peak = int(vals[np.argmax(cnt)])
    best = None
    for r1 in range(peak - span, peak + span + 1):
        for r2 in range(r1 + 1, peak + span + 2):
            if np.sum((d == r1) | (d == r2)) < len(bits):
                continue
            st, used = embed(cover, bits, r1, r2, m, n, W, b)
            if used < len(bits):
                continue
            p = _psnr(cover, st)
            if best is None or p > best[0]:
                best = (p, st, r1, r2)
    return best


def max_ec(cover, m=2, n=2):
    """Paper Sec. 3.2: rho1, rho2 = the two most frequent difference values."""
    X, _ = _blocks(cover, m, n)
    W, b = fit_lsq(X)
    d = diff_hist(X, W, b)
    vals, cnt = np.unique(d, return_counts=True)
    top = vals[np.argsort(-cnt)[:2]]
    r1, r2 = int(min(top)), int(max(top))
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, cover.size)
    st, used = embed(cover, bits, r1, r2, m, n, W, b)
    return used, _psnr(cover, st), (r1, r2)


def _psnr(a, b):
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return 10 * np.log10(255 ** 2 / mse) if mse else float("inf")
