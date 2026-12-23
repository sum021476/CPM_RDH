"""
CPMRD-RDH: Class-wise Predictor, Multi-histogram, Rate-Distortion-optimal
Reversible Data Hiding for 8-bit grayscale images.

Core ideas
1. Two-layer checkerboard embedding.  Every pixel of the current layer is
   predicted ONLY from pixels of the opposite layer, which are never modified
   while the current layer is embedded.  Prediction-error propagation (the
   problem the "compensation coefficient" scheme tries to patch) cannot occur
   by construction, and every prediction error is known exactly before
   embedding, so the bin optimisation below is exact, not heuristic.
2. Extended opposite-set stencil: 16 pixels (rhombus 4 + knight 8 + distance-3
   4), tied into 6 symmetric groups -> a 6-weight linear predictor.
3. Local-complexity ranking -> K rank-equal classes.  Each class gets its own
   predictor (fixed rhombus mean OR a class-wise least-squares predictor whose
   12-bit quantised weights are embedded as side information) and its own pair
   of expansion bins (a_k < b_k).
4. Side-information-aware Lagrangian rate-distortion optimisation selects, per
   class, {skip | predictor x (a_k, b_k)} by minimising
       D_k + 0.5*s_k  - lambda * (C_k - s_k)
   where D_k = shifted + 0.5*expanded pixels, C_k = expandable pixels and s_k
   the side bits the option costs.  lambda is found by bisection.
5. Fully blind: all parameters are LSB-embedded in a reserved 4-row strip that
   no embedded pixel uses as context; the replaced LSBs and the (compressed)
   overflow location map travel inside the payload.  Nothing is sent
   out of band.  Recovery is bit-exact.
"""
import zlib
import numpy as np

# ---------------------------------------------------------------- stencil --
GROUPS = [
    [(0, -1), (0, 1)],                                   # horizontal pair
    [(-1, 0), (1, 0)],                                   # vertical pair
    [(-1, -2), (-1, 2), (1, -2), (1, 2)],                # horizontal knights
    [(-2, -1), (-2, 1), (2, -1), (2, 1)],                # vertical knights
    [(0, -3), (0, 3)],                                   # distance-3 horizontal
    [(-3, 0), (3, 0)],                                   # distance-3 vertical
]
NEAR12 = GROUPS[0] + GROUPS[1] + GROUPS[2] + GROUPS[3]
QBITS = 10                      # weight step 1/1024
WBITS = 12                      # signed 12-bit weight -> range [-2, 2)
RHOMBUS_W = np.array([256, 256, 0, 0, 0, 0], dtype=np.int64)  # mean of 4
RESERVED_ROWS = 6
# ---- ablation switches (defaults = full method) ----
USE_LS = True           # class-wise least-squares predictors
CMODES = None           # None = adaptive selection over all measures; or [0]
FIXED_BINS = None       # None = RD-optimal bins; or (a, b) for every class
MARGIN = 3
BIN_LO, BIN_HI = -12, 12        # candidate bin range
BIN_OFF = 16                    # a stored as a+16 in 5 bits
LEN_BITS = 24


# ------------------------------------------------------------- bit utils --
def int2bits(v, n):
    if v < 0 or v >= (1 << n):
        raise ValueError(f"value {v} does not fit in {n} bits")
    return [(v >> (n - 1 - i)) & 1 for i in range(n)]


def bits2int(b):
    v = 0
    for x in b:
        v = (v << 1) | int(x)
    return v


def sint2bits(v, n):
    return int2bits(v + (1 << (n - 1)), n)


def bits2sint(b):
    return bits2int(b) - (1 << (len(b) - 1))


class BitReader:
    def __init__(self, bits):
        self.b, self.p = bits, 0

    def read(self, n):
        out = self.b[self.p:self.p + n]
        if len(out) < n:
            raise ValueError("side information truncated")
        self.p += n
        return bits2int(out)

    def sread(self, n):
        out = self.b[self.p:self.p + n]
        self.p += n
        return bits2sint(out)


# --------------------------------------------------------- layer geometry --
def layer_coords(H, W, layer):
    """Candidate pixels of a layer (layer 0 = (i+j) even, 1 = odd)."""
    ii, jj = np.mgrid[MARGIN:H - RESERVED_ROWS - MARGIN,
                      MARGIN:W - MARGIN]
    m = ((ii + jj) & 1) == layer
    return ii[m].ravel(), jj[m].ravel()


def features(img, ii, jj):
    I = img.astype(np.int64)
    F = np.empty((ii.size, len(GROUPS)), dtype=np.int64)
    for g, offs in enumerate(GROUPS):
        s = 0
        for di, dj in offs:
            s = s + I[ii + di, jj + dj]
        F[:, g] = s
    return F


RING_PAIRS = [((0, -1), (-1, 0)), ((-1, 0), (0, 1)), ((0, 1), (1, 0)),
              ((1, 0), (0, -1)), ((0, -1), (0, -3)), ((0, 1), (0, 3)),
              ((-1, 0), (-3, 0)), ((1, 0), (3, 0)), ((-1, 0), (-1, -2)),
              ((-1, 0), (-1, 2)), ((1, 0), (1, -2)), ((1, 0), (1, 2)),
              ((0, -1), (-2, -1)), ((0, -1), (2, -1)), ((0, 1), (-2, 1)),
              ((0, 1), (2, 1))]
N_CMODES = 5


def _spread(I, ii, jj, offs):
    V = np.stack([I[ii + di, jj + dj] for di, dj in offs], axis=1)
    s = V.sum(1, keepdims=True)
    return np.abs(len(offs) * V - s).sum(1)


def complexity(img, ii, jj, mode=0):
    """Local-activity measures computed only from opposite-set pixels.

    0: dispersion of the 12 nearest      1: gradient ring (16 abs diffs)
    2: dispersion of rhombus 4           3: dispersion of all 16
    4: 2*ring + near12/6 (mixture)
    """
    I = img.astype(np.int64)
    if mode == 0:
        return _spread(I, ii, jj, NEAR12)
    if mode == 2:
        return 3 * _spread(I, ii, jj, GROUPS[0] + GROUPS[1])
    if mode == 3:
        return _spread(I, ii, jj, sum(GROUPS, []))
    ring = 0
    for (a, b), (c, d) in RING_PAIRS:
        ring = ring + np.abs(I[ii + a, jj + b] - I[ii + c, jj + d])
    if mode == 1:
        return ring
    return 2 * ring + _spread(I, ii, jj, NEAR12) // 6


def order_and_classes(C, K):
    order = np.lexsort((np.arange(C.size), C))     # by C, ties by raster
    n = C.size
    cls_of_rank = (np.arange(n) * K) // n          # rank-equal classes
    return order, cls_of_rank


def predict(F, w):
    return np.floor_divide(F @ w + (1 << (QBITS - 1)), 1 << QBITS)


# ------------------------------------------------------- RD optimisation --
def class_options(e, use_ls_cost):
    """All (a,b) options for one class: returns arrays cap, dist, a, b."""
    lo, hi = BIN_LO - 1, BIN_HI + 1
    ec = np.clip(e, lo, hi)
    h = np.bincount(ec - lo, minlength=hi - lo + 1)
    vals = np.arange(lo, hi + 1)
    cum = np.cumsum(h)
    n = e.size
    A, B = np.meshgrid(np.arange(BIN_LO, BIN_HI + 1),
                       np.arange(BIN_LO, BIN_HI + 1), indexing="ij")
    ok = (B > A) & (B - A - 1 < 16)
    A, B = A[ok], B[ok]
    ia, ib = A - lo, B - lo
    ha, hb = h[ia], h[ib]
    below = cum[ia] - ha                     # count(e < a)
    above = n - cum[ib]                      # count(e > b)
    cap = ha + hb
    dist = below + above + 0.5 * cap
    side = 1 + 1 + 5 + 4 + (WBITS * len(GROUPS) if use_ls_cost else 0)
    return cap.astype(np.float64), dist, A, B, side


def ls_weights(F, y):
    w, *_ = np.linalg.lstsq(F.astype(np.float64), y.astype(np.float64),
                            rcond=None)
    wq = np.round(w * (1 << QBITS)).astype(np.int64)
    lim = 1 << (WBITS - 1)
    return np.clip(wq, -lim, lim - 1)


def optimise_layer(img, layer, K, target_bits, fixed_side, max_mode=False,
                   cmodes=None):
    """Try every complexity measure; keep the one with least model distortion."""
    best = None
    if cmodes is None:
        cmodes = range(N_CMODES) if CMODES is None else CMODES
    for cm in cmodes:
        r = _optimise_layer(img, layer, K, target_bits, max_mode, cm)
        if r is not None and (best is None or r["exact_D"] < best["exact_D"]):
            best = r
    return best


def _optimise_layer(img, layer, K, target_bits, max_mode, cmode):
    """Choose per-class predictor + bins for one layer.

    target_bits : stream bits this layer must carry (excluding its own
                  per-class side bits, which are added automatically).
    Returns dict of parameters or None if capacity is insufficient.
    """
    H, W = img.shape
    ii, jj = layer_coords(H, W, layer)
    F = features(img, ii, jj)
    y = img[ii, jj].astype(np.int64)
    C = complexity(img, ii, jj, cmode)
    order, cls_rank = order_and_classes(C, K)
    Fo, yo = F[order], y[order]

    opts = []   # per class list of option tuples
    errs = []   # per class {kind: prediction errors}
    for k in range(K):
        sel = cls_rank == k
        Fk, yk = Fo[sel], yo[sel]
        cand = []
        e_rh = yk - predict(Fk, RHOMBUS_W)
        cap, dist, A, B, side = class_options(e_rh, False)
        cand.append(("rh", RHOMBUS_W, cap, dist, A, B, side))
        if FIXED_BINS is not None:
            keep = (A == FIXED_BINS[0]) & (B == FIXED_BINS[1])
            cap, dist, A, B = cap[keep], dist[keep], A[keep], B[keep]
            cand[0] = ("rh", RHOMBUS_W, cap, dist, A, B, side)
        if USE_LS and yk.size > 50:
            wq = ls_weights(Fk, yk)
            e_ls = yk - predict(Fk, wq)
            cap2, dist2, A2, B2, side2 = class_options(e_ls, True)
            if FIXED_BINS is not None:
                keep = (A2 == FIXED_BINS[0]) & (B2 == FIXED_BINS[1])
                cap2, dist2, A2, B2 = cap2[keep], dist2[keep], A2[keep], B2[keep]
            cand.append(("ls", wq, cap2, dist2, A2, B2, side2))
        opts.append(cand)
        errs.append({"rh": e_rh,
                     "ls": e_ls if (USE_LS and yk.size > 50) else None})

    def exact(picks, need_bits):
        """Exact distortion when embedding stops as soon as need_bits fit."""
        cost, exp_ = [], []
        side = 0
        for k, p in enumerate(picks):
            if p is None:
                side += 1
                n = errs[k]["rh"].size
                cost.append(np.zeros(n))
                exp_.append(np.zeros(n, bool))
                continue
            e = errs[k][p[0]]
            a, b = p[2], p[3]
            side += p[6]
            ex = (e == a) | (e == b)
            c = np.where(ex, 0.5, np.where((e < a) | (e > b), 1.0, 0.0))
            cost.append(c)
            exp_.append(ex)
        cost = np.concatenate(cost)
        ce = np.cumsum(np.concatenate(exp_))
        tot = need_bits + side
        if tot <= 0:
            return 0.5 * side
        if ce[-1] < tot:
            return np.inf
        stop = int(np.searchsorted(ce, tot)) + 1
        return float(cost[:stop].sum()) + 0.5 * side

    def choose(lam):
        picks, net, D = [], 0.0, 0.0
        for cand in opts:
            best = (0.5 * 1 - lam * (-1), None)   # skip: 1 side bit
            for (kind, w, cap, dist, A, B, side) in cand:
                if max_mode:
                    score = -(cap - side) + 1e-9 * dist
                else:
                    score = dist + 0.5 * side - lam * (cap - side)
                i = int(np.argmin(score))
                if score[i] < best[0]:
                    best = (score[i], (kind, w, int(A[i]), int(B[i]),
                                       cap[i], dist[i], side))
            if max_mode and best[1] is None:
                pass
            picks.append(best[1])
            if best[1] is None:
                net -= 1
                D += 0.5
            else:
                net += best[1][4] - best[1][6]
                D += best[1][5] + 0.5 * best[1][6]
        return picks, net, D

    need = target_bits
    if max_mode:
        picks, net, D = choose(0.0)
    else:
        lo_l, hi_l = 0.0, 1.0
        picks, net, D = choose(hi_l)
        while net < need and hi_l < 1e6:
            hi_l *= 2
            picks, net, D = choose(hi_l)
        if net < need:
            return None
        for _ in range(40):
            mid = 0.5 * (lo_l + hi_l)
            p2, n2, d2 = choose(mid)
            if n2 >= need:
                hi_l, picks, net, D = mid, p2, n2, d2
            else:
                lo_l = mid
    # refine: the Lagrangian model assumes whole classes are processed while
    # embedding actually stops mid-way, so test a few larger multipliers
    # with the exact stop-aware distortion and keep the best.
    exD = exact(picks, need)
    if not max_mode:
        for f in (1.15, 1.35, 1.7, 2.2, 3.0, 5.0, 10.0, 30.0):
            p2, n2, d2 = choose(hi_l * f)
            e2 = exact(p2, need)
            if e2 < exD:
                picks, net, D, exD = p2, n2, d2, e2
    return dict(layer=layer, K=K, picks=picks, net=net, model_D=D, exact_D=exD,
                cmode=cmode)


def layer_side_bits(params, stop):
    bits = (int2bits(stop, 20) + int2bits(params["cmode"], 3)
            + [int(params.get("pair", 0)), int(params.get("pad", 0))])
    for p in params["picks"]:
        if p is None:
            bits += [0]
            continue
        kind, w, a, b = p[0], p[1], p[2], p[3]
        bits += [1, 1 if kind == "ls" else 0]
        bits += int2bits(a + BIN_OFF, 5) + int2bits(b - a - 1, 4)
        if kind == "ls":
            for v in w:
                bits += sint2bits(int(v), WBITS)
    return bits


def read_layer_side(br, K):
    stop = br.read(20)
    cmode = br.read(3)
    pair, pad = br.read(1), br.read(1)
    picks = []
    for _ in range(K):
        if br.read(1) == 0:
            picks.append(None)
            continue
        is_ls = br.read(1)
        a = br.read(5) - BIN_OFF
        b = a + 1 + br.read(4)
        if is_ls:
            w = np.array([br.sread(WBITS) for _ in GROUPS], dtype=np.int64)
        else:
            w = RHOMBUS_W
        picks.append(("ls" if is_ls else "rh", w, a, b))
    return stop, cmode, pair, pad, picks


# ------------------------------------------------------ embed one layer --
def embed_layer(img, layer, K, picks, bits, cmode):
    """Embed `bits` (list) into one layer in place.  Returns stop index."""
    H, W = img.shape
    ii, jj = layer_coords(H, W, layer)
    F = features(img, ii, jj)
    y = img[ii, jj].astype(np.int64)
    C = complexity(img, ii, jj, cmode)
    order, cls_rank = order_and_classes(C, K)
    n = order.size
    e = np.zeros(n, np.int64)
    A = np.zeros(n, np.int64)
    B = np.zeros(n, np.int64)
    P = np.zeros(n, np.int64)
    active = np.zeros(n, bool)
    Fo, yo = F[order], y[order]
    for k, p in enumerate(picks):
        sel = cls_rank == k
        if p is None:
            continue
        kind, w, a, b = p[0], p[1], p[2], p[3]
        P[sel] = predict(Fo[sel], w)
        e[sel] = yo[sel] - P[sel]
        A[sel], B[sel] = a, b
        active[sel] = True
    expand = active & ((e == A) | (e == B))
    need = len(bits)
    if need == 0:
        return 0
    cum = np.cumsum(expand)
    if cum[-1] < need:
        raise ValueError("insufficient capacity in layer")
    stop = int(np.searchsorted(cum, need) + 1)   # pixels [0, stop) processed
    proc = np.zeros(n, bool)
    proc[:stop] = True
    proc &= active
    msg = np.zeros(n, np.int64)
    idx = np.nonzero(expand[:stop])[0]
    msg[idx] = np.asarray(bits, dtype=np.int64)
    e2 = e.copy()
    m = proc & (e == A)
    e2[m] = e[m] - msg[m]
    m = proc & (e == B)
    e2[m] = e[m] + msg[m]
    m = proc & (e < A)
    e2[m] = e[m] - 1
    m = proc & (e > B)
    e2[m] = e[m] + 1
    newv = P + e2
    ch = proc & (newv != yo)
    if np.any(newv[proc] < 0) or np.any(newv[proc] > 255):
        raise RuntimeError("overflow - location map preprocessing failed")
    oi, oj = ii[order], jj[order]
    img[oi[ch], oj[ch]] = newv[ch].astype(np.uint8)
    return stop


def extract_layer(img, layer, K, picks, stop, cmode):
    H, W = img.shape
    ii, jj = layer_coords(H, W, layer)
    F = features(img, ii, jj)
    y = img[ii, jj].astype(np.int64)
    C = complexity(img, ii, jj, cmode)
    order, cls_rank = order_and_classes(C, K)
    n = order.size
    Fo, yo = F[order], y[order]
    e = np.zeros(n, np.int64)
    A = np.zeros(n, np.int64)
    B = np.zeros(n, np.int64)
    P = np.zeros(n, np.int64)
    active = np.zeros(n, bool)
    for k, p in enumerate(picks):
        sel = cls_rank == k
        if p is None:
            continue
        kind, w, a, b = p
        P[sel] = predict(Fo[sel], w)
        e[sel] = yo[sel] - P[sel]
        A[sel], B[sel] = a, b
        active[sel] = True
    proc = np.zeros(n, bool)
    proc[:stop] = True
    proc &= active
    eo = e.copy()
    bit = np.full(n, -1, np.int64)
    m = proc & ((e == A - 1) | (e == A))
    bit[m] = A[m] - e[m]
    eo[m] = A[m]
    m = proc & ((e == B) | (e == B + 1))
    bit[m] = e[m] - B[m]
    eo[m] = B[m]
    m = proc & (e < A - 1)
    eo[m] = e[m] + 1
    m = proc & (e > B + 1)
    eo[m] = e[m] - 1
    bits = bit[bit >= 0].tolist()
    oi, oj = ii[order], jj[order]
    img[oi[proc], oj[proc]] = (P + eo)[proc].astype(np.uint8)
    return bits


# ------------------------------------------------- location map handling --
def preprocess(img):
    """Map 0->1, 255->254; LM = one bit per pixel valued 1/254 afterwards."""
    has = bool(np.any(img == 0) or np.any(img == 255))
    if not has:
        return img.copy(), []
    flat = img.ravel()
    cand = (flat <= 1) | (flat >= 254)
    lm = ((flat[cand] == 0) | (flat[cand] == 255)).astype(np.uint8)
    pre = img.copy()
    pre[pre == 0] = 1
    pre[pre == 255] = 254
    comp = zlib.compress(np.packbits(lm).tobytes(), 9)
    cbits = np.unpackbits(np.frombuffer(comp, np.uint8)).tolist()
    return pre, cbits


def postprocess(pre, cbits):
    if not cbits:
        return pre
    raw = zlib.decompress(np.packbits(np.array(cbits, np.uint8)).tobytes())
    lm = np.unpackbits(np.frombuffer(raw, np.uint8))
    out = pre.copy().ravel()
    cand = np.nonzero((out == 1) | (out == 254))[0]
    lm = lm[:cand.size]
    sel = cand[lm == 1]
    out[sel] = np.where(out[sel] == 1, 0, 255)
    return out.reshape(pre.shape)


# --------------------------------------------------------- full encoder --
def _header_bits(msg_len, lm_len, K, side1, side2):
    return (int2bits(msg_len, LEN_BITS) + int2bits(lm_len, 20)
            + int2bits(K, 6) + side1 + side2)


LAYER_FIXED = 20 + 3 + 1 + 1     # stop, cmode, pair flag, pad flag


def _embed_one(img, layer, K, picks, cmode, bits, pair):
    if pair:
        return embed_layer_2d(img, layer, K, picks, bits, cmode)
    return embed_layer(img, layer, K, picks, bits, cmode), 0


def embed(cover, message_bits, K=16, split=0.5, pair=(False, False),
          infl=(1.0, 1.15, 1.3, 1.5, 1.8)):
    """Returns stego image (uint8).  message_bits: list/array of 0/1.

    pair : per-layer use of the pairwise prefix-coded mode.
    infl : capacity inflation factors tried for pairwise layers (the RD model
           is 1-D; a pairwise layer carries fewer bits per (0,0) pair).
    """
    cover = np.asarray(cover, np.uint8)
    H, W = cover.shape
    msg = [int(b) for b in message_bits]
    pre, lmbits = preprocess(cover)
    stream = lmbits + msg
    resv = pre[H - RESERVED_ROWS:, :].ravel()
    n1 = int(round(split * len(stream)))
    bits1 = stream[:n1]
    rest = stream[n1:]
    hdr_fixed = LEN_BITS + 20 + 6

    # ---------------- layer 1
    for f in (infl if pair[0] else (1.0,)):
        img = pre.copy()
        p1 = optimise_layer(img, 0, K, int(np.ceil(n1 * f)), 0)
        if p1 is None:
            raise ValueError("payload too large (layer 1)")
        try:
            stop1, pad1 = _embed_one(img, 0, K, p1["picks"], p1["cmode"],
                                     bits1, pair[0])
            break
        except ValueError:
            continue
    else:
        raise ValueError("payload too large (layer 1, pairwise)")
    p1.update(pair=int(pair[0]), pad=pad1)
    side1 = layer_side_bits(p1, stop1)

    # ---------------- layer 2 (carries rest + saved LSBs of the header strip)
    base = len(rest) + hdr_fixed + len(side1) + LAYER_FIXED
    img_l1 = img
    for f in (infl if pair[1] else (1.0,)):
        img = img_l1.copy()
        p2 = optimise_layer(img, 1, K, int(np.ceil(base * f)), 0)
        if p2 is None:
            raise ValueError("payload too large (layer 2)")
        p2.update(pair=int(pair[1]), pad=0)
        hdr_len = hdr_fixed + len(side1) + len(layer_side_bits(p2, 0))
        if hdr_len > resv.size:
            raise ValueError("side information exceeds reserved strip")
        saved = (resv[:hdr_len] & 1).tolist()
        try:
            stop2, pad2 = _embed_one(img, 1, K, p2["picks"], p2["cmode"],
                                     rest + saved, pair[1])
            break
        except ValueError:
            continue
    else:
        raise ValueError("payload too large (layer 2, pairwise)")
    p2["pad"] = pad2
    side2 = layer_side_bits(p2, stop2)
    hdr = _header_bits(len(msg), len(lmbits), K, side1, side2)
    assert len(hdr) == hdr_len
    r = img[H - RESERVED_ROWS:, :].ravel().copy()
    r[:hdr_len] = (r[:hdr_len] & 0xFE) | np.array(hdr, np.uint8)
    img[H - RESERVED_ROWS:, :] = r.reshape(RESERVED_ROWS, W)
    return img


def embed_max(cover, K=16):
    """Embed the maximum single-pass payload; returns (stego, n_bits, msg)."""
    rng = np.random.default_rng(0)
    # binary search on payload size using the RD optimiser in max mode
    lo, hi = 0, cover.size
    best = None
    while hi - lo > 200:
        mid = (lo + hi) // 2
        m = rng.integers(0, 2, mid)
        try:
            st = embed(cover, m, K=K)
            lo, best = mid, (st, mid, m)
        except ValueError:
            hi = mid
    return best


def _extract_one(img, layer, K, L):
    stop, cmode, pair, pad, picks = L
    if pair:
        return extract_layer_2d(img, layer, K, picks, stop, pad, cmode)
    return extract_layer(img, layer, K, picks, stop, cmode)


def extract(stego):
    stego = np.asarray(stego, np.uint8)
    H, W = stego.shape
    img = stego.copy()
    r = img[H - RESERVED_ROWS:, :].ravel()
    br = BitReader((r & 1).tolist())
    msg_len = br.read(LEN_BITS)
    lm_len = br.read(20)
    K = br.read(6)
    L1 = read_layer_side(br, K)
    L2 = read_layer_side(br, K)
    hdr_len = br.p
    bits2 = _extract_one(img, 1, K, L2)
    bits1 = _extract_one(img, 0, K, L1)
    saved = bits2[len(bits2) - hdr_len:]
    rest = bits2[:len(bits2) - hdr_len]
    stream = bits1 + rest
    lmbits = stream[:lm_len]
    msg = stream[lm_len:lm_len + msg_len]
    r = img[H - RESERVED_ROWS:, :].ravel().copy()
    r[:hdr_len] = (r[:hdr_len] & 0xFE) | np.array(saved, np.uint8)
    img[H - RESERVED_ROWS:, :] = r.reshape(RESERVED_ROWS, W)
    cover = postprocess(img, lmbits)
    return cover, msg


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def best_embed(cover, msg, Ks=(16,), splits=(0.5,),
               pairs=((False, False), (True, True))):
    """Encoder-side search over K, layer split and 1-D/pairwise mode.

    Every candidate is a complete, valid stego image; the decoder reads all
    choices from the header, so the search costs nothing at the receiver.
    Returns (psnr, stego, K, split, pair).
    """
    best = None
    for K in Ks:
        for s in splits:
            for pr in pairs:
                try:
                    st = embed(cover, msg, K=K, split=s, pair=pr)
                except ValueError:
                    continue
                p = psnr(cover, st)
                if best is None or p > best[0]:
                    best = (p, st, K, s, pr)
    if best is None:
        raise ValueError("payload exceeds capacity")
    return best


# ===================================================== pairwise (2-D) mode ==
# Folded magnitude t: e>=b -> t=e-b (upper side), e<=a -> t=a-e (lower side).
# Pixels with a<e<b are never touched.  Consecutive non-inner pixels (in the
# complexity-sorted order) form pairs (t1,t2), modified jointly:
#   (0,0)        -> prefix-coded ternary: '0'->(0,0) '10'->(1,0) '11'->(0,1)
#                   expected cost 0.5 per 1.5 bits = 0.333 per bit
#   (0,t2>=1)    -> (bit, t2+1)          (t1>=1,0) -> (t1+1, bit)
#   (1,1)        -> (1,1)  (unchanged, free)
#   other t1,t2>=1 -> (t1+1, t2+1)
def _sorted_layer(img, layer, K, picks, cmode):
    H, W = img.shape
    ii, jj = layer_coords(H, W, layer)
    F = features(img, ii, jj)
    y = img[ii, jj].astype(np.int64)
    C = complexity(img, ii, jj, cmode)
    order, cls_rank = order_and_classes(C, K)
    n = order.size
    Fo, yo = F[order], y[order]
    e = np.zeros(n, np.int64); A = np.zeros(n, np.int64)
    B = np.zeros(n, np.int64); P = np.zeros(n, np.int64)
    active = np.zeros(n, bool)
    for k, p in enumerate(picks):
        if p is None:
            continue
        sel = cls_rank == k
        w, a, b = p[1], p[2], p[3]
        P[sel] = predict(Fo[sel], w)
        e[sel] = yo[sel] - P[sel]
        A[sel], B[sel] = a, b
        active[sel] = True
    return ii[order], jj[order], yo, e, A, B, P, active


def embed_layer_2d(img, layer, K, picks, bits, cmode):
    """Returns (stop_pairs, pad_flag)."""
    oi, oj, yo, e, A, B, P, active = _sorted_layer(img, layer, K, picks, cmode)
    cand = np.nonzero(active & ((e <= A) | (e >= B)))[0]
    up = e >= B
    t = np.where(up, e - B, A - e)
    npairs = cand.size // 2
    tn = t.copy()
    pos, L = 0, len(bits)
    pad = 0
    stop = 0
    if L == 0:
        return 0, 0
    for q in range(npairs):
        if pos >= L:
            break
        i1, i2 = cand[2 * q], cand[2 * q + 1]
        t1, t2 = t[i1], t[i2]
        if t1 == 0 and t2 == 0:
            b0 = bits[pos]; pos += 1
            if b0 == 0:
                n1, n2 = 0, 0
            else:
                if pos < L:
                    b1 = bits[pos]; pos += 1
                else:
                    b1 = 0; pad = 1
                n1, n2 = (1, 0) if b1 == 0 else (0, 1)
        elif t1 == 0:
            n1, n2 = bits[pos], t2 + 1; pos += 1
        elif t2 == 0:
            n1, n2 = t1 + 1, bits[pos]; pos += 1
        elif t1 == 1 and t2 == 1:
            n1, n2 = 1, 1
        else:
            n1, n2 = t1 + 1, t2 + 1
        tn[i1], tn[i2] = n1, n2
        stop = q + 1
    if pos < L:
        raise ValueError("insufficient capacity in layer (2D)")
    proc = cand[:2 * stop]
    en = np.where(up, B + tn, A - tn)
    newv = P + en
    if np.any(newv[proc] < 0) or np.any(newv[proc] > 255):
        raise RuntimeError("overflow")
    ch = proc[newv[proc] != yo[proc]]
    img[oi[ch], oj[ch]] = newv[ch].astype(np.uint8)
    return stop, pad


def extract_layer_2d(img, layer, K, picks, stop, pad, cmode):
    oi, oj, yo, e, A, B, P, active = _sorted_layer(img, layer, K, picks, cmode)
    cand = np.nonzero(active & ((e <= A) | (e >= B)))[0]
    up = e >= B
    t = np.where(up, e - B, A - e)
    to = t.copy()
    out = []
    for q in range(stop):
        i1, i2 = cand[2 * q], cand[2 * q + 1]
        u, v = t[i1], t[i2]
        if u <= 1 and v <= 1 and not (u == 1 and v == 1):
            to[i1], to[i2] = 0, 0
            if u == 0 and v == 0:
                out.append(0)
            elif u == 1:
                out += [1, 0]
            else:
                out += [1, 1]
        elif u == 1 and v == 1:
            pass
        elif u <= 1:
            out.append(int(u)); to[i1], to[i2] = 0, v - 1
        elif v <= 1:
            out.append(int(v)); to[i1], to[i2] = u - 1, 0
        else:
            to[i1], to[i2] = u - 1, v - 1
    if pad:
        out = out[:-1]
    proc = cand[:2 * stop]
    eo = np.where(up, B + to, A - to)
    img[oi[proc], oj[proc]] = (P + eo)[proc].astype(np.uint8)
    return out
