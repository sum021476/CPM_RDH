"""
Re-implementations of two published PEE baselines for an identical-input
comparison with the proposed CPM-RDH scheme.

1. Li et al. 2015, multiple histogram modification (MHM)
   X. Li, W. Zhang, X. Gui, B. Yang, "Efficient reversible data hiding based
   on multiple histograms modification", IEEE Trans. Inf. Forensics Secur.
   10(9), 2016-2027, 2015.
   As described in Shen et al. arXiv:2308.15211 Sec. II-B: checkerboard
   double-layer embedding, rhombus-mean predictor, complexity Eq. (8),
   M=16 quantile complexity classes, one pair of expansion bins per class
   histogram chosen to minimise expected distortion s.t. capacity.

2. Shen, Zheng & Li 2023, dual-predictor 2D-DPEH + MHM
   arXiv:2308.15211, Sec. III (multiple 2D-DPEH variant behind Tables II-IV):
   as MHM, but each pixel also gets a second, nonlinear full-enclosing
   rhombus prediction (Eq. 23); histograms are split additionally by the
   diagonal b = e^II - e^I; lines with total height < H=20 are invalid;
   candidate expansion bins are occupied bins with e^I in [-14, 14]
   (including one-sided options); bin pairs are chosen by exact grouped-
   knapsack DP minimising ED = EC/2 + shifted-pixel count subject to
   EC >= EC_exp (Eqs. 26-37, Algorithms 1-2).

Documented interpretation choices where Shen et al. are ambiguous/silent
(see shen2023_notes.md Sec. 12):
  * Blue layer (parity (i+j) even) embedded first (their Table IV).
  * Embeddable rows/cols 1..H-3 / 1..W-3 (their Fig. 2/3 context), except
    rows H-12..H-1 are additionally reserved (6 per layer) so the auxiliary-information
    rows never enter any prediction/complexity context (the paper stores
    aux in the last two rows but its context reaches them; reserving them
    is required for exact reversibility and costs <1% of pixels).
  * Eq. (23) has no "otherwise" case: cases are tested top-to-bottom and
    uncovered pixels fall back to predictor I (so b=0).  I1/I2 (Eq. 22)
    are computed as printed (signed sums) on the current layer image with
    edge replication at borders, and are stored in the auxiliary block
    (2 x 32-bit floats) so the decoder uses identical values; the paper
    does not list them as aux but also does not say how the decoder
    recomputes them.
  * Objective: DP minimises ED = EC/2 + shifted (their Sec. III-C.1
    candidate costs), not the ED/EC ratio of Eq. (32).
  * Side information is really serialised (thresholds, selected-bin list,
    N_end, overflow location map, I1/I2 for Shen), LZMA-compressed,
    charged against capacity (EC_exp = payload share + aux bits, iterated
    to a fixed point) and carried by LSB replacement in the reserved
    bottom rows; displaced LSBs are embedded through the PEE bins after
    the secret share, exactly as in Sec. III-D.  The paper's exact aux
    encoding is unspecified, so the bit count is ours, but the charging
    principle and carriage are theirs.
  * Early stopping: pixels are processed in raster order until secret
    share + displaced LSBs are embedded (N_end mechanism, Sec. III-D);
    remaining pixels are untouched.  DP/histograms use all layer pixels.
  * Overflow: pixels valued 0/255 are pre-shifted to 1/254 before layer 1
    and recorded in a location map (compressed into aux), restored after
    extraction (inferred from Sec. III-E).
  * Payload split: first layer carries ceil(P/2), second floor(P/2)
    ("each takes half of the capacity").

Extraction is exact: every reported run is verified bit-for-bit
(payload and recovered cover) by the experiment driver.
"""
import lzma
import zlib
import struct
import numpy as np

M_CLASSES = 16
H_INVALID = 20
BIN_RANGE = 14
DELTA = 2000
RESERVED_ROWS = 12         # bottom rows: aux LSB carriage, never context
INF_BIN = 10 ** 6

# context offsets (Fig. 3 of Shen et al.)
V_OFF = [(-1, 0), (0, -1), (1, 0), (0, 1)]            # v1..v4
U_OFF = {1: (-1, 2), 2: (0, 2), 3: (1, -1), 4: (1, 1), 5: (1, 2),
         6: (2, -1), 7: (2, 0), 8: (2, 1), 9: (2, 2)}


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


# ------------------------------------------------------------------ context
def layer_coords(H, W, parity):
    ii, jj = np.mgrid[1:H - RESERVED_ROWS - 2, 1:W - 2]
    m = ((ii + jj) & 1) == parity
    return ii[m].ravel(), jj[m].ravel()


def context(img, ii, jj):
    I = img.astype(np.int64)
    v = [I[ii + di, jj + dj] for di, dj in V_OFF]
    u = {k: I[ii + di, jj + dj] for k, (di, dj) in U_OFF.items()}
    return v, u


def predict_I(v):
    return -((-sum(v)) // 4)          # ceil(mean)


def edge_intensities(img):
    """Eq. (22) as printed: signed sums, edge replication at borders."""
    x = np.pad(img.astype(np.float64), 1, mode="edge")
    c = x[1:-1, 1:-1]
    right = x[:-2, 2:] + x[1:-1, 2:] + x[2:, 2:]
    left = x[:-2, :-2] + x[1:-1, :-2] + x[2:, :-2]
    top = x[:-2, :-2] + x[:-2, 1:-1] + x[:-2, 2:]
    bottom = x[2:, :-2] + x[2:, 1:-1] + x[2:, 2:]
    n = img.size
    return float((right - left).sum() / n), float((top - bottom).sum() / n)


def predict_II(v, I1, I2, fallback):
    """Eq. (23) full-enclosing nonlinear rhombus; fallback where undefined."""
    v1, v2, v3, v4 = v
    out = fallback.copy()
    done = np.zeros(v1.shape, bool)

    def put(mask, val):
        m = mask & ~done
        out[m] = val[m]
        done[m] = True

    def ceil2(a):
        return -((-a) // 2)

    put(np.minimum(v1, v2) >= np.maximum(v3, v4),
        ceil2(np.maximum(v1, v2) + np.minimum(v3, v4)))
    put(np.minimum(v2, v3) >= np.maximum(v1, v4),
        ceil2(np.maximum(v2, v3) + np.minimum(v1, v4)))
    put(np.minimum(v3, v4) >= np.maximum(v1, v2),
        ceil2(np.maximum(v3, v4) + np.minimum(v1, v2)))
    put(np.minimum(v1, v4) >= np.maximum(v2, v3),
        ceil2(np.maximum(v1, v4) + np.minimum(v2, v3)))
    if I1 >= I2:
        put(np.minimum(v1, v3) >= np.maximum(v2, v4), ceil2(v1 + v3))
    else:
        put(np.minimum(v2, v4) >= np.maximum(v1, v3), ceil2(v2 + v4))
    return out, done


def complexity(v, u, xhat):
    """Eq. (8): 19 absolute-difference terms."""
    v1, v2, v3, v4 = v
    return (np.abs(v1 - xhat) + np.abs(v2 - xhat) + np.abs(v3 - xhat)
            + np.abs(v4 - xhat)
            + np.abs(u[3] - v3) + np.abs(v3 - u[4]) + np.abs(u[4] - u[5])
            + np.abs(u[6] - u[7]) + np.abs(u[7] - u[8])
            + np.abs(u[8] - u[9]) + np.abs(v2 - u[3]) + np.abs(u[3] - u[6])
            + np.abs(v3 - u[7]) + np.abs(v4 - u[4]) + np.abs(u[4] - u[8])
            + np.abs(u[1] - u[2]) + np.abs(u[2] - u[5])
            + np.abs(u[5] - u[9]) + np.abs(v4 - u[2]))


def thresholds_of(n, M=M_CLASSES):
    """Eq. (9): smallest th with CDF(th) >= (i+1)/M."""
    s = np.sort(n)
    N = s.size
    th = []
    for i in range(M - 1):
        k = int(np.ceil((i + 1) / M * N)) - 1
        th.append(int(s[min(max(k, 0), N - 1)]))
    return th


def classes(n, th):
    # V0=[0,s0], V1=[s0+1,s1], ... : class = #{s_i < n}
    return np.sum(n[:, None] > np.asarray(th)[None, :], axis=1)


# ------------------------------------------------------------- DP bin choice
def group_candidates(counts, symmetric=False):
    """counts: dict e->height for one histogram line/class.
    Returns Pareto-pruned list of (ec, ed2, p, q); ed2 = 2*ED."""
    es = sorted(e for e in counts if -BIN_RANGE <= e <= BIN_RANGE
                and counts[e] > 0)
    if not es:
        return []
    # suffix/prefix shifted counts over the whole line
    all_e = sorted(counts)
    pref = {}
    run = 0
    for e in all_e:
        pref[e] = run
        run += counts[e]
    total = run
    suff = {e: total - pref[e] - counts[e] for e in all_e}
    opts = []
    if symmetric:
        for b in range(0, 8):
            a = -b - 1
            ec = counts.get(a, 0) + counts.get(b, 0)
            if ec:
                shifted = sum(c for e, c in counts.items() if e < a or e > b)
                opts.append((ec, ec + 2 * shifted, a, b))
        return opts
    for e in es:
        opts.append((counts[e], counts[e] + 2 * pref[e], e, INF_BIN))
        opts.append((counts[e], counts[e] + 2 * suff[e], -INF_BIN, e))
        for f in es:
            if f > e:
                ec = counts[e] + counts[f]
                opts.append((ec, ec + 2 * (pref[e] + suff[f]), e, f))
    # Pareto prune: for increasing ec keep strictly decreasing ed2 minima
    opts.sort(key=lambda o: (o[0], o[1]))
    best_for_ec = []
    for o in opts:
        if best_for_ec and best_for_ec[-1][0] == o[0]:
            continue
        best_for_ec.append(o)
    pruned, best_ed = [], None
    for o in reversed(best_for_ec):
        if best_ed is None or o[1] < best_ed:
            pruned.append(o)
            best_ed = o[1]
    return list(reversed(pruned))


def dp_choose(groups, ec_exp, delta=DELTA, penalty_ed2=0):
    """groups: list of candidate lists. Exact grouped knapsack:
    minimise total ed2 subject to total ec in [ec_exp, ec_exp+delta].
    Returns (chosen list of option-or-None per group, total_ec, total_ed2)
    or None if capacity unreachable."""
    cap = ec_exp + delta
    BIG = np.int64(4e14)
    dp = np.full(cap + 1, BIG, np.int64)
    dp[0] = 0
    decisions = []
    for cands in groups:
        ndp = dp.copy()
        choice = np.full(cap + 1, -1, np.int32)
        for k, (ec, ed2, p, q) in enumerate(cands):
            if ec > cap:
                # a single option larger than cap: only usable truncated
                # state ec'=cap is not exact; skip (other options exist)
                continue
            cand = dp[:cap + 1 - ec] + ed2 + penalty_ed2
            tgt = ndp[ec:]
            better = cand < tgt
            if better.any():
                tgt[better] = cand[better]
                ch = choice[ec:]
                ch[better] = k
        decisions.append(choice)
        dp = ndp
    lo = ec_exp
    seg = dp[lo:cap + 1]
    if seg.min() >= BIG // 2:
        return None
    j = lo + int(np.argmin(seg))
    total_ec = j
    total_ed2 = None  # filled after backtrack (penalty excluded)
    chosen = [None] * len(groups)
    for gi in range(len(groups) - 1, -1, -1):
        k = decisions[gi][j]
        if k >= 0:
            chosen[gi] = groups[gi][k]
            j -= groups[gi][k][0]
    assert j == 0
    total_ed2 = sum(c[1] for c in chosen if c)
    return chosen, total_ec, total_ed2


# ------------------------------------------------------------------ aux I/O
def _pack_bits(bits):
    bits = list(bits)
    while len(bits) % 8:
        bits.append(0)
    out = bytearray()
    for i in range(0, len(bits), 8):
        b = 0
        for x in bits[i:i + 8]:
            b = (b << 1) | int(x)
        out.append(b)
    return bytes(out)


def _bits_of(data):
    return [(byte >> (7 - i)) & 1 for byte in data for i in range(8)]


def _varint_bits(v):
    # Elias gamma-ish: unary length + value; v>=0
    v = int(v) + 1
    n = v.bit_length()
    return [0] * (n - 1) + [1] + [(v >> (n - 2 - i)) & 1
                                  for i in range(n - 1)] if n > 1 else [1]


class BitReader:
    def __init__(self, bits):
        self.b, self.p = bits, 0

    def read(self, n):
        v = 0
        for _ in range(n):
            v = (v << 1) | self.b[self.p]
            self.p += 1
        return v

    def varint(self):
        n = 1
        while self.read(1) == 0:
            n += 1
        return (1 << (n - 1)) + (self.read(n - 1) if n > 1 else 0) - 1


def _leb128(v):
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _read_leb128(data, pos):
    v, shift = 0, 0
    while True:
        b = data[pos]
        pos += 1
        v |= (b & 0x7F) << shift
        if not b & 0x80:
            return v, pos
        shift += 7


def serialise_aux(th, selected, n_end, locmap_bits, extra_floats=()):
    """Compact byte-oriented aux encoding, LZMA/zlib/raw whichever is
    smallest (1 flag bit prefix in the returned bit list is implicit in
    the first byte).  Selected bins are stored as a (t, b) bitmap plus
    5-bit p/q codes in bitmap order."""
    raw = bytearray()
    prev = 0
    for s_ in th:
        raw += _leb128(s_ - prev)
        prev = s_
    raw += _leb128(n_end)
    lm = _pack_bits(locmap_bits)
    raw += _leb128(len(locmap_bits)) + lm
    for f in extra_floats:
        raw += struct.pack("<f", f)
    if selected:
        bmin = min(b for _, b, _, _ in selected)
        bmax = max(b for _, b, _, _ in selected)
    else:
        bmin, bmax = 0, -1
    raw += _leb128(bmin + 64) + _leb128(bmax - bmin + 1)
    width = max(0, bmax - bmin + 1)
    bitmap = [0] * (M_CLASSES * width)
    ordered = []
    sel = {(t, b): (p, q) for t, b, p, q in selected}
    for t in range(M_CLASSES):
        for bi in range(width):
            pq = sel.get((t, bmin + bi))
            if pq:
                bitmap[t * width + bi] = 1
                ordered.append(pq)
    raw += _pack_bits(bitmap)
    codes = []
    for p, q in ordered:
        for val in (p, q):
            code = 0 if val == -INF_BIN else 30 if val == INF_BIN \
                else val + BIN_RANGE + 1
            codes += [(code >> (4 - i)) & 1 for i in range(5)]
    raw += _pack_bits(codes)
    raw = bytes(raw)
    cands = [(0, raw), (1, zlib.compress(raw, 9)),
             (2, lzma.compress(raw, preset=9))]
    flag, comp = min(cands, key=lambda c: len(c[1]))
    return _bits_of(bytes([flag]) + comp)


def deserialise_aux(bits, M=M_CLASSES, n_floats=0):
    data = _pack_bits(bits)
    flag, comp = data[0], data[1:]
    raw = comp if flag == 0 else zlib.decompress(comp) if flag == 1 \
        else lzma.decompress(comp)
    pos = 0
    th, prev = [], 0
    for _ in range(M - 1):
        d, pos = _read_leb128(raw, pos)
        prev += d
        th.append(prev)
    n_end, pos = _read_leb128(raw, pos)
    lm_len, pos = _read_leb128(raw, pos)
    lm_bytes = (lm_len + 7) // 8
    locmap = _bits_of(raw[pos:pos + lm_bytes])[:lm_len]
    pos += lm_bytes
    floats = []
    for _ in range(n_floats):
        floats.append(struct.unpack("<f", raw[pos:pos + 4])[0])
        pos += 4
    bmin64, pos = _read_leb128(raw, pos)
    bmin = bmin64 - 64
    width, pos = _read_leb128(raw, pos)
    bm_bytes = (M * width + 7) // 8
    bitmap = _bits_of(raw[pos:pos + bm_bytes])[:M * width]
    pos += bm_bytes
    selected = []
    br = BitReader(_bits_of(raw[pos:]))
    for t in range(M):
        for bi in range(width):
            if bitmap[t * width + bi]:
                pq = []
                for _ in range(2):
                    code = br.read(5)
                    pq.append(-INF_BIN if code == 0 else
                              INF_BIN if code == 30
                              else code - BIN_RANGE - 1)
                selected.append((t, bmin + bi, pq[0], pq[1]))
    return th, selected, n_end, locmap, floats


# ------------------------------------------------------------------- layers
def layer_data(img, parity, dual, I1I2=None):
    ii, jj = layer_coords(img.shape[0], img.shape[1], parity)
    v, u = context(img, ii, jj)
    x = img[ii, jj].astype(np.int64)
    xhatI = predict_I(v)
    eI = x - xhatI
    if dual:
        if I1I2 is None:
            I1I2 = edge_intensities(img)
        xhatII, covered = predict_II(v, I1I2[0], I1I2[1], xhatI)
        b = xhatI - xhatII
    else:
        b = np.zeros_like(eI)
        covered = np.ones_like(eI, bool)
    n = complexity(v, u, xhatI)
    return dict(ii=ii, jj=jj, x=x, xhatI=xhatI, eI=eI, b=b, n=n,
                I1I2=I1I2, covered=covered)


def build_groups(d, th, dual, symmetric=False):
    """Returns (group_keys, candidate lists). Key = (t, b)."""
    t = classes(d["n"], th)
    keys = {}
    for idx in range(d["x"].size):
        key = (int(t[idx]), int(d["b"][idx]) if dual else 0)
        keys.setdefault(key, []).append(idx)
    group_keys, cand_lists = [], []
    for key in sorted(keys):
        idxs = keys[key]
        if dual and len(idxs) < H_INVALID:
            continue                      # invalid line: untouched
        counts = {}
        for e in d["eI"][idxs]:
            counts[int(e)] = counts.get(int(e), 0) + 1
        cands = group_candidates(counts, symmetric)
        if cands:
            group_keys.append(key)
            cand_lists.append(cands)
    return t, group_keys, cand_lists


def embed_layer(img, parity, share_bits, dual, locmap_bits, charge_aux=True, symmetric=False, penalty_ed2=0, write_aux=True):
    """Embed share_bits in one checkerboard layer of img (modified copy
    returned). Aux carried in reserved bottom rows (layer parity picks the
    row pair). Returns (stego, info)."""
    H, W = img.shape
    d = layer_data(img, parity, dual)
    th = thresholds_of(d["n"])
    t, group_keys, cand_lists = build_groups(d, th, dual, symmetric)

    aux_guess = 800
    best_cand = None
    for _ in range(14):
        ec_exp = len(share_bits) + (20 + aux_guess if charge_aux else 0)
        res = dp_choose(cand_lists, ec_exp, penalty_ed2=penalty_ed2)
        if res is None:
            raise ValueError("payload exceeds capacity")
        chosen, total_ec, total_ed2 = res
        selected = [(group_keys[g][0], group_keys[g][1],
                     chosen[g][2], chosen[g][3])
                    for g in range(len(group_keys)) if chosen[g]]
        # simulate embedding to find N_end (depends on aux length)
        stream_len = len(share_bits) + (20 + aux_guess if charge_aux else 0)
        n_end, _ = _simulate(d, t, selected, stream_len, dual)
        aux = serialise_aux(th, selected, n_end, locmap_bits,
                            d["I1I2"] if dual else ())
        if len(aux) <= aux_guess:
            if best_cand is None or aux_guess < best_cand[0]:
                best_cand = (aux_guess, selected, n_end, aux,
                             total_ec, total_ed2)
            if aux_guess - len(aux) < 32:
                break
            aux_guess = len(aux)
        else:
            aux_guess = len(aux)
    if best_cand is None:
        raise RuntimeError("aux fixed point did not converge")
    aux_guess, selected, n_end, aux, total_ec, total_ed2 = best_cand
    stream_len = len(share_bits) + (20 + aux_guess if charge_aux else 0)

    # displaced LSBs of the aux strip
    strip_rows = list(range(H - RESERVED_ROWS + 6 * parity,
                            H - RESERVED_ROWS + 6 * parity + 6))
    strip = img[strip_rows, :].ravel()
    if write_aux and len(aux) + 20 > strip.size:
        raise ValueError(f"aux {len(aux)} bits exceeds strip {strip.size}")
    saved = (strip[:20 + len(aux)] & 1).tolist()
    # stream = share + saved LSBs (padded to stream_len with zeros)
    stream = list(share_bits) + (saved if charge_aux else [])
    stream += [0] * max(0, stream_len - len(stream))
    stego = img.copy()
    n_end2, used = _apply(stego, d, t, selected, stream, dual)
    assert used == len(stream) and n_end2 == n_end, (used, n_end2, n_end)
    # write aux: 20-bit length + aux bits into strip LSBs
    header = [(len(aux) >> (19 - i)) & 1 for i in range(20)]
    if write_aux:
        s = stego[strip_rows, :].ravel().copy()
        s[:20 + len(aux)] = (s[:20 + len(aux)] & 0xFE) | \
            np.array(header + aux, np.uint8)
        stego[strip_rows, :] = s.reshape(6, W)
    info = dict(aux_bits=len(aux), ec=total_ec, ed2=total_ed2,
                n_end=n_end, n_selected=len(selected),
                thresholds=th, covered=float(d["covered"].mean()))
    return stego, info


def _bin_map(selected):
    return {(t, b): (p, q) for t, b, p, q in selected}


def _simulate(d, t, selected, stream_len, dual):
    """Raster scan: how many pixels processed to embed stream_len bits."""
    bins = _bin_map(selected)
    used = 0
    for idx in range(d["x"].size):
        if used >= stream_len:
            return idx, used
        pq = bins.get((int(t[idx]), int(d["b"][idx]) if dual else 0))
        if pq is None:
            continue
        p, q = pq
        e = d["eI"][idx]
        if e == p or e == q:
            used += 1
    if used < stream_len:
        raise ValueError("insufficient expansion slots in scan")
    return d["x"].size, used


def _apply(stego, d, t, selected, stream, dual):
    bins = _bin_map(selected)
    used = 0
    ii, jj, x, eI = d["ii"], d["jj"], d["x"], d["eI"]
    for idx in range(x.size):
        if used >= len(stream):
            return idx, used
        pq = bins.get((int(t[idx]), int(d["b"][idx]) if dual else 0))
        if pq is None:
            continue
        p, q = pq
        e = eI[idx]
        if p < e < q:
            continue
        elif e == q:
            stego[ii[idx], jj[idx]] = x[idx] + stream[used]
            used += 1
        elif e == p:
            stego[ii[idx], jj[idx]] = x[idx] - stream[used]
            used += 1
        elif e > q:
            stego[ii[idx], jj[idx]] = x[idx] + 1
        else:  # e < p
            stego[ii[idx], jj[idx]] = x[idx] - 1
    return x.size, used


def extract_layer(img, parity, share_len, dual):
    """Reverse of embed_layer. Returns (restored img, share bits, locmap)."""
    H, W = img.shape
    strip_rows = list(range(H - RESERVED_ROWS + 6 * parity,
                            H - RESERVED_ROWS + 6 * parity + 6))
    strip = img[strip_rows, :].ravel()
    sbits = (strip & 1).tolist()
    aux_len = 0
    for bit in sbits[:20]:
        aux_len = (aux_len << 1) | bit
    aux = sbits[20:20 + aux_len]
    th, selected, n_end, locmap, floats = deserialise_aux(
        aux, n_floats=2 if dual else 0)
    bins = _bin_map(selected)
    out = img.copy()
    ii, jj = layer_coords(H, W, parity)
    extracted_rev = []          # bits in reverse-scan order
    th_arr = list(th)
    I1 = floats[0] if dual else 0.0
    I2 = floats[1] if dual else 0.0
    a = out.astype(np.int64)
    for idx in range(n_end - 1, -1, -1):
        i, j = int(ii[idx]), int(jj[idx])
        v1, v2, v3, v4 = a[i-1, j], a[i, j-1], a[i+1, j], a[i, j+1]
        xhatI = -((-(v1 + v2 + v3 + v4)) // 4)
        if dual:
            # Eq. (23), top-to-bottom, fallback xhatI
            xhatII = xhatI
            if min(v1, v2) >= max(v3, v4):
                xhatII = -((-(max(v1, v2) + min(v3, v4))) // 2)
            elif min(v2, v3) >= max(v1, v4):
                xhatII = -((-(max(v2, v3) + min(v1, v4))) // 2)
            elif min(v3, v4) >= max(v1, v2):
                xhatII = -((-(max(v3, v4) + min(v1, v2))) // 2)
            elif min(v1, v4) >= max(v2, v3):
                xhatII = -((-(max(v1, v4) + min(v2, v3))) // 2)
            elif I1 >= I2 and min(v1, v3) >= max(v2, v4):
                xhatII = -((-(v1 + v3)) // 2)
            elif I1 < I2 and min(v2, v4) >= max(v1, v3):
                xhatII = -((-(v2 + v4)) // 2)
            b = int(xhatI - xhatII)
        else:
            b = 0
        u1, u2 = a[i-1, j+2], a[i, j+2]
        u3, u4, u5 = a[i+1, j-1], a[i+1, j+1], a[i+1, j+2]
        u6, u7, u8, u9 = a[i+2, j-1], a[i+2, j], a[i+2, j+1], a[i+2, j+2]
        n = (abs(v1-xhatI) + abs(v2-xhatI) + abs(v3-xhatI) + abs(v4-xhatI)
             + abs(u3-v3) + abs(v3-u4) + abs(u4-u5) + abs(u6-u7)
             + abs(u7-u8) + abs(u8-u9) + abs(v2-u3) + abs(u3-u6)
             + abs(v3-u7) + abs(v4-u4) + abs(u4-u8) + abs(u1-u2)
             + abs(u2-u5) + abs(u5-u9) + abs(v4-u2))
        t = sum(1 for s_ in th_arr if n > s_)
        pq = bins.get((t, b))
        if pq is None:
            continue
        p, q = pq
        e = int(a[i, j]) - int(xhatI)
        if p <= e <= q:
            if e == p or e == q:
                extracted_rev.append(0)
        elif e > q:
            if e == q + 1:
                extracted_rev.append(1)
            a[i, j] = xhatI + e - 1
        else:
            if e == p - 1:
                extracted_rev.append(1)
            a[i, j] = xhatI + e + 1
    out = a.astype(np.uint8)
    stream = extracted_rev[::-1]
    share = stream[:share_len]
    saved = stream[share_len:share_len + 20 + aux_len]
    assert len(saved) == 20 + aux_len, (len(stream), share_len, aux_len)
    s = out[strip_rows, :].ravel().copy()
    s[:20 + aux_len] = (s[:20 + aux_len] & 0xFE) | \
        np.array(saved, np.uint8)
    out[strip_rows, :] = s.reshape(6, W)
    return out, share, locmap


# -------------------------------------------------------------------- whole
def _preprocess(cover):
    img = cover.copy()
    loc = np.zeros(img.shape, bool)
    loc |= img == 0
    loc |= img == 255
    img[img == 0] = 1
    img[img == 255] = 254
    # location map as compressed bit list (zlib via lzma on packed bits)
    if not loc.any():
        return img, [], loc
    pos = np.nonzero(loc.ravel())[0]
    bits = _varint_bits(len(pos))
    prev = 0
    for p in pos:
        bits += _varint_bits(int(p) - prev)
        prev = int(p)
    raw = np.packbits(loc.ravel()).tobytes()
    comp_bits = _bits_of(zlib.compress(raw, 9))
    return img, ([0] + bits if len(bits) + 1 <= len(comp_bits) + 1
                 else [1] + comp_bits), loc


def _postprocess(img, locmap_bits):
    if not locmap_bits:
        return img.copy()
    if locmap_bits[0] == 0:
        br = BitReader(locmap_bits[1:])
        loc = np.zeros(img.size, bool)
        prev = 0
        for _ in range(br.varint()):
            prev += br.varint()
            loc[prev] = True
        loc = loc.reshape(img.shape)
    else:
        raw = zlib.decompress(_pack_bits(locmap_bits[1:]))
        loc = np.unpackbits(np.frombuffer(raw, np.uint8))[:img.size] \
            .reshape(img.shape).astype(bool)
    out = img.copy()
    out[loc & (out == 1)] = 0
    out[loc & (out == 254)] = 255
    return out


def embed(cover, msg_bits, dual, charge_aux=True, symmetric=False, penalty_ed2=None, write_aux=True):
    """Returns (stego, info). Net payload = len(msg_bits); all side
    information is charged inside."""
    cover = np.asarray(cover, np.uint8)
    msg = [int(b) for b in msg_bits]
    img, locmap_bits, _ = _preprocess(cover)
    n1 = (len(msg) + 1) // 2
    if penalty_ed2 is None:
        penalty_ed2 = 40 if dual else 0
    img, info1 = embed_layer(img, 0, msg[:n1], dual, locmap_bits, charge_aux, symmetric, penalty_ed2, write_aux)
    img, info2 = embed_layer(img, 1, msg[n1:], dual, [], charge_aux, symmetric, penalty_ed2, write_aux)
    return img, dict(layer1=info1, layer2=info2)


def extract(stego, msg_len, dual):
    n1 = (msg_len + 1) // 2
    img, share2, _ = extract_layer(stego, 1, msg_len - n1, dual)
    img, share1, locmap = extract_layer(img, 0, n1, dual)
    cover = _postprocess(img, locmap)
    return cover, share1 + share2
