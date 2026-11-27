"""CPM-RDH: complexity-adaptive, pairwise-coded, multi-predictor reversible data hiding.
Implementation of the scheme described in the manuscript (Sec. 3). Encoder + blind decoder."""
import zlib
import numpy as np
import numba as nb

K_DEF, R_STRIP, OFFB = 16, 6, 40
NB = 2 * OFFB + 1
FIXED_HDR = 24 + 20 + 6 + 2 * (20 + 3 + 1 + 1)            # 100 bits
PAIRS = [(a, b) for a in range(-12, 13) for b in range(a + 1, min(12, a + 16) + 1)]
PA = np.array([p[0] for p in PAIRS], np.int64)
PB = np.array([p[1] for p in PAIRS], np.int64)
NP = len(PAIRS)                                            # 264
LAMS = [1, 1.15, 1.35, 1.7, 2.2, 3, 5, 10, 30]
FACT = [1.0, 1.15, 1.3, 1.5, 1.8]
IDX_M10 = PAIRS.index((-1, 0))

# ------------------------------------------------------------------ stencil
_G = {1: [(0, -1), (0, 1)], 2: [(-1, 0), (1, 0)],
      3: [(s, 2 * t) for s in (-1, 1) for t in (-1, 1)],
      4: [(2 * s, t) for s in (-1, 1) for t in (-1, 1)],
      5: [(0, -3), (0, 3)], 6: [(-3, 0), (3, 0)]}
ST16 = sorted([o for g in _G.values() for o in g], key=lambda o: np.arctan2(o[0], o[1]))
_d2 = np.array([o[0] ** 2 + o[1] ** 2 for o in ST16])
N12 = np.where(_d2 <= 5)[0]
RH4 = np.where(_d2 == 1)[0]


def feats(img, ii, jj):
    g = lambda di, dj: img[ii + di, jj + dj]
    f = [g(0, -1) + g(0, 1), g(-1, 0) + g(1, 0),
         g(-1, -2) + g(-1, 2) + g(1, -2) + g(1, 2),
         g(-2, -1) + g(-2, 1) + g(2, -1) + g(2, 1),
         g(0, -3) + g(0, 3), g(-3, 0) + g(3, 0)]
    return np.stack(f, 1)


def complexities(img, ii, jj):
    V = np.stack([img[ii + di, jj + dj] for di, dj in ST16], 1)
    v12 = V[:, N12]
    c1 = np.abs(12 * v12 - v12.sum(1, keepdims=True)).sum(1)
    c2 = np.abs(V - np.roll(V, -1, 1)).sum(1)
    v4 = V[:, RH4]
    c3 = np.abs(4 * v4 - v4.sum(1, keepdims=True)).sum(1)
    c4 = np.abs(16 * V - V.sum(1, keepdims=True)).sum(1)
    c5 = c1 + 12 * c2
    return np.stack([c1, c2, c3, c4, c5], 1)


class Geo:
    def __init__(s, H, W):
        s.H, s.W = H, W
        I, J = np.mgrid[3:H - R_STRIP - 3, 3:W - 3]
        m = (I + J) % 2
        s.ii = [I[m == l].astype(np.int64) for l in (0, 1)]
        s.jj = [J[m == l].astype(np.int64) for l in (0, 1)]


# ------------------------------------------------------------------ numba kernels
@nb.njit(cache=True)
def emb1d(e, a, b, act, bits, need):
    n = e.size
    out = e.copy()
    cnt = 0
    stop = 0
    for r in range(n):
        if not act[r]:
            continue
        ek = e[r]
        if ek == a[r] or ek == b[r]:
            m = bits[cnt]
            if ek == a[r]:
                out[r] = ek - m
            else:
                out[r] = ek + m
            cnt += 1
            if cnt == need:
                stop = r + 1
                break
        elif ek < a[r]:
            out[r] = ek - 1
        elif ek > b[r]:
            out[r] = ek + 1
    return out, stop, cnt, 0


@nb.njit(cache=True)
def embpair(e, a, b, act, bits, need):
    n = e.size
    out = e.copy()
    cnt = 0
    stop = 0
    pad = 0
    pend = -1
    s1 = 0
    t1 = 0
    for r in range(n):
        if not act[r]:
            continue
        ek = e[r]
        if ek > a[r] and ek < b[r]:
            continue
        if ek >= b[r]:
            side = 1
            t = ek - b[r]
        else:
            side = 0
            t = a[r] - ek
        if pend < 0:
            pend = r
            s1 = side
            t1 = t
            continue
        t2 = t
        rem = need - cnt
        if t1 == 0 and t2 == 0:
            if bits[cnt] == 0:
                u1 = 0
                u2 = 0
                cnt += 1
            else:
                if rem >= 2:
                    x2 = bits[cnt + 1]
                    cnt += 2
                else:
                    x2 = 0
                    cnt += 1
                    pad = 1
                if x2 == 0:
                    u1 = 1
                    u2 = 0
                else:
                    u1 = 0
                    u2 = 1
        elif t1 == 0:
            m = bits[cnt]
            cnt += 1
            u1 = m
            u2 = t2 + 1
        elif t2 == 0:
            m = bits[cnt]
            cnt += 1
            u1 = t1 + 1
            u2 = m
        elif t1 == 1 and t2 == 1:
            u1 = 1
            u2 = 1
        else:
            u1 = t1 + 1
            u2 = t2 + 1
        if s1 == 1:
            out[pend] = b[pend] + u1
        else:
            out[pend] = a[pend] - u1
        if side == 1:
            out[r] = b[r] + u2
        else:
            out[r] = a[r] - u2
        pend = -1
        if cnt >= need:
            stop = r + 1
            break
    return out, stop, cnt, pad


@nb.njit(cache=True)
def ext1d(e, a, b, act, stop):
    out = e.copy()
    bits = np.empty(stop + 1, np.uint8)
    cnt = 0
    for r in range(stop):
        if not act[r]:
            continue
        ek = e[r]
        if ek == a[r] or ek == a[r] - 1:
            bits[cnt] = a[r] - ek
            out[r] = a[r]
            cnt += 1
        elif ek == b[r] or ek == b[r] + 1:
            bits[cnt] = ek - b[r]
            out[r] = b[r]
            cnt += 1
        elif ek < a[r] - 1:
            out[r] = ek + 1
        elif ek > b[r] + 1:
            out[r] = ek - 1
    return out, bits[:cnt]


@nb.njit(cache=True)
def extpair(e, a, b, act, stop):
    out = e.copy()
    bits = np.empty(2 * stop + 2, np.uint8)
    cnt = 0
    pend = -1
    s1 = 0
    u1 = 0
    for r in range(stop):
        if not act[r]:
            continue
        ek = e[r]
        if ek > a[r] and ek < b[r]:
            continue
        if ek >= b[r]:
            side = 1
            u = ek - b[r]
        else:
            side = 0
            u = a[r] - ek
        if pend < 0:
            pend = r
            s1 = side
            u1 = u
            continue
        u2 = u
        if u1 == 0 and u2 == 0:
            bits[cnt] = 0
            cnt += 1
            t1 = 0
            t2 = 0
        elif u1 == 1 and u2 == 0:
            bits[cnt] = 1
            bits[cnt + 1] = 0
            cnt += 2
            t1 = 0
            t2 = 0
        elif u1 == 0 and u2 == 1:
            bits[cnt] = 1
            bits[cnt + 1] = 1
            cnt += 2
            t1 = 0
            t2 = 0
        elif u1 <= 1 and u2 >= 2:
            bits[cnt] = u1
            cnt += 1
            t1 = 0
            t2 = u2 - 1
        elif u1 >= 2 and u2 <= 1:
            bits[cnt] = u2
            cnt += 1
            t1 = u1 - 1
            t2 = 0
        elif u1 == 1 and u2 == 1:
            t1 = 1
            t2 = 1
        else:
            t1 = u1 - 1
            t2 = u2 - 1
        if s1 == 1:
            out[pend] = b[pend] + t1
        else:
            out[pend] = a[pend] - t1
        if side == 1:
            out[r] = b[r] + t2
        else:
            out[r] = a[r] - t2
        pend = -1
    return out, bits[:cnt]


# ------------------------------------------------------------------ helpers
def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float('inf') if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def _bits(v, n):
    return [(v >> (n - 1 - i)) & 1 for i in range(n)]


def _val(bits, pos, n):
    v = 0
    for i in range(n):
        v = (v << 1) | int(bits[pos + i])
    return v, pos + n


_OPT_SIDE = np.concatenate([[1], np.full(NP, 11), np.full(NP, 83)]).astype(np.float64)


def _prep(img, layer, geo, cfg):
    """Per-layer, per-complexity-measure tables used by the optimiser."""
    ii, jj = geo.ii[layer], geo.jj[layer]
    n = ii.size
    K = cfg.get('K', K_DEF)
    x = img[ii, jj]
    F = feats(img, ii, jj)
    Cx = complexities(img, ii, jj)
    e_rh = x - ((F[:, 0] + F[:, 1] + 2) >> 2)
    cls_rank = (np.arange(n) * K) // n
    bounds = np.searchsorted(cls_rank, np.arange(K + 1))
    qs = [cfg['fixed_measure']] if cfg.get('fixed_measure') is not None else range(5)
    use_ls = cfg.get('ls', True)
    rd = cfg.get('rd_bins', True)
    out = []
    for q in qs:
        order = np.argsort(Cx[:, q], kind='stable')
        cls = np.empty(n, np.int64)
        cls[order] = cls_rank
        Wk = np.zeros((K, 6), np.int64)
        if use_ls:
            for k in range(K):
                idx = order[bounds[k]:bounds[k + 1]]
                if idx.size >= 6:
                    sol = np.linalg.lstsq(F[idx].astype(np.float64), x[idx].astype(np.float64), rcond=None)[0]
                    Wk[k] = np.clip(np.round(sol * 1024), -2048, 2047)
        e_ls = x - (((F * Wk[cls]).sum(1) + 512) >> 10)
        er = [e_rh[order], e_ls[order]]
        hist = np.zeros((K, 2, NB), np.int64)
        for p in range(2):
            c = np.clip(er[p], -OFFB, OFFB) + OFFB
            hist[:, p, :] = np.bincount(cls_rank * NB + c, minlength=K * NB).reshape(K, NB)
        cle = np.cumsum(hist, axis=2)
        ia, ib = PA + OFFB, PB + OFFB
        Cc = hist[:, :, ia] + hist[:, :, ib]
        D = cle[:, :, ia - 1] + (cle[:, :, -1:] - cle[:, :, ib]) + Cc / 2.0
        cap = np.concatenate([np.zeros((K, 1)), Cc.reshape(K, -1)], 1).astype(np.float64)
        dist = np.concatenate([np.zeros((K, 1)), D.reshape(K, -1)], 1)
        allowed = np.ones((K, 1 + 2 * NP), bool)
        if not use_ls:
            allowed[:, 1 + NP:] = False
        if not rd:
            allowed[:] = False
            allowed[:, 1 + IDX_M10] = True
        out.append(dict(q=q, order=order, cls=cls, cls_rank=cls_rank, Wk=Wk, er=er, cap=cap,
                        dist=dist, allowed=allowed, x=x, K=K, n=n))
    return out


def _choose(P, lam, charge):
    J = P['dist'] + 0.5 * _OPT_SIDE[None, :] - lam * (P['cap'] - charge * _OPT_SIDE[None, :])
    J = np.where(P['allowed'], J, np.inf)
    return J.argmin(1)


def _net(P, idx, charge):
    r = np.arange(P['K'])
    return P['cap'][r, idx].sum() - charge * _OPT_SIDE[idx].sum()


def _lam_for(P, target, charge):
    hi = 1e7
    if _net(P, _choose(P, hi, charge), charge) < target:
        return None
    if _net(P, _choose(P, 0.0, charge), charge) >= target:
        return 0.0
    lo = 0.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if _net(P, _choose(P, mid, charge), charge) >= target:
            hi = mid
        else:
            lo = mid
    return hi


def _decode_idx(idx):
    act = idx > 0
    j = np.maximum(idx - 1, 0)
    p = np.where(act, j // NP, 0)
    pr = np.where(act, j % NP, 0)
    return act, p, PA[pr], PB[pr]


def _simulate(P, idx, bits_for, pair):
    act, p, a, b = _decode_idx(idx)
    s = int((1 + act * (10 + 72 * p)).sum())
    bits = bits_for(s)
    need = len(bits)
    cr = P['cls_rank']
    e_r = np.where(p[cr] == 1, P['er'][1], P['er'][0])
    fn = embpair if pair else emb1d
    out, stop, cnt, pad = fn(e_r, a[cr], b[cr], act[cr], bits, need)
    if cnt < need:
        return None
    d = float(((out - e_r) ** 2).sum()) + 0.5 * s
    return dict(dist=d, out=out, e_r=e_r, stop=int(stop), pad=int(pad), s=s, act=act, p=p, a=a, b=b)


def plan_layer(preps, bits_for, base_target, charge, pair, cfg):
    best = None
    for P in preps:
        for f in (FACT if pair else [1.0]):
            lam0 = _lam_for(P, base_target * f, charge)
            if lam0 is None:
                continue
            found = None
            for m in (LAMS if lam0 > 0 else [0]):
                idx = _choose(P, lam0 * m, charge)
                r = _simulate(P, idx, bits_for, pair)
                if r is not None and (found is None or r['dist'] < found['dist']):
                    found = r
            if found is not None:
                if best is None or found['dist'] < best[0]['dist']:
                    best = (found, P)
                break
    return best


def _skip_plan(P, K):
    z = np.zeros(K, bool)
    return dict(dist=0.5 * K, out=None, stop=0, pad=0, s=K, act=z, p=np.zeros(K, np.int64),
                a=np.zeros(K, np.int64), b=np.zeros(K, np.int64))


def _apply(img, geo, layer, r, P):
    ii, jj = geo.ii[layer], geo.jj[layer]
    if r['out'] is None:
        return
    order = P['order']
    xr = P['x'][order] + (r['out'] - r['e_r'])
    img[ii[order], jj[order]] = xr


def layer_cap(preps, charge):
    best = 0
    for P in preps:
        idx = _choose(P, 1e9, charge)
        best = max(best, int(P['cap'][np.arange(P['K']), idx].sum()))
    return best


def _preprocess(cover):
    img0 = cover.astype(np.int64)
    pre = img0.copy()
    pre[pre == 0] = 1
    pre[pre == 255] = 254
    msk = ((pre == 1) | (pre == 254)).ravel()
    orig = img0.ravel()[msk]
    if np.any((img0 == 0) | (img0 == 255)):
        lm = np.packbits(((orig == 0) | (orig == 255)).astype(np.uint8))
        comp = zlib.compress(lm.tobytes(), 9)
        mb = np.unpackbits(np.frombuffer(comp, np.uint8))
    else:
        mb = np.zeros(0, np.uint8)
    return pre, mb


def _write_header(pre_strip_flat, hdr):
    n = len(hdr)
    v = pre_strip_flat.copy()
    v[:n] = (v[:n] & ~1) | np.array(hdr, np.int64)
    return v


def _run(pre, S, strip_lsb, n0, pair, cfg, geo):
    K = cfg.get('K', K_DEF)
    img = pre.copy()
    L0 = len(S)
    B0 = S[:n0]
    plans = []
    # ---- layer 0
    if n0 == 0:
        r0, P0 = _skip_plan(None, K), None
    else:
        preps0 = _prep(img, 0, geo, cfg)
        res = plan_layer(preps0, lambda s: B0, len(B0), 0, pair, cfg)
        if res is None:
            return None
        r0, P0 = res
        _apply(img, geo, 0, r0, P0)
    Srest = S[n0:]
    # ---- layer 1
    bits_for = lambda s: np.concatenate([Srest, strip_lsb[:FIXED_HDR + r0['s'] + s]]).astype(np.uint8)
    base = len(Srest) + FIXED_HDR + r0['s']
    preps1 = _prep(img, 1, geo, cfg)
    res = plan_layer(preps1, bits_for, base, 1, pair, cfg)
    if res is None:
        return None
    r1, P1 = res
    _apply(img, geo, 1, r1, P1)
    hdr_len = FIXED_HDR + r0['s'] + r1['s']
    if hdr_len > len(strip_lsb):
        return None
    return img, [(r0, P0), (r1, P1)], hdr_len


def encode(cover, msg, cfg=None, n0=None, modes=None):
    """Return dict(marked, psnr, mode) or None if the payload does not fit."""
    cfg = cfg or {}
    H, W = cover.shape
    geo = cfg.get('_geo') or Geo(H, W)
    pre, mb = _preprocess(cover)
    msg = np.asarray(msg, np.uint8)
    S = np.concatenate([mb, msg]).astype(np.uint8)
    strip_flat = pre[H - R_STRIP:, :].ravel()
    strip_lsb = (strip_flat & 1).astype(np.uint8)
    if modes is None:
        modes = ['1d', 'pair'] if cfg.get('pairwise', True) else ['1d']
    best = None
    K = cfg.get('K', K_DEF)
    for mode in modes:
        pair = mode == 'pair'
        cands = [n0] if n0 is not None else [min(len(S), (len(S) + 600) // 2), int(len(S) * .7), len(S)]
        res = None
        for c in cands:
            res = _run(pre, S, strip_lsb, c, pair, cfg, geo)
            if res is not None:
                break
        if res is None and n0 is None and not pair:
            cap0 = layer_cap(_prep(pre, 0, geo, cfg), 0)
            for c in (min(len(S), cap0), min(len(S), int(cap0 * .97)), min(len(S), int(cap0 * .9))):
                res = _run(pre, S, strip_lsb, c, pair, cfg, geo)
                if res is not None:
                    break
        if res is None:
            continue
        img, plans, hdr_len = res
        hdr = []
        hdr += _bits(len(msg), 24) + _bits(len(mb) // 8, 20) + _bits(K, 6)
        for (r, P) in plans:
            hdr += _bits(r['stop'], 20) + _bits(P['q'] if P is not None else 0, 3) + [int(pair), r['pad']]
            for k in range(K):
                if not r['act'][k]:
                    hdr += [0]
                    continue
                hdr += [1, int(r['p'][k]), ] + _bits(int(r['a'][k]) + 16, 5) + _bits(int(r['b'][k] - r['a'][k]) - 1, 4)
                if r['p'][k]:
                    for w in P['Wk'][k]:
                        hdr += _bits(int(w) & 0xFFF, 12)
        assert len(hdr) == hdr_len, (len(hdr), hdr_len)
        strip_new = _write_header(strip_flat, hdr)
        img[H - R_STRIP:, :] = strip_new.reshape(R_STRIP, W)
        marked = img.astype(np.uint8)
        pv = psnr(cover, marked)
        if best is None or pv > best['psnr']:
            best = dict(marked=marked, psnr=pv, mode=mode, hdr_len=hdr_len)
    return best


def decode(marked, K_cfg=None):
    H, W = marked.shape
    geo = Geo(H, W)
    img = marked.astype(np.int64)
    strip_flat = img[H - R_STRIP:, :].ravel()
    hb = strip_flat & 1
    pos = 0
    L, pos = _val(hb, pos, 24)
    mbytes, pos = _val(hb, pos, 20)
    K, pos = _val(hb, pos, 6)
    lay = []
    for l in range(2):
        stop, pos = _val(hb, pos, 20)
        q, pos = _val(hb, pos, 3)
        pair, pos = _val(hb, pos, 1)
        pad, pos = _val(hb, pos, 1)
        act = np.zeros(K, bool)
        p = np.zeros(K, np.int64)
        a = np.zeros(K, np.int64)
        b = np.zeros(K, np.int64)
        Wk = np.zeros((K, 6), np.int64)
        for k in range(K):
            f, pos = _val(hb, pos, 1)
            if not f:
                continue
            act[k] = True
            p[k], pos = _val(hb, pos, 1)
            v, pos = _val(hb, pos, 5)
            a[k] = v - 16
            v, pos = _val(hb, pos, 4)
            b[k] = a[k] + v + 1
            if p[k]:
                for i in range(6):
                    w, pos = _val(hb, pos, 12)
                    Wk[k, i] = w - 4096 if w >= 2048 else w
        lay.append(dict(stop=stop, q=q, pair=pair, pad=pad, act=act, p=p, a=a, b=b, Wk=Wk))
    hdr_len = pos
    outbits = [None, None]
    for l in (1, 0):
        d = lay[l]
        ii, jj = geo.ii[l], geo.jj[l]
        n = ii.size
        x = img[ii, jj]
        F = feats(img, ii, jj)
        Cx = complexities(img, ii, jj)[:, d['q']]
        order = np.argsort(Cx, kind='stable')
        cr = (np.arange(n) * K) // n
        cls = np.empty(n, np.int64)
        cls[order] = cr
        e_rh = x - ((F[:, 0] + F[:, 1] + 2) >> 2)
        e_ls = x - (((F * d['Wk'][cls]).sum(1) + 512) >> 10)
        e_r = np.where(d['p'][cr] == 1, e_ls[order], e_rh[order])
        fn = extpair if d['pair'] else ext1d
        eo, bits = fn(e_r, d['a'][cr], d['b'][cr], d['act'][cr], d['stop'])
        if d['pad']:
            bits = bits[:-1]
        outbits[l] = bits
        img[ii[order], jj[order]] = x[order] + (eo - e_r)
    T = np.concatenate([outbits[0], outbits[1]])
    nm = 8 * mbytes
    mapb, msg, lsb = T[:nm], T[nm:nm + L], T[nm + L:]
    assert len(lsb) == hdr_len, (len(lsb), hdr_len)
    sf = img[H - R_STRIP:, :].ravel().copy()
    sf[:hdr_len] = (sf[:hdr_len] & ~1) | lsb.astype(np.int64)
    img[H - R_STRIP:, :] = sf.reshape(R_STRIP, W)
    if mbytes:
        lm = np.unpackbits(np.frombuffer(zlib.decompress(np.packbits(mapb).tobytes()), np.uint8))
        flat = img.ravel()
        msk = np.where((flat == 1) | (flat == 254))[0]
        lm = lm[:msk.size]
        flat[msk[lm == 1]] = np.where(flat[msk[lm == 1]] == 1, 0, 255)
        img = flat.reshape(H, W)
    return msg.astype(np.uint8), img.astype(np.uint8)


# ------------------------------------------------------------------ capacity
def max_capacity(cover, cfg=None, seed=0):
    """Largest payload the single-pass codec carries (1-D mode); returns (L, encode result)."""
    cfg = dict(cfg or {})
    H, W = cover.shape
    geo = cfg.get('_geo') or Geo(H, W)
    cfg['_geo'] = geo
    pre, mb = _preprocess(cover)
    preps0 = _prep(pre, 0, geo, cfg)
    cap0 = layer_cap(preps0, 0)
    est = None
    rng = np.random.default_rng(seed)
    # rough upper bound: cap0 + cap1 (layer 1 on cover) - header - map
    preps1 = _prep(pre, 1, geo, cfg)
    cap1 = layer_cap(preps1, 1)
    est = cap0 + cap1 - FIXED_HDR - len(mb) - 80 * 16
    for step in range(60):
        L = max(est, 0)
        msg = rng.integers(0, 2, L)
        n0 = min(cap0, L + len(mb))
        r = encode(cover, msg, cfg, n0=n0, modes=['1d'])
        if r is not None:
            return L, r
        est = int(L * 0.998) - 20
    return 0, None
