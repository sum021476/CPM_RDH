"""Experiment harness: reproduces Tables 4-6 and 8 and Figs 3-4 of the CPM-RDH manuscript. Table 7 uses literature-reported comparison values."""
import os, json, time, numpy as np, cv2, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim
import cpm_rdh as C
import nguyen2026_baseline as NG

IMG_DIR = 'imgs/standard_test_images/'
MAIN = dict(Airplane='jetplane.tif', Mandrill='baboon.png', Peppers='peppers_gray.tif', Boat='boat.png',
            House='house.tif', Lena='lena_gray_512.tif', Barbara='barbara.bmp', Lake='lake.tif',
            Cameraman='cameraman.tif', Pirate='pirate.tif')
EXTRA = {'Living room': 'livingroom.tif', 'Walk bridge': 'walkbridge.tif',
         'Woman (blonde)': 'woman_blonde.tif', 'Woman (dark hair)': 'woman_darkhair.tif'}
PUB = dict(Airplane=58.62, Mandrill=49.96, Peppers=54.83, Boat=54.96, House=65.33, Lena=57.07,
           Barbara=54.92, Lake=54.39, Cameraman=61.44)          # values printed in Nguyen [13]
OUT = os.environ.get('CPM_OUT', 'results'); os.makedirs(OUT, exist_ok=True)
CACHE = os.path.join(OUT, 'cache.json')
_cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}


def cached(key, fn):
    if key not in _cache:
        _cache[key] = fn()
        json.dump(_cache, open(CACHE, 'w'))
    return _cache[key]


def load(name, d=None):
    d = d or {**MAIN, **EXTRA}
    return cv2.imread(IMG_DIR + d[name], cv2.IMREAD_GRAYSCALE)


def msg(L, seed): return np.random.default_rng(1000 + seed).integers(0, 2, L)


def prop(im, L, seed, cfg=None, check=True):
    m = msg(L, seed)
    r = C.encode(im, m, cfg)
    if r is None: return None
    if check:
        mm, rec = C.decode(r['marked'])
        assert np.array_equal(mm, m) and np.array_equal(rec, im), 'NOT REVERSIBLE'
    return dict(psnr=float(r['psnr']), ssim=float(ssim(im, r['marked'], data_range=255)), mode=r['mode'])


def base(im, L, seed):
    b = NG.best_embed(im, msg(L, seed))
    if b is None: return None
    return dict(psnr=float(b[0]), ssim=float(ssim(im, b[1], data_range=255)))


def table4(nmsg=5):
    rows = []
    for n in MAIN:
        im = load(n); row = dict(Image=n)
        for L in (10000, 20000):
            P = cached(f't4|{n}|{L}|P|{nmsg}', lambda: [prop(im, L, s) for s in range(nmsg)])
            B = cached(f't4|{n}|{L}|B|{nmsg}', lambda: [base(im, L, s) for s in range(nmsg)])
            row[f'Prop {L}'] = np.mean([p['psnr'] for p in P]); row[f'Prop std {L}'] = np.std([p['psnr'] for p in P])
            ok = [b for b in B if b]
            row[f'Nguyen {L}'] = np.mean([b['psnr'] for b in ok]) if len(ok) == len(B) else np.nan
            row[f'SSIM P {L}'] = np.mean([p['ssim'] for p in P])
            row[f'SSIM N {L}'] = np.mean([b['ssim'] for b in ok]) if len(ok) == len(B) else np.nan
        row['Pub 10000'] = PUB.get(n, np.nan); rows.append(row)
    df = pd.DataFrame(rows).set_index('Image')
    df.loc['Mean'] = df.mean(numeric_only=True)
    df.to_csv(f'{OUT}/table4.csv'); return df


def table5(nmsg=2):
    rows = []
    for n in EXTRA:
        im = load(n); row = dict(Image=n)
        for L in (10000, 20000):
            P = cached(f't5|{n}|{L}|P', lambda: [prop(im, L, s) for s in range(nmsg)])
            B = cached(f't5|{n}|{L}|B', lambda: [base(im, L, s) for s in range(nmsg)])
            row[f'Prop {L}'] = np.mean([p['psnr'] for p in P])
            row[f'Nguyen {L}'] = np.mean([b['psnr'] for b in B]) if all(B) else np.nan
        rows.append(row)
    df = pd.DataFrame(rows).set_index('Image'); df.to_csv(f'{OUT}/table5.csv'); return df


def table6():
    rows = []
    for n in MAIN:
        im = load(n)
        def go():
            mx, r = C.max_capacity(im)
            mm, rec = C.decode(r['marked']); assert np.array_equal(rec, im)
            ng_ec, ng_ps, _ = NG.max_ec(im)
            at = prop(im, int(ng_ec), 0)
            return dict(ng_ec=int(ng_ec), ng_ps=float(ng_ps), p_ec=int(mx), p_ps=float(r['psnr']), at=at['psnr'])
        d = cached(f't6|{n}', go)
        rows.append(dict(Image=n, **{'Nguyen EC': d['ng_ec'], 'Nguyen PSNR': d['ng_ps'], 'Prop EC': d['p_ec'],
                                     'Prop PSNR': d['p_ps'], 'Prop @Nguyen EC': d['at'], 'EC ratio': d['p_ec'] / d['ng_ec']}))
    df = pd.DataFrame(rows).set_index('Image'); df.to_csv(f'{OUT}/table6.csv'); return df


def table8(L=10000):
    names = ['Lena', 'Airplane', 'Barbara', 'Boat', 'Peppers', 'Mandrill', 'Lake', 'House']
    cfgs = {'Full scheme': {}, 'w/o pairwise coding': dict(pairwise=False), 'w/o class-wise LS': dict(ls=False),
            'w/o adaptive complexity': dict(fixed_measure=0), 'w/o RD bins (a=-1,b=0)': dict(rd_bins=False, ls=False),
            'Rhombus, sorting, fixed bins': dict(rd_bins=False, ls=False, pairwise=False, fixed_measure=0)}
    rows = {}
    for cn, cfg in cfgs.items():
        rows[cn] = {}
        for n in names:
            im = load(n)
            r = cached(f't8|{cn}|{n}|{L}', lambda: prop(im, L, 0, cfg, check=False))
            rows[cn][n] = r['psnr'] if r else np.nan
    df = pd.DataFrame(rows).T; df['Mean'] = df.mean(1); df.to_csv(f'{OUT}/table8.csv'); return df


def ls_extra():
    out = {}
    for n in ('Boat', 'Lake'):
        im = load(n)
        a = cached(f'lsx|{n}|on', lambda: prop(im, 30000, 0, {}, check=False))
        b = cached(f'lsx|{n}|off', lambda: prop(im, 30000, 0, dict(ls=False), check=False))
        out[f'{n} PSNR gain @30000 (dB)'] = a['psnr'] - b['psnr']
    for n in ('Lena', 'Boat', 'Lake'):
        im = load(n)
        a = cached(f'lsc|{n}|on', lambda: C.max_capacity(im)[0])
        b = cached(f'lsc|{n}|off', lambda: C.max_capacity(im, dict(ls=False))[0])
        out[f'{n} max-capacity gain (%)'] = 100 * (a - b) / b
    return pd.Series(out)


def fig3(df):
    d = df.drop('Mean').sort_values('Prop 10000'); gain = d['Prop 10000'] - d['Nguyen 10000']
    d = d.loc[gain.sort_values().index]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (n, r) in enumerate(d.iterrows()):
        ax.plot([r['Nguyen 10000'], r['Prop 10000']], [i, i], color='#aab', lw=1.5)
        ax.scatter(r['Nguyen 10000'], i, c='#aab', zorder=3)
        ax.scatter(r['Prop 10000'], i, c='#c0392b', zorder=3)
        ax.text(r['Prop 10000'] + .3, i, f"+{r['Prop 10000'] - r['Nguyen 10000']:.1f}", va='center', fontsize=8)
    ax.set_yticks(range(len(d))); ax.set_yticklabels(d.index); ax.set_xlabel('PSNR (dB) at 10,000 bits')
    ax.scatter([], [], c='#aab', label='Nguyen [13], re-implemented'); ax.scatter([], [], c='#c0392b', label='Proposed')
    ax.legend(fontsize=8); ax.grid(axis='x', alpha=.3); fig.tight_layout(); fig.savefig(f'{OUT}/fig3.png', dpi=200); plt.close(fig)


def fig4(t6):
    names = ['Airplane', 'Lena', 'Barbara', 'Boat', 'Peppers', 'House']
    grid = [5000, 10000, 20000, 30000, 40000, 50000, 60000, 80000, 100000]
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.5))
    for ax, n in zip(axs.ravel(), names):
        im = load(n); mp, mn = int(t6.loc[n, 'Prop EC']), int(t6.loc[n, 'Nguyen EC'])
        def curve(f, mx):
            xs = sorted(set([g for g in grid if g < mx - 200] + [mx])); ys = []
            for L in xs:
                r = f(L); ys.append(r['psnr'] if r else np.nan)
            return xs, ys
        xp, yp = curve(lambda L: cached(f'f4|P|{n}|{L}', lambda: prop(im, L, 0, check=False) if L != mp else {'psnr': float(t6.loc[n, 'Prop PSNR'])}), mp)
        xn, yn = curve(lambda L: cached(f'f4|B|{n}|{L}', lambda: base(im, L, 0) if L != mn else {'psnr': float(t6.loc[n, 'Nguyen PSNR'])}), mn)
        ax.plot(np.array(xp) / 1e3, yp, 'o-', c='#c0392b', ms=3, lw=1, label='Proposed')
        ax.plot(np.array(xn) / 1e3, yn, 's--', c='#99a', ms=3, lw=1, label='Nguyen [13]')
        ax.set_title(n, fontsize=9); ax.set_xlabel('Payload (kbits)'); ax.set_ylabel('PSNR (dB)'); ax.grid(alpha=.3)
    axs[0, 0].legend(fontsize=7); fig.tight_layout(); fig.savefig(f'{OUT}/fig4.png', dpi=200); plt.close(fig)
