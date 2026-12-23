"""Summarise results_net.csv / results_gross.csv into mean PSNR tables."""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGES = ["Airplane", "Mandrill", "Peppers", "Boat", "House",
          "Lena", "Barbara", "Lake", "Cameraman", "Pirate"]
PUBLISHED_10K = {  # Shen et al. Table II
    "Lena": (61.03, 61.68), "Mandrill": (56.22, 57.52),
    "Barbara": (61.41, 62.10), "Boat": (58.62, 60.16),
    "Airplane": (63.87, 64.25), "Peppers": (59.06, 60.22)}
PUBLISHED_20K = {  # Shen et al. Table III
    "Lena": (57.56, 57.98), "Mandrill": (49.99, 52.17),
    "Barbara": (57.67, 58.25), "Boat": (54.58, 55.96),
    "Airplane": (60.55, 60.75), "Peppers": (55.12, 56.12)}


def summarise(df):
    ok = df[df.psnr.notna()]
    g = ok.groupby(["method", "image", "payload"]).psnr.agg(
        ["mean", "std", "count"]).reset_index()
    return g


if __name__ == "__main__":
    net = pd.read_csv(os.path.join(HERE, "results_net.csv"))
    print("net rows", len(net), "errors", net.error.notna().sum()
          if "error" in net else 0)
    print(net[net.error.notna() & (net.error != "")]
          .groupby(["method", "image", "payload"]).size())
    print("reversible all True:",
          bool((net[net.psnr.notna()].reversible == True).all()))  # noqa: E712
    g = summarise(net)
    for payload in sorted(g.payload.unique()):
        print(f"\n=== net, {payload} bits: mean PSNR (5 seeds) ===")
        piv = g[g.payload == payload].pivot(index="image", columns="method",
                                            values="mean")
        piv = piv.reindex([i for i in IMAGES if i in piv.index])
        print(piv.round(2).to_string())
        print("mean over images:", piv.mean().round(3).to_dict())
        both = piv.dropna()
        print(f"mean over {len(both)} complete images:",
              both.mean().round(3).to_dict())
    aux = net.groupby(["method", "payload"]).aux_bits.mean()
    print("\nmean aux bits:\n", aux.round(0).to_string())
    gpath = os.path.join(HERE, "results_gross.csv")
    if os.path.exists(gpath):
        gross = pd.read_csv(gpath)
        gg = summarise(gross)
        for payload, pub in [(10000, PUBLISHED_10K), (20000, PUBLISHED_20K)]:
            print(f"\n=== gross validation, {payload} bits ===")
            piv = gg[gg.payload == payload].pivot(
                index="image", columns="method", values="mean")
            for im, (mhm_pub, shen_pub) in pub.items():
                if im in piv.index:
                    print(f"{im:10s} MHM {piv.loc[im,'mhm_gross']:.2f} "
                          f"(pub {mhm_pub}, diff "
                          f"{piv.loc[im,'mhm_gross']-mhm_pub:+.2f})  "
                          f"Shen {piv.loc[im,'shen_gross']:.2f} "
                          f"(pub {shen_pub}, diff "
                          f"{piv.loc[im,'shen_gross']-shen_pub:+.2f})")
    g.to_csv(os.path.join(HERE, "summary_net.csv"), index=False)
