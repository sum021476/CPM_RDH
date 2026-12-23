# CPM-RDH Reproduction Code

Implementation and experiments for *Complexity-adaptive class-wise
prediction and rate-distortion-optimal pairwise shifting for high-fidelity
reversible data hiding* (CPM-RDH).

## Contents

- `cpmrd_rdh.py` — the exact manuscript encoder/decoder (`best_embed`,
  `extract`); bit-exact, blind recovery, all side information embedded.
- `cpm_rdh.py` — compatibility wrapper re-exporting `cpmrd_rdh` with
  `encode`/`decode`/`max_capacity` aliases.
- `nguyen2026_baseline.py` — re-implementation of the Nguyen baseline.
- `experiments.py` — fixed-payload / max-capacity / curves / ablation drivers.
- `exp.py` — command-line entry point (see below).
- `prepare_images.py` — downloads the standard test images and verifies
  pixel-array MD5s against `comparison/image_hashes.csv`.
- `comparison/` — identical-input comparison vs re-implemented Li et al.
  2015 MHM and Shen et al. 2023 dual predictors (`baselines.py`,
  `run_comparison.py`, `analyse.py`, `rerun_tabfixed.py`, result CSVs).
- `results/` — recorded result tables (`tabfixed_rerun.csv`,
  `summary_net.csv`).
- `tests/smoke_test.py` — round-trip and edge-case checks.
- `CPM_RDH_reproduce.ipynb` — minimal notebook importing the modules above.

## Reproduce (local, Python 3.10-3.12)

```bash
pip install -r requirements.txt
python prepare_images.py     # download + hash-verify test images
python exp.py smoke          # quick bit-exact round-trip check
python tests/smoke_test.py   # full smoke/edge tests + manuscript anchor
python exp.py fixed          # proposed vs Nguyen at 10k/20k bits
python comparison/run_comparison.py net    # SOTA comparison (checkpointed)
python exp.py analyse        # summarise comparison results
```

## Google Colab

Clone this repository in Colab, `pip install -r requirements.txt`, then run
`CPM_RDH_reproduce.ipynb` top to bottom. No Drive mount is required.

## Verified status

- 570 feasible net-payload comparison runs (proposed/MHM/dual-predictor,
  10 images, 5k-30k bits, 5 seeds) decoded bit-exactly (payload + cover).
- Gross-accounting validation reproduces Shen et al.'s published 10k values
  within 0.17 dB (dual predictors) and 0.25 dB (MHM).
- Manuscript anchor: Barbara at 10,000 bits, 5-seed mean PSNR 66.12 dB;
  mean gain over the Nguyen baseline +5.50 dB at 10,000 bits.

## Dataset note

Test images are downloaded by `prepare_images.py` from a public
standard-test-images mirror and hash-verified; they are not redistributed
here. Standard test images (including Lena/Barbara) have unclear
redistribution terms — check licensing/attribution before reuse.

## License

See `LICENSE_NOTE.txt` — license to be confirmed by the authors.
