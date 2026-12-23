# Identical-input SOTA comparison

Re-implementations of Li et al. 2015 MHM (symmetric bins) and Shen et al.
2023 dual-predictor 2D-DPEH+MHM (arXiv:2308.15211), run against CPM-RDH on
identical image files, payloads and random messages.

- `baselines.py` — both baselines; docstring documents interpretation
  choices where the papers are ambiguous.
- `run_comparison.py` — driver; `net` = all side information charged and
  carried in the marked image (headline), `gross` = aux neither charged
  nor written (validation vs Shen et al.'s published tables).
- `results_net.csv` / `results_gross.csv` / `summary_net.csv` — recorded
  runs; every feasible net run verified bit-exact.
- `rerun_tabfixed.py` — reruns the manuscript fixed-payload table on the
  same arrays/messages so both tables share proposed values.
- `image_hashes.csv` — MD5 of the exact pixel arrays used.

Run from the repository root after `python prepare_images.py`:

```bash
python comparison/run_comparison.py net   # checkpointed; rerun to resume
python comparison/analyse.py
```
