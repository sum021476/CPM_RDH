# CPM-RDH Reproduction Code

This repository contains the implementation and experiment notebook for CPM-RDH.

## Contents
- `cpm_rdh.py`: CPM-RDH encoder/decoder and algorithmic routines.
- `nguyen2026_baseline.py`: baseline implementation used in the manuscript's controlled experiments.
- `exp.py`: experiment harness for Tables 4-6 and 8 and Figures 3-4.
- `CPM_RDH_reproduce_cleaned.ipynb`: Google Colab-compatible reproduction notebook, with the separate BOWS-2 extension removed.

**Manuscript Table 7 is not computationally reproduced by this notebook:** it contains literature-reported comparison values as described in the manuscript.

## Run in Google Colab
1. Upload/open the notebook in Colab.
2. Run the installation and image-source setup cell.
3. Run all cells from top to bottom.
4. The notebook performs its built-in reversibility checks for the experiments configured to check restoration.

## Dataset
The notebook retrieves the standard test images from the source repository specified in its setup cell. Please review dataset/source licensing and attribution requirements before redistribution.

## Dependencies
Install with:
```bash
pip install -r requirements.txt
```

## Important
Experiment results should be regenerated and independently checked before being relied upon. The notebook's cached outputs are cleared in this cleaned copy; this copy has not yet been fully executed end-to-end in a fresh runtime.
