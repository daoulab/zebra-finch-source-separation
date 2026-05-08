# Separation of Overlapping Zebra Finch Vocalizations

This repository contains the code used for the thesis method **Separation of Overlapping Zebra Finch Vocalizations Using Syllable-Based Optimization**.

The script processes real mixture recordings using per-bird syllable dictionaries, candidate retrieval, waveform alignment, NNLS reconstruction, and a lightweight learned active-set decision model.

## Repository structure

```text
zebra-finch-source-separation/
├── src/
│   └── run_real_mixture_separation.py
├── data/
│   ├── bird1_isolated/
│   ├── bird2_isolated/
│   └── mixtures/
├── outputs/
├── config.example.json
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Data preparation

Place the recordings in the following folders:

```text
data/bird1_isolated/   # isolated recordings for Bird 1
data/bird2_isolated/   # isolated recordings for Bird 2
data/mixtures/         # real mixture .wav files
```

Only `.wav` files are processed.

## Configuration

Copy the example configuration:

```bash
cp config.example.json config.json
```

On Windows PowerShell, use:

```powershell
Copy-Item config.example.json config.json
```

Then edit `config.json` if the recordings are stored somewhere else.

Example:

```json
{
  "iso_dirs": [
    "data/bird1_isolated",
    "data/bird2_isolated"
  ],
  "mix_dir": "data/mixtures",
  "output_root": "outputs/real_mixtures_learned_decision_hybrid"
}
```

## Running the code

From the repository root, run:

```bash
python src/run_real_mixture_separation.py --config config.json
```

## Outputs

The script creates an output folder containing:

- separated audio files for each bird (`bird1.wav`, `bird2.wav`)
- cleaned mixture audio
- per-mixture diagnostics
- CSV summary of real-mixture results
- generated figures used for analysis and reporting
- `source_contribution_weights_over_time.csv`, which reports Bird 1, Bird 2, and mixture reference weights for each detected segment
- `Fig5_source_contribution_weights_over_time`, which visualizes the estimated contribution of each bird over time

## Main method summary

The code performs the following steps:

1. Builds a syllable dictionary for each bird from isolated recordings.
2. Segments real mixture recordings into syllable-level events.
3. Retrieves candidate syllables using MFCC-based similarity and DTW refinement.
4. Aligns candidates to the mixture segment using cross-correlation.
5. Fits reconstruction hypotheses using non-negative least squares.
6. Uses a learned decision model trained on synthetic examples to classify each segment as Bird 1 only, Bird 2 only, or Bird 1 + Bird 2.
7. Reconstructs separated bird-level outputs and evaluates how well their sum explains the mixture.
8. Outputs time-varying source contribution weights. For one-bird segments, the selected bird receives contribution weight 1 and the other bird receives 0. For two-bird segments, the NNLS gains are saved as raw weights, and energy-normalized contribution weights are computed so that Bird 1 + Bird 2 = 1 for the segment. The input mixture is shown as a reference weight of 1 over time.

## Notes for advisors/reviewers

The repository does not include audio recordings by default. The user should place the required `.wav` files in the `data/` folders or update `config.json` to point to the local recording paths.
