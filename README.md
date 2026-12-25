# First-reading risk control for contactless radar heart-rate monitors

Code for *Risk control for the first reading of a contactless radar heart-rate monitor: calibration across people,
limited reference checks and failure at high rates* (J. Shi, L. Chu, Z. Xu, Y. Wang, R. Braun).

A monitor shows its first number when confidence crosses a threshold. This package contains

- the calibration of that threshold across people, and the rule for a limited number of reference checks;
- the radar heart-rate estimator used in the paper, with its training and evaluation;
- the phase-modulation test of the estimator above 150 bpm.

It is research software, not a medical device.

## What is controlled

With calibration people exchangeable with the new person, and one fixed estimator, the probability that a reading is
**issued and wrong** (error above 5 bpm) is at most 10%, averaged over calibration sets and people. This is not a bound
for each person, for the share of issued readings that are wrong, or for a radar or population that differs from the
calibration data. In the three test people with rates above 150 bpm every reading was too low, so the estimator should
not be used where such rates are expected.

## Start without any data

    pip install -r requirements.txt
    python -m unittest discover tests
    python examples/calibrate_scores.py

To try every script on small synthetic files (a few minutes on a CPU; the results have no meaning):

    python examples/make_synthetic.py synthetic
    python run/train.py synthetic/source.npz synthetic/models --folds 1 --epochs 3 --device cpu
    python run/evaluate.py synthetic/source.npz synthetic/models/primary
    python run/external.py synthetic/source.npz synthetic/models/primary synthetic/target.npz

To calibrate the scores of another monitor, use only `firstreading/reporting.py`, which needs NumPy and nothing else:

    from firstreading.reporting import recording_scores, crc_threshold, first_report
    b = [recording_scores(z, wrong)[1] for z, wrong in calibration]   # chronological scores and error flags
    threshold = crc_threshold(b, person, alpha=0.10)                  # person: one identifier per recording
    first_report(new_scores, threshold)                               # index of the first reading, or None

## Data

No recordings are included. Download them from the original repositories and follow the terms given there.

| Name in the paper | Source | Converter |
|---|---|---|
| UEX | doi:10.5281/zenodo.18599983, version 1.1 | `python prepare/uex.py db_records uex.npz` |
| Cai | doi:10.5281/zenodo.16900785, files `00.mat` and `00.csv` of P01-P15 | `python prepare/cai.py FOLDER cai.npz` |
| Twente rest, Twente post | doi:10.4121/48acba04-96bc-4131-b52f-9e18458ad92b | `python prepare/twente.py Human rest twente_rest.npz`, `... post twente_post.npz` |
| RS6240 | doi:10.5281/zenodo.24036350, `RS6240_Independent_RawData_32Participants_V1.0.zip` | `python prepare/rs6240.py ARCHIVE.zip rs6240.npz` |

The UEX archive stores radar arrays as Python pickles, which can run code when opened. Use only the official files.
The Twente archive is about 195 GB; only the folders `1. Distance Scenario/80 cm/1` and `4. Elevated/80 cm` and the
matching reference files are read. It is registered under CC BY-NC-SA 4.0.

All converters write the same file: ten-second windows every 2 s, `(windows, 100, 6 gates, channels)`, with person,
recording, start time and reference (`firstreading/data.py`).

## Reproducing the paper

    python run/train.py uex.npz models --device cuda                         # Primary, 10 folds x 3 seeds
    python run/train.py uex.npz models --estimator original --device cuda
    python run/train.py uex.npz models --estimator js --device cuda          # also js_fh, paired
    python run/evaluate.py uex.npz models/primary                            # point errors and policies on UEX
    python run/external.py uex.npz models/primary cai.npz                    # also twente_rest.npz, rs6240.npz
    python run/external.py uex.npz models/primary twente_post.npz --calibration twente_rest.npz
    python run/phase.py uex.npz models/primary frequency.csv --probe frequency
    python run/phase.py uex.npz models/primary mirror.csv --probe mirror

Values in the paper for the Primary estimator on held-out UEX people: mean absolute error 4.53 bpm at rest and
10.24 bpm after exercise, 15.18 bpm for references at or above 100 bpm. With first-report calibration at rest,
88.94% of recordings gave a reading and 4.70-7.73% were issued and wrong; the range covers missing references.

The paper trained with PyTorch 2.11.0 (CUDA 12.8). Retraining on other hardware or versions gives slightly different
weights, so expect small differences. Trained weights are not part of this package.

## How this code relates to the published numbers

This is a compact rewrite of the research code. Before release it was compared with the archived research outputs:

- UEX reference rates from the archived R peaks: same validity for all 9,680 windows, rates within 0.00001 bpm;
- features, network and history rule from raw UEX radar, with archived weights, for ten recordings in two folds:
  readings within 0.0001 bpm;
- all UEX thresholds and policy results, and the external results with the source threshold and with ten checks:
  equal to rounding error;
- training functions on a small artificial data set: identical weights for the Primary, paired, JS and JS+FH models;
  the Original model differs at rounding level because two loss terms are averaged in another order;
- phase modulation for one or two people: readings within 0.0001 bpm.

Not repeated with this rewrite: the full GPU training, R-peak detection, and the Cai, Twente and RS6240 converters on
the real archives. The three converters were compared with the research code on artificial input files only.
Ablations, reference-shift checks and figure scripts of the paper are not included.

## Contents

    firstreading/   reporting.py (calibration, reference checks), features.py, history.py, estimator.py, splits.py,
                    probe.py (phase modulation), data.py
    prepare/        one converter per data set
    run/            train.py, evaluate.py, external.py, phase.py
    tests/          checks of the calibration rules by enumeration, and of the signal steps
    examples/       calibration from scores alone, and synthetic files

## License

MIT, see `LICENSE`. The data sets keep their own terms.
