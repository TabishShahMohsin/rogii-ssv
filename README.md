# Soft segment-Viterbi (SSV) for TVT prediction

Code for *Learning the segment cost of a differentiable segment-Viterbi for true vertical thickness prediction in
horizontal wells* (Al-Fakih and Shah Mohsin). Data: Kaggle competition
[ROGII – Wellbore Geology Prediction](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction).

## Results (out-of-fold RMSE, ft; 773 training wells, 5 folds)

| Model | Soft | Hard |
|---|---|---|
| Hold last known TVT | 15.91 | |
| Neighbour structure field | 11.80 | |
| Viterbi with hand-crafted GR cost | | 10.71 |
| **SSV, released weights (seed 0)** | **6.90** | **7.12** |
| SSV, mean ± s.d. over 3 seeds | 7.13 ± 0.21 | 7.32 ± 0.17 |

The average of the five released fold models scores 6.913 ft (private) and 7.406 ft (public) on the hidden test set.
The model has 9,290 parameters. Model choices were made on the pooled out-of-fold RMSE only, never on the hidden test set.

## Layout

| Path | Content |
|---|---|
| `ssv/config.py` | every setting, with the measurement that motivates it |
| `ssv/data.py` | reading the competition files; the 5-fold split (sorted names, permutation seed 42, position mod 5) |
| `ssv/field.py`, `ssv/neighbours.py` | neighbour structure field and the fold-safe neighbour inputs |
| `ssv/features.py` | detrended lattice coordinate, reference GR (typewell + own known section), raw inputs of every candidate segment |
| `ssv/model.py` | standardization constants, segment-cost and transition networks, lattice cost assembly, decoding |
| `ssv/dp.py` | second-order soft (forward-backward with soft-min) and hard segment-Viterbi; brute-force reference |
| `ssv/train.py` | training on one fold (`fold=-1`: all wells) |
| `ssv/predict.py` | test prediction with one or several models, `submission.csv` |
| `ssv/evaluate.py` | pooled RMSE, per-well errors, error concentration, error along the lateral, out-of-fold summary |
| `ssv/baselines.py` | hold-TVT, trend, neighbour field, lattice oracle, hand-crafted-cost Viterbi |
| `analysis/` | data analyses and figures of Section 3 of the paper |
| `kaggle/build_notebook.py` | builds self-contained Kaggle notebooks (training, evaluation, submission) |
| `kaggle/*.json` | the job lists of every run in the paper |
| `recipe/` | training-recipe checks (learning rate, capacity, initialization) |
| `models/swa_f0` … `swa_f4` | released weights: the five fold models of the paper (`model.pt`) with their training logs |
| `tests/` | DP vs brute force; lattice alignment; input scaling; loss weighting |

## Install and test

```bash
pip install -r requirements.txt
export ROGII_DATA=/path/to/rogii-wellbore-geology-prediction   # holds train/, test/, sample_submission.csv
python -m pytest -q tests
```

## Train, evaluate, predict

```bash
python -m ssv.train --config '{"fold": 0, "seed": 0}' --out runs/f0s0 --nb-cache nb_train.pkl
python -m ssv.evaluate runs/f*s0/val.pkl                       # out-of-fold RMSE once all five folds are trained
python -m ssv.predict --models runs/f*s0/model.pt --out submission.csv
python -m ssv.baselines --out baselines.pkl --hand
```

Predict with the released weights:

```bash
python -m ssv.predict --models models/swa_f*/model.pt --out submission.csv
```

Any `Config` field can be set in the JSON (`ssv/config.py`). The released configuration is
`{"ema": 0.998, "swa_epochs": 5}`. The ablations reported in the paper are `{"momentum": false}`,
`{"neighbour": false}`, `{"gr": false}` and `{"scaling": "legacy"}` (job lists in `kaggle/jobs_abl1.json` and
`kaggle/jobs_abl2.json`); the larger segment networks are in `kaggle/jobs_big_*.json`.

Training needs a GPU (about 5 minutes per epoch on one T4 for 618 wells); inference runs on a CPU.

## Kaggle

```bash
python kaggle/make_jobs.py                                     # writes kaggle/jobs_*.json (all runs of the paper)
python kaggle/build_notebook.py train    kaggle/jobs_final_s0.json  train_final_s0.ipynb
python kaggle/build_notebook.py evaluate kaggle/eval_final.json     evaluate.ipynb
python kaggle/build_notebook.py submit   kaggle/submit_final.json   submit_final.ipynb
```

Import the notebook, add the competition data (and, for evaluation/submission, the training notebooks' outputs) as
inputs, choose *GPU T4 x2* for training (two folds run in parallel) or no accelerator for submission, and save a version.

## Citation and license

If you use this code, please cite the paper (Al-Fakih and Shah Mohsin, submitted to *Computers & Geosciences*).
Code and weights are released under the MIT license (`LICENSE`). Contact: abdulrahman.fakih@kfupm.edu.sa.
