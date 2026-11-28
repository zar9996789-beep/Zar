# AI network intrusion detection practical

This repository contains the practical evidence for Part B of the Artificial Intelligence in Cyber Security assignment. It compares a majority-class baseline, Logistic Regression, Random Forest and Isolation Forest on UNSW-NB15.

## Dataset

The experiment uses the official UNSW-NB15 ML-ready partitions: 175,341 training rows and 82,332 held-out test rows. The official dataset page documents the dataset and partition sizes: <https://research.unsw.edu.au/projects/unsw-nb15-dataset>. The files are obtained from the public mirror <https://github.com/tichill/UNSW_DATA>. That mirror has the two CSV filenames reversed by partition size; the script assigns them by the published row counts and asserts both counts before training. The CSV data are downloaded on first run and are not committed here. The data contain generated normal activity mixed with synthetic contemporary attacks, so benchmark performance does not establish readiness for live networks.

## Reproduce

Use Python 3.12 or later. From this folder, install requirements and run:

```bash
pip install -r requirements.txt
python run_experiment.py
```

The script splits the official training partition into stratified fitting and validation subsets (80/20, random seed 42). Imputation, scaling and one-hot encoding are fitted on the fitting subset. The held-out test partition remains untouched until scoring. The baseline predicts the majority class. Logistic Regression and Random Forest are trained on the same transformed fitting data. Isolation Forest is trained only on benign fitting flows. For each learned detector, the decision threshold is calibrated on normal validation flows to target a 5% validation false-positive rate; test false-positive rates can differ under distribution shift. The report includes the measured confusion matrices and metrics in `results.json` and `confusion_matrices.png`.

## Measured held-out test results

| Model | Accuracy | Attack precision | Attack recall | Attack F1 | False-positive rate |
|---|---:|---:|---:|---:|---:|
| Majority baseline | 55.060% | 55.060% | 100.000% | 71.018% | 100.000% |
| Logistic Regression | 87.054% | 88.370% | 88.079% | 88.224% | 14.203% |
| Random Forest | 90.413% | 86.902% | 97.245% | 91.783% | 17.957% |
| Isolation Forest | 60.814% | 85.350% | 34.803% | 49.445% | 7.319% |

The Random Forest gives the highest attack recall and F1 in this run, while its 17.957% test false-positive rate remains high. Isolation Forest has a lower test false-positive rate but misses many attacks. These are benchmark results from the fixed pipeline in this repository, not live-network performance claims.

## Files

- `AI in Cyber Security Assignment Parts A and B.docx`: combined Part A and Part B report containing the metrics reported above.
- `PartB_Practical.ipynb`: notebook entry point and results view.
- `run_experiment.py`: full preprocessing, training, threshold calibration, evaluation and figure-generation code.
- `results.json`: exact parameters, thresholds, counts and measured metrics.
- `confusion_matrices.png`: confusion matrices for all four models.
- `requirements.txt`: Python dependencies.
- `README.md`: dataset, method and reproduction notes.

## Citation

Moustafa, N. and Slay, J. (2015) “UNSW-NB15: a comprehensive data set for network intrusion detection systems”, *Military Communications and Information Systems Conference*. doi:10.1109/MilCIS.2015.7348942.
