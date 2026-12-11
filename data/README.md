# Data

The dataset is **not** stored in this repository (Kaggle competition data should not be redistributed).

## Download

1. Create a free Kaggle account and accept the rules on the
   [Playground Series S6E10 competition page](https://www.kaggle.com/competitions/playground-series-s6e10).
2. Download the files, either from the **Data** tab or with the Kaggle CLI:

```bash
pip install kaggle                      # needs your API token in ~/.kaggle/kaggle.json
kaggle competitions download -c playground-series-s6e10 -p data/
unzip data/playground-series-s6e10.zip -d data/
```

## Expected layout

```
data/
├── train.csv              # 699,635 rows x 23 columns (id, 21 features, satisfaction)
├── test.csv               # 299,844 rows to predict (id and 21 features)
└── sample_submission.csv  # format of the submission file
```

`airline_satisfaction.ipynb` uses only `train.csv`; `submission.ipynb` also uses `test.csv` and `sample_submission.csv`.

## Column overview

| Group | Columns |
|---|---|
| Identifier (dropped) | `id` |
| Categorical (4) | `Gender`, `Customer Type`, `Type of Travel`, `Class` |
| Numerical (17) | `Age`, `Flight Distance`, `Inflight wifi service`, `Departure/Arrival time convenient`, `Ease of Online booking`, `Gate location`, `Food and drink`, `Online boarding`, `Seat comfort`, `Inflight entertainment`, `On-board service`, `Leg room service`, `Baggage handling`, `Checkin service`, `Cleanliness`, `Departure Delay in Minutes`, `Arrival Delay in Minutes` |
| Target | `satisfaction` (True = satisfied, 44.36% of rows) |
