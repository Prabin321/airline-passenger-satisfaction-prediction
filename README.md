![Airline Passenger Satisfaction Prediction logo](images/project-logo.png)

# Airline Passenger Satisfaction Prediction

This repository holds my first Kaggle competition project: a Logistic Regression model that predicts whether an airline passenger is satisfied, using data from the [Kaggle Playground Series S6E10 challenge](https://www.kaggle.com/competitions/playground-series-s6e10).

## Overview

The task is to predict the probability that a passenger is satisfied from 21 features: passenger details, trip details, 13 service ratings and two delay columns. The submission is scored with ROC-AUC. I inspected the data, compared satisfaction across travel classes, imputed the one column with missing values, one-hot encoded the four text columns, standardized the numerical columns and trained a single Logistic Regression model on a stratified 80/20 split. It reached a ROC-AUC of **0.9205** on the validation split and **0.9219** on the training split; the gap of 0.0014 gives little evidence of overfitting on this validation split. The submission made from this model scored **0.92229** on Kaggle's public leaderboard and **0.92164** on the private leaderboard, in line with the validation result.

This is a baseline project: one model, default settings, no tuning and no comparison with other algorithms.

## Data

* **Source:** [Kaggle Playground Series S6E10](https://www.kaggle.com/competitions/playground-series-s6e10). The data is synthetic, generated for the competition. It is not stored here; see [`data/README.md`](data/README.md).
* **Format and size:** `train.csv`, 699,635 rows × 23 columns: `id`, 21 features and the target `satisfaction`. `test.csv` has 299,844 rows without the target.
* **Features:** 4 text categorical columns (`Gender`, `Customer Type`, `Type of Travel`, `Class`) and 17 numerical columns (`Age`, `Flight Distance`, 13 service ratings on a 0–5 scale (`Baggage handling` only uses 1–5), `Departure Delay in Minutes` and `Arrival Delay in Minutes`).
* **Target:** `satisfaction` (True = satisfied). 389,296 not satisfied (55.64%) and 310,339 satisfied (44.36%), so always predicting "not satisfied" would be right 55.64% of the time.
* **Split:** stratified 80/20, `random_state=42`: 559,708 training rows and 139,927 validation rows.

### Preprocessing and clean-up

* **Missing values:** only `Arrival Delay in Minutes` has them (0.04% of rows: 227 in the training split, 65 in validation, 130 in `test.csv`). They are filled with the training-split median, which is 0.0.
* **Dropped `id`:** it only numbers the rows.
* **Encoding:** the 4 text columns are one-hot encoded (9 indicator columns, `handle_unknown="ignore"`), the 17 numerical columns are standardized, and the two parts are joined into a sparse matrix of 26 inputs. The imputer, encoder and scaler are fit on the training split only.

### Data visualization

![Target balance in train.csv](figures/eda_satisfaction_balance.png)

![Passengers and satisfaction rate by class](figures/eda_class_satisfaction.png)

| Class | Share of passengers | Satisfied |
|---|---:|---:|
| Business | 48.91% | 72.53% |
| Eco | 46.80% | 16.76% |
| Eco Plus | 4.29% | 24.22% |

Travel class is strongly related to satisfaction: almost three in four Business passengers are satisfied, against about one in six Eco passengers. This is a correlation in the data, not evidence that class causes satisfaction.

## Problem formulation

* **Input:** the 21 features of one passenger (26 model inputs after encoding). **Output:** the probability that the passenger is satisfied.
* **Model:** Logistic Regression (scikit-learn, `max_iter=1000`, `C=1.0`). It is fast on 560,000 rows, easy to interpret and a sensible first model.
* **Metric:** ROC-AUC, the competition's metric: the probability that a random satisfied passenger gets a higher score than a random unsatisfied one.

## Training

The model was fit once with the settings above; no hyperparameters were tuned.

## Performance comparison

| Model | Evaluated on | ROC-AUC |
|---|---|---:|
| Logistic Regression | Training split (80%) | 0.9219 |
| Logistic Regression | Validation split (20%) | **0.9205** |
| Logistic Regression | Kaggle test set, public leaderboard | 0.92229 |
| Logistic Regression | Kaggle test set, private leaderboard | 0.92164 |

The Kaggle scores come from the submission `submission_logistic_v1.csv` ("My first submission for kaggle project"). The model behind it was trained on the 80% training split only, not refit on all labeled rows.

![Kaggle submission scores: private 0.92164, public 0.92229](images/kaggle_score.png)

*Screenshot of the Kaggle submissions page for this submission.*

![ROC curve on the validation split](figures/logistic_roc_curve_validation.png)

*The ROC curve was added when the notebook was organized for this repository; it plots the same validation predictions that give 0.9205.*

## Conclusions and future work

A plain Logistic Regression model already ranks passengers well (ROC-AUC about 0.92), and the training, validation and Kaggle scores agree closely, so on the data evaluated there is little evidence of overfitting. This rests on one validation split and one Kaggle test set; it is not a general guarantee. Limitations: a single model with default settings, a single split with no cross-validation, accuracy-type metrics and the decision threshold not examined, and synthetic data.

What I would try next: tree-based models such as gradient boosting, which can capture interactions between service ratings; cross-validation; refitting the final model on all labeled rows; and looking at which features drive the predictions.

## How to reproduce your results

1. **Get the data.** Accept the competition rules on the [Kaggle page](https://www.kaggle.com/competitions/playground-series-s6e10) and put `train.csv`, `test.csv` and `sample_submission.csv` in `data/` (see [`data/README.md`](data/README.md)). No data is committed to this repository.
2. **Install packages** (Python 3.13 was used for the re-run; versions in `requirements.txt`):

```bash
git clone https://github.com/Prabin321/airline-passenger-satisfaction-prediction.git
cd airline-passenger-satisfaction-prediction
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

3. **Run `airline_satisfaction.ipynb`** top to bottom. It produces every number above and saves the figures to `figures/`.
4. **Run `submission.ipynb`** (optional). It trains the same model, predicts `test.csv`, checks the format against `sample_submission.csv` and writes `submission.csv`.

## Overview of files

| File | What it does |
|---|---|
| `airline_satisfaction.ipynb` | The analysis: loading, data checks, exploration, split, preprocessing, Logistic Regression, evaluation, conclusions |
| `submission.ipynb` | Trains the model and writes `submission.csv` for Kaggle |
| `utils.py` | Settings shared by the notebooks: column lists, split, preprocessing and model parameters |
| `figures/` | Plots saved by `airline_satisfaction.ipynb` |
| `data/README.md` | How to download the data (the data itself is git-ignored) |
| `images/project-logo.png` | Logo at the top of this README |
| `images/kaggle_score.png` | Screenshot of the Kaggle leaderboard scores for the submission |
| `requirements.txt` | Python packages |

## Citations

* Kaggle. *Playground Series, Season 6, Episode 10.* https://www.kaggle.com/competitions/playground-series-s6e10
* Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research 12, 2825-2830.
