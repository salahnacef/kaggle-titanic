# Titanic survival prediction

This project uses XGBoost to predict passenger survival in Kaggle’s Titanic competition. The best model achieved 83.05% accuracy in five-fold cross-validation and a Kaggle score of 0.77511.

An AI assistant explained the methods and wrote the code. The project author chose the experiments and ran the scripts.

## How to run

From the repository root, install the dependencies.

```bash
pip install -r requirements.txt
```

Put the [Kaggle Titanic data](https://www.kaggle.com/competitions/titanic/data) in `data/train.csv` and `data/test.csv`. Then run the scripts in order from the repository root.

```bash
python src/01_baseline.py
python src/02_error_analysis.py
python src/03_experiments.py
python src/04_best_model.py
```

The last script writes `submission.csv`.

## Results from the original runs

| Model | Mean accuracy (5-fold CV) | Kaggle accuracy |
| :--- | ---: | ---: |
| Baseline (70% of the training data) | Not measured | 0.76555 |
| XGBoost reference (all training data) | 0.8283 | 0.76076 |
| + Title | 0.8282 | Not submitted |
| + Title + age by title | 0.8249 | 0.75837 |
| + HasCabin | 0.8204 | Not submitted |
| **+ UpperBoy (best)** | **0.8305** | **0.77511** |
| Ensemble + UpperBoy | 0.8215 | 0.77511 |
| + UpperBoy + LargeFamily | 0.8294 | 0.77272 |
| + UpperBoy + name words | Not recorded | 0.77272 |

## From error analysis to the best model

The baseline used passenger class, sex, age, and two counts of relatives aboard. A breakdown of cross-validation errors by sex and class showed the most mistakes among third-class women (53 of 144) and first-class men (43 of 122).

In the training data, all 12 boys with the title “Master” in first or second class survived. This observation led to a new feature, `UpperBoy`. It equals 1 when the passenger’s name contains `Master.` and the passenger traveled in first or second class. Otherwise, it equals 0. The feature uses only the passenger’s name and class.

## Key findings

- Five-fold cross-validation gives a more reliable estimate of accuracy than a single small validation set.
- Changing one feature at a time makes it easier to tell which changes helped.
- The median and the trimmed mean are less sensitive to extreme values than the ordinary mean.
- Calculating fill values from the training split alone prevents information from the validation or test set from leaking into training.
- The ensemble tied the simpler XGBoost model on Kaggle. Both scored 0.77511.
- Adding titles, cabin availability, or a large-family indicator gave no clear improvement.

## Limits

The differences between Kaggle scores amount to only a few passengers. The pattern behind `UpperBoy` came from the same training data used for cross-validation. The small gain may not hold up on new data.
