# Titanic survival prediction

I wanted to predict who survived the Titanic. I used accuracy, the share of passengers whose outcomes I predicted correctly.

I worked with an AI assistant. I chose what to try and ran the code. The assistant explained the ideas and wrote the code.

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

## Results from my original runs

| Model | Mean accuracy (5-fold CV) | Kaggle accuracy |
| :--- | ---: | ---: |
| First baseline (70% of the training data) | Not measured | 0.76555 |
| XGBoost reference (all training data) | 0.8283 | 0.76076 |
| + Title | 0.8282 | Not submitted |
| + Title + age by title | 0.8249 | 0.75837 |
| + HasCabin | 0.8204 | Not submitted |
| **+ UpperBoy (best)** | **0.8305** | **0.77511** |
| Ensemble + UpperBoy | 0.8215 | 0.77511 |
| + UpperBoy + LargeFamily | 0.8294 | 0.77272 |
| + UpperBoy + name words | Not recorded | 0.77272 |

## How I got to my best model

I started with a baseline, then looked at where the model made mistakes. In `train.csv`, I noticed that all 12 boys with the title “Master” in first or second class survived.

I added a feature called `UpperBoy`. It equals 1 if the passenger’s name contains `Master.` and they traveled in first or second class. Otherwise, it equals 0. The feature uses only the passenger’s name and class. It never uses the survival label.

## What I learned

- I trust cross-validation more than a single small validation set because I can see how the model performs on several different splits.
- When I change one thing at a time, I can tell what helped.
- The median and the trimmed mean are less sensitive to extreme values than the ordinary mean.
- I learned to use only the training split to calculate values for filling in missing data. This prevents data leakage.
- My ensemble tied the simpler model’s Kaggle score of 0.77511.
- Several features that made sense to me gave no clear improvement.

## Limits

Only a few passengers separate my Kaggle scores. I also chose `UpperBoy` after looking at the training data. The gain is encouraging, but I need more evidence to know whether it will hold up on new data.
