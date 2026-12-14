# Spaceship Titanic - Logistic Regression Baseline

Binary classification for the Kaggle competition
[Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic):
predict whether a passenger was transported to another dimension (`Transported`).

## Data
Download `train.csv` and `test.csv` from the competition page and put them in the project folder
(the CSV files are not included in this repo, per Kaggle's rules).

## Preprocessing
- Dropped `PassengerId` and `Name`
- Split `Cabin` into `deck` and `side` (`num` dropped)
- Added `TotalSpend` (sum of the 5 spending columns)
- Numeric columns: median imputation + `StandardScaler`
- Categorical columns: most-frequent imputation + `OneHotEncoder`
- Everything is wrapped in a scikit-learn `Pipeline` + `ColumnTransformer`

## Results (5-fold cross-validation accuracy)

| Experiment | CV accuracy |
|---|---|
| Logistic Regression (baseline) | 0.787 |
| + log1p on spending columns | 0.773 (worse) |
| + TotalSpend feature | 0.787 (no change) |
| Random Forest | 0.787 (same) |

Final model: Logistic Regression (simplest, same accuracy).

## Files
- `pred.py`: final pipeline and evaluation
- `experiments.py`: earlier experiments (log1p comparison)

## Next ideas
- Cabin number and group size (from `PassengerId`) as features
- Gradient boosting with tuned hyperparameters