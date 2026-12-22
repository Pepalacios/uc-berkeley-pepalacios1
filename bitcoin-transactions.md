# Illicit Bitcoin transactions

**UC Berkeley MIDS, DATASCI 207 final project, 2026. Team of four.**

We trained models to flag illicit Bitcoin transactions, such as scams and dark-market payments, among ordinary ones.

## Data

We used the [Elliptic dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) from Kaggle. After cleaning, it had 46,536 labeled transactions.

- **We removed 72 of the 165 features.** They were computed from data recorded after the test period, so using them would let the model see the future.
- **We split by time, not at random.** Models trained on steps 1-29, were tuned on steps 30-34 and were tested on steps 35-49. This is closer to real use, where a model only knows the past.

## My part

- Built the preprocessing pipeline: cleaning, the time-based split, feature selection and transforms.
- Combined the team's best feature ideas into 14 engineered features, added them to XGBoost and compared the result with our other models.

## Results

Scores are for the illicit class on the test period, from one random seed.

| Model | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Random forest | 0.665 | 0.578 | 0.618 | 0.641 |
| XGBoost | 0.738 | 0.581 | 0.650 | 0.682 |
| XGBoost + 14 engineered features | **0.806** | 0.567 | **0.666** | **0.705** |

The engineered features cut false alarms: about 81% of flagged transactions were illicit, up from 74%. Recall dropped slightly.

## The main lesson

All three models stopped working after step 43, when a dark market shut down and illicit behavior changed. For the best model, F1 fell from 0.766 on steps 35-42 to 0.024 on steps 43-49. A model like this needs monitoring and retraining, and one overall score would have hidden the problem.

## Credits

| Team member | Contribution |
|---|---|
| Ananya Kumar | Exploratory analysis, XGBoost model and tuning |
| Fischer Sherrod | Baseline and random forest, neighbor-comparison features |
| Medha Upadhyay | Exploratory analysis, volume-over-time features and input/output ratio ideas |
| Pedro Palacios | Preprocessing, final feature engineering and model comparison |

Feature names came from work by Šafář et al. (2026).

[The code I wrote](bitcoin-transactions/) is in this repo. My teammates' code isn't included.

**Tools:** Python, pandas, scikit-learn, XGBoost, Jupyter
