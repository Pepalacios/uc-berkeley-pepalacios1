# Code: illicit Bitcoin transactions

My code from a four-person UC Berkeley team project. The [write-up](../bitcoin-transactions.md) covers the results and what each teammate did.

| File | What it does |
|---|---|
| `src/preprocessing.py` | Cleans the data, splits it by time, removes 72 leaky features and transforms skewed ones |
| `src/pedro_feature_engineering_xgboost.py` | Builds 14 engineered features and compares a random forest, XGBoost, and XGBoost with the new features |
| `results/pedro_feature_engineering_xgboost.csv` | Scores from the original project run |

## Run it

1. Download the [Elliptic dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) and put its CSV files in `data/raw/elliptic_bitcoin_dataset/`.
2. From this folder, run:

```
pip install -r requirements.txt
python src/preprocessing.py
python src/pedro_feature_engineering_xgboost.py
```

On a Mac, XGBoost also needs `brew install libomp`.

## Credits

I wrote the code in this folder. It builds on my teammates' work:

- **Fischer Sherrod:** neighbor-comparison feature ideas
- **Medha Upadhyay:** volume-over-time features and input/output ratio ideas
- **Ananya Kumar:** tuned XGBoost settings

Feature names and the list of address-level features come from Šafář, Pluskal, Veselý and Ryšavý (2026), "The enemy of reproducibility is opacity: What's inside the Elliptic bitcoin dataset (and why it is wrong)", *Forensic Science International: Digital Investigation* 57, 302124 ([repository](https://github.com/nesfit/DeanonymizedEllipticBitcoinDataset)).
