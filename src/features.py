"""
Feature engineering for IEEE-CIS fraud model.
Ported from ieee-cis-fraud-detection-model.ipynb — same logic, same order.
Any change here must match the notebook, or served predictions will diverge
from what the model was trained on.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def add_missing_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Binary flags for column blocks that go missing together (see EDA)."""
    df = df.copy()
    df['missing_identity'] = df['id_37'].isna().astype(np.int8)
    df['missing_d8_block'] = df['D8'].isna().astype(np.int8)
    df['missing_v_block'] = df['V171'].isna().astype(np.int8)
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Hour of day / day of week from TransactionDT (seconds from unknown epoch)."""
    df = df.copy()
    df['hour'] = (df['TransactionDT'] // 3600) % 24
    df['day_of_week'] = (df['TransactionDT'] // 86400) % 7
    return df


def add_uid_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Leak-aware per-card history: expanding stats shifted by one step so each
    row only sees transactions strictly before it.

    IMPORTANT: this function assumes df is already sorted by TransactionDT
    and contains the full history for each uid. For a single new transaction
    served in production, history must come from a lookup (see inference.py),
    not from this function alone.
    """
    df = df.copy()
    df['uid'] = df['card1'].astype(str) + '_' + df['card2'].astype(str)
    df = df.sort_values('TransactionDT').reset_index(drop=True)

    for stat in ['mean', 'std', 'max']:
        df[f'uid_amt_exp_{stat}'] = (
            df.groupby('uid')['TransactionAmt']
            .transform(lambda x: x.expanding().agg(stat).shift(1))
        )

    df['time_since_prev_uid'] = df.groupby('uid')['TransactionDT'].diff()
    df['amt_vs_uid_history'] = df['TransactionAmt'] / df['uid_amt_exp_mean']
    df['uid_count_before'] = df.groupby('uid').cumcount()
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Full FE pipeline in the exact order used during training."""
    df = add_missing_flags(df)
    df = add_time_features(df)
    df = add_uid_history_features(df)
    return df


class CardinalityEncoder(BaseEstimator, TransformerMixin):
    """
    High-cardinality categoricals (>4 unique values) -> frequency encoding.
    Low-cardinality -> category codes, passed to LightGBM as native categoricals.

    Fit on train only. transform() applies the train-time mapping to any new
    data; unseen categories map to 0 instead of getting inconsistent codes.
    """

    def fit(self, X, y=None):
        X = X.copy()
        cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

        self.high_card_ = [c for c in cat_cols if X[c].nunique() > 4]
        self.low_card_ = [c for c in cat_cols if X[c].nunique() <= 4]

        self.freq_maps_ = {}
        for col in self.high_card_:
            self.freq_maps_[col] = X[col].value_counts()

        self.cat_maps_ = {}
        for col in self.low_card_:
            self.cat_maps_[col] = X[col].astype('category').cat.categories

        return self

    def transform(self, X):
        X = X.copy()

        for col in self.high_card_:
            X[col] = X[col].map(self.freq_maps_[col]).fillna(0)

        for col in self.low_card_:
            X[col] = pd.Categorical(X[col], categories=self.cat_maps_[col]).codes

        return X

    def get_low_card_cols(self):
        return self.low_card_
