"""
End-to-end demo: load artifacts from Project 1, pick a couple of
transactions, explain them in plain language.

Requires artifacts/model.pkl, artifacts/encoder.pkl, artifacts/feature_columns.pkl
(exported from the Kaggle notebook) and a raw transaction sample to run
build_features() on. ANTHROPIC_API_KEY must be set in the environment.

sample_transactions.csv lists the 8 transactions shown in the demo.
sample_history.csv carries those same 8 rows plus each one's real
prior same-card transactions (pulled from train_transaction.csv), so
build_features()'s per-card history features (uid_amt_exp_*, etc.) are
computed correctly instead of coming out NaN for cards whose only
occurrence in a bare 8-row sample is the demo row itself.
"""

import __main__

import joblib
import pandas as pd
from anthropic import Anthropic
from dotenv import load_dotenv

from src.features import build_features, CardinalityEncoder
from src.explain import FraudExplainer
from src.llm import explain_in_plain_language

load_dotenv()

# encoder.pkl was pickled from a notebook, where CardinalityEncoder lived in
# __main__; register it there so joblib can resolve the class on unpickle.
__main__.CardinalityEncoder = CardinalityEncoder

ARTIFACTS = 'artifacts'


def load_artifacts():
    model = joblib.load(f'{ARTIFACTS}/model.pkl')
    encoder = joblib.load(f'{ARTIFACTS}/encoder.pkl')
    feature_columns = joblib.load(f'{ARTIFACTS}/feature_columns.pkl')
    return model, encoder, feature_columns


def prepare(raw_df: pd.DataFrame, encoder, feature_columns) -> pd.DataFrame:
    """Raw transaction rows -> model-ready encoded matrix, same pipeline as training."""
    df = build_features(raw_df)
    transaction_ids = df['TransactionID'].values
    df = df[feature_columns]  
    df = encoder.transform(df)
    df.index = transaction_ids
    return df


def main():
    model, encoder, feature_columns = load_artifacts()

    # Replace with real transactions — a holdout sample, or live data later.
    # raw carries genuine prior history for each target so history features
    # aren't NaN; target_ids picks out just the 8 curated rows to display.
    raw = pd.read_csv('sample_history.csv')
    target_ids = pd.read_csv('sample_transactions.csv')['TransactionID'].tolist()

    X_all = prepare(raw, encoder, feature_columns)
    X = X_all.loc[target_ids]

    explainer = FraudExplainer(model, background_data=X)
    client = Anthropic()  # reused across calls

    # Deliberate mix, not "first N": a legitimate transaction with real uid
    # history, the true-first-transaction edge case (NaN history), and a
    # fraud transaction with real uid history.
    demo_ids = [2987104, 2987240, 2987245]

    for txn_id in demo_ids:
        row = X.loc[[txn_id]]
        result = explainer.explain(row, top_k=6)
        text = explain_in_plain_language(result, client=client)

        print(f"--- transaction {txn_id} ---")
        print(f"p(fraud) = {result['fraud_probability']:.3f}")
        print(text)
        print()


if __name__ == '__main__':
    main()
