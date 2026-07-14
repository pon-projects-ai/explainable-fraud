"""
Model + SHAP wrapper. Turns a single feature row into a probability and a
ranked list of signed feature contributions — same logic as
explain_transaction() in the model notebook, packaged for reuse.
"""

import shap
import pandas as pd

# Features an LLM can reason about without guessing what they mean.
# Anonymized C*/V* counters are real drivers (see SHAP analysis in the model
# notebook — they dominate the top ranks) but meaningless by name alone, so
# they're summarized as a group instead of explained individually.
INTERPRETABLE_FEATURES = {
    'TransactionAmt', 'hour', 'day_of_week',
    'missing_identity', 'missing_d8_block', 'missing_v_block',
    'uid_amt_exp_mean', 'uid_amt_exp_std', 'uid_amt_exp_max',
    'time_since_prev_uid', 'amt_vs_uid_history', 'uid_count_before',
    'card1', 'card2', 'card4', 'card6', 'addr1', 'addr2',
    'P_emaildomain', 'R_emaildomain', 'DeviceType', 'DeviceInfo',
}


class FraudExplainer:
    def __init__(self, model, background_data: pd.DataFrame):
        """
        model: trained LGBMClassifier
        background_data: a sample of encoded training/holdout data used by
            TreeExplainer to compute the base rate (E[f(X)]). A few thousand
            rows is enough — this does not need to be the full dataset.
        """
        self.model = model
        self.explainer = shap.TreeExplainer(model)

        base_value = self.explainer.expected_value
        if isinstance(base_value, (list, tuple)):
            base_value = base_value[-1]
        self.base_value = base_value

    def explain(self, X_row: pd.DataFrame, top_k: int = 8) -> dict:
        """
        X_row: single-row DataFrame, already through the full FE + encoding
            pipeline (see features.py), same columns/order as training.
        """
        assert len(X_row) == 1, "explain() takes one transaction at a time"

        proba = float(self.model.predict_proba(X_row)[:, 1][0])

        shap_values = self.explainer.shap_values(X_row)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        contrib = pd.Series(shap_values[0], index=X_row.columns)

        # Split into named, interpretable drivers vs. an aggregated
        # "everything else" bucket (mostly anonymized C*/V* counters).
        interp = contrib[contrib.index.isin(INTERPRETABLE_FEATURES)]
        other = contrib[~contrib.index.isin(INTERPRETABLE_FEATURES)]

        top_interp = interp.reindex(
            interp.abs().sort_values(ascending=False).index
        ).head(top_k)

        drivers = [
            {
                'feature': f,
                'value': float(X_row.iloc[0][f]),
                'shap': float(v),
                'direction': 'toward fraud' if v > 0 else 'toward legitimate',
            }
            for f, v in top_interp.items()
        ]

        return {
            'fraud_probability': proba,
            'drivers': drivers,
            'other_signals': {
                'count': int(len(other)),
                'net_contribution': float(other.sum()),
                'direction': 'toward fraud' if other.sum() > 0 else 'toward legitimate',
                'note': 'anonymized behavioral counters (C*/V* columns), not individually interpretable',
            },
        }
