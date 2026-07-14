# Explainable Fraud

SHAP + Claude explain individual predictions from the IEEE-CIS fraud model
(../ieee-cis-fraud-detection-model*.ipynb) in plain language.
transaction -> features.py -> model.pkl -> explain.py (SHAP) -> llm.py (Claude) -> explanation

`explain.py` splits SHAP contributions into named/interpretable drivers vs.
an aggregated bucket of anonymized C*/V* counters — Claude can't reason
about a column called "V258."

## Demo

Legit transaction, first-ever-transaction fraud case (NaN history —
correct, not a bug), and a fraud case with real history:

```
--- transaction 2987104 ---
p(fraud) = 0.031
This transaction scored very low risk, with a fraud probability of about 3%. The main individual factor pushing toward fraud was the account's historical average transaction amount (around $240), along with the card type used, but these were outweighed by several legitimacy signals — the card identifier, email domain, short time gap since the account's last transaction (39 units), and the overnight hour of the transaction all pushed toward "legitimate." Importantly, the largest factor by far was a large block of 420 anonymized behavioral counters, which together pushed strongly toward legitimate — this background signal outweighs all the named drivers combined, so the low-risk call is being driven mainly by these unnamed features rather than the individual factors listed above.

--- transaction 2987240 ---
p(fraud) = 0.910
This transaction was flagged with a very high fraud probability of 91.0%. Looking at the named factors, the card type (card6) and a missing address value (addr1) both pushed toward fraud, while the card2 value, the sender's email domain, the small transaction amount ($37.10), and typical-spending-pattern signal (uid_amt_exp_std) all pushed toward it looking legitimate. However, the biggest factor by far isn't in this named list — a large batch of 420 anonymized behavioral counters together contributed heavily and consistently toward fraud, far outweighing all the named drivers combined, so the model's decision here is really being driven mostly by those unlabeled signals rather than the specific features we can see.

--- transaction 2987245 ---
p(fraud) = 0.936
This transaction was flagged with a very high fraud probability of 93.6%. Looking at the individually named factors, most actually point toward it being legitimate — the low, stable transaction amount (around $37), the card2 value, and the email domain all reduce the risk score, with only the card6 field pushing toward fraud. However, this is overwhelmingly outweighed by a large group of 420 anonymized behavioral counters, which together contribute far more heavily toward fraud than all the named factors combined. In short, the model's decision here is driven almost entirely by these background behavioral signals rather than the specific transaction details we can name.
```

## Limitations

- **Explainability ceiling**: named features are consistently outweighed by
  ~420 anonymized counters — even the highest-confidence fraud case is
  explained almost entirely by the unnamed signal block, not by anything
  interpretable. Dataset constraint, not a pipeline bug.
- **History needs batch context**: per-card stats in features.py require a
  card's full prior history in the same call (see docstring). Demo ships
  sample_history.csv for this; a live service would need a lookup store
  updated incrementally, not built yet.

## Setup

```bash
pip install -r src/requirements.txt
export ANTHROPIC_API_KEY=...
python3 demo.py
```

Requires artifacts/{model.pkl, encoder.pkl, feature_columns.pkl}.
