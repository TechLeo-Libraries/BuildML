# rivulet-stream-risk

Follow a risk model as it updates on a synthetic payment stream, then use
validation scores to choose which transactions to review.

Rare attacks arrive in a continuous feed. The script streams train-cursor
`partial_fit` updates (test never enters the stream), runs unsupervised
anomaly with validation-only threshold tuning, and selects cost-sensitive
threshold / knapsack policies on validation.

## Data

The script generates the payment stream and marks a small share of rows as attacks.

## Leakage

Stratified split before online / anomaly / supervised / decisions. Online
`partial_fit` consumes the train cursor only. Anomaly threshold + decision
policies tuned on validation only. Test evaluated once per stage after that
stage locks.

## What fails if leakage is ignored

Streaming updates that include test rows make online metrics meaningless.
Tuning thresholds on test inflates F1 and understates review cost. Fitting
the supervised scorer on the full table invents holdout ROC.

## How to run

```bash
python proofs/rivulet-stream-risk/script.py
```

## What you'll get

`results/` summary and per-stage JSON.

## Upstream

`stream-fraud-online`, `clickstream-online`, `payment-rail-anomaly`,
`network-intrusion-anomaly`, `cost-sensitive-collections`.

## Limitations

Synthetic payment rail. Missing extras are skipped with JSON disclosures
(`MissingExtraError`).
