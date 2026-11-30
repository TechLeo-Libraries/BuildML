# apex-uplift-studio

Estimate how a promotion changes spending on synthetic customer records.
Use a separate conversion model to help decide whom to contact.

Treatment assignment is confounded by RFM features; true spend ATE is about
1.2. The script declares causal assumptions, estimates promo ATE (AIPW)
with a placebo refute, trains a conversion scorer (optional spend ridge
disclosure), and selects threshold / knapsack promo allocation on
validation only.

## Data

The generated customer records include purchase history, a promotion indicator, and simulated spending.

## Leakage

Shared stratified split before causal / classical / decisions. Causal
assumptions declared before `session.causal.fit`. Promo budget knapsack /
threshold tuned on validation only. Test evaluated after each stage locks.

## What fails if leakage is ignored

Choose the promotion budget on validation, then use the test split to
estimate the policy's return. Declare the causal assumptions before
estimating the treatment effect. Fit the conversion model on training
rows so the test AUC describes held-out predictions.

## How to run

```bash
python proofs/apex-uplift-studio/script.py
```

## What you'll get

`results/` summary and per-stage JSON.

## Upstream

`uplift-marketing-causal`, `causal-treatment-effect`,
`loan-approval-classical`, `campaign-budget-optimize`,
`cost-sensitive-collections`.

## Limitations

Synthetic uplift DGP. ATE assumes declared unconfoundedness (not proven).
