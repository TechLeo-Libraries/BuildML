# mosaic-warranty-desk

Review synthetic warranty claims using similar past cases, rules learned
from training claims, and a separate approval score.

The script builds CBR case memory from train claims only, induces symbolic
decision-tree guardrails on the same split, and fits a classical logistic
scorer for calibrated approve scores.

## Data

The generated warranty claims include both case features and approval outcomes.

## Leakage

Stratified split before CBR / symbolic / classical. CBR case memory built
from train cases only. Symbolic rules induced on the same train split;
test after lock. Classical scorer uses `inject_split`: never refits on
test.

## What fails if leakage is ignored

Putting test claims into CBR memory makes accuracy meaningless. Inducing
guardrail rules on the full book looks more "fair" than they would in
production. Fitting classical scores on the full table invents holdout ROC.

## How to run

```bash
python proofs/mosaic-warranty-desk/script.py
```

## What you'll get

`results/` summary and per-stage JSON.

## Upstream

`warranty-cbr-memory`, `case-memory-claims`, `policy-rules-neuro-symbolic`,
`compliance-neuro-symbolic`, `loan-approval-classical`.

## Limitations

Synthetic warranty claims. CBR is not RAG.
