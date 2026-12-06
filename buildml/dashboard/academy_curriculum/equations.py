"""Structured equations for native MathML in the live and offline Academy."""

from __future__ import annotations

from typing import TypeAlias, TypedDict

from buildml.dashboard.academy_curriculum.equation_terms import EQUATION_TERMS, Terms

Math: TypeAlias = "str | tuple[Math, ...]"


class Equation(TypedDict):
    """Store an equation with text and input definitions for the reader."""

    label: str
    spoken: str
    expression: Math
    terms: Terms


class NoteNotation(TypedDict):
    """Store the explanatory text and equations shown in a concept note."""

    text: str
    equations: tuple[Equation, ...]


def row(*parts: Math) -> Math:
    return ("row", *parts)


def fraction(numerator: Math, denominator: Math) -> Math:
    return ("fraction", numerator, denominator)


def sub(base: Math, index: Math) -> Math:
    return ("sub", base, index)


def sup(base: Math, exponent: Math) -> Math:
    return ("sup", base, exponent)


def word(text: str) -> Math:
    return ("text", text)


def parens(*parts: Math) -> Math:
    return row("(", *parts, ")")


def absolute(part: Math) -> Math:
    return row("|", part, "|")


def hat(part: Math) -> Math:
    return ("over", part, "^")


def root(part: Math) -> Math:
    return ("root", part)


def equation(label: str, spoken: str, *parts: Math) -> Equation:
    return {
        "label": label,
        "spoken": spoken,
        "expression": row(*parts),
        "terms": EQUATION_TERMS.get(label, ()),
    }


PRECISION = equation(
    "Precision",
    "True positives divided by predicted positives.",
    word("Precision"),
    "=",
    fraction("TP", row("TP", "+", "FP")),
)
RECALL = equation(
    "Recall",
    "True positives divided by actual positives.",
    word("Recall"),
    "=",
    fraction("TP", row("TP", "+", "FN")),
)
FPR = equation(
    "False positive rate",
    "False positives divided by actual negatives.",
    word("False positive rate"),
    "=",
    fraction("FP", row("FP", "+", "TN")),
)
IQR = equation(
    "Interquartile range",
    "The third quartile minus the first quartile.",
    "IQR",
    "=",
    sub("Q", "3"),
    "−",
    sub("Q", "1"),
)
MI = equation(
    "Mutual information",
    "Target entropy minus the target entropy conditional on the feature.",
    "I",
    parens("X", ";", "Y"),
    "=",
    "H",
    parens("Y"),
    "−",
    "H",
    parens("Y", "|", "X"),
    "≥",
    "0",
)
VIF = equation(
    "Variance inflation factor",
    "One divided by one minus the R squared of the auxiliary regression for feature j.",
    sub("VIF", "j"),
    "=",
    fraction("1", row("1", "−", sup(sub("R", "j"), "2"))),
)
STANDARD = equation(
    "Standardization",
    "Subtract the training mean, then divide by the training standard deviation.",
    "z",
    "=",
    fraction(row("x", "−", sub("μ", word("train"))), sub("σ", word("train"))),
)
PREVALENCE = equation(
    "Positive prevalence",
    "Number of positive labels divided by the number of labelled observations.",
    "π",
    "=",
    fraction(sub("n", word("positive")), sub("n", word("labelled"))),
)
CALIBRATION = equation(
    "Calibration target",
    "Among observations with predicted probability p, the positive probability is p.",
    "P",
    parens("Y", "=", "1", "|", "s", parens("X"), "=", "p"),
    "=",
    "p",
)
BRIER = equation(
    "Brier score",
    "The average squared difference between a predicted probability and the observed zero or one.",
    word("Brier score"),
    "=",
    fraction("1", "n"),
    "∑",
    sup(parens(sub("p", "i"), "−", sub("y", "i")), "2"),
)


LESSON_EQUATIONS = {
    "column-roles": (
        equation(
            "Feature columns",
            "From the set of columns, choose those whose role is feature.",
            "F",
            "=",
            "{",
            "c",
            "∈",
            "C",
            ":",
            "r",
            parens("c"),
            "=",
            word("feature"),
            "}",
        ),
    ),
    "missingness-mechanisms": (
        equation(
            "Missing rate in a group",
            "Divide its missing readings by its expected readings.",
            sub("p", "g"),
            "=",
            fraction(sub("n", word("missing in group")), sub("n", word("expected in group"))),
        ),
    ),
    "target-encoding": (
        equation(
            "Smoothed category rate",
            "For category c, add its positive count to the smoothing weight times the training positive rate. Divide by its count plus the smoothing weight.",
            sub("p", "c"),
            "=",
            fraction(
                row(sub("a", "c"), "+", "α", "×", sub("p", word("train"))),
                row(sub("n", "c"), "+", "α"),
            ),
        ),
    ),
    "dataset-drift": (
        equation(
            "Two-sample Kolmogorov–Smirnov statistic",
            "The largest absolute difference between the training and comparison cumulative shares over all thresholds.",
            "D",
            "=",
            ("under", "max", "x"),
            absolute(
                row(sub("F", word("train")), parens("x"), "−", sub("F", word("later")), parens("x"))
            ),
        ),
    ),
    "unit-of-analysis": (
        equation(
            "Uniqueness check",
            "If each row should represent one unit, the row count should equal the count of distinct valid keys.",
            sub("n", word("rows")),
            "=",
            sub("n", word("distinct valid keys")),
        ),
    ),
    "missing-data": (
        equation(
            "Column missing rate",
            "Missing values in the column divided by all rows checked.",
            sub("p", word("missing")),
            "=",
            fraction(sub("n", word("missing")), sub("n", word("rows"))),
        ),
        equation(
            "Table completeness",
            "One minus missing cells divided by rows times columns.",
            word("Completeness"),
            "=",
            "1",
            "−",
            fraction(
                sub("n", word("missing cells")),
                row(sub("n", word("rows")), "×", sub("n", word("columns"))),
            ),
        ),
    ),
    "duplicate-records": (
        equation(
            "Extra rows",
            "Subtract the distinct row count from the total row count.",
            sub("n", word("extra rows")),
            "=",
            sub("n", word("rows")),
            "−",
            sub("n", word("distinct rows")),
        ),
        equation(
            "Extra rows per key",
            "Add the number of records beyond the first one for each key.",
            sub("n", word("extra keys")),
            "=",
            sub("n", word("rows")),
            "−",
            sub("n", word("distinct keys")),
        ),
    ),
    "constant-and-near-constant": (
        equation(
            "Dominant value rate",
            "Count of the most common value, including a missing value as a level, divided by the row count.",
            sub("p", word("mode")),
            "=",
            fraction(sub("n", word("mode")), sub("n", word("rows"))),
        ),
        equation(
            "BuildML's near-constant screen",
            "The dominant rate is at least 95 percent.",
            sub("p", word("mode")),
            "≥",
            "0.95",
        ),
    ),
    "high-cardinality": (
        equation(
            "Full one-hot width",
            "Sum the number of represented categories across the encoded columns.",
            sub("p", word("encoded")),
            "=",
            ("under", "∑", "j"),
            sub("k", "j"),
        ),
    ),
    "join-integrity": (
        equation(
            "Left key match rate",
            "Matched distinct left keys divided by distinct left keys checked.",
            sub("p", word("match")),
            "=",
            fraction(sub("n", word("matched left keys")), sub("n", word("distinct left keys"))),
        ),
        equation(
            "Rows contributed by a key in a left join",
            "Multiply the number of left rows by the number of right matches, using one when there are no matches.",
            sub("n", word("joined")),
            "=",
            sub("n", word("left")),
            "×",
            word("max"),
            parens("1", ",", sub("n", word("right"))),
        ),
    ),
    "univariate-distributions": (IQR,),
    "skew-and-transforms": (
        equation(
            "Population skewness",
            "The third central moment divided by the standard deviation cubed.",
            sub("γ", "1"),
            "=",
            fraction(row("E", "[", sup(parens("X", "−", "μ"), "3"), "]"), sup("σ", "3")),
        ),
    ),
    "correlation": (
        equation(
            "Pearson correlation",
            "Covariance divided by the product of the two standard deviations.",
            "r",
            "=",
            fraction(row("cov", parens("X", ",", "Y")), row(sub("σ", "X"), sub("σ", "Y"))),
        ),
    ),
    "mutual-information": (MI,),
    "mi-vs-correlation": (
        equation(
            "Pearson range",
            "Pearson correlation ranges from negative one to positive one.",
            "−1",
            "≤",
            "r",
            "≤",
            "1",
        ),
        MI,
        equation(
            "Discrete entropy in bits",
            "Sum each outcome's probability times its base-two logarithm and change the sign.",
            "H",
            parens("Y"),
            "=",
            "−",
            ("under", "∑", "y"),
            sub("p", "y"),
            sub("log", "2"),
            parens(sub("p", "y")),
        ),
    ),
    "variance-inflation": (VIF,),
    "interaction-effects": (
        equation(
            "Product interaction",
            "The interaction column is the product of the two input values.",
            sub("x", word("interaction")),
            "=",
            sub("x", "1"),
            "×",
            sub("x", "2"),
        ),
    ),
    "dimensionality-reduction": (
        equation(
            "PCA reconstruction",
            "The centered feature matrix is approximated by the retained scores times the transpose of the loading matrix.",
            sub("X", word("centered")),
            "≈",
            "T",
            sup("P", "⊤"),
        ),
    ),
    "feature-scaling": (STANDARD,),
    "sparsity-and-dimensionality": (
        equation(
            "Density of a matrix",
            "The number of nonzero entries divided by rows times columns.",
            word("Density"),
            "=",
            fraction(sub("n", word("nonzero")), row("n", "×", "p")),
        ),
    ),
    "data-splitting": (
        equation(
            "Test rows for a fractional size",
            "Round the number of rows times the requested test fraction up to an integer.",
            sub("n", word("test")),
            "=",
            "⌈",
            "n",
            "×",
            sub("s", word("test")),
            "⌉",
        ),
    ),
    "cross-validation": (
        equation(
            "Mean fold score",
            "Add the K validation scores and divide by K.",
            ("over", "s", "¯"),
            "=",
            fraction("1", "K"),
            ("limits", "∑", row("i", "=", "1"), "K"),
            sub("s", "i"),
        ),
    ),
    "leakage": (
        equation(
            "Fit on training data",
            "The estimated parameters come only from the training rows.",
            hat("θ"),
            "=",
            word("fit"),
            parens(sub("X", word("train"))),
        ),
        equation(
            "Apply to held-out rows",
            "Apply the transform with the fitted training parameters to the test rows.",
            sub("Z", word("test")),
            "=",
            sub("g", hat("θ")),
            parens(sub("X", word("test"))),
        ),
    ),
    "outlier-screens": (
        IQR,
        equation(
            "Lower and upper fences",
            "Subtract one and a half interquartile ranges from the first quartile and add it to the third quartile.",
            "L",
            "=",
            sub("Q", "1"),
            "−",
            "1.5",
            "×",
            "IQR",
            ",",
            "U",
            "=",
            sub("Q", "3"),
            "+",
            "1.5",
            "×",
            "IQR",
        ),
    ),
    "class-imbalance": (
        PREVALENCE,
        equation(
            "Binary majority baseline",
            "The larger of the positive and negative class proportions.",
            sub("a", word("baseline")),
            "=",
            word("max"),
            parens("π", ",", "1", "−", "π"),
        ),
    ),
    "thresholds-and-costs": (
        equation(
            "Error cost at threshold tau",
            "Multiply each kind of error by its cost and add the two totals.",
            "C",
            parens("τ"),
            "=",
            sub("c", "FN"),
            "×",
            "FN",
            parens("τ"),
            "+",
            sub("c", "FP"),
            "×",
            "FP",
            parens("τ"),
        ),
    ),
    "calibration": (CALIBRATION, BRIER),
    "probability-calibration": (CALIBRATION, BRIER),
    "confusion-matrix": (PRECISION, RECALL, FPR),
    "residual-diagnostics": (
        equation(
            "Residual",
            "The observed value minus the model's prediction.",
            sub("e", "i"),
            "=",
            sub("y", "i"),
            "−",
            hat(sub("y", "i")),
        ),
    ),
    "group-disparity": (
        equation(
            "Selection rate in group g",
            "True positives plus false positives divided by every row scored in the group.",
            sub("s", "g"),
            "=",
            fraction(row(sub("TP", "g"), "+", sub("FP", "g")), sub("n", "g")),
        ),
        equation(
            "Selection gap and ratio",
            "Subtract the smaller selection rate from the larger, then divide the smaller rate by the larger.",
            "Δ",
            "=",
            sub("s", word("max")),
            "−",
            sub("s", word("min")),
            ",",
            "ρ",
            "=",
            fraction(sub("s", word("min")), sub("s", word("max"))),
        ),
        RECALL,
        FPR,
    ),
    "sample-size-and-power": (
        equation(
            "Approximate standard error",
            "Square root of p times one minus p divided by the number of independent cases in the denominator.",
            "SE",
            parens(hat("p")),
            "≈",
            root(fraction(row(hat("p"), parens("1", "−", hat("p"))), "n")),
        ),
    ),
}

# The full notes have their own scope. Keep their explanations when an Academy
# lesson links to a wider concept, and typeset only that note's own equations.
_NOTE_FORMAL_TEXT = {
    "mutual-information": (
        "Independent variables have zero population mutual information. Estimates depend on encoding, estimator "
        "settings and sample size. Compare rankings across compatible inputs and validate with held-out data."
    ),
    "feature-scaling": (
        "Standard scaling centers and scales each feature using estimates from training data. Min–max scaling also "
        "uses training statistics. Apply the saved transform unchanged to validation and new observations."
    ),
    "target-encoding": (
        "Estimate a category's positive rate from the training labels and shrink it toward the training prior. "
        "Each training fold uses a mapping learned without its rows. Held-out or future observations use the mapping "
        "from the full training set. Categories with no observations use the relevant training prior."
    ),
    "dataset-drift": (
        "For numeric inputs compare the shapes of the empirical distributions. Categorical drift can be measured "
        "with Jensen–Shannon divergence. A change in the inputs can be measured before labels arrive. "
        "Evaluation on labelled observations is needed to measure a change in prediction errors."
    ),
    "group-disparity": (
        "BuildML finds the range of the defined group values for each rate. The selection ratio uses "
        "the lowest and highest selection rates. A group needs the relevant outcome class for recall "
        "or false positive rate to be defined."
    ),
    "probability-calibration": (
        "Reliability diagrams estimate the event frequency in groups of predicted probabilities. "
        "The standard Brier score decomposition adds reliability error and outcome uncertainty, "
        "then subtracts resolution."
    ),
    "variance-inflation": (
        "The auxiliary regression predicts one feature from the others. A VIF of one means the other "
        "features explain none of its centered variation. A VIF of five or ten may prompt a review. "
        "Whether it matters depends on the model and which coefficients you need to interpret."
    ),
    "class-imbalance": (
        "Positive prevalence is the probability that an observation belongs to the positive class. "
        "At low prevalence, accuracy and ROC AUC can look strong while precision at useful recall "
        "is poor. After resampling, check probability calibration and thresholds on data drawn "
        "from the intended population."
    ),
    "cross-validation": (
        "For each fold, fit on its training partition and score its held-out partition. Report the "
        "mean and standard deviation of the fold scores alongside the fold sizes. Grouped splits "
        "separate entities. Time splits keep evaluation after training and may leave early rows unscored."
    ),
    "leakage-boundary": (
        "Fit each learned step on training data and apply the saved rule to validation and test data. "
        "Fitting on pooled data or using the test result for model selection makes the evaluation depend "
        "on information the training process should never see."
    ),
    "outlier-handling": (
        "A cap replaces values below the lower fence with the lower fence, and values above the upper "
        "fence with the upper fence. Dropping removes rows with at least one flagged value. Estimate "
        "the fences from training data and apply them unchanged on held-out data."
    ),
    "missing-data": (
        "Imputation estimates a fill rule for each column from its observed training values. Apply "
        "the same rule when transforming new rows. If gaps can depend on the missing values, "
        "a simple fill or missingness indicator may leave important bias."
    ),
    "diagnostic-uncertainty": (
        "A statistic computed from one sample varies across possible samples. Use repeats, "
        "intervals or stable partitions to judge how much the observed value might move. A cutoff "
        "should prompt review unless it is validated for the decision."
    ),
}

_NOTE_EQUATIONS = {
    "mutual-information": LESSON_EQUATIONS["mutual-information"],
    "feature-scaling": LESSON_EQUATIONS["feature-scaling"],
    "target-encoding": LESSON_EQUATIONS["target-encoding"],
    "dataset-drift": LESSON_EQUATIONS["dataset-drift"],
    "group-disparity": LESSON_EQUATIONS["group-disparity"],
    "probability-calibration": LESSON_EQUATIONS["calibration"],
    "variance-inflation": LESSON_EQUATIONS["variance-inflation"],
    "class-imbalance": (PREVALENCE,),
    "cross-validation": LESSON_EQUATIONS["cross-validation"],
    "leakage-boundary": LESSON_EQUATIONS["leakage"],
    "outlier-handling": (
        LESSON_EQUATIONS["outlier-screens"][0],
        equation(
            "IQR fences",
            "The lower and upper quartiles extended by k interquartile ranges.",
            "L",
            "=",
            sub("Q", "1"),
            "−",
            "k",
            "×",
            "IQR",
            ",",
            "U",
            "=",
            sub("Q", "3"),
            "+",
            "k",
            "×",
            "IQR",
        ),
        equation(
            "Standard deviation fences",
            "Center the interval at the training mean and extend by tau standard deviations in each direction.",
            hat("μ"),
            "±",
            "τ",
            "×",
            hat("σ"),
        ),
    ),
    "missing-data": (
        equation(
            "Median fill for column j",
            "The median of the observed training values in column j.",
            sub("m", "j"),
            "=",
            word("median"),
            parens(sub("x", word("training, observed in j"))),
        ),
    ),
    "diagnostic-uncertainty": (),
}


# Notation for full notes whose explanations combine several mathematical ideas.
_EXTRA_NOTE_NOTATION: dict[str, NoteNotation] = {
    "anomaly-novelty-vs-unsupervised": {
        "text": "Fit the unsupervised detector on eligible training rows. With known-normal novelty detection, fit it on the normal training rows only. Use the resulting detector unchanged when scoring holdout.",
        "equations": (),
    },
    "automl-beyond-hpo": {
        "text": "A candidate can include a model family, a preprocessing recipe and hyperparameters. Compare candidates on the same selection data. Fit the chosen recipe and model on the full training partition before final evaluation.",
        "equations": (),
    },
    "automl-industry-backends": {
        "text": "The search backend proposes configurations during development. Select using the agreed development protocol and keep final test rows out of search.",
        "equations": (),
    },
    "automl-recipe-strategy-search": {
        "text": "In each fold, fit the recipe on the fitting rows, use it to transform both populations, fit the model on transformed fitting rows, and score the transformed fold. Use a separate test partition for final evaluation.",
        "equations": (),
    },
    "batch-leakage": {
        "text": "Keep source partitions disjoint before forming batches. Fit transforms on training rows and apply the fixed parameters to validation and test batches.",
        "equations": (),
    },
    "causal-assumptions": {
        "text": "If the measured covariates block the relevant backdoor paths, both treatments have support, and the observed outcome agrees with the corresponding potential outcome, compare conditional expected outcomes and average over the target covariate distribution.",
        "equations": (
            equation(
                "Backdoor-adjusted mean difference",
                "Average the difference between the conditional outcome means with treatment one and treatment zero, at the same covariates W.",
                word("ATE"),
                "=",
                "𝔼",
                "[",
                "𝔼",
                "[",
                "Y",
                "|",
                "T",
                "=",
                "1",
                ",",
                "W",
                "]",
                "−",
                "𝔼",
                "[",
                "Y",
                "|",
                "T",
                "=",
                "0",
                ",",
                "W",
                "]",
                "]",
            ),
        ),
    },
    "causal-t-learner": {
        "text": "Fit an outcome model for each treatment group. Score each target row under both models and average the paired differences.",
        "equations": (
            equation(
                "T-learner mean effect estimate",
                "Average the two fitted conditional mean predictions' difference over n target rows.",
                hat(word("ATE")),
                "=",
                fraction("1", "n"),
                sub("∑", "i"),
                parens(
                    sub(hat("μ"), "1"),
                    parens(sub("W", "i")),
                    "−",
                    sub(hat("μ"), "0"),
                    parens(sub("W", "i")),
                ),
            ),
        ),
    },
    "cbr-case-memory": {
        "text": "Build the case library from permitted training examples and their outcomes. For each query, use the configured distance to find its neighbours in that library.",
        "equations": (),
    },
    "decision-allocation": {
        "text": "Choose allocations with the greatest total estimated benefit subject to the budget. Use a binary variable for an indivisible choice, or a bounded share when the action can be divided.",
        "equations": (
            equation(
                "Total allocation benefit",
                "Sum the estimated benefit per item multiplied by the selected allocation.",
                sub("∑", "i"),
                sub("v", "i"),
                sub("x", "i"),
            ),
            equation(
                "Budget constraint",
                "The sum of per-item cost times the allocation must be at most budget B.",
                sub("∑", "i"),
                sub("c", "i"),
                sub("x", "i"),
                "≤",
                "B",
            ),
        ),
    },
    "early-stopping-partition": {
        "text": "For a loss, pick the epoch with the lowest validation loss. Then evaluate the saved checkpoint on test. For a score to maximize, use the highest validation result.",
        "equations": (
            equation(
                "Best epoch under a validation loss",
                "Choose the epoch t that minimizes validation loss.",
                sup("t", "∗"),
                "=",
                ("under", "argmin", "t"),
                sub("L", word("validation")),
                parens("t"),
            ),
        ),
    },
    "encoding-imputation-scaling": {
        "text": "Fit the imputation values, category vocabulary and scaling parameters on training rows. Apply the fitted steps in the same order for evaluation and serving.",
        "equations": (),
    },
    "engine-choice": {
        "text": "The engine and memory mode affect how the Session produces a design matrix. Check which operations stay in the backend and which materialize data before fitting.",
        "equations": (),
    },
    "ensemble-blending-holdout": {
        "text": "Fit base estimators on the base-training rows. Use their predictions on a separate blending holdout to fit the combiner. Use a further holdout to score the finished ensemble.",
        "equations": (
            equation(
                "Combiner prediction from two base predictions",
                "Apply the fitted combiner g to the two fitted base predictors' outputs for the same input x.",
                "ŷ",
                "=",
                "g",
                parens(sub("f", "1"), parens("x"), ",", sub("f", "2"), parens("x")),
            ),
        ),
    },
    "ensemble-stacking-oof": {
        "text": "For each fold, train the bases without that fold and predict its rows. Stack those out-of-fold predictions to train the meta-model. At inference, the refitted bases supply the same columns.",
        "equations": (),
    },
    "evaluation-partitions": {
        "text": "Use validation to choose among models or policies. Once the choice is fixed, score it on untouched test rows. Choices based on test outcomes break that separation.",
        "equations": (),
    },
    "feature-selection": {
        "text": "Estimate feature scores on training data. Choose a retained column set using the selection policy and apply it to every evaluated row in a fixed order.",
        "equations": (),
    },
    "federated-simulation": {
        "text": "Selected clients start from the round's global model and fit on their eligible training rows. The aggregate comes from the participating clients and their row counts.",
        "equations": (
            equation(
                "New shared model parameter",
                "Sum each client's local parameter times its eligible row count and divide by the participating count.",
                sub("w", row("t", "+", "1")),
                "=",
                fraction(
                    row(sub("∑", "k"), sub("n", "k"), sub("w", "k")),
                    row(sub("∑", "k"), sub("n", "k")),
                ),
            ),
        ),
    },
    "forecast-classical-ets-arima": {
        "text": "Exponential smoothing represents the series through a level and, where chosen, a trend and seasonality. ARIMA uses a differenced series and relates it to past observations and residuals. Read the selected order and validate on future time blocks.",
        "equations": (
            equation(
                "Example ARIMA with one difference and one lag",
                "The first difference equals phi times the previous difference plus a new residual, in an ARIMA one, one, zero model without drift.",
                "Δ",
                sub("y", "t"),
                "=",
                "φ",
                "Δ",
                sub("y", row("t", "−", "1")),
                "+",
                sub("ε", "t"),
            ),
        ),
    },
    "forecast-eval-protocols": {
        "text": "A rolling evaluation can refit or update after new actuals are known. For a fixed-origin forecast, generate all requested horizons from the same history and align the resulting values to their future timestamps.",
        "equations": (),
    },
    "graph-data-model": {
        "text": "The graph has a node set and an edge set. Attributes and labels can belong to nodes or edges. Preserve IDs and a common node order when joining features or reading model outputs.",
        "equations": (
            equation(
                "Graph components",
                "Graph G consists of node set V and edge set E.",
                "G",
                "=",
                parens("V", ",", "E"),
            ),
        ),
    },
    "ltr-pointwise": {
        "text": "Fit the scorer to one relevance judgment at a time. During evaluation, sort each query's candidates by its scores and measure the resulting order at the requested cutoff.",
        "equations": (
            equation(
                "Sum of pointwise training losses",
                "For each judgment i, compare the score of its features with the corresponding relevance label, then sum the losses.",
                sub("∑", "i"),
                "ℓ",
                parens("f", parens(sub("x", "i")), ",", sub("y", "i")),
            ),
        ),
    },
    "ltr-tabular-ranking": {
        "text": "One row describes one candidate within one query. Pointwise training predicts a judgment per row. Pairwise training learns which candidate should rank higher within a query.",
        "equations": (),
    },
    "metalearning-episodic": {
        "text": "Give the model labelled support from one task, then score it on disjoint query rows from that task. Hold out entire tasks if the result is intended to measure transfer to unfamiliar tasks.",
        "equations": (),
    },
    "metalearning-maml": {
        "text": "Make a task-specific copy with one or more support updates. MAML uses a query objective to update the shared initialization. Reptile instead moves the shared parameters toward the adapted copy.",
        "equations": (
            equation(
                "One support update",
                "Subtract the inner rate times the support-loss gradient from the shared parameters.",
                "θ′",
                "=",
                "θ",
                "−",
                "α",
                sub("∇", "θ"),
                sub("L", word("support")),
                parens("θ"),
            ),
        ),
    },
    "metalearning-prototypical": {
        "text": "Average the support feature vectors for each label. Assign a query to the class with the nearest centre in that fitted feature space.",
        "equations": (
            equation(
                "Nearest prototype prediction",
                "Choose the class k whose prototype c k minimizes Euclidean distance to the query x.",
                "ŷ",
                "=",
                ("under", "argmin", "k"),
                sub(parens("‖", "x", "−", sub("c", "k"), "‖"), "2"),
            ),
        ),
    },
    "metalearning-torch-prototypical": {
        "text": "Project all rows through the same encoder. Use support embeddings to form class means, then compare a query embedding with those means.",
        "equations": (
            equation(
                "Nearest embedded prototype",
                "Choose the class k whose support centre minimizes Euclidean distance to the encoded query.",
                "ŷ",
                "=",
                ("under", "argmin", "k"),
                sub(row("‖", sub("φ", "θ"), parens("x"), "−", sub("c", "k"), "‖"), "2"),
            ),
        ),
    },
    "multitask-multi-output": {
        "text": "A feature row can produce one prediction for each declared target. Keep training targets out of the feature inputs and compare holdout scores target by target.",
        "equations": (
            equation(
                "Multi-output prediction",
                "The fitted multi-output model returns a row of predictions for every input row.",
                hat("Y"),
                "=",
                sub("f", "θ"),
                parens("X"),
            ),
        ),
    },
    "multitask-target-roles": {
        "text": "Declare at least two targets for the multitask path. One target uses the ordinary supervised workflow. Check which columns remain available as features after assigning roles.",
        "equations": (),
    },
    "neuro-symbolic-hybrid": {
        "text": "A rule overlay acts on the prediction. A rules-as-features model uses indicators among its inputs. A repair step resolves supported constraints according to the chosen backend.",
        "equations": (),
    },
    "nlp-document-representation": {
        "text": "In sklearn's default smoothed mode, the inverse document frequency uses document counts from the fitting corpus. Multiply the document's term frequency by this weight before row normalization. If sublinear term frequency is enabled, use the logarithmic frequency for observed terms. Hashing instead maps tokens to fixed buckets and can collide.",
        "equations": (
            equation(
                "Smoothed inverse document frequency",
                "The natural log of one plus the fitting document count divided by one plus the term's document frequency, then add one.",
                word("idf"),
                parens("t"),
                "=",
                word("ln"),
                parens(fraction(row("1", "+", "N"), row("1", "+", word("df"), parens("t")))),
                "+",
                "1",
            ),
            equation(
                "Unnormalized term weight",
                "Multiply the frequency of term t in document d by the fitted inverse document frequency of t.",
                "w",
                parens("t", ",", "d"),
                "=",
                word("tf"),
                parens("t", ",", "d"),
                "×",
                word("idf"),
                parens("t"),
            ),
        ),
    },
    "nlp-keyphrases-vs-topics": {
        "text": "A keyphrase extractor ranks phrases that help summarize the text. RAKE uses how often words occur and how often they co-occur with other words in candidate phrases. TextRank spreads scores over a term graph.",
        "equations": (
            equation(
                "RAKE word score",
                "Divide the sum of co-occurrence degree and frequency by frequency.",
                fraction(
                    row(word("degree"), parens("w"), "+", word("frequency"), parens("w")),
                    row(word("frequency"), parens("w")),
                ),
            ),
        ),
    },
    "nlp-topic-models": {
        "text": "Non-negative matrix factorization approximates a document-term matrix with non-negative document-topic and topic-term weights. LDA models each document as a mixture of topic distributions. Coherence describes relationships among a topic's top terms. Read examples and term support alongside it.",
        "equations": (
            equation(
                "Document word probability in a topic mixture",
                "Sum the probability of word w within each topic k weighted by that topic's probability in document d.",
                "p",
                parens("w", "|", "d"),
                "=",
                sub("∑", "k"),
                "p",
                parens("w", "|", "k"),
                "p",
                parens("k", "|", "d"),
            ),
        ),
    },
    "online-class-discovery": {
        "text": "Declare the possible labels or infer them from the eligible training partition before the first incremental classification update. Keep that class order for later chunks and prediction.",
        "equations": (),
    },
    "online-partial-fit": {
        "text": "Each update continues from the fitted model state and uses the next eligible chunk. Separate the training stream from the data used to assess later performance.",
        "equations": (),
    },
    "probabilistic-uncertainty": {
        "text": "A Bayesian predictive distribution provides a model-based uncertainty estimate. A split conformal interval uses an order statistic of absolute calibration residuals from the development data. Evaluate the resulting coverage on independent data.",
        "equations": (
            equation(
                "Symmetric split conformal interval",
                "Use the point prediction minus the calibration radius and the point prediction plus that same radius.",
                "[",
                "ŷ",
                "−",
                "q",
                ",",
                "ŷ",
                "+",
                "q",
                "]",
            ),
        ),
    },
    "recommender-collaborative-filtering": {
        "text": "Organize eligible training interactions by user and item. Neighbour approaches compare interaction patterns. Factorization approximates the interaction matrix with user factors and item factors.",
        "equations": (
            equation(
                "User by item factorization",
                "Approximate the interaction matrix R by user factors U times the transpose of item factors V.",
                "R",
                "≈",
                "U",
                sup("V", "ᵀ"),
            ),
        ),
    },
    "recommender-content-based": {
        "text": "Use eligible item attributes to represent the user's history and compare that profile with candidate item vectors. Keep held-out interactions out of the profile fit.",
        "equations": (
            equation(
                "Weighted user profile",
                "Sum each item vector weighted by its interaction value, then divide by the sum of absolute interaction values.",
                "u",
                "=",
                fraction(
                    row(sub("∑", "i"), sub("r", "i"), sub("x", "i")),
                    row(sub("∑", "i"), absolute(sub("r", "i"))),
                ),
            ),
        ),
    },
    "rl-sb3-industry": {
        "text": "Train the selected policy through environment interactions, then compare frozen policies on a separate set of rollouts. Record the wrappers, action space, observation preparation and episode cap.",
        "equations": (),
    },
    "semisupervised-label-missingness": {
        "text": "Use a separate internal marker for missing training labels. Fit the label encoder on the observed classes and preserve their decoded meaning when predicting.",
        "equations": (),
    },
    "semisupervised-ssl-pipeline": {
        "text": "Fit the encoder with a pretext task on eligible training inputs. Use embeddings from the fitted encoder as features for the partially labelled training data.",
        "equations": (),
    },
    "semisupervised-train-only-fit": {
        "text": "Use partial labels in the training partition to fit the model. Predict for the requested partition and use its observed labels to calculate supervised metrics.",
        "equations": (),
    },
    "semisupervised-vs-novelty": {
        "text": "Semi-supervised classification uses observed labels and unlabelled training examples. Known-normal novelty detection fits a detector with eligible normal training examples and scores unusualness.",
        "equations": (),
    },
    "ssl-pretext-then-head": {
        "text": "Learn the encoder on the training pretext task, then freeze it to fit and compare a supervised head. Keep the downstream label budget and scoring data fixed when comparing representations.",
        "equations": (),
    },
    "symbolic-traces": {
        "text": "Declared rules are sorted from highest to lowest priority, with rule ID breaking ties. The trace records every match and identifies the first match in that order. If none match, the fallback supplies the prediction.",
        "equations": (),
    },
    "synthetic-fidelity-vs-tstr": {
        "text": "Fidelity compares the distributions of synthetic and real data. Train on synthetic, test on real (TSTR) instead measures how a model learned from synthetic training data scores on an independent real population.",
        "equations": (),
    },
    "synthetic-train-only-generator": {
        "text": "Fit the generator on eligible training data. Draw synthetic examples from that fitted generator and reserve original holdout rows for evaluation.",
        "equations": (),
    },
    "synthetic-vs-resample": {
        "text": "Resampling changes which existing rows are represented, often to adjust class balance. A generator estimates relationships among data values to produce rows from its fitted distribution.",
        "equations": (),
    },
    "training-curves": {
        "text": "Track the chosen metric after each epoch on the defined partitions. Select any early stopping point using validation, then use an independent test partition to estimate generalization.",
        "equations": (),
    },
    "unsupervised-train-fit-holdout-assign": {
        "text": "Learn the cluster representation and assignment rule from training data. Apply the fitted assignment to holdout and compute the reported internal metrics on those holdout assignments.",
        "equations": (),
    },
    "imitation-behavioral-cloning": {
        "text": "Fit the policy on demonstrated observations and actions. Compare it with separate demonstrations and use rollouts to check outcomes under its own actions.",
        "equations": (
            equation(
                "Example loss for a demonstrated action",
                "Compare the policy prediction at observation s with the demonstrated action a using the supervised loss.",
                "ℓ",
                parens("π", parens("s"), ",", "a"),
            ),
        ),
    },
    "rl-contextual-bandit": {
        "text": "The log contains the outcome of the chosen action. LinUCB ranks each action by its fitted reward estimate plus an uncertainty bonus.",
        "equations": (
            equation(
                "LinUCB action score",
                "The action's fitted reward plus alpha times the square root of its estimated uncertainty.",
                hat(sub("r", "a")),
                parens("x"),
                "+",
                "α",
                root(row(sup("x", "ᵀ"), sup(sub("A", "a"), "−1"), "x")),
            ),
        ),
    },
    "rl-offline-metrics": {
        "text": "The direct method predicts each candidate action's reward. Ordinary IPS weights matching logged rewards by logging probabilities and divides by the full evaluation count.",
        "equations": (
            equation(
                "Direct method",
                "Average the predicted reward of the candidate action for every evaluation row.",
                fraction("1", "n"),
                "∑",
                hat("r"),
                parens(sub("x", "i"), ",", "π", parens(sub("x", "i"))),
            ),
            equation(
                "Inverse propensity score",
                "Divide the sum of reward times the match indicator over the logging probability by the number of evaluation rows.",
                fraction("1", "n"),
                "∑",
                fraction(
                    row(
                        sub("r", "i"), "𝟙", "[", "π", parens(sub("x", "i")), "=", sub("a", "i"), "]"
                    ),
                    row(sub("π", "b"), parens(sub("a", "i"), "|", sub("x", "i"))),
                ),
            ),
        ),
    },
    "rl-gym-reinforce": {
        "text": "BuildML multiplies each sampled action's log-probability gradient by its discounted return after subtracting the episode mean.",
        "equations": (
            equation(
                "Centred weight for a sampled action",
                "The return from step t minus the mean return across the episode.",
                sub("G", "t"),
                "−",
                ("over", "G", "¯"),
            ),
        ),
    },
    "rl-tabular-q-learning": {
        "text": "Use the observed reward plus the discounted best next-state action value for a continuing transition. A terminal transition uses the reward alone.",
        "equations": (
            equation(
                "Continuing Q-learning target",
                "Reward plus gamma times the maximum Q value at the next state.",
                "r",
                "+",
                "γ",
                ("under", "max", "a′"),
                "Q",
                parens("s′", ",", "a′"),
            ),
        ),
    },
    "rl-sarsa-on-policy": {
        "text": "SARSA uses the next action sampled by the behaviour policy. Expected SARSA averages over the probabilities of the available next actions.",
        "equations": (
            equation(
                "SARSA target",
                "Reward plus gamma times the Q value for the selected next action.",
                "r",
                "+",
                "γ",
                "Q",
                parens("s′", ",", "a′"),
            ),
            equation(
                "Expected SARSA target",
                "Reward plus gamma times the sum of next action probabilities times their Q values.",
                "r",
                "+",
                "γ",
                ("under", "∑", "a′"),
                "π",
                parens("a′", "|", "s′"),
                "Q",
                parens("s′", ",", "a′"),
            ),
        ),
    },
    "rl-state-discretization": {
        "text": "Uniform binning uses the fitted edges on every later observation. BuildML's tabular route sets the same number of bins per Box dimension.",
        "equations": (
            equation(
                "Number of tabular states with equal bins",
                "With b bins and d dimensions there are b to the power of d state cells.",
                word("states"),
                "=",
                sup("b", "d"),
            ),
        ),
    },
    "rl-monte-carlo-returns": {
        "text": "Work backwards from the end of the episode. Add this step's reward and the discounted return from the following step.",
        "equations": (
            equation(
                "Return from step t",
                "G at t equals reward at t plus gamma times G at t plus one.",
                sub("G", "t"),
                "=",
                sub("r", "t"),
                "+",
                "γ",
                sub("G", row("t", "+", "1")),
            ),
        ),
    },
    "rl-n-step-td": {
        "text": "Add the observed rewards and then a discounted estimate of continuation if the trajectory has not ended. The displayed target uses a state value for continuation.",
        "equations": (
            equation(
                "General n-step target",
                "Sum the observed discounted rewards, then add gamma to the power n times the estimated state value after n transitions.",
                ("over", ("under", "∑", row("i", "=", "0")), row("n", "−", "1")),
                sup("γ", "i"),
                sub("r", row("t", "+", "i")),
                "+",
                sup("γ", "n"),
                "V",
                parens(sub("s", row("t", "+", "n"))),
            ),
        ),
    },
    "rl-actor-critic": {
        "text": "Compare an observed update target with the critic's estimate of the current state. An actor can use that estimate to weight a sampled action's update.",
        "equations": (
            equation(
                "One-step advantage estimate",
                "Reward plus gamma times the next state value minus the current state value.",
                "r",
                "+",
                "γ",
                "V",
                parens("s′"),
                "−",
                "V",
                parens("s"),
            ),
        ),
    },
    "tda-persistent-homology": {
        "text": "The filtration scale determines when a topological feature appears and disappears. Report the distance and scaling behind the diagram.",
        "equations": (
            equation(
                "Persistence of a finite interval",
                "Subtract birth from death.",
                word("persistence"),
                "=",
                word("death"),
                "−",
                word("birth"),
            ),
        ),
    },
    "tda-vectorization": {
        "text": "For a landscape, form a tent for each interval and sort their heights at each grid point. A silhouette averages the tent heights using persistence weights.",
        "equations": (
            equation(
                "Weighted average of the tent heights",
                "The sum of weights times the tent heights at t divided by the sum of the weights.",
                fraction(
                    row("∑", sub("w", "i"), sub("Λ", "i"), parens("t")), row("∑", sub("w", "i"))
                ),
            ),
        ),
    },
    "tda-supervised-head": {
        "text": "First transform a row using the fitted topology pipeline. Then apply the classifier or regressor. Both steps reuse training state on held-out records.",
        "equations": (
            equation(
                "Fitted prediction",
                "Apply the head h to the transformed input phi of x.",
                "ŷ",
                "=",
                "h",
                parens("φ", parens("x")),
            ),
        ),
    },
    "federated-fedavg": {
        "text": "Average matched coefficients from the participating clients. Each client's weight is its number of eligible fitting rows.",
        "equations": (
            equation(
                "Row-weighted model parameter",
                "Sum each participating client's count times its local parameter, then divide by the total participating row count.",
                sub("w", word("global")),
                "=",
                fraction(
                    row("∑", sub("n", "k"), sub("w", "k")),
                    row("∑", sub("n", "k")),
                ),
            ),
        ),
    },
    "federated-fedprox": {
        "text": "After each local epoch, subtract a multiple of the difference between the local and reference coefficients. Compare the effect on held-out cases by client.",
        "equations": (
            equation(
                "Local coefficient after the proximal pull",
                "Subtract mu times the difference between the local and global coefficients from the local coefficient.",
                sub("w", word("adjusted")),
                "=",
                sub("w", word("local")),
                "−",
                "μ",
                parens(sub("w", word("local")), "−", sub("w", word("global"))),
            ),
        ),
    },
    "categorical-encoding": {
        "text": "One-hot encoding uses the vocabulary learned from training. Dropping one level is a modelling choice. Ordinal encoding assigns integers in a declared order. Decide how to handle values absent from the training vocabulary.",
        "equations": (
            equation(
                "One-hot indicator",
                "The indicator is one when the input equals the category and zero otherwise.",
                sub("z", "v"),
                "=",
                "𝟙",
                "[",
                "x",
                "=",
                "v",
                "]",
            ),
        ),
    },
    "model-selection": {
        "text": "Compare candidates using the same validation design and scoring rule. If the score is a loss, choose the lower value. Using the final test during selection biases the reported result. An outer holdout or nested validation estimates the performance of the selection procedure.",
        "equations": (
            equation(
                "Choose the highest validation score",
                "Find the candidate index m that maximizes the score measured on validation data.",
                sup("m", "∗"),
                "=",
                ("under", "argmax", "m"),
                "S",
                parens(sub("f", "m"), ",", sub("D", word("validation"))),
            ),
        ),
    },
    "feature-importance": {
        "text": "Measure the score before and after shuffling a feature on the same evaluation rows. Use a metric oriented so that higher is better. A large drop means the fitted model relies on the feature for that score. Related features can share predictive information, so shuffling one may have little effect.",
        "equations": (
            equation(
                "Drop in score after permutation",
                "Subtract the score after shuffling feature j from the original score.",
                sub("Δ", "j"),
                "=",
                "S",
                parens("f", ",", "D"),
                "−",
                "S",
                parens("f", ",", sub("D", word("j shuffled"))),
            ),
        ),
    },
    "feature-binning": {
        "text": "Fit the edges on training data and use them unchanged on held-out data. The expression below uses left-closed intervals. Check the interval convention for the actual transformer and define how new extremes and missing values are handled.",
        "equations": (
            equation(
                "Assign a value to bin i",
                "The value is at or above the left edge and below the next edge.",
                sub("e", "i"),
                "≤",
                "x",
                "<",
                sub("e", row("i", "+", "1")),
            ),
        ),
    },
    "thresholds": {
        "text": "Use validation data to choose a threshold for the costs, capacity or error rates that matter. Changing the threshold changes the decisions while keeping the ranking scores fixed. Assess the locked operating point on an independent test.",
        "equations": LESSON_EQUATIONS["thresholds-and-costs"],
    },
    "decision-operating-point": {
        "text": "On validation data, price each missed positive and false alarm, and subtract the benefits of correct decisions when you have estimates for them. Apply any capacity or service constraints before comparing feasible thresholds.",
        "equations": (
            equation(
                "Net cost at threshold t",
                "Add false positive and false negative costs, then subtract the benefits of true positives and true negatives.",
                "C",
                parens("t"),
                "=",
                sub("c", "FP"),
                "×",
                "FP",
                parens("t"),
                "+",
                sub("c", "FN"),
                "×",
                "FN",
                parens("t"),
                "−",
                sub("b", "TP"),
                "×",
                "TP",
                parens("t"),
                "−",
                sub("b", "TN"),
                "×",
                "TN",
                parens("t"),
            ),
        ),
    },
    "decision-cost-matrix": {
        "text": "For each action, take its cost in every outcome and weight each cost by the predicted outcome probability. Choose the action with the lowest expected cost. The calculation relies on calibrated probabilities and costs that match the situation where the model is used.",
        "equations": (
            equation(
                "Minimum expected-cost action",
                "Choose the action that minimizes the sum of each outcome's probability times the cost of that action for that outcome.",
                sup("a", "∗"),
                parens("x"),
                "=",
                ("under", "argmin", "a"),
                ("under", "∑", "y"),
                "P",
                parens("Y", "=", "y", "|", "x"),
                sub("C", row("y", ",", "a")),
            ),
        ),
    },
    "probabilistic-split-conformal": {
        "text": "Sort the calibration scores and choose the score at the computed rank. If the rank exceeds the calibration count, BuildML requires more calibration rows or a larger miscoverage level for a finite cutoff. With absolute residual scores, add and subtract the cutoff around a prediction. For classification, compare each class's nonconformity score with the same cutoff.",
        "equations": (
            equation(
                "Calibration rank",
                "Round up the calibration count plus one, multiplied by the intended coverage.",
                "k",
                "=",
                "⌈",
                parens("n", "+", "1"),
                parens("1", "−", "α"),
                "⌉",
            ),
            equation(
                "Classification set membership",
                "Include the class when one minus its predicted probability is at most the cutoff.",
                "1",
                "−",
                "p",
                parens("y"),
                "≤",
                hat("q"),
            ),
        ),
    },
    "cbr-retrieve-reuse": {
        "text": "Inverse-distance reuse gives closer training cases more influence. A positive constant in the denominator keeps the exact-match weight finite.",
        "equations": (
            equation(
                "Weight from neighbour distance",
                "The weight of case i is one divided by its distance plus epsilon.",
                sub("w", "i"),
                "=",
                fraction("1", row(sub("d", "i"), "+", "ε")),
            ),
        ),
    },
    "nlp-token-attribution": {
        "text": "The score uses the feature vector observed for this document. To explain one class, add that class's weighted feature values and intercept.",
        "equations": (
            equation(
                "Linear decision function",
                "The class score is its bias plus the sum across features of each coefficient times its value for the document.",
                sub("s", "c"),
                parens("d"),
                "=",
                sub("b", "c"),
                "+",
                sub("∑", "j"),
                sub("w", row("c", ",", "j")),
                sub("x", "j"),
                parens("d"),
            ),
        ),
    },
    "nlp-extractive-summarization": {
        "text": "The retained sentence fraction describes compression. It does not establish that the selected text covers the necessary information.",
        "equations": (
            equation(
                "Fraction of sentences retained",
                "Divide the number of retained sentences by the number of original sentences.",
                word("Retained fraction"),
                "=",
                fraction(word("retained sentences"), word("source sentences")),
            ),
        ),
    },
    "synthetic-merge-provenance": {
        "text": "Track where each input row came from. If you append accepted generated records to training, the augmented size is the sum of the original and appended training counts.",
        "equations": (
            equation(
                "Augmented training count",
                "Add the real training row count and the number of accepted synthetic rows.",
                sub("n", word("augmented")),
                "=",
                sub("n", word("real train")),
                "+",
                sub("n", word("accepted synthetic")),
            ),
        ),
    },
    "automl-selection-honesty": {
        "text": "Nested evaluation averages the results from each outer assessment. The candidate in each outer fold was selected using only that fold's inner fit and selection data.",
        "equations": (
            equation(
                "Mean outer assessment score",
                "Sum the assessment scores from the outer folds and divide by their count.",
                sub(word("Mean score"), word("outer")),
                "=",
                fraction("1", "m"),
                sub("∑", "j"),
                sub("s", "j"),
            ),
        ),
    },
    "graph-gcn": {
        "text": "After adding self-loops, normalize each edge weight using the product of the endpoint degrees. These normalized edges determine the contribution of each neighbouring feature.",
        "equations": (
            equation(
                "Symmetric adjacency normalization",
                "The normalized entry for nodes i and j is the adjacency entry with self-loops divided by the square root of their degree product.",
                sub(hat("A"), row("i", ",", "j")),
                "=",
                fraction(
                    sub(("over", "A", "∼"), row("i", ",", "j")),
                    root(row(sub("d", "i"), sub("d", "j"))),
                ),
            ),
        ),
    },
    "kg-transe-distmult": {
        "text": "TransE scores a triple using the negative norm of its translation residual. DistMult adds coordinatewise products of the head, relation and tail embeddings.",
        "equations": (
            equation(
                "TransE score",
                "Negate the norm of the head embedding plus the relation embedding minus the tail embedding.",
                "s",
                parens("h", ",", "r", ",", "t"),
                "=",
                "−",
                "‖",
                "h",
                "+",
                "r",
                "−",
                "t",
                "‖",
            ),
            equation(
                "DistMult score",
                "Sum products of the head, relation and tail coordinates over the embedding dimensions.",
                "s",
                parens("h", ",", "r", ",", "t"),
                "=",
                sub("∑", "j"),
                sub("h", "j"),
                sub("r", "j"),
                sub("t", "j"),
            ),
        ),
    },
    "kg-link-prediction": {
        "text": "Filtered ranking removes other known true completions before locating the target. The reciprocal of that position measures how early the target appears.",
        "equations": (
            equation(
                "Reciprocal rank for one filtered completion",
                "Take one divided by the rank of the target after filtering other true completions.",
                "RR",
                "=",
                fraction("1", word("filtered rank")),
            ),
        ),
    },
    "ltr-ranking-metrics": {
        "text": "Graded nDCG discounts each item's gain by position and divides the result by the gain of the best possible order at the same cutoff.",
        "equations": (
            equation(
                "Grade gain at rank j",
                "Two raised to the relevance grade minus one, divided by log base two of rank plus one.",
                fraction(
                    row(sup("2", sub(word("grade"), "j")), "−", "1"),
                    row(sub(word("log"), "2"), parens("j", "+", "1")),
                ),
            ),
        ),
    },
    "recommender-ranking-metrics": {
        "text": "Precision uses the requested cutoff as its denominator. Recall divides by the number of known relevant items.",
        "equations": (
            equation(
                "Precision at k",
                "Divide the number of relevant recommended items by the requested list length k.",
                sub(word("Precision"), "k"),
                "=",
                fraction(word("relevant recommendations"), "k"),
            ),
            equation(
                "Recall at k",
                "Divide the relevant recommendations by the total number of eligible relevant items.",
                sub(word("Recall"), "k"),
                "=",
                fraction(word("relevant recommendations"), word("eligible relevant items")),
            ),
        ),
    },
    "rag-retrieval-metrics": {
        "text": "Choose a ranking cutoff and relevance unit. For document labels, repeated chunks from one document supply at most one match.",
        "equations": (
            equation(
                "Recall at k",
                "Divide the number of distinct relevant items retrieved within the cutoff by the number of labelled relevant items.",
                sub(word("Recall"), "k"),
                "=",
                fraction(word("relevant retrieved items"), word("relevant items")),
            ),
            equation(
                "Reciprocal rank",
                "The reciprocal of the rank of the first relevant result, or zero when there is no hit.",
                "RR",
                "=",
                fraction("1", word("first relevant rank")),
            ),
        ),
    },
    "activelearning-uncertainty": {
        "text": "Least-confidence priority rises as the largest predicted probability falls. It is one way to choose review candidates.",
        "equations": (
            equation(
                "Least-confidence priority",
                "Subtract the greatest class probability from one.",
                "u",
                parens("x"),
                "=",
                "1",
                "−",
                sub(word("max"), "c"),
                "p",
                parens("c", "|", "x"),
            ),
        ),
    },
    "ssl-masked-tabular": {
        "text": "Create a corrupted training input and preserve the original features as the target. This is the whole-vector squared-error average for one row.",
        "equations": (
            equation(
                "Mean squared reconstruction error",
                "Sum the squared feature residuals and divide by the number of features.",
                "L",
                "=",
                fraction("1", "d"),
                sub("∑", "j"),
                sup(parens(sub("x", "j"), "−", sub(hat("x"), "j")), "2"),
            ),
        ),
    },
    "ts-decomposition": {
        "text": "In an additive decomposition, subtract the trend and seasonal components from the observation to obtain the remainder.",
        "equations": (
            equation(
                "Additive decomposition",
                "The observed value at time t equals its trend plus its seasonal component plus its remainder.",
                sub("y", "t"),
                "=",
                sub("T", "t"),
                "+",
                sub("S", "t"),
                "+",
                sub("R", "t"),
            ),
        ),
    },
    "ts-changepoint-detection": {
        "text": "An illustrative segmentation objective sums the fit costs within segments and adds a penalty for each detected break. The penalty approach depends on the selected algorithm.",
        "equations": (
            equation(
                "Penalized segmentation objective",
                "Sum the segment costs and add beta times k for the k breaks.",
                sub("∑", "i"),
                "C",
                parens(sub(word("segment"), "i")),
                "+",
                "β",
                "⋅",
                "k",
            ),
        ),
    },
    "forecast-temporal-leakage": {
        "text": "A past-dated observation may be released later. Check that its availability time is within the information present at issuance.",
        "equations": (
            equation(
                "Availability at forecast origin",
                "The release time must be at or before the forecast origin.",
                sub("t", word("release")),
                "≤",
                sub("t", word("origin")),
            ),
        ),
    },
    "forecast-lag-features": {
        "text": "Form the feature at each target date from its previous observations. This assumes a regular sampling grid and keeps each series separate.",
        "equations": (
            equation(
                "Lagged feature",
                "For lag k at time t, use the observed value at time t minus k.",
                sub("x", row("t", ",", "k")),
                "=",
                sub("y", row("t", "−", "k")),
            ),
        ),
    },
    "forecast-univariate-vs-exog": {
        "text": "This schematic forecast depends on history available through the origin and a future covariate either supplied as known or specified as a scenario.",
        "equations": (
            equation(
                "Forecast conditional on future input",
                "The predicted target at t plus h depends on the available target history and on the supplied future covariate.",
                sub(hat("y"), row("t", "+", "h")),
                "=",
                "f",
                parens(sub(word("history"), "t"), ",", sub("x", row("t", "+", "h"))),
            ),
        ),
    },
    "forecast-horizon-generate": {
        "text": "The first prediction is the first step after the specified origin. Attach dates using the operating calendar when the result contains horizon steps only.",
        "equations": (
            equation(
                "Two successive forecast steps",
                "The first predicted value is indexed by t plus one, and the second by t plus two.",
                sub(hat("y"), row("t", "+", "1")),
                ",",
                sub(hat("y"), row("t", "+", "2")),
            ),
        ),
    },
    "forecast-metric-limits": {
        "text": "MAE and RMSE use the units of the outcome. RMSE gives larger misses more influence. A percentage error uses the observed value as its denominator, so values near zero can dominate. If you exclude near-zero observations, report the rule and the number of excluded points.",
        "equations": (
            equation(
                "Mean absolute error",
                "Average the absolute prediction errors.",
                "MAE",
                "=",
                fraction("1", "n"),
                ("under", "∑", "i"),
                absolute(row(sub("y", "i"), "−", hat(sub("y", "i")))),
            ),
            equation(
                "Root mean squared error",
                "Take the square root of the mean squared prediction error.",
                "RMSE",
                "=",
                root(
                    row(
                        fraction("1", "n"),
                        ("under", "∑", "i"),
                        sup(parens(sub("y", "i"), "−", hat(sub("y", "i"))), "2"),
                    )
                ),
            ),
            equation(
                "Absolute percentage error for one row",
                "Divide the absolute error by the absolute observed value and multiply by one hundred percent.",
                sub("APE", "i"),
                "=",
                fraction(
                    absolute(row(sub("y", "i"), "−", hat(sub("y", "i")))), absolute(sub("y", "i"))
                ),
                "×",
                "100%",
            ),
        ),
    },
    "probabilistic-bayesian-ridge": {
        "text": "Multiply the predictive standard deviation by the Gaussian critical value to obtain the half-width. This is a central model-based prediction interval.",
        "equations": (
            equation(
                "Gaussian prediction bounds",
                "Take the predictive mean plus or minus the chosen Gaussian multiplier times the predictive standard deviation.",
                "μ",
                "±",
                "z",
                "⋅",
                "σ",
            ),
        ),
    },
    "probabilistic-gaussian-process": {
        "text": "For this RBF similarity, distance is measured in units of the length scale. The exponent uses the squared distance.",
        "equations": (
            equation(
                "Unit-amplitude RBF kernel",
                "The kernel equals e raised to minus the squared distance divided by twice the squared length scale.",
                "k",
                parens("x", ",", "x′"),
                "=",
                sup(
                    "e",
                    row(
                        "−",
                        fraction(sup(absolute(row("x", "−", "x′")), "2"), row("2", sup("ℓ", "2"))),
                    ),
                ),
            ),
        ),
    },
    "ensemble-voting-vs-single-tree": {
        "text": "With equal soft voting, average probabilities for the same class across component models. Choose the class with the highest average.",
        "equations": (
            equation(
                "Equally weighted probability for one class",
                "Sum the probabilities for the same class across the models and divide by the number of models.",
                word("Mean class probability"),
                "=",
                fraction(row(sub("∑", "m"), sub("p", "m")), "M"),
            ),
        ),
    },
    "anomaly-train-fit-holdout-score": {
        "text": "Score a new observation using the frozen detector. BuildML selects the row when its score reaches the stored cutoff.",
        "equations": (
            equation(
                "Inclusive flag rule",
                "Select observation i when its anomaly score is at least tau.",
                sub("s", "i"),
                "≥",
                "τ",
            ),
        ),
    },
    "anomaly-isolation-forest": {
        "text": "Shorter average paths imply stronger evidence of isolation. The denominator is the reference path length for the tree sample size.",
        "equations": (
            equation(
                "Isolation score",
                "Two raised to the negative ratio of mean isolation path length to the reference length.",
                "s",
                parens("x"),
                "=",
                sup(
                    "2",
                    row(
                        "−",
                        fraction(
                            row(word("mean"), parens("h", parens("x"))), parens("c", parens("n"))
                        ),
                    ),
                ),
            ),
        ),
    },
    "anomaly-lof": {
        "text": "Divide the mean density of the neighbours by the density of the point. This comparison uses local reachability density.",
        "equations": (
            equation(
                "Local outlier factor",
                "Mean neighbour reachability density divided by reachability density of x.",
                "LOF",
                parens("x"),
                "=",
                fraction(word("mean neighbour density"), word("density of x")),
            ),
        ),
    },
    "anomaly-one-class-svm": {
        "text": "BuildML reverses the native decision value. The decision-zero policy flags values on the boundary or outside it.",
        "equations": (
            equation(
                "BuildML score from the estimator",
                "The anomaly score of x equals minus the estimator decision value of x.",
                "s",
                parens("x"),
                "=",
                "−",
                "f",
                parens("x"),
            ),
        ),
    },
    "anomaly-imbalance-metrics": {
        "text": "Precision uses the alert count. Recall uses the number of confirmed faults. Keep the inspection population visible when reporting both.",
        "equations": (PRECISION, RECALL),
    },
    "anomaly-autoencoder": {
        "text": "For one row, subtract the reconstructed value of each feature from its input value. Square the residuals and divide their sum by the number of features.",
        "equations": (
            equation(
                "Mean squared reconstruction error",
                "Sum the squared feature residuals and divide by the feature count d.",
                "s",
                parens("x"),
                "=",
                fraction("1", "d"),
                sub("∑", "j"),
                sup(parens(sub("x", "j"), "−", sub(hat("x"), "j")), "2"),
            ),
        ),
    },
    "anomaly-threshold-alert-rate": {
        "text": "For a contamination setting, use an upper quantile of training anomaly scores. A larger score means a more unusual observation. Score ties can change how many rows cross the threshold. Other policies can use a fixed score or the fitted detector's decision boundary.",
        "equations": (
            equation(
                "Threshold for a contamination fraction c",
                "Use the training score quantile at one minus the chosen contamination fraction.",
                "τ",
                "≈",
                sub("Q", row("1", "−", "c")),
                parens(sub("s", word("train"))),
            ),
        ),
    },
    "online-torch-continual": {
        "text": "Elastic weight consolidation adds a penalty for moving away from the earlier parameter anchor. Parameter importance determines how much each movement contributes.",
        "equations": (
            equation(
                "Elastic weight consolidation penalty",
                "Lambda times the sum of importance weights times squared changes from the anchored values.",
                "λ",
                sub("∑", "i"),
                sub("F", "i"),
                sup(parens(sub("θ", "i"), "−", sub(sup("θ", "∗"), "i")), "2"),
            ),
        ),
    },
    "multitask-chain": {
        "text": "The first estimator scores the original features. Later estimators can receive earlier predictions as additional inputs.",
        "equations": (
            equation(
                "Second prediction in a chain",
                "The second prediction uses the features and the first predicted target.",
                sub(hat("y"), "2"),
                "=",
                sub("f", "2"),
                parens("X", ",", sub(hat("y"), "1")),
            ),
        ),
    },
    "online-drift-disclose": {
        "text": "Compare each incoming chunk's feature mean with the initial reference. Use a small positive floor in the denominator for near-zero reference means. Inspect the feature and its context after a flag, because the comparison only measures a change in the mean.",
        "equations": (
            equation(
                "Relative shift in the feature mean",
                "Flag when the absolute change divided by the larger of the absolute initial mean and epsilon is at least one half.",
                fraction(
                    absolute(row(sub("μ", word("chunk")), "−", sub("μ", word("initial")))),
                    row(word("max"), parens(absolute(sub("μ", word("initial"))), ",", "ε")),
                ),
                "≥",
                "0.5",
            ),
        ),
    },
}


def note_notation(key: str | None) -> NoteNotation | None:
    """Find the structured notation for a concept note.

    The dashboard uses the structured expressions to render MathML. The
    Python concept note can still be read as text.

    Parameters
    ----------
    key : str or None
        Concept note key. Pass None when the lesson has no linked note.

    Returns
    -------
    NoteNotation or None
        Explanatory text and equations when display notation is available.
    """
    if key is not None and key in _EXTRA_NOTE_NOTATION:
        return _EXTRA_NOTE_NOTATION[key]
    if key is None or key not in _NOTE_FORMAL_TEXT:
        return None
    return {"text": _NOTE_FORMAL_TEXT[key], "equations": _NOTE_EQUATIONS[key]}
