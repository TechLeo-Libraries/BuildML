"""Structured equations for native MathML in the live and offline Academy."""

from __future__ import annotations

from typing import TypeAlias, TypedDict

Math: TypeAlias = "str | tuple[Math, ...]"


class Equation(TypedDict):
    label: str
    spoken: str
    expression: Math


class NoteNotation(TypedDict):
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
    return {"label": label, "spoken": spoken, "expression": row(*parts)}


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


def note_notation(key: str | None) -> NoteNotation | None:
    """Return a note's display notation without changing its text API."""
    if key is None or key not in _NOTE_FORMAL_TEXT:
        return None
    return {"text": _NOTE_FORMAL_TEXT[key], "equations": _NOTE_EQUATIONS[key]}
