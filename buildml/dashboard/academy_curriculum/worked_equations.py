"""Substitutions shown beside the figures in the Academy walkthroughs."""

from buildml.dashboard.academy_curriculum.equations import (
    Equation,
    equation,
    fraction,
    parens,
    root,
    row,
    sub,
    sup,
    word,
)


def rate(
    label: str, numerator: int, denominator: int, result: str, *, rounded: bool = False
) -> Equation:
    relation = "approximately" if rounded else "exactly"
    return equation(
        label,
        f"{numerator} divided by {denominator} is {relation} {result}.",
        fraction(str(numerator), str(denominator)),
        "≈" if rounded else "=",
        result,
    )


WORKED_EQUATIONS: dict[str, tuple[tuple[Equation, ...], ...]] = {
    "missing-data": (
        (rate("Missing measurements", 2, 6, "33.3%", rounded=True),),
        (
            equation(
                "Training median",
                "The median of eight, twelve and fourteen is twelve.",
                word("median"),
                parens("8", ",", "12", ",", "14"),
                "=",
                "12",
            ),
        ),
        (
            equation(
                "Pooled median",
                "The middle two values of the pooled set are twelve and fourteen. Their mean is thirteen.",
                fraction(row("12", "+", "14"), "2"),
                "=",
                "13",
            ),
        ),
    ),
    "duplicate-records": (
        (
            equation(
                "Extra copies",
                "Six rows minus five distinct rows leaves one extra copy.",
                "6",
                "−",
                "5",
                "=",
                "1",
            ),
        ),
        (
            equation(
                "Extra rows by key",
                "Six rows minus four distinct order and item keys leaves two extra rows.",
                "6",
                "−",
                "4",
                "=",
                "2",
            ),
        ),
    ),
    "correlation": (
        (),
        (),
        (
            equation(
                "Changing units",
                "One point eight times the Celsius variance divided by one point eight times the same variance equals one.",
                "r",
                "=",
                fraction(row("1.8", "×", sup("σ", "2")), row("1.8", "×", sup("σ", "2"))),
                "=",
                "1",
            ),
        ),
    ),
    "variance-inflation": (
        (),
        (
            equation(
                "Torque variance multiplier",
                "One divided by one minus zero point nine equals ten.",
                "VIF",
                "=",
                fraction("1", row("1", "−", "0.90")),
                "=",
                "10",
            ),
        ),
        (
            equation(
                "Torque standard error multiplier",
                "The square root of ten is approximately three point one six.",
                root("10"),
                "≈",
                "3.16",
            ),
        ),
    ),
    "cross-validation": (
        (),
        (
            equation(
                "Give each fold equal weight",
                "Average one half, two thirds, and eighteen twentieths to get about 68.9 percent.",
                fraction(
                    row(fraction("1", "2"), "+", fraction("2", "3"), "+", fraction("18", "20")), "3"
                ),
                "≈",
                "68.9%",
            ),
        ),
        (rate("Give each positive equal weight", 21, 25, "84%"),),
    ),
    "outlier-screens": (
        (
            equation(
                "Find the spread", "Eighteen minus ten equals eight.", "18", "−", "10", "=", "8"
            ),
        ),
        (
            equation(
                "Lower fence",
                "Ten minus one point five times eight equals minus two.",
                "L",
                "=",
                "10",
                "−",
                "1.5",
                "×",
                "8",
                "=",
                "−2",
            ),
            equation(
                "Upper fence",
                "Eighteen plus one point five times eight equals thirty.",
                "U",
                "=",
                "18",
                "+",
                "1.5",
                "×",
                "8",
                "=",
                "30",
            ),
        ),
    ),
    "sample-size-and-power": (
        (),
        (rate("Change per positive case in the small test", 1, 2, "50%"),),
        (
            equation(
                "Standard error with 20 positive cases",
                "The square root of zero point eight times zero point two divided by twenty is about 8.9 percent.",
                root(fraction(row("0.8", "×", "0.2"), "20")),
                "≈",
                "8.9%",
            ),
            equation(
                "Standard error with 200 positive cases",
                "Replace twenty with two hundred to get about 2.8 percent.",
                root(fraction(row("0.8", "×", "0.2"), "200")),
                "≈",
                "2.8%",
            ),
        ),
    ),
    "class-imbalance": (
        (rate("Fault prevalence", 10, 1000, "1%"),),
        (rate("Recall", 8, 10, "80%"), rate("Precision", 8, 20, "40%")),
        (rate("Accuracy for the review rule", 986, 1000, "98.6%"),),
    ),
    "calibration": (
        (
            equation(
                "Gap in the high-score group",
                "Eighty percent predicted minus sixty percent observed is a gap of twenty percentage points.",
                "0.80",
                "−",
                "0.60",
                "=",
                "0.20",
            ),
        ),
        (
            equation(
                "Mean squared error in the high-score group",
                "Weight the event and non-event squared errors by their observed shares.",
                "0.60",
                "×",
                sup(parens("0.80", "−", "1"), "2"),
                "+",
                "0.40",
                "×",
                sup(parens("0.80", "−", "0"), "2"),
                "=",
                "0.28",
            ),
        ),
        (
            equation(
                "Overall Brier score",
                "The groups contain the same number of cases, so average 0.28 and 0.16 to get 0.22.",
                fraction(row("0.28", "+", "0.16"), "2"),
                "=",
                "0.22",
            ),
        ),
    ),
    "confusion-matrix": (
        (rate("Precision", 12, 20, "60%"),),
        (rate("Recall", 12, 15, "80%"),),
        (rate("False positive rate", 8, 85, "9.4%", rounded=True),),
    ),
    "thresholds-and-costs": (
        (),
        (
            equation(
                "Cost at A",
                "Four misses at five units each plus ten false alarms at one unit each cost thirty units.",
                sub("C", "A"),
                "=",
                "4",
                "×",
                "5",
                "+",
                "10",
                "×",
                "1",
                "=",
                "30",
            ),
            equation(
                "Cost at B",
                "Two misses at five units each plus eighteen false alarms at one unit each cost twenty-eight units.",
                sub("C", "B"),
                "=",
                "2",
                "×",
                "5",
                "+",
                "18",
                "×",
                "1",
                "=",
                "28",
            ),
        ),
        (
            equation(
                "Apply the review limit",
                "A generates twenty-six alerts and fits the limit of thirty. B generates thirty-six alerts and exceeds it.",
                "26",
                "≤",
                "30",
                "<",
                "36",
            ),
        ),
    ),
    "group-disparity": (
        (
            rate("Group A selection rate", 20, 50, "40%"),
            rate("Group B selection rate", 18, 50, "36%"),
        ),
        (rate("Group A recall", 20, 25, "80%"), rate("Group B recall", 12, 12, "100%")),
        (
            rate("Group A false positive rate", 0, 25, "0%"),
            rate("Group B false positive rate", 6, 38, "15.8%", rounded=True),
        ),
    ),
    "join-integrity": (
        (
            equation(
                "Distinct-key coverage",
                "Two of three distinct keys matched, or about 66.7 percent.",
                fraction("2", "3"),
                "≈",
                "66.7%",
            ),
        ),
        (rate("Order coverage", 3, 4, "75%"),),
        (
            equation(
                "Left join output",
                "The four orders contribute two, two, one and one rows.",
                "2",
                "+",
                "2",
                "+",
                "1",
                "+",
                "1",
                "=",
                "6",
            ),
        ),
    ),
    "data-splitting": (
        (),
        (
            equation(
                "Row-based holdout",
                "Round up one hundred times twenty percent. This would hold out twenty rows.",
                "⌈",
                "100",
                "×",
                "0.20",
                "⌉",
                "=",
                "20",
            ),
        ),
    ),
    "leakage": (
        (),
        (
            equation(
                "Compare the two fit boundaries",
                "The training median is twelve. Adding the held-out reading changes it to thirteen.",
                word("median"),
                parens("8", ",", "12", ",", "14"),
                "=",
                "12",
                "≠",
                word("median"),
                parens("8", ",", "12", ",", "14", ",", "30"),
                "=",
                "13",
            ),
        ),
    ),
    "mi-vs-correlation": (
        (
            equation(
                "Paired products cancel",
                "Negative four plus one plus zero minus one plus four equals zero.",
                "−4",
                "+",
                "1",
                "+",
                "0",
                "−",
                "1",
                "+",
                "4",
                "=",
                "0",
            ),
        ),
        (),
        (
            equation(
                "Wear uncertainty removed by the setting",
                "The entropy is about 1.52 bits and the conditional entropy is zero.",
                "I",
                "=",
                "H",
                parens("Y"),
                "−",
                "0",
                "≈",
                "1.52",
                word(" bits"),
            ),
        ),
    ),
    "missingness-mechanisms": (
        (rate("Morning", 10, 100, "10%"), rate("Afternoon", 30, 100, "30%")),
        (
            equation(
                "Difference between shifts",
                "Thirty percent minus ten percent is twenty percentage points.",
                "0.30",
                "−",
                "0.10",
                "=",
                "0.20",
            ),
        ),
    ),
    "constant-and-near-constant": (
        (rate("Dominant rate for the flag and sensor", 96, 100, "96%"),),
    ),
    "feature-scaling": (
        (
            equation(
                "Training mean",
                "Ninety plus one hundred and ten divided by two is one hundred.",
                fraction(row("90", "+", "110"), "2"),
                "=",
                "100",
            ),
        ),
        (
            equation(
                "Population standard deviation",
                "The square root of the mean squared deviations is ten.",
                root(fraction(row(sup(parens("−10"), "2"), "+", sup("10", "2")), "2")),
                "=",
                "10",
            ),
        ),
        (
            equation(
                "Apply the training reference",
                "One hundred and thirty minus one hundred, divided by ten, is three.",
                fraction(row("130", "−", "100"), "10"),
                "=",
                "3",
            ),
        ),
    ),
    "dataset-drift": (
        (
            rate("Training at or below zero", 75, 100, "75%"),
            rate("Later period at or below zero", 55, 100, "55%"),
        ),
        (
            equation(
                "Maximum absolute difference",
                "Take the largest magnitude of the differences at minus one, zero and one.",
                word("max"),
                parens("0.20", ",", "0.20", ",", "0"),
                "=",
                "0.20",
            ),
        ),
    ),
    "target-encoding": (
        (rate("Training prior", 20, 100, "20%"),),
        (
            equation(
                "One positive in one row",
                "The numerator is one observed positive plus two prior positives. The denominator is one observed row and ten prior rows.",
                fraction(row("1", "+", "10", "×", "0.20"), row("1", "+", "10")),
                "=",
                fraction("3", "11"),
                "≈",
                "27.3%",
            ),
        ),
    ),
    "residual-diagnostics": (
        (
            equation(
                "North's first residual",
                "Eight observed minus six predicted is positive two.",
                "8",
                "−",
                "6",
                "=",
                "2",
            ),
        ),
        (
            equation(
                "Mean signed error",
                "The two underestimates of two cancel the two overestimates of two.",
                fraction(row("2", "+", "2", "−", "2", "−", "2"), "4"),
                "=",
                "0",
            ),
        ),
        (
            equation(
                "Root mean squared error",
                "The average squared error is four. Its square root is two.",
                root(fraction(row("4", "+", "4", "+", "4", "+", "4"), "4")),
                "=",
                "2",
            ),
        ),
    ),
}
