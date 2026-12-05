"""Detector-specific Academy lessons with small, interpretable score examples."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction, row, sup
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

ANOMALY_METHOD_LESSONS = {
    "anomaly-isolation-forest": reviewed_lesson(
        question="Why can a single extreme reading be easy for a random tree to isolate?",
        meaning=(
            "An Isolation Forest repeatedly splits the data along randomly chosen features and thresholds. A point far from the other observations can be separated after relatively few decisions.",
            "The fitted forest combines that evidence over many trees. BuildML exposes larger anomaly scores for observations the forest finds easier to isolate.",
        ),
        case=WorkedCase(
            "A point beyond the cloud is isolated by the first split",
            "Consider one feature with training values 0, 1, 2 and 12. Trace an illustrative tree that first splits between 2 and 12, then separates the crowded readings. Actual forest paths vary.",
            ("Point", "First branch", "Decisions to isolate"),
            (("12", "Alone above 5", "1"), ("1", "With 0 and 2 below 5", "3 in this tree")),
            "A short path for 12 supplies evidence of unusualness. Check whether many trees agree and whether this difference identifies real faults in the relevant data.",
        ),
        walkthrough=(
            (
                "Make the first partition",
                "A split at five sends 12 to a leaf and leaves the other three readings together.",
            ),
            (
                "Trace a typical reading",
                "Splits at 0.5 and 1.5 are enough to isolate the middle reading after three decisions in total.",
            ),
            (
                "Move from one tree to a forest",
                "Each tree may draw different samples and split points. The deployed score reflects the aggregate paths and their normalization.",
            ),
        ),
        why=(
            "Isolation can find unusual multivariate rows without requiring labelled faults or a Euclidean distance to a global centre.",
            "An unusual row could reflect a new normal operating mode or an input error. Confirm the operational meaning before escalating it as a fault.",
        ),
        read=(
            (
                "Use the score orientation returned by BuildML",
                "Compare scores within the same fitted plan and read the cutoff beside them.",
            ),
            (
                "Check the evidence at your capacity",
                "Review high-score records from several sources and measure whether important known faults reach the top of the list.",
            ),
        ),
        technical=(
            "The score is a decreasing transformation of normalized path length. Leaf-size adjustments matter if the fit stops before fully isolating a point.",
            "Purely axis-aligned splits can be inefficient when the anomaly is a subtle combination of correlated features. Validate on that type of anomaly if it matters.",
        ),
        adapt=(
            (
                "Select features that distinguish faults",
                "Keep measurement units and feature definitions stable. Consider a derived temperature difference if paired readings matter.",
            ),
            (
                "Repeat if the ranking is unstable",
                "Try more trees or compare across seeds and sample sizes on development data. Use the same held-out reference for comparisons.",
            ),
        ),
        pitfalls=(
            (
                "Reading the score as a fault probability",
                "Use labelled evidence for probabilities or decision quality.",
            ),
            (
                "Assuming a large score proves corrupt data",
                "Inspect the original records and alternative normal regimes before discarding anything.",
            ),
        ),
        exercise=(
            "If a different first threshold puts 12 and 2 together, is the example disproved?",
            "No. One tree can keep them together. Isolation Forest uses their typical isolation depth over many random trees.",
        ),
        python=(
            "Fit a small forest and check the ordering for two new cases.",
            """from sklearn.ensemble import IsolationForest

train = [[0], [1], [2], [3], [4], [5], [6], [7]]
model = IsolationForest(n_estimators=128, random_state=0).fit(train)
near, far = -model.score_samples([[3.5], [20]])
print("Farther reading scores higher:", far > near)""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Illustrative path lengths",
                    "The middle reading takes three splits, compared with one for the extreme reading.",
                    "1",
                    "+",
                    "1",
                    "+",
                    "1",
                    "=",
                    "3",
                ),
            ),
        ),
    ),
    "anomaly-lof": reviewed_lesson(
        question="Is this point sparse compared with its own neighbours?",
        meaning=(
            "Local Outlier Factor compares a point's estimated local density with its neighbours' densities. A sparse neighbourhood can be ordinary if its points have similar local densities.",
            "A point beside a dense group can have a high score if it has lower density than its neighbours. The neighbour count and feature distance define that comparison.",
        ),
        case=WorkedCase(
            "A reading in the quiet regime is less unusual than a reading at a crowded edge",
            "Use representative local reachability densities for two candidate points. The units match because the same distance definition is used throughout.",
            ("Candidate", "Own density", "Mean neighbour density", "Density ratio"),
            (
                ("Inside quiet regime", "2", "2.2", "1.10"),
                ("Edge of dense regime", "4", "12", "3.00"),
            ),
            "The point with the smaller absolute density has the lower ratio. Its neighbours are similarly sparse. The dense-edge point stands out locally.",
        ),
        walkthrough=(
            (
                "Calculate each relative density",
                "For the quiet point, divide 2.2 by two. For the edge point, divide 12 by four.",
            ),
            (
                "Read the relative comparison",
                "A ratio near one means similar densities in this illustration. A ratio of three means the neighbours have three times the point's local density on average.",
            ),
            (
                "Check how neighbours were found",
                "If the chosen neighbour count crosses into another operating regime, the comparison changes. Inspect the actual neighbour set before acting.",
            ),
        ),
        why=(
            "Global distance can overflag a valid quiet regime if it is far from the most common regime.",
            "A local method helps when neighbourhoods have enough observations to serve as reference groups. A tiny regime can still be swallowed by its surroundings.",
        ),
        read=(
            (
                "Inspect the distance inputs",
                "Check how variables were scaled and whether one feature overwhelms all others.",
            ),
            (
                "Explain individual alerts with their neighbours",
                "Compare the alert with nearby reference values and check whether they represent the same regime.",
            ),
        ),
        technical=(
            "LOF uses reachability distances, which floor pairwise distances at a neighbour's distance to its own boundary neighbour. The local reachability density is the inverse of mean reachability distance.",
            "BuildML uses sklearn's new-observation scoring interface and reverses its score sign. The API used to fit or describe training scores differs from the interface for new observations.",
        ),
        adapt=(
            (
                "Set a neighbourhood scale with validation",
                "Compare choices of neighbour count under a fixed feature representation and inspect rare operating modes.",
            ),
            (
                "Retain enough normal support",
                "For sparse groups, verify that the relevant neighbours are actually present in the reference set.",
            ),
        ),
        pitfalls=(
            (
                "Relying on raw units for mixed measurements",
                "Scale fit inputs where needed before comparing distances.",
            ),
            (
                "Expecting one neighbour count to suit every regime",
                "Review performance by regime and consider a different method if stable neighbourhoods do not exist.",
            ),
        ),
        exercise=(
            "If both local densities for the quiet regime are halved, what happens to its displayed ratio?",
            "It stays at 1.10. Both numerator and denominator change by the same factor.",
        ),
        python=(
            "Compute the two density ratios from the case.",
            """for name, own, neighbours in [("Quiet", 2, [2, 2.4]), ("Edge", 4, [10, 14])]:
    ratio = sum(neighbours) / len(neighbours) / own
    print(f"{name}: {ratio:.2f}")""",
        ),
        worked_equations=(
            (
                equation(
                    "Density ratio for the edge point",
                    "Twelve divided by four gives three.",
                    fraction("12", "4"),
                    "=",
                    "3",
                ),
            ),
        ),
    ),
    "anomaly-one-class-svm": reviewed_lesson(
        question="What do signs mean on either side of the fitted boundary?",
        meaning=(
            "A one-class SVM fits a support region for its training data. A kernel lets the boundary curve around patterns in the feature space.",
            "Under BuildML's decision-zero policy, a nonpositive estimator decision value gives an alert. BuildML reverses the decision function so higher scores mean more unusual.",
        ),
        case=WorkedCase(
            "The boundary and the score use opposite signs",
            "A fitted model gives three decision-function values on new sensor windows. The plan uses the zero cutoff on reversed scores.",
            ("Window", "Estimator decision value", "BuildML score", "Alert"),
            (
                ("A", "0.40", "−0.40", "No"),
                ("B", "−0.10", "0.10", "Yes"),
                ("C", "0.00", "0.00", "Yes"),
            ),
            "B is outside the fitted region, and C is exactly at the boundary. Both receive an alert with the inclusive zero rule.",
        ),
        walkthrough=(
            (
                "Read the native decision sign",
                "Positive A is on the inside. Negative B is on the outside. Zero is the boundary.",
            ),
            (
                "Convert to a high-is-unusual score",
                "Negating −0.10 gives 0.10. At cutoff zero this is selected. A's score becomes negative and falls below the cutoff.",
            ),
            (
                "Include the equality case",
                "C's score is zero and the stored rule uses greater than or equal. Keep this convention when reproducing decisions.",
            ),
        ),
        why=(
            "It is easy to select the wrong cases when moving between a raw estimator and an anomaly reporting interface.",
            "The score helps order observations relative to a learned region. Fault labels are still needed to establish useful detection rates.",
        ),
        read=(
            (
                "Check the stored threshold policy",
                "A quantile cutoff or fixed score can select a different subset from the zero rule.",
            ),
            (
                "Check the fit population and scaling",
                "Use the same feature transformations on new rows and see whether normal holdout modes fall disproportionately outside.",
            ),
        ),
        technical=(
            "For the standard one-class SVM formulation, under its regularity conditions nu is an upper bound on the training fraction of errors and a lower bound on the fraction of support vectors.",
            "The RBF kernel's gamma sets a length scale in feature space. A different scaling or gamma can change the region substantially. The training bound does not promise a holdout alert rate.",
        ),
        adapt=(
            (
                "Fit scaling within the training boundary",
                "Keep the fitted scale parameters with the deployed representation.",
            ),
            (
                "Test kernel settings for your intended rate",
                "Use held-out normal cases and any confirmed faults. Compare sensitivity by operating mode and run time for the ready-to-score workload.",
            ),
        ),
        pitfalls=(
            (
                "Treating the native decision value as a high-is-unusual score",
                "Use the BuildML orientation consistently with the stored cutoff.",
            ),
            (
                "Reading nu as an exact alert quota",
                "Measure false alerts and actual workload on independent data.",
            ),
        ),
        exercise=(
            "What if the BuildML cutoff becomes 0.05?",
            "Only B remains selected. C falls below 0.05 even though it was exactly on the learned boundary.",
        ),
        python=(
            "Convert the three native decision values and apply the zero rule.",
            """for name, decision in [("A", .40), ("B", -.10), ("C", 0.0)]:
    score = -decision
    print(f"{name}: alert {score >= 0.0}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Reverse the decision sign for B",
                    "The negative of minus zero point one is plus zero point one.",
                    "−",
                    "(",
                    "−0.10",
                    ")",
                    "=",
                    "0.10",
                ),
            ),
        ),
    ),
    "anomaly-pyod-hbos-copod-ecod": reviewed_lesson(
        question="Can common individual values form an unusual pair?",
        meaning=(
            "HBOS scores observations using feature histograms. COPOD and ECOD combine empirical feature-tail evidence with different rules. In BuildML these methods use the optional PyOD backend.",
            "All three can be useful comparisons for marginal extremes. A score built from separate feature distributions may miss a fault that appears only in the relationship between features.",
        ),
        case=WorkedCase(
            "Both temperatures are common, but their disagreement is new",
            "Two thermometers reading the same chamber normally agree. Each instrument has seen 20 and 26 degrees many times, with the following observed pairs.",
            ("Reading pair", "Training occurrences", "Gap"),
            (("20 and 20", "30", "0"), ("26 and 26", "30", "0"), ("20 and 26", "0", "6")),
            "The crossed pair is new even though each reading is familiar. A temperature-gap feature exposes the mismatch to a detector that scores features separately.",
        ),
        walkthrough=(
            (
                "Read the separate distributions",
                "Twenty occurs in half of the first readings and 26 in half of the second. Both are individually familiar.",
            ),
            (
                "Read the joint pattern",
                "The two sensors always agree in the known reference. None of the 60 pairs has the crossed pattern.",
            ),
            (
                "Test a derived feature",
                "The absolute temperature difference is zero on all training pairs and six for the candidate. Compare alerts on real held-out mismatches and allowed measurement noise.",
            ),
        ),
        why=(
            "Marginally ordinary faults can be missed if an evaluation set contains only obvious single-feature spikes.",
            "A derived feature can express a known invariant directly and make the proposed alert intelligible to the operator.",
        ),
        read=(
            (
                "Check which backend and method ran",
                "Confirm the extras are available and read the resulting score direction and threshold.",
            ),
            (
                "Compare failure types",
                "Inspect isolated feature extremes, cross-feature inconsistencies and benign conditions that also make features disagree.",
            ),
        ),
        technical=(
            "HBOS uses per-feature histograms with an independence approximation. COPOD estimates empirical tail evidence through a copula-based construction. ECOD computes feature-wise empirical tail evidence. None of these descriptions makes the resulting score a calibrated probability of fault.",
            "The example isolates a limitation of separate marginals. It does not assert a particular numeric PyOD score for a constant derived feature.",
        ),
        adapt=(
            (
                "Choose relationships that have domain meaning",
                "For paired sensors, preserve device and timestamp alignment before building a gap. Decide what difference is meaningful given known tolerances.",
            ),
            (
                "Compare detectors fairly",
                "Use the same frozen holdout, score orientation and alert workload. Install the industry extra if running these backend comparisons.",
            ),
        ),
        pitfalls=(
            (
                "Comparing unsupported raw scores across estimators",
                "Compare ranking quality at the same review capacity or use an explicitly calibrated quantity.",
            ),
            (
                "Using arbitrary feature combinations",
                "Validate new features against known measurements and realistic benign changes.",
            ),
        ),
        exercise=(
            "If 20 and 26 now occur together frequently during a legitimate calibration mode, how should you change the evaluation?",
            "Mark that mode and examine its normal gap distribution separately. Verify that a rule will not turn the calibration procedure into an alert stream.",
        ),
        python=(
            "Check whether the individual readings and the pair appear in training.",
            """known = [(20, 20)] * 30 + [(26, 26)] * 30
new = (20, 26)
print("Both individual values seen:", all(new[i] in {pair[i] for pair in known} for i in (0, 1)))
print("Pair seen:", new in known)
print("New gap:", abs(new[0] - new[1]))""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Gap between the thermometers",
                    "The difference between twenty-six and twenty is six degrees.",
                    "|",
                    "26",
                    "−",
                    "20",
                    "|",
                    "=",
                    "6",
                ),
            ),
        ),
    ),
    "anomaly-autoencoder": reviewed_lesson(
        question="Which measurement accounts for a large reconstruction error?",
        meaning=(
            "An autoencoder learns to represent inputs and reconstruct them. BuildML's Torch detector scores each row by averaging the squared differences between its features and their reconstructions.",
            "A large error means the row was difficult for this fitted model to reproduce. Investigate which features contribute and whether their units and preprocessing match the training inputs.",
        ),
        case=WorkedCase(
            "A two-feature window has one feature that dominates its score",
            "Take two standardized sensor windows and their decoder outputs as given. Compute the row scores from the two squared residuals.",
            ("Window", "Input", "Reconstruction", "Squared residuals", "Row score"),
            (
                ("A", "0.5, −0.5", "0.4, −0.6", "0.01, 0.01", "0.01"),
                ("B", "0.5, 1.5", "0.4, 0.5", "0.01, 1.00", "0.505"),
            ),
            "B scores much higher, mostly because its second feature is one standardized unit away from the reconstruction. Check that sensor and its preprocessing first.",
        ),
        walkthrough=(
            (
                "Calculate residuals in the model's units",
                "In B the decoder differs from input by 0.1 on feature one and by 1.0 on feature two.",
            ),
            (
                "Square and average inside the row",
                "The contributions 0.01 and 1.00 sum to 1.01. Divide by two features to get 0.505.",
            ),
            (
                "Investigate the dominant residual",
                "A changed sensor scale can also yield a large residual. Verify the source units and compare windows with known healthy or faulty outcomes.",
            ),
        ),
        why=(
            "An aggregate score helps rank records but can conceal which source signal changed. Residuals can make an alert easier to investigate.",
            "Scaling affects how much each feature can contribute. On raw inputs a high-variance sensor can drown out a useful signal in another feature.",
        ),
        read=(
            (
                "Check how the model was trained",
                "Confirm its inputs, training population, number of epochs and stopping or selection choices.",
            ),
            (
                "Read both row and feature errors",
                "Look for errors concentrated in a single feature or spread across a combination. Decide whether the pattern is consistent with a real fault.",
            ),
        ),
        technical=(
            "The anomaly score is a mean over features. Its value is in squared input units, which in the example are standardized units.",
            "An expressive model can learn to reconstruct outliers present in training. For a verified normal reference, use novelty mode and measure alert performance on later known outcomes.",
        ),
        adapt=(
            (
                "Standardize and inspect measurement quality",
                "Fit transformations on training data, keep the correct feature order and apply identical handling at scoring time.",
            ),
            (
                "Compare checkpoint and threshold choices on development data",
                "Measure both reconstruction error and the usefulness of the ranking. Use independent data for the final estimate.",
            ),
        ),
        pitfalls=(
            (
                "Calling reconstruction error a fault probability",
                "Use separate labelled evidence to interpret scores as risks.",
            ),
            (
                "Using an error caused by pipeline drift to remove records",
                "Check raw units and the fitted transformations before deciding that the window is abnormal.",
            ),
        ),
        exercise=(
            "If window B's second residual is only 0.2, what does its score become?",
            "Its squared residuals are 0.01 and 0.04. Their average is 0.025.",
        ),
        python=(
            "Calculate row scores and show the squared feature contributions.",
            """rows = [("A", [.5, -.5], [.4, -.6]), ("B", [.5, 1.5], [.4, .5])]
for name, actual, reconstructed in rows:
    parts = [(value - estimate) ** 2 for value, estimate in zip(actual, reconstructed)]
    print(f"{name}: score {sum(parts) / len(parts):.3f}, parts {[round(part, 2) for part in parts]}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Row B mean squared reconstruction error",
                    "The average of zero point one squared and one squared is zero point five zero five.",
                    fraction(row(sup("0.1", "2"), "+", sup("1", "2")), "2"),
                    "=",
                    "0.505",
                ),
            ),
        ),
    ),
}
