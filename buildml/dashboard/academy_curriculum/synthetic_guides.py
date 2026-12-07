"""Worked Academy cases for generation, utility and synthetic-data provenance."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

SYNTHETIC_LESSONS = {
    "synthetic-train-only-generator": reviewed_lesson(
        question="Which source records may influence generated samples?",
        meaning=(
            "A tabular generator learns distributions or draws examples from a reference table. Its learned categories, observed ranges and relationships are shaped by the data it can see.",
            "Split real data before generator fit. Hold-out observations must remain independent when the goal is to assess synthetic utility on new real cases.",
        ),
        case=WorkedCase(
            "A future device type must not appear in a training bootstrap sample",
            "The training table has three records of type A and two of type B. A real holdout has type C only. The example generator uses ordinary bootstrap draws from training.",
            ("Source", "Rows", "Device types", "Used to fit"),
            (("Train", "5", "A and B", "Yes"), ("Real holdout", "2", "C", "No")),
            "A training bootstrap can return A or B. Adding C to the source pool would expose the later category and change what the evaluation measures.",
        ),
        walkthrough=(
            (
                "Freeze the real split",
                "Decide whether dates or assets need group boundaries and set those first.",
            ),
            (
                "Fit the generator inside train",
                "For bootstrap the five allowed rows define every possible draw. Other generators learn parameters or category support from the permitted source.",
            ),
            (
                "Evaluate on separately held-out real rows",
                "Check fidelity and downstream utility before choosing how generated samples are used.",
            ),
        ),
        why=(
            "Synthetic samples can carry information from a holdout if the generator itself saw that holdout.",
            "A missing category can reveal a genuine training support gap. Document it instead of hiding the problem by broadening the fit.",
        ),
        read=(
            (
                "Check the source columns and partition",
                "Read the generator's feature or target scope, fitted vocabulary and origin.",
            ),
            (
                "Check outside-support behaviour",
                "Report categories or rare patterns the generator cannot produce under the chosen source population.",
            ),
        ),
        technical=(
            "An ordinary bootstrap reuses allowed observations directly. A fitted parametric model can interpolate but its evidence still comes from the training population.",
            "Generator choices, postprocessing rules and classifier training can each leak evidence if tuned repeatedly on the real final test.",
        ),
        adapt=(
            (
                "Use an evaluation split that represents new data",
                "Version the source snapshot and choose dates or entity groups to preserve independence.",
            ),
            (
                "Audit identifiable or unusual records",
                "Check what the generator can expose before sharing outputs and measure downstream effects separately.",
            ),
        ),
        pitfalls=(
            (
                "Fitting the generator on all real rows",
                "Scope generator fitting and configuration to the permitted development data.",
            ),
            (
                "Interpreting a supported category as useful coverage",
                "Measure how much sample support it receives and whether relationships are credible.",
            ),
        ),
        exercise=(
            "An evaluator adds the two C rows to the bootstrap pool and reruns the test. What changed?",
            "The generator now has access to the same real holdout category and rows. Use a fresh independent holdout to evaluate that changed workflow.",
        ),
        python=(
            "Check the supported types in a reproducible training-only draw.",
            """from random import Random

train = ["A", "A", "A", "B", "B"]
holdout = ["C", "C"]
sample = Random(7).choices(train, k=30)
print("Sampled types:", sorted(set(sample)))
print("Uses holdout-only types:", bool(set(sample) & set(holdout)))""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Number of eligible source rows",
                    "Three type A records plus two type B records gives five training rows.",
                    "3",
                    "+",
                    "2",
                    "=",
                    "5",
                ),
            ),
        ),
    ),
    "synthetic-vs-resample": reviewed_lesson(
        question="Are you changing training weights or creating a separately managed sample?",
        meaning=(
            "Resampling changes which training examples are used or how often they appear. Some resampling methods also interpolate minority rows. A synthetic generator creates a separate dataset under a fitted sample process.",
            "The implementation operations have different state and reporting. Decide whether you need a balancing step inside each train fold or a separate synthetic data product to inspect.",
        ),
        case=WorkedCase(
            "Repeating two minority records balances counts without adding independent cases",
            "A training set has six clear outcomes and two faults. To illustrate oversampling, repeat each fault twice more to match the six clear rows.",
            ("Training view", "Clear rows", "Fault rows", "Distinct recorded faults"),
            (("Before repetition", "6", "2", "2"), ("After repetition", "6", "6", "2")),
            "The repeated view is balanced by count. It still contains two independently observed faults. A separately generated sample requires additional checks of fidelity and downstream use.",
        ),
        walkthrough=(
            (
                "Read the original label counts",
                "Six clear and two fault records are available within training.",
            ),
            (
                "Apply the chosen balancing rule",
                "Repeat each fault three times in total. Keep the validation and test data under the original evaluation protocol.",
            ),
            (
                "Compare effects on a real holdout",
                "Assess whether balancing improves fault detection or harms calibration. Count independent evidence separately from generated or duplicated rows.",
            ),
        ),
        why=(
            "Balancing can make a model pay more attention to a minority class. It does not create new verified outcomes.",
            "When a separate dataset will be reused or shared, document its origin and scope and consider privacy and realistic relationships.",
        ),
        read=(
            (
                "Check operation scope and counts",
                "Read which partition was resampled and the resulting number of distinct real records.",
            ),
            (
                "Check how new rows were defined",
                "Record whether observations were copied, interpolated or drawn from a probabilistic generator.",
            ),
        ),
        technical=(
            "Class balancing changes the empirical training distribution. Probability estimates may require calibration for the real prevalence.",
            "BuildML exposes resampling and synthetic sampling separately. Some methods may produce interpolated examples in either workflow. The fitting and data state still matter.",
        ),
        adapt=(
            (
                "Choose the workflow based on the downstream use",
                "Use fold-local resampling for a model comparison and a versioned generator when a separate sample is the goal.",
            ),
            (
                "Preserve a real-only comparison",
                "Evaluate on the same independent population and inspect effects at the intended threshold.",
            ),
        ),
        pitfalls=(
            (
                "Resampling before making train and test splits",
                "Apply the operation only within training to avoid duplicated or related holdout rows.",
            ),
            (
                "Counting repeated rows as independent evidence",
                "Report original observations and augmented rows separately.",
            ),
        ),
        exercise=(
            "How many distinct observed fault labels remain after the example oversampling?",
            "Two. The six rows contain repeated copies of the two recorded fault examples.",
        ),
        python=(
            "Measure the class balance and the unique fault identities.",
            """fault_ids = ["F1", "F2"] * 3
print("Fault rows:", len(fault_ids))
print("Observed fault cases:", len(set(fault_ids)))""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Number of fault rows after repetition",
                    "Two observed fault cases, each present three times, gives six rows.",
                    "2",
                    "×",
                    "3",
                    "=",
                    "6",
                ),
            ),
        ),
    ),
    "synthetic-fidelity-vs-tstr": reviewed_lesson(
        question="Do matching summary distributions preserve the prediction relationship?",
        meaning=(
            "Fidelity describes how closely synthetic and real data match under selected summaries. Train-on-synthetic, test-on-real measures one downstream task using a real independent holdout.",
            "The assessments can disagree. A generator can match individual columns while breaking how the target and features relate.",
        ),
        case=WorkedCase(
            "Matching marginal counts hides opposite predictive relationships",
            "In the real example, feature values zero and one match their corresponding binary targets. The synthetic training sample reverses the relationship while preserving the two column totals.",
            ("Dataset", "Pairs shown as feature and target", "Counts of ones per column"),
            (
                ("Real reference", "(0, 0), (1, 1)", "1 and 1"),
                ("Synthetic", "(0, 1), (1, 0)", "1 and 1"),
            ),
            "A learner that fits the synthetic rule predicts the opposite class when applied to these real cases. Matching marginals cannot establish task utility.",
        ),
        walkthrough=(
            (
                "Compare column summaries",
                "Both datasets have equal numbers of zeros and ones in each column.",
            ),
            (
                "Compare the conditional relationship",
                "A feature value of one points to target one in real data and target zero in the synthetic sample.",
            ),
            (
                "Run a paired utility comparison",
                "Fit the same learner on synthetic and real training examples and score both against a real holdout. Report that comparison with relationship checks.",
            ),
        ),
        why=(
            "A useful synthetic dataset must preserve the signal needed for the specific analysis.",
            "A utility score can change with model family, target and real holdout. It does not describe every potential use of the sample.",
        ),
        read=(
            (
                "Read what fidelity measured",
                "Check whether summaries include marginal distributions, dependence and rare groups.",
            ),
            (
                "Read the task and evaluation inputs",
                "Confirm the learner, target, baseline, population and that final real holdout labels did not tune the generator.",
            ),
        ),
        technical=(
            "TSTR evaluates a model fitted on synthetic data and scored on real holdout. A train-on-real reference helps quantify what was lost or gained with the same setup.",
            "Small examples are diagnostic. Use enough real holdout support and inspect uncertainty or variation across generator seeds.",
        ),
        adapt=(
            (
                "Choose diagnostics for the intended relationships",
                "Check whether the generator preserves important group and target dependencies, not only marginal histograms.",
            ),
            (
                "Compare with a realistic real-only baseline",
                "Hold features, evaluation protocol and thresholds fixed when attributing a difference to synthetic training.",
            ),
        ),
        pitfalls=(
            (
                "Calling one good utility result evidence of privacy",
                "Assess disclosure separately.",
            ),
            (
                "Tuning repeatedly against the final real holdout",
                "Use development data for configuration and a fresh test for the final comparison.",
            ),
        ),
        exercise=(
            "If no prediction task is planned, do these results still tell you what to check?",
            "Yes. Examine whether the needed relationships and summaries survive. Use an analysis-specific utility check when there is no supervised prediction target.",
        ),
        python=(
            "Compare the training associations and apply the synthetic lookup to real pairs.",
            """real = [(0, 0), (1, 1)]
synthetic = [(0, 1), (1, 0)]
print("Column totals match:", [sum(c) for c in zip(*real)] == [sum(c) for c in zip(*synthetic)])
fit = dict(synthetic)
print("Synthetic rule correct on real:", sum(fit[x] == y for x, y in real))""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Toy utility score",
                    "Zero correct predictions out of two real comparison cases equals zero.",
                    fraction("0", "2"),
                    "=",
                    "0",
                ),
            ),
        ),
    ),
    "synthetic-merge-provenance": reviewed_lesson(
        question="Can you tell which rows were generated after extending the training set?",
        meaning=(
            "Generate samples separately until you explicitly choose to merge them. When adding rows to training, keep a provenance field so later reports can distinguish generated examples from observed ones.",
            "This field describes record origin. Give it an ignore role when the model should not learn a shortcut based on whether a row was generated.",
        ),
        case=WorkedCase(
            "Training grows while the two real holdouts retain their identities",
            "Start with 1,000 real training rows, 100 validation rows and 100 test rows. Add 200 generated examples to train only.",
            ("Partition", "Real before", "Synthetic added", "Total after"),
            (
                ("Train", "1,000", "200", "1,200"),
                ("Validation", "100", "0", "100"),
                ("Test", "100", "0", "100"),
            ),
            "The final training set contains 200 generated examples, one-sixth of its rows. Compare the augmented model with a real-only reference on the exact same real holdout.",
        ),
        walkthrough=(
            (
                "Keep generated rows distinct before merging",
                "Check their schema, target meaning and intended sample size.",
            ),
            (
                "Append them to the training partition",
                "Retain the original holdout identities and record a provenance flag with an ignore role.",
            ),
            (
                "Refit and evaluate explicitly",
                "The data change can invalidate earlier fitted state. Fit the planned model again and measure performance on independent real outcomes.",
            ),
        ),
        why=(
            "A provenance field supports comparisons and incident investigation after data changes.",
            "Appending rows to a test set would change the evaluation population. That can make a published comparison misleading.",
        ),
        read=(
            (
                "Check row identities and split counts",
                "Verify indices and memberships before and after merge. Confirm existing evaluation rows were preserved.",
            ),
            (
                "Check provenance role and fit state",
                "Ensure the marker does not enter feature estimation and verify which model fit produced an evaluation.",
            ),
        ),
        technical=(
            "BuildML supports explicit extension of training with synthetic sample rows. The usual sample call returns the generated frame separately.",
            "The feature recipe should exclude any source flag unless the workflow deliberately consumes it. Even without that flag, other differences can let a model infer source.",
        ),
        adapt=(
            (
                "Define the augmented data contract",
                "Record the generator, version, seed, allowed columns and which real rows formed its fit population.",
            ),
            (
                "Compare multiple augmentation proportions",
                "Tune on validation, preserve a real-only comparator and report exactly how much synthetic data entered the selected fit.",
            ),
        ),
        pitfalls=(
            (
                "Adding provenance as an ordinary predictor",
                "Keep its role intentional and check the actual selected feature list.",
            ),
            (
                "Reusing a cached score after changing training rows",
                "Refit and score using the stated augmented population.",
            ),
        ),
        exercise=(
            "If 100 of the 200 generated rows are rejected by validation, what fraction of the resulting training set is synthetic?",
            "One hundred out of 1,100, or about 9.1%. Report the accepted count and the source rule.",
        ),
        python=(
            "Calculate post-merge counts and the synthetic share.",
            """real = {"train": 1000, "validation": 100, "test": 100}
generated = 200
after = {name: n + (generated if name == "train" else 0) for name, n in real.items()}
print("After merge:", after)
print(f"Synthetic share of train: {generated / after['train']:.1%}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Generated share of augmented train",
                    "Two hundred out of one thousand two hundred equals one sixth.",
                    fraction("200", "1200"),
                    "=",
                    fraction("1", "6"),
                ),
            ),
        ),
    ),
    "synthetic-privacy-limits": reviewed_lesson(
        question="What can a sample audit tell you about privacy, and what remains unknown?",
        meaning=(
            "Generated data can closely resemble or repeat training records. The term synthetic describes how a dataset was produced. It does not confer a privacy guarantee.",
            "Check what the generator was designed to protect and how the output will be used. Exact-match screening can reveal some copying and cannot prove that all disclosures are prevented.",
        ),
        case=WorkedCase(
            "Suppressing identifiers still leaves a distinctive record",
            "A made-up training table has two common combinations of job band and annual hours and one distinctive combination. A bootstrap copy samples the distinctive row exactly without its internal ID.",
            ("Example check", "Observation", "What it supports"),
            (
                (
                    "Internal ID removed",
                    "No ID column in sample",
                    "One direct identifier was removed",
                ),
                (
                    "Exact attribute match",
                    "The distinctive values repeat",
                    "The sample preserves that record pattern",
                ),
                (
                    "Privacy guarantee",
                    "No dedicated mechanism claimed",
                    "Exact-match results alone cannot establish protection",
                ),
            ),
            "Treat the matching record as a reason to review the sample's suitability and access rules. A release decision requires a privacy assessment appropriate to its audience and data.",
        ),
        walkthrough=(
            (
                "Identify sensitive attributes and user access",
                "Decide who can receive the data and what related information they might already know.",
            ),
            (
                "Inspect an illustrative copying check",
                "Compare output patterns locally using approved sources and record exact matches and rare combinations.",
            ),
            (
                "Evaluate protection and utility separately",
                "A useful match for modelling has no automatic privacy meaning. If formal privacy is required, use a mechanism with an explicit protection definition and accounting.",
            ),
        ),
        why=(
            "High utility and fidelity can reward reproducing details that are sensitive.",
            "An appropriate judgement depends on the release scope, dataset and what the generation method guarantees.",
        ),
        read=(
            (
                "Read the training and output contract",
                "Check the generator choice, any copying or smoothing and whether the output includes keys or sensitive values.",
            ),
            (
                "Read what each audit measures",
                "Distinguish exact duplication, plausible uniqueness and a formal disclosure guarantee.",
            ),
        ),
        technical=(
            "Differential privacy is a property of the full data-dependent mechanism under a defined neighbouring dataset relation. A deterministic change to identifiers cannot substitute for that mechanism.",
            "Exact matches provide one diagnostic of copying. No exact matches can coexist with recognizable near-matches or disclosure at the population level.",
        ),
        adapt=(
            (
                "Define the protection needed before generation",
                "Consider the audience, allowed fields and appropriate privacy process. Use suitably invented data for examples shared broadly.",
            ),
            (
                "Document the limits of evaluation",
                "Record what was reviewed and keep sensitive files under the applicable controls.",
            ),
        ),
        pitfalls=(
            (
                "Treating high TSTR utility as proof of anonymity",
                "Assess privacy with its own assumptions and evidence.",
            ),
            (
                "Clearing a release solely because exact matches are absent",
                "Review what can still be learned from the data and process.",
            ),
        ),
        exercise=(
            "If the distinctive row's hours change slightly, does failure to find an exact match establish privacy?",
            "No. The resulting pattern can still be identifiable. Evaluate near matches and the release context under the appropriate privacy process.",
        ),
        python=(
            "Demonstrate the limited exact-match check with invented feature values.",
            """training = {("common", 100), ("common", 120), ("rare", 231)}
generated = [("common", 110), ("rare", 231)]
print("Exact matches:", sum(row in training for row in generated))""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Exact-match count in the toy sample",
                    "One of two generated rows has an exact observed match.",
                    fraction("1", "2"),
                ),
            ),
        ),
    ),
    "synthetic-bundle-boundary": reviewed_lesson(
        question="What must be saved to reproduce a generated sample?",
        meaning=(
            "A synthetic bundle stores a fitted generator and the metadata needed to use it. Session data and split history live in a separate workflow artifact.",
            "Replaying a generator requires the same sampling settings and a compatible environment. Comparing the schema and rows for deterministic fixtures helps catch restore errors.",
        ),
        case=WorkedCase(
            "The same fitted sampler produces a repeatable small acceptance draw",
            "An analyst saves a bootstrap generator fitted on a tiny invented training table. The receiving workflow requests six rows with the same random seed and no smoothing.",
            ("Item", "Reference evidence"),
            (
                ("Generator", "Saved fitted sample source and column contract"),
                ("Sampling request", "Six rows and the specified seed"),
                ("Acceptance replay", "Same schema and six identical rows in order"),
            ),
            "Keep a separate acceptance draw to check the fitted artifact. A successful local replay says nothing about whether the generated data is suitable for external release.",
        ),
        walkthrough=(
            (
                "Record the fitted configuration",
                "Save the generator type, supported columns, train population and sampling settings.",
            ),
            (
                "Restore to a compatible workflow",
                "Load your own artifact and apply the same seed, row count and condition, if any.",
            ),
            (
                "Compare a fixed reference",
                "Check names, types and complete sample rows. If deterministic exact replay is unsupported, compare documented population properties and tolerances.",
            ),
        ),
        why=(
            "Matching only the row count can conceal a changed generator or category mapping.",
            "When retaining fitted synthetic artifacts, treat any underlying learned or copied data according to the intended access rules.",
        ),
        read=(
            (
                "Read the artifact class and model identity",
                "Check whether its fitted backend and feature specifications match what was used for the reference.",
            ),
            (
                "Read generation provenance",
                "Record the sample configuration, intended use and compatible dependencies.",
            ),
        ),
        technical=(
            "An unsmoothed bootstrap can retain the fitted data needed to draw copies. Other methods may store fitted distributions or backend state.",
            "Serialization restores state under compatible versions. Repeatability depends on the requested seed and the estimator or provider being used.",
        ),
        adapt=(
            (
                "Use a versioned replay request",
                "Record selected output columns, filters, seed and what changes should trigger a new acceptance check.",
            ),
            (
                "Set data access for both state and samples",
                "Review fitted artifacts and generated files together before sharing either.",
            ),
        ),
        pitfalls=(
            (
                "Saving a Session checkpoint and expecting it to contain the generator",
                "Use the fitted synthetic bundle for sampling state.",
            ),
            (
                "Checking only one generated statistic on restore",
                "Compare schema and deterministic rows or a suitable group of distributional checks.",
            ),
        ),
        exercise=(
            "If you change the seed for bootstrap, should the selected rows always be identical?",
            "No. Different seeds can produce different allowed draws. Repeat the original seed before judging a deterministic replay.",
        ),
        python=(
            "Fit and restore a bootstrap generator using invented data.",
            """from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from buildml import Session

frame = pd.DataFrame({"reading": [1., 2., 3., 4., 5., 6., 7., 8.]})
def prepared():
    return Session.ingest(frame).inject_split(train_indices=list(range(6)), test_indices=[6, 7])

s = prepared()
s.synthetic.fit(method="bootstrap", columns=["reading"], smooth_sigma=0)
before = s.synthetic.sample(n=6, random_state=7).frame
with TemporaryDirectory() as directory:
    path = s.synthetic.save_bundle(Path(directory) / "synth")
    restored = prepared().synthetic.load_bundle(path, trusted=True)
    after = restored.synthetic.sample(n=6, random_state=7).frame
    print("Same seeded sample:", before.equals(after))
    print("Sample rows:", len(after))""",
        ),
    ),
}
