"""Worked Academy cases for train-fitted topological features."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction, parens, word
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

TDA_LESSONS = {
    "tda-persistent-homology": reviewed_lesson(
        question="What changes as a point cloud connects at larger distances?",
        meaning=(
            "Persistent homology follows features through a series of distance thresholds. At each threshold, nearby points connect. Components can merge, and in higher dimensions loops and cavities can appear or disappear.",
            "Record when each feature appears and disappears. The time it spans on the filtration scale measures persistence in the chosen geometry.",
        ),
        case=WorkedCase(
            "Three points produce two finite component intervals",
            "Place three points at positions 0, 2 and 5 along one line. Add edges when their distance is at most the current threshold.",
            ("Threshold", "New edge", "Components"),
            (("0", "None", "3"), ("2", "0 to 2", "2"), ("3", "2 to 5", "1"), ("5", "0 to 5", "1")),
            "Two components end when they merge at distances 2 and 3. The remaining component persists for the rest of the filtration. These points have no persistent loop.",
        ),
        walkthrough=(
            ("Compute pairwise distances", "The sorted distances are 2, 3 and 5."),
            (
                "Connect one threshold at a time",
                "At 2, the first pair joins. At 3, the second edge connects the entire cloud.",
            ),
            (
                "Record the intervals",
                "Both finite components appear at zero. Their lifetimes are 2 and 3. One connected component remains.",
            ),
        ),
        why=(
            "Two local neighborhoods may have similar averages yet very different spacing or connectivity.",
            "The intervals describe the supplied point cloud and distance. Use domain evidence to judge whether a long-lived feature corresponds to a useful pattern.",
        ),
        read=(
            (
                "Read birth and death together",
                "The horizontal span or distance above the diagram diagonal is the feature lifetime.",
            ),
            (
                "Read the homology dimension",
                "Dimension zero tracks components. Dimension one tracks loops. Use the selected dimensions when comparing diagrams.",
            ),
        ),
        technical=(
            "The Vietoris–Rips filtration adds a simplex when all pairwise distances between its vertices are within the threshold. The triangle at distance 5 fills as soon as its last edge appears.",
            "BuildML forms local neighborhoods from the fitted training reference. Scaling, the selected features, neighborhood size and the treatment of infinite intervals affect the resulting vectors.",
        ),
        adapt=(
            (
                "Choose a distance you can interpret",
                "Scale measurements appropriately and document the features that define proximity.",
            ),
            (
                "Vary neighborhood size on validation",
                "Check if the main structures persist when the sample or neighborhood budget changes.",
            ),
        ),
        pitfalls=(
            (
                "Reading a long interval as a significant result",
                "Check sensitivity to measurement scaling and compare with a relevant null or baseline.",
            ),
            (
                "Fitting the neighbor index on all rows",
                "Use training reference neighbors when evaluating generalization.",
            ),
        ),
        exercise=(
            "How many components remain at a threshold of 2.5?",
            "Two. The first pair is joined, and the distance from 2 to 5 is still larger than 2.5.",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Lifetime of the second finite component",
                    "Death at three minus birth at zero gives a lifetime of three.",
                    "3",
                    "−",
                    "0",
                    "=",
                    "3",
                ),
            ),
        ),
        python=(
            "Count connected components for this one-dimensional cloud.",
            """points = [0, 2, 5]
gaps = [right - left for left, right in zip(points, points[1:])]
for threshold in (0, 2, 3, 5):
    components = 1 + sum(gap > threshold for gap in gaps)
    print(threshold, "components:", components)
print("Finite lifetimes:", sorted(gaps))""",
        ),
    ),
    "tda-vectorization": reviewed_lesson(
        question="Why can two different diagrams look identical after vectorization?",
        meaning=(
            "A persistence diagram has a variable number of birth and death pairs. A vectorizer summarizes those pairs into a fixed number of coordinates for a model.",
            "A persistence image spreads weighted points across pixels. Landscapes and silhouettes sample functions along a filtration grid. A coarse grid can miss a narrow feature.",
        ),
        case=WorkedCase(
            "A coarse landscape misses the narrower tent",
            "One feature lives from 0 to 4 and a second from 2.5 to 3.5. Each is represented by a tent that peaks halfway through its lifetime.",
            ("Grid position", "Wide tent", "Narrow tent"),
            (("0", "0", "0"), ("2", "2", "0"), ("3", "1", "0.5"), ("4", "0", "0")),
            "The grid at 0, 2 and 4 would miss the second tent entirely. Including position 3 makes it visible in the second landscape layer.",
        ),
        walkthrough=(
            (
                "Construct each tent",
                "At any position, use the smaller of the distances to the two endpoints if the position lies between them. Outside the interval use zero.",
            ),
            (
                "Sample the chosen grid",
                "The narrow tent contributes zero at 2 and 4 but rises to 0.5 at 3.",
            ),
            (
                "Read the layer at the same position",
                "The first layer at 3 is 1 from the wide tent. The second layer is 0.5 from the narrow one.",
            ),
        ),
        why=(
            "The choice of representation discards some information about the original diagram. It can obscure an effect a downstream model needs.",
            "The benefit of a finer grid depends on the data and can increase feature count, memory and fitting cost.",
        ),
        read=(
            (
                "Read dimensions and resolution",
                "Check which homology dimensions, grid bins and landscape layers were requested.",
            ),
            (
                "Check actual vector shape",
                "Record the measured output width and check for zero features or unusual distributions on validation.",
            ),
        ),
        technical=(
            "A landscape layer reports the corresponding order statistic of the tent heights at a grid point. A silhouette combines heights using persistence weights.",
            "BuildML fits ranges or grids on training diagrams. Scaling and the backend's vectorizer can change coordinates, so compare feature layouts before reusing a head.",
        ),
        adapt=(
            (
                "Compare grids on held-out data",
                "Check whether a denser grid improves the endpoint you care about and record the runtime cost.",
            ),
            (
                "Retain meaningful homology dimensions",
                "Drop unused dimensions only after checking the expected structures and score differences.",
            ),
        ),
        pitfalls=(
            (
                "Refitting the grid for every holdout",
                "Reuse the exact training grid so each feature location keeps its meaning.",
            ),
            (
                "Assuming the first layer preserves every feature",
                "Inspect lower layers and diagrams when short-lived features matter.",
            ),
        ),
        exercise=(
            "Which layer shows the narrow feature at position 3?",
            "The second. It is lower than the wide tent at that position.",
        ),
        worked_equations=(
            (
                equation(
                    "Narrow tent at grid position three",
                    "The smaller of three minus two point five and three point five minus three is zero point five.",
                    word("min"),
                    parens("3", "−", "2.5", ",", "3.5", "−", "3"),
                    "=",
                    "0.5",
                ),
            ),
        ),
        python=(
            "Compare the active landscape layers at each grid point.",
            """intervals = [(0, 4), (2.5, 3.5)]
for t in (0, 2, 3, 4):
    tents = [max(0, min(t - birth, death - t)) for birth, death in intervals]
    print(t, sorted(tents, reverse=True))""",
        ),
    ),
    "tda-supervised-head": reviewed_lesson(
        question="Do the topology features improve prediction on records from outside the fit?",
        meaning=(
            "A supervised head is a classifier or regressor that consumes the topology vectors. The measured gain comes from the entire pipeline, including neighborhood construction and vectorization.",
            "Compare the head against a baseline using the same held-out rows and metric. Without a fitted head, the transformation can supply features but cannot score supervised predictions.",
        ),
        case=WorkedCase(
            "One additional detected fault comes with one additional false alarm",
            "Compare two models on eight confirmation cases, including three faults. The raw-feature baseline finds two faults. A topology head finds all three and flags one normal case.",
            ("Head inputs", "Faults found", "False alarms", "Correct overall"),
            (
                ("Original readings", "2 of 3", "0", "7 of 8"),
                ("Topology vectors", "3 of 3", "1", "7 of 8"),
            ),
            "Accuracy is equal, while the balance of missed faults and false alarms changes. Decide which error matters in the work the model supports.",
        ),
        walkthrough=(
            (
                "Fit both pipelines on training",
                "Fit the neighborhood reference, representation and supervised head using the allowed training records.",
            ),
            (
                "Score identical held-out rows",
                "Use the same truth labels and report a paired comparison.",
            ),
            (
                "Separate the types of error",
                "Inspect which fault was found and which new false alarm it cost.",
            ),
        ),
        why=(
            "An interesting diagram can produce a feature that predicts little. A baseline tests whether additional computation solves the intended problem.",
            "A change in performance can matter even when the headline metric is unchanged. Compare errors at the threshold you would actually use.",
        ),
        read=(
            (
                "Read the data flow",
                "Check the split, role assignments, fitted feature count and score population.",
            ),
            (
                "Read the task-appropriate metrics",
                "Use metrics and operating thresholds that reflect the cost of class or regression errors.",
            ),
        ),
        technical=(
            "BuildML fits its chosen sklearn head on transformed training features and target values. Holdout features use the frozen scaler, neighbor reference and vectorizer.",
            "The estimate depends on how neighborhood, diagram and head settings were selected. Reserve separate test data when tuning these settings.",
        ),
        adapt=(
            (
                "Choose a simple control",
                "Train on the original readings, then add the topology representation under the same split.",
            ),
            (
                "Measure cost as well as score",
                "Track feature generation time and latency for the held-out evaluation size you expect in use.",
            ),
        ),
        pitfalls=(
            (
                "Evaluating after refitting the representation on test",
                "Keep the whole fitted transform fixed.",
            ),
            (
                "Promoting a score from a tiny sample",
                "Use more independent confirmation cases and report the support behind both types of error.",
            ),
        ),
        exercise=(
            "What happens to recall and precision with the topology head in this case?",
            "Recall rises from two thirds to one. Precision falls from one to three quarters.",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Precision of the topology head",
                    "Three true faults divided by four alarms equals seventy-five percent.",
                    fraction("3", "4"),
                    "=",
                    "75%",
                ),
            ),
        ),
        python=(
            "Compare the errors behind equal accuracy.",
            """truth = [1, 1, 1, 0, 0, 0, 0, 0]
predictions = {"Raw": [1, 1, 0, 0, 0, 0, 0, 0], "TDA": [1, 1, 1, 1, 0, 0, 0, 0]}
for name, pred in predictions.items():
    pairs = list(zip(truth, pred))
    print(name, "correct:", sum(a == b for a, b in pairs),
          "found:", sum(a == b == 1 for a, b in pairs),
          "false alarms:", sum(a == 0 and b == 1 for a, b in pairs))""",
        ),
    ),
    "tda-giotto-backend": reviewed_lesson(
        question="What do you need to recheck when changing the persistence backend?",
        meaning=(
            "The optional Giotto path computes Vietoris–Rips persistence and vectorizes diagrams using that backend's implementations. Similar vectorizer names across backends do not establish feature equivalence.",
            "Compare neighborhood selection, homology dimensions, filtration settings and the fitted representation. Refit and validate the downstream head if the feature contract changes.",
        ),
        case=WorkedCase(
            "Padding equalizes a diagram batch without introducing a new feature",
            "One diagram has two finite intervals, from 1 to 3 and from 2 to 5. Another has just the interval from 1 to 3. The batch format needs the same number of points per diagram.",
            ("Diagram", "Finite lifetimes", "Extra zero-lifetime point"),
            (("First", "2 and 3", "None"), ("Second", "2", "Birth and death both at 1")),
            "The extra point lies on the diagonal. Its lifetime is zero, but its coordinates still matter to a vectorizer that infers a grid from the collection. BuildML places padding at an existing birth for that dimension.",
        ),
        walkthrough=(
            (
                "Check the required rectangular format",
                "The smaller diagram needs one filler point in this example.",
            ),
            (
                "Keep the padding on the diagonal",
                "Placing birth and death at 1 adds zero lifetime.",
            ),
            (
                "Inspect the fitted feature grid",
                "Confirm the padding did not extend the intended range and compare outputs using matched train-only settings.",
            ),
        ),
        why=(
            "A backend switch can alter vectors even for the same input and dimension count. A model trained on one feature layout can misread another.",
            "Empty or uneven diagrams are normal on small neighborhoods. Comparing only well-populated examples misses a common source of errors.",
        ),
        read=(
            (
                "Inspect backend disclosures",
                "Record backend, installed package version, neighborhood size and any omitted or backend-specific parameters.",
            ),
            (
                "Read the output shape and scale",
                "Use an uneven or empty diagram in comparison fixtures and check held-out error after the switch.",
            ),
        ),
        technical=(
            "Giotto's transformer consumes padded birth, death and dimension triples. In BuildML, dimensions are preserved when forming the rectangular input.",
            "The Giotto route uses its own filtration defaults. A native Ripser cutoff is not automatically carried over to that backend.",
        ),
        adapt=(
            (
                "Fit a fresh pipeline when moving backends",
                "Use the new vectorizer and verify the head with the same split.",
            ),
            (
                "Verify the supported runtime",
                "Check the actual environment before distributing an artifact that needs the optional backend.",
            ),
        ),
        pitfalls=(
            (
                "Assuming same shape means equal features",
                "Inspect numeric values and the training grid before comparing outputs.",
            ),
            (
                "Padding with arbitrary distant coordinates",
                "Keep filler points on the diagonal and avoid extending a fitted range.",
            ),
        ),
        exercise=(
            "At birth 1 and death 1, what is the filler point's persistence?",
            "Zero. The point serves the rectangular input contract and adds no interval lifetime.",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Padding point lifetime",
                    "Death and birth are both one, so their difference is zero.",
                    "1",
                    "−",
                    "1",
                    "=",
                    "0",
                ),
            ),
        ),
        python=(
            "Verify the padded lifetimes before vectorization.",
            """diagrams = [[(1, 3), (2, 5)], [(1, 3), (1, 1)]]
for diagram in diagrams:
    print("Lifetimes:", [death - birth for birth, death in diagram])""",
        ),
    ),
    "tda-extra-boundary": reviewed_lesson(
        question="Which installation do you need to run the same topology workflow?",
        meaning=(
            "BuildML's topology workflow has optional dependencies. The native route uses Ripser for diagrams and the native vectorization stack. The Giotto route has a separate optional runtime.",
            "The method can appear in the Session interface before its dependencies are installed. Check availability in the environment that will fit or load the plan.",
        ),
        case=WorkedCase(
            "A collaborator can open the report but cannot yet reproduce the topology pipeline",
            "An analyst reads an exported report on one machine, runs native TDA on a second and uses the Giotto backend on a dedicated machine.",
            ("Task", "What the environment needs"),
            (
                ("Read an exported HTML report", "Browser"),
                ("Fit native topology features", "BuildML TDA extra"),
                ("Run a Giotto plan", "Giotto backend and compatible Python"),
            ),
            "Report portability and fitted-model portability depend on different things. Verify the selected backend before promising another analyst the same feature output.",
        ),
        walkthrough=(
            (
                "Identify the operation",
                "Reading an already exported report uses its embedded data. Recomputing features runs Python.",
            ),
            (
                "Check backend and prerequisites",
                "Look up the plan's actual backend and probe availability in the receiving environment.",
            ),
            (
                "Run a small transform",
                "Compare the vector width and values on a known fixture before scheduling a larger computation.",
            ),
        ),
        why=(
            "Optional backends affect both installation and the behaviour of generated features. Discovering that during a long run wastes time.",
            "Recording which backend built an artifact helps analysts restore an existing result and compare versions reproducibly.",
        ),
        read=(
            (
                "Read the available path",
                "Use the availability checks in the Python environment running the Session.",
            ),
            (
                "Read what a check establishes",
                "An available import is the first check. Fit or load a small fixture and try transforming before relying on it.",
            ),
        ),
        technical=(
            "The native tda extra declares ripser and persim. The tda-industry dependency on Giotto has a Python version marker. A package install can finish without Giotto when the marker excludes it.",
            "The dashboard HTML reader does not refit the plan. Its contents are the report data and the app resources captured by the export.",
        ),
        adapt=(
            (
                "Choose the needed backend explicitly",
                "Record whether the task is native or Giotto and use compatible package versions.",
            ),
            (
                "Test on the target Python version",
                "Run the availability checks and a real transform before handing off a trained bundle.",
            ),
        ),
        pitfalls=(
            (
                "Changing backend just to make import succeed",
                "Treat it as a feature-pipeline change and validate the new output.",
            ),
            (
                "Assuming a successful report view verifies training",
                "Use the backend environment and a small consumer workflow to check reproducibility.",
            ),
        ),
        exercise=(
            "A receiver only needs to view the standalone report. Which topology package must they install?",
            "None for viewing. Recomputing or restoring a pipeline requires the corresponding Python environment.",
        ),
        python=(
            "Check this environment without installing anything.",
            """from buildml.tda.extras import giotto_available, tda_available

print("Native TDA available:", tda_available())
print("Giotto available:", giotto_available())""",
        ),
    ),
    "tda-bundle-boundary": reviewed_lesson(
        question="What must travel with a topology model so its feature coordinates keep their meaning?",
        meaning=(
            "A TDA bundle preserves the fitted topology pipeline, including feature preparation, the training-neighbor reference and the vectorizer. It can also contain the supervised head.",
            "A Session checkpoint saves other Session workflow state. Keep the prepared inputs and split needed for the operation you plan to replay.",
        ),
        case=WorkedCase(
            "Swapping two feature columns changes the classifier even when the dimension matches",
            "A toy classifier uses two landscape coordinates in fixed order. The first coefficient is 2 and the second is −1. The same row is passed in both the expected and reversed order.",
            ("Input order", "Values", "Linear score"),
            (("Expected", "3 and 1", "5"), ("Reversed", "1 and 3", "−1")),
            "Both vectors are width two. A layout mismatch crosses the model's zero decision boundary. Comparing both the transformed features and predictions catches this.",
        ),
        walkthrough=(
            (
                "Recreate known input rows",
                "Use the same measurements, order and preprocessing used when producing the replay fixture.",
            ),
            (
                "Transform with the saved plan",
                "Compare the full feature vector before scoring. A width check alone misses a permutation.",
            ),
            (
                "Apply the restored head",
                "Compare predicted labels or values on the same ordered rows and check any reported drift.",
            ),
        ),
        why=(
            "Topology features depend on trained reference data and vectorization settings. Recreating them from configuration alone may change what the downstream head receives.",
            "A successful bundle load establishes that it could be opened. A replay demonstrates whether the resulting pipeline reproduces a known input and output.",
        ),
        read=(
            (
                "Inspect pipeline metadata",
                "Read the backend, feature columns, homology dimensions and vectorizer settings.",
            ),
            (
                "Read both output comparisons",
                "Check transformed vectors and matched row IDs, then check labels or scores if a head was saved.",
            ),
        ),
        technical=(
            "BuildML restores the fitted training reference and learned transform state in the topology plan. Its stored reference observations may be sensitive and should be handled accordingly.",
            "Some dependencies can change numerics across platforms. Record a justified tolerance for the fixture and compare discrete outputs independently.",
        ),
        adapt=(
            (
                "Write a replay fixture",
                "Choose representative rows with different expected features and retain enough metadata to repeat their preparation.",
            ),
            (
                "Check the receiver's backend",
                "Verify dependencies, transform values and the supervised head when present.",
            ),
        ),
        pitfalls=(
            (
                "Assuming every fitted plan has a prediction head",
                "Look at the saved head setting before selecting predict or transform.",
            ),
            (
                "Distributing an unreviewed bundle",
                "Check training reference contents and only load trusted artifacts.",
            ),
        ),
        exercise=(
            "Why does checking the number of columns miss this problem?",
            "Both feature sequences have two columns. The classifier needs the expected meaning and order of those coordinates.",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Score with the saved feature order",
                    "Two times three minus one times one equals five.",
                    "2",
                    "×",
                    "3",
                    "−",
                    "1",
                    "×",
                    "1",
                    "=",
                    "5",
                ),
            ),
        ),
        python=(
            "Recalculate the score for both feature orders.",
            """weights = [2, -1]
for features in ([3, 1], [1, 3]):
    score = sum(value * weight for value, weight in zip(features, weights))
    print(features, "score:", score)""",
        ),
    ),
}
