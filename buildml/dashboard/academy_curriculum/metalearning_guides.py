"""Worked Academy cases for adapting to new tasks with limited labels."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction, parens
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

METALEARNING_LESSONS = {
    "metalearning-episodic": reviewed_lesson(
        question="Can the model adapt to a new task from the number of labels we will actually have?",
        meaning=(
            "An episode runs one small adaptation test. Give the model a labelled support set from a task, then score its predictions on separate query rows from that task.",
            "A new-task test also requires the task itself to be absent from meta-training. A clean split within a familiar task answers a different question.",
        ),
        case=WorkedCase(
            "Two labels per class to set up an inspection at a new plant",
            "A two-class inspector uses two labelled measurements per class at each new plant. It must classify two other measurements from that same plant.",
            ("Population", "Rows per plant", "Purpose"),
            (
                ("Support", "4", "Set the class prototypes"),
                ("Query", "2", "Measure predictions"),
                ("Meta-train", "0 from either plant", "Fit across other tasks"),
            ),
            "The two held-out plants share an adaptation budget. Keeping four support rows separate from each pair of scored rows makes the result interpretable.",
        ),
        walkthrough=(
            (
                "Hold out plants first",
                "Keep both new plants outside Session training before fitting the meta-learning plan.",
            ),
            (
                "Set the label budget",
                "Two classes at two support rows per class give four labelled measurements at each plant.",
            ),
            (
                "Score fresh measurements",
                "Evaluate two queries per plant. Report four scored observations across the two plants and the score at each one.",
            ),
        ),
        why=(
            "Good results on training tasks can conceal a model that depends on a plant's established calibration. New-task episodes measure how well it works after a small local setup.",
            "Query results from very small episodes vary widely. Compare identical episodes across methods and report how many plants actually qualified.",
        ),
        read=(
            (
                "Check the task identities",
                "Read novel and overlapping task IDs before interpreting an average as transfer.",
            ),
            (
                "Check eligible episodes",
                "Look at support and query counts plus failures. A plant with only one class may fail the two-class protocol.",
            ),
        ),
        technical=(
            "In the Session evaluation call, k_shot gives the support budget per class and n_query gives the total query budget per episode. This example has two-way episodes.",
            "BuildML can score familiar tasks when novel tasks cannot be scored under the requested protocol. Check the reported population to see which question the metric answers.",
        ),
        adapt=(
            (
                "Match the deployment budget",
                "Count the labels you can obtain per task and class before setting k_shot.",
            ),
            (
                "Plan a realistic split",
                "Use a plant holdout for new plants. Use later cases at a known plant if the job is continued operation.",
            ),
        ),
        pitfalls=(
            (
                "Reusing support rows as queries",
                "Keep adaptation and scoring rows disjoint even if the task is small.",
            ),
            (
                "Tuning on the final episode set",
                "Use separate validation tasks for choices such as distance, scaling or support size.",
            ),
        ),
        exercise=(
            "At three support labels per class, how many labels would be spent before scoring?",
            "Six labelled support rows per plant. The query budget can still be two.",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Support rows per task",
                    "Two classes times two rows per class equals four support rows.",
                    "2",
                    "×",
                    "2",
                    "=",
                    "4",
                ),
            ),
        ),
        python=(
            "Check the held-out population and score in a real Session.",
            """import pandas as pd
from buildml import Session

rows = [(t, t + 6 * (i % 2) + i / 20, i % 2)
        for t in range(6) for i in range(16)]
data = pd.DataFrame(rows, columns=["plant", "reading", "label"])
s = Session.ingest(data).set_roles({"plant": "group", "label": "target", "reading": "feature"})
s.inject_split(train_indices=range(64), test_indices=range(64, 96))
s.metalearning.fit(method="prototypical", k_shot=2, n_query=2, n_episodes=4, random_state=0)
result = s.metalearning.evaluate(partition="test", k_shot=2, n_query=2, random_state=0)
print("Novel plants:", list(result.novel_task_ids))
print("Scored queries:", result.n_query_rows)""",
        ),
    ),
    "metalearning-prototypical": reviewed_lesson(
        question="Which class is closest to a query after two labelled examples per class?",
        meaning=(
            "A prototype is the mean feature vector of the support examples for one class. Classify a query by finding its nearest prototype.",
            "This version computes means in the supplied feature space. Feature scales and missing-value handling can change which class looks nearest.",
        ),
        case=WorkedCase(
            "Two support temperatures define each class centre",
            "Use one normalized temperature feature. Stable support values are 1 and 3. Alert values are 7 and 9. A query has value 5.5.",
            ("Class", "Support values", "Centre", "Query distance"),
            (("Stable", "1 and 3", "2", "3.5"), ("Alert", "7 and 9", "8", "2.5")),
            "The model predicts Alert. The gap between the distances is one unit in this feature space. It is a distance margin rather than a calibrated probability.",
        ),
        walkthrough=(
            ("Build the two prototypes", "Average each label's support values separately."),
            (
                "Measure the distance to each",
                "The distances from 5.5 to centres 2 and 8 are 3.5 and 2.5.",
            ),
            (
                "Take the nearest",
                "The alert prototype wins. Compare this prediction with the query label after the prediction is fixed.",
            ),
        ),
        why=(
            "A nearest-prototype rule makes the effect of a small support set visible. A single unusual example can pull the centre far enough to change downstream decisions.",
            "With few labels, this rule is a straightforward baseline for comparing a learned embedding or a task-specific classifier.",
        ),
        read=(
            (
                "Inspect support counts and prototypes",
                "One point can represent a class, but its centre will be as noisy as that point.",
            ),
            (
                "Inspect feature scales",
                "A feature measured in thousands can dominate Euclidean distance even when another feature holds more signal.",
            ),
        ),
        technical=(
            "Squared Euclidean distance gives the same winner as Euclidean distance because squaring is strictly increasing for non-negative distances.",
            "Each class is represented by one centre. A class with multiple separated clusters can have a mean in a region where no class member lives.",
        ),
        adapt=(
            (
                "Keep transformations consistent",
                "Fit scaling and feature selection using the permitted development data and reuse the transform for support and query.",
            ),
            (
                "Check stability",
                "Resample support within the development tasks and record how often the prediction changes.",
            ),
        ),
        pitfalls=(
            (
                "Mixing labels when averaging",
                "Keep one mean per class and preserve the label that belongs to it.",
            ),
            (
                "Treating a distance as confidence",
                "Calibrate if downstream decisions need probabilities and you have enough independent labels.",
            ),
        ),
        exercise=(
            "Where is the tie between centres 2 and 8 on this line?",
            "At 5, where both distances are 3. Check how the implementation resolves ties before relying on its answer there.",
        ),
        worked_equations=(
            (
                equation(
                    "Stable prototype",
                    "One plus three divided by two equals two.",
                    fraction(parens("1", "+", "3"), "2"),
                    "=",
                    "2",
                ),
            ),
        ),
        python=(
            "Use the class means to predict a query.",
            """from statistics import mean

support = {"Stable": [1, 3], "Alert": [7, 9]}
centres = {label: mean(values) for label, values in support.items()}
query = 5.5
distances = {label: abs(query - centre) for label, centre in centres.items()}
print("Distances:", distances)
print("Nearest:", min(distances, key=distances.__getitem__))""",
        ),
    ),
    "metalearning-torch-prototypical": reviewed_lesson(
        question="How can a learned representation change which prototype wins?",
        meaning=(
            "The Torch approach trains an encoder to map input rows into an embedding. For a new episode, encode support and query rows with the same encoder and average the support embeddings by label.",
            "The embedding is learned from meta-training tasks. A query may be closer to a different class in that space than it was in the original features.",
        ),
        case=WorkedCase(
            "A signal feature outweighs a large nuisance reading",
            "A simplified encoder keeps only the first coordinate. Stable support is (0, 0) and (2, 2). Alert support is (6, 8) and (8, 10). The query is (2, 9).",
            ("Space", "Squared distance to Stable", "Squared distance to Alert", "Prediction"),
            (
                ("Original features", "65", "25", "Alert"),
                ("One-coordinate embedding", "1", "25", "Stable"),
            ),
            "The query's first coordinate resembles stable cases, while the second is closer to alert cases. Dropping the second changes the winner. Check on new tasks whether that coordinate was actually useful.",
        ),
        walkthrough=(
            (
                "Encode support and query",
                "With this toy transform, stable embeds at 0 and 2, alert at 6 and 8, and the query at 2.",
            ),
            ("Average the support embeddings", "Stable centres at 1 and alert at 7."),
            (
                "Compare squared distances",
                "The query is one squared unit from the stable centre and 25 from the alert centre.",
            ),
        ),
        why=(
            "Features can carry different kinds of variation. A learned encoder can suppress distracting measurement differences if its training tasks provide the right evidence.",
            "An encoder can also amplify a shortcut shared by the training tasks. Compare it against raw-feature prototypes at the same adaptation budget.",
        ),
        read=(
            (
                "Distinguish the two fits",
                "Meta-training fits the encoder. Building episode prototypes uses support labels after the encoder is chosen.",
            ),
            (
                "Check the held-out tasks",
                "Report the query scores by task and compare them with a baseline at the same support size.",
            ),
        ),
        technical=(
            "BuildML uses a tabular encoder with linear layers and a nonlinearity. It learns parameters across episodes and uses distances to the resulting class prototypes.",
            "The projection in the example is fixed so you can check every distance by hand. The optional Torch backend learns its transform from episode data.",
        ),
        adapt=(
            (
                "Use representative training tasks",
                "Include differences in measurement conditions that future tasks will share.",
            ),
            (
                "Save the preprocessing contract",
                "Preserve the feature order and scaling when testing the encoder on another dataset.",
            ),
        ),
        pitfalls=(
            (
                "Using an unrelated normalization for the queries",
                "Use the same fitted feature transforms for both episode parts.",
            ),
            (
                "Reading coordinates as raw units",
                "Check distances in the fitted embedding. Individual coordinates usually have no natural physical interpretation.",
            ),
        ),
        exercise=(
            "What would the query prediction be if the encoder kept only the second coordinate?",
            "Alert. Its centre is at 9 and the stable centre is at 1.",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Squared distance from the embedded stable centre",
                    "Two minus one, multiplied by itself, gives one.",
                    parens("2", "−", "1"),
                    "×",
                    parens("2", "−", "1"),
                    "=",
                    "1",
                ),
            ),
        ),
        python=(
            "Compare both representations with the same query.",
            """from statistics import mean

support = {"Stable": [(0, 0), (2, 2)], "Alert": [(6, 8), (8, 10)]}
query = (2, 9)
for label, points in support.items():
    centre = tuple(mean(feature) for feature in zip(*points))
    differences = [(a - b) ** 2 for a, b in zip(query, centre)]
    print(label, "original:", sum(differences), "embedded:", differences[0])""",
        ),
    ),
    "metalearning-warm-start": reviewed_lesson(
        question="How do you tell whether a pooled fit influences the model after adaptation?",
        meaning=(
            "Warm starting means using fitted parameters as the initial state for a later optimization. A copied estimator only transfers those parameters if its training call retains them.",
            "BuildML's sklearn method named warm_start fits on pooled rows, copies the estimator and calls fit on task support. Its default logistic and SGD estimators reset fitted parameters on that call.",
        ),
        case=WorkedCase(
            "Copying a fitted classifier can give the same result as a fresh fit",
            "A pooled logistic classifier learned from several tasks. The new task has a different feature scale and gives you four labelled support rows. Fit the copied estimator and a fresh estimator on those same four rows.",
            ("Estimator state", "Training data for fit", "What to compare"),
            (
                ("Initial", "Pooled tasks", "Starting coefficients"),
                ("Adapted copy", "New task support", "Post-fit coefficients"),
                ("Fresh estimator", "Same support", "Post-fit coefficients"),
            ),
            "In the example the copied and fresh estimators produce the same coefficients with the default settings. A good query score in that setup is evidence for support-only learning.",
        ),
        walkthrough=(
            (
                "Confirm the estimator setting",
                "Inspect warm_start on the pooled estimator. The default LogisticRegression value is False.",
            ),
            (
                "Refit with the same conditions",
                "Use identical support data, features and estimator settings for the copy and a new estimator.",
            ),
            (
                "Compare on untouched queries",
                "Equal fitted states explain equal scores. If the states differ, check whether the difference persists on other tasks.",
            ),
        ),
        why=(
            "Attributing the gain to pretraining can lead you to collect pooled task data that the adapted model does not use.",
            "Reporting the fitted configuration and fresh baseline makes a claimed transfer gain checkable.",
        ),
        read=(
            (
                "Read the fitted configuration",
                "Record the estimator, optimizer, stopping budget and setting that governs reuse.",
            ),
            (
                "Read what the benchmark measures",
                "Check convergence and holdout results. A model that starts elsewhere can still converge to the same optimum.",
            ),
        ),
        technical=(
            "The sklearn fit call reinitializes the default logistic and SGD fits in this path. Copying preserves configuration and state before the call, with no guarantee about the state after it.",
            "True reuse is easiest to detect when you can hold optimization budget fixed and inspect the parameter path. A final coefficient comparison alone cannot prove that two paths started alike.",
        ),
        adapt=(
            (
                "Keep the fresh baseline",
                "Include a support-only model with the same features and tuning budget in the benchmark.",
            ),
            (
                "Check fit support",
                "Require both classes in this binary example and use untouched query rows from the same new task.",
            ),
        ),
        pitfalls=(
            (
                "Reading the method name as transfer evidence",
                "Verify actual estimator behavior before attributing a result to pooled coefficients.",
            ),
            (
                "Comparing unequal label budgets",
                "Keep the support and query populations fixed when comparing adaptations.",
            ),
        ),
        exercise=(
            "What does equal query accuracy tell you about whether parameters were reused?",
            "It tells you that the scores agree. Inspect the estimator settings and parameter changes to establish whether reuse occurred.",
        ),
        python=(
            "Check the behavior of the default logistic fitting step.",
            """from copy import deepcopy
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

pooled = LogisticRegression(max_iter=500, random_state=0).fit([[-10], [-8], [8], [10]], [0, 0, 1, 1])
support, labels = [[0], [1], [2], [3]], [0, 0, 1, 1]
copied = deepcopy(pooled).fit(support, labels)
fresh = clone(pooled).fit(support, labels)
print("Retain parameters:", pooled.warm_start)
print("Same fitted coefficients:", np.allclose(copied.coef_, fresh.coef_))""",
        ),
    ),
    "metalearning-maml": reviewed_lesson(
        question="What does the outer loop learn when every task gets its own fast adaptation?",
        meaning=(
            "Model-agnostic meta-learning (MAML) searches for starting parameters that perform well after a small update on a new task. Each training episode uses support data for the inner update and query data to assess it.",
            "An adapted task copy changes during the inner step. The outer step changes the shared initialization for future episodes. Reptile is a related method that moves the shared initialization toward the adapted copies.",
        ),
        case=WorkedCase(
            "A support update takes a shared scalar from 2.0 to 1.7",
            "Imagine one trainable parameter with a support gradient of 3 and inner step size 0.10. Use a squared query loss with target 1 to see what happens after adaptation.",
            ("Quantity", "Value"),
            (
                ("Shared start", "2.0"),
                ("Adapted parameter", "1.7"),
                ("Squared query loss after adapting", "0.49"),
            ),
            "The outer objective sees a query loss of 0.49. The support derivative gives the inner step, while the query objective determines how MAML evaluates the adapted initialization.",
        ),
        walkthrough=(
            (
                "Update the episode copy",
                "Subtract the support gradient times the inner rate from the shared start.",
            ),
            (
                "Score the copy on the query",
                "Its prediction is still 0.7 above the query target, which yields squared error of 0.49.",
            ),
            (
                "Use this evidence in the outer step",
                "MAML updates the shared start using query-loss gradients. Reptile uses movement toward adapted parameters instead.",
            ),
        ),
        why=(
            "A model can fit pooled data yet be difficult to adapt. This training protocol optimizes for what happens after the label budget is spent.",
            "The gain depends on the tasks available during development and the support signal at deployment. A matched prototype or support-only baseline gives the result context.",
        ),
        read=(
            (
                "Separate inner and outer schedules",
                "Report the support step count and rate alongside the meta-training episode budget.",
            ),
            (
                "Report novel-query results",
                "Inspect variation between tasks and how performance changes as the support budget grows.",
            ),
        ),
        technical=(
            "Full MAML differentiates through the adaptation steps. First-order schedules approximate this gradient and generally reduce the cost of the outer update.",
            "BuildML's optional paths are designed for tabular episodes. Check the selected backend and algorithm before describing how the outer gradient was computed.",
        ),
        adapt=(
            (
                "Choose a small support budget",
                "Match the labels and steps you can afford when a new task arrives.",
            ),
            (
                "Compare fair baselines",
                "Use the same tasks, support rows and query rows when comparing initialization algorithms.",
            ),
        ),
        pitfalls=(
            (
                "Updating a shared model on the query before scoring it",
                "Query labels train the outer loop only in meta-training. Keep final evaluation queries independent.",
            ),
            (
                "Treating Reptile and MAML updates as identical",
                "Distinguish an interpolation toward a task copy from a query-loss gradient.",
            ),
        ),
        exercise=(
            "Where would an inner rate of 0.05 move the parameter with the same gradient?",
            "To 1.85. Recompute the query loss at that value before judging the change.",
        ),
        worked_equations=(
            (
                equation(
                    "Inner update",
                    "Two minus zero point one times three equals one point seven.",
                    "2",
                    "−",
                    "0.1",
                    "×",
                    "3",
                    "=",
                    "1.7",
                ),
            ),
        ),
        python=(
            "Follow one inner update and measure the query loss.",
            """start = 2.0
support_gradient = 3.0
inner_rate = 0.1
adapted = start - inner_rate * support_gradient
query_target = 1.0
print(f"Task copy: {adapted:.2f}")
print(f"Query loss: {(adapted - query_target) ** 2:.2f}")""",
        ),
    ),
    "metalearning-bundle-boundary": reviewed_lesson(
        question="What does a saved meta-learning plan recreate on a new Session?",
        meaning=(
            "A meta-learning bundle saves the fitted plan and its task, feature and episode contract. Reloading the plan lets another Session run adaptation or evaluation with compatible input.",
            "The receiver still supplies its data, roles, transformations and the split for this evaluation. Support and query cases are selected from the receiving Session.",
        ),
        case=WorkedCase(
            "Repeat the same held-out task evaluation after reloading",
            "A trained two-class plan is handed off with a reproducible fixture. Both Sessions assign tasks 4 and 5 to test and supply two labels per class for adaptation.",
            ("Replay check", "Expected"),
            (
                ("Task IDs", "4 and 5"),
                ("Query rows", "4 in total"),
                ("Mean accuracy", "1.0 for both runs"),
            ),
            "The fixture is deliberately separable. Matching the task population and score checks the handoff. It cannot establish accuracy on a receiver's production data.",
        ),
        walkthrough=(
            (
                "Record the input contract",
                "Keep the features, labels, task identifiers, partition and random seed used for the replay.",
            ),
            (
                "Save and load the fitted plan",
                "Create a receiving Session with the same input contract and only load trusted bundles.",
            ),
            (
                "Compare the same evaluation",
                "Verify novel IDs, support/query counts and per-task scores along with the aggregate.",
            ),
        ),
        why=(
            "An artifact can load successfully even when the next Session gives it different meanings for the same column names.",
            "An exact fixture replay catches mismatched transformations or task definitions before the team spends labels on a new evaluation.",
        ),
        read=(
            ("Inspect the plan", "Read features, class labels, method and task IDs after loading."),
            (
                "Inspect the evaluated population",
                "Match novel or overlapping task IDs, support size and query count when comparing to an earlier run.",
            ),
        ),
        technical=(
            "The bundle persists the trained plan. It is separate from the dataset and from a task-specific support fit produced by adapt.",
            "Use exact seeds and support/query inputs when verifying deterministic paths. Document tolerances and dependency differences for numerical backends that may vary.",
        ),
        adapt=(
            (
                "Prepare a project-specific replay fixture",
                "Use a small representative dataset you are allowed to distribute and document its roles and transformations.",
            ),
            (
                "Record how you ran the check",
                "Capture versions, split indices, task IDs and the prediction or score values used for comparison.",
            ),
        ),
        pitfalls=(
            (
                "Assuming test rows travel in the plan",
                "Attach compatible data and recreate the evaluation split.",
            ),
            (
                "Loading bundles from unknown origins",
                "Use a trusted artifact and verify its origin before loading it.",
            ),
        ),
        exercise=(
            "Your replay scores one plant instead of two. Is matching mean accuracy enough?",
            "Check why a plant is missing and compare the eligible population before treating the scores as equivalent.",
        ),
        python=(
            "Replay the same native plan in two small Sessions.",
            """from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from buildml import Session

frame = pd.DataFrame([(t, 6 * (i % 2) + i / 20, i % 2) for t in range(6) for i in range(16)],
                     columns=["task", "x", "label"])

def make_session():
    s = Session.ingest(frame).set_roles({"task": "group", "x": "feature", "label": "target"})
    return s.inject_split(train_indices=range(64), test_indices=range(64, 96))

def evaluate(s):
    return s.metalearning.evaluate(partition="test", k_shot=2, n_query=2, random_state=0)

first = make_session()
first.metalearning.fit(method="prototypical", k_shot=2, n_query=2, n_episodes=4, random_state=0)
with TemporaryDirectory() as directory:
    bundle = first.metalearning.save_bundle(Path(directory) / "few-shot")
    replay = make_session()
    replay.metalearning.load_bundle(bundle, trusted=True)
    original, restored = evaluate(first), evaluate(replay)
    print("Matched per-task scores:", original.per_task_metrics == restored.per_task_metrics)
    print("Matched novel tasks:", original.novel_task_ids == restored.novel_task_ids)""",
        ),
    ),
}
