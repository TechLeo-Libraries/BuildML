"""Worked Academy cases for behaviour cloning and policy handoff."""

from buildml.dashboard.academy_curriculum.equations import equation, parens, sup
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

IMITATION_LESSONS = {
    "imitation-behavioral-cloning": reviewed_lesson(
        question="How well will a policy trained to copy demonstrations recover from its own mistakes?",
        meaning=(
            "Behavioural cloning fits a supervised model to predict a demonstrated action from a state. Evaluate agreement on demonstrations held out from the fit.",
            "When the policy controls a sequence, its own choices can lead to states unlike the demonstrations. Test recovery and final outcomes in rollouts where that matters.",
        ),
        case=WorkedCase(
            "Ninety-five percent action agreement can still leave many sequences with a mistake",
            "An assistant copies a ten-step inventory procedure. Assume independent steps and a constant probability of 0.95 that it matches the demonstrated action on each step.",
            ("Measure under the toy assumptions", "Value"),
            (
                ("Match one step", "95%"),
                ("Match all ten steps", "About 59.9%"),
                ("At least one mismatch", "About 40.1%"),
            ),
            "The calculation illustrates accumulation under independence. Real mistakes can alter subsequent states. Measure the sequence success and recovery behavior directly.",
        ),
        walkthrough=(
            (
                "Define the observation and label",
                "Use only information available before each choice. The demonstration action is the training label.",
            ),
            (
                "Measure agreement on independent demonstrations",
                "Group repeated observations from the same episode before splitting when examples share a trajectory.",
            ),
            (
                "Estimate and then test whole-run behaviour",
                "The toy model multiplies ten match probabilities. Use representative rollouts to see what really happens after mistakes.",
            ),
        ),
        why=(
            "Supervised imitation offers a starting policy when expert demonstrations exist. It can learn the demonstrated routine quickly.",
            "A demonstration set that omits recovery cases can leave the model with no good basis for choosing actions in those states.",
        ),
        read=(
            (
                "Read agreement by action and situation",
                "Report which actions are rare and where the policy disagrees with the demonstrator.",
            ),
            (
                "Read rollout outcomes separately",
                "Track completed runs, failure modes and recovery actions on independent initial conditions.",
            ),
        ),
        technical=(
            "BuildML supports supervised cloning on Session training pairs. Agreement metrics score demonstrated actions on held-out rows, before any policy-driven state shift.",
            "The product of probabilities assumes independent, equally difficult decisions. In sequence tasks, the actual state distribution changes with the policy.",
        ),
        adapt=(
            (
                "Collect representative recovery examples",
                "Include states that occur after mistakes and check whether labelers agree on recovery decisions.",
            ),
            (
                "Split by a whole source unit",
                "If rows share an actor, episode or date, design the holdout to match future deployment.",
            ),
        ),
        pitfalls=(
            (
                "Calling imitation accuracy rollout success",
                "Measure both because the policy can visit different states when controlling the process.",
            ),
            (
                "Using outcome information as a feature",
                "Keep later rewards, completion and post-action fields out of the observation.",
            ),
        ),
        exercise=(
            "Under the same assumptions, what if each run only has five steps?",
            "About 77.4% would match every step. Check this against observed short runs before making a deployment estimate.",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "At least one mismatch in ten steps",
                    "One minus zero point nine five to the power of ten is about forty point one percent.",
                    "1",
                    "−",
                    sup(parens("0.95"), "10"),
                    "≈",
                    "40.1%",
                ),
            ),
        ),
        python=(
            "Compare the illustrative probabilities for two run lengths.",
            """per_step_agreement = 0.95
for steps in (5, 10):
    all_steps = per_step_agreement ** steps
    print(f"{steps} steps: all match {all_steps:.1%}, at least one mismatch {1 - all_steps:.1%}")""",
        ),
    ),
    "imitation-bundle-boundary": reviewed_lesson(
        question="Does a restored imitation model still emit the same action labels on the same observations?",
        meaning=(
            "An imitation bundle saves the fitted policy and its observation and action contract. Check both the observations supplied to a restored policy and how its numeric classes are turned back into actions.",
            "The receiving Session supplies evaluation data. Preserve any external transformations, role assignments and action meanings used when training.",
        ),
        case=WorkedCase(
            "Two string actions keep their original meaning after restore",
            "Clone a demonstrator who sends a sparse inventory to Reorder and a stocked inventory to Keep. The fixed replay includes both situations.",
            ("Prepared observation", "Demonstrated action", "Replay check"),
            (
                ("Low stock", "Reorder", "Same decoded label"),
                ("High stock", "Keep", "Same decoded label"),
            ),
            "Checking both labels catches a swapped action map. Equal accuracy on a balanced aggregate by itself cannot tell you which decisions were reproduced.",
        ),
        walkthrough=(
            (
                "Record the observation contract",
                "Keep feature names, units, order and any trained preprocessing needed by the receiver.",
            ),
            (
                "Save and restore the policy bundle",
                "Use a trusted artifact and provide the same held-out observations to both Sessions.",
            ),
            (
                "Compare labels row by row",
                "Check the original decoded actions, the restored actions and the expected demonstration actions separately.",
            ),
        ),
        why=(
            "Action labels often have direct meanings in a process. A policy replay must preserve those meanings as well as the shape of its outputs.",
            "The replay checks engineering consistency. Separate held-out agreement or rollout evaluation measures how useful the policy is.",
        ),
        read=(
            (
                "Inspect the saved task",
                "Check whether the model predicts discrete actions or continuous outputs and what type each output uses.",
            ),
            (
                "Inspect paired actions",
                "Verify row order and original labels. Use tolerances for continuous actions when that reflects the use case.",
            ),
        ),
        technical=(
            "The imitation bundle contains the fitted classifier or regressor and plan metadata. It does not supply the observation stream or the environment executing the actions.",
            "String and numeric labels can carry different identities. Preserve the same representation for scoring and decoding after restore.",
        ),
        adapt=(
            (
                "Build a balanced replay fixture",
                "Include the most frequently used actions, infrequent actions and observations near a decision boundary.",
            ),
            (
                "Verify receiver preparation",
                "Run the same raw-to-model transforms and compare prepared columns before interpreting a mismatch.",
            ),
        ),
        pitfalls=(
            (
                "Checking just the number of actions",
                "Compare identifiers and decoded values for the same rows.",
            ),
            (
                "Loading a serialized model from an unknown source",
                "Verify the artifact's origin before using the relevant loading API.",
            ),
        ),
        exercise=(
            "If the action labels are the same but their order is reversed, what should you check?",
            "Align the input row IDs. If the same rows really receive different actions, inspect feature order, preprocessing and action mapping.",
        ),
        python=(
            "Check decoded labels after restoring an imitation policy.",
            """from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from buildml import Session

data = pd.DataFrame({"stock": [1, 2, 3, 8, 9, 10, 2, 9],
                     "action": ["Reorder"] * 3 + ["Keep"] * 3 + ["Reorder", "Keep"]})

def make_session():
    s = Session.ingest(data).set_roles({"stock": "feature", "action": "target"})
    return s.inject_split(train_indices=range(6), test_indices=[6, 7])

first = make_session()
first.rl.fit_imitation(task="classification")
with TemporaryDirectory() as directory:
    bundle = first.rl.save_imitation_bundle(Path(directory) / "policy")
    restored = make_session()
    restored.rl.load_imitation_bundle(bundle, trusted=True)
    before = first.rl.predict_imitation(partition="test").actions
    after = restored.rl.predict_imitation(partition="test").actions
    print("Actions:", list(after))
    print("Matched labels:", tuple(before) == tuple(after))""",
        ),
    ),
}
