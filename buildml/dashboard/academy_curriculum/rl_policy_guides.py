"""Worked Academy cases for fitting, evaluating and restoring policies."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction, parens
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

RL_POLICY_LESSONS = {
    "rl-contextual-bandit": reviewed_lesson(
        question="When can a context help choose between actions whose outcomes are only partially observed?",
        meaning=(
            "A contextual bandit recommends one action using information available at decision time. The log records the action actually chosen and its outcome.",
            "Each row has feedback for just one action. It cannot tell you what the alternative would have earned on that same row.",
        ),
        case=WorkedCase(
            "Two checkout prompts work differently on short and long forms",
            "A balanced experiment randomly selected prompts A and B. The analyst sees four helpful completions from five short forms shown A, and three from five long forms shown B.",
            ("Context", "A successes per five", "B successes per five", "Candidate choice"),
            (("Short form", "4", "2", "A"), ("Long form", "1", "3", "B")),
            "Within each context the observed action means suggest a different choice. Five observations per arm give a starting hypothesis, with substantial uncertainty.",
        ),
        walkthrough=(
            (
                "Define pre-decision context",
                "Form length is known before the choice. Completion status is the reward and stays out of the context.",
            ),
            (
                "Estimate reward by context and action",
                "On short forms the observed fractions are 0.8 and 0.4. On long forms they are 0.2 and 0.6.",
            ),
            (
                "Decide how to compare a policy",
                "Evaluate recommendations on independent logs with adequate overlap. A live experiment would measure outcomes under the policy itself.",
            ),
        ),
        why=(
            "A global best action can obscure cases where the other action is more suitable. A context-specific policy can use this difference.",
            "Sparse or biased logs limit the policy's evidence. Inspect which contexts and actions were observed together before trusting the recommendations.",
        ),
        read=(
            (
                "Read action coverage",
                "Tabulate logged counts and rewards by meaningful context group.",
            ),
            (
                "Read recommendations and uncertainty",
                "Inspect action labels and score order. A policy score may include an exploration bonus.",
            ),
        ),
        technical=(
            "LinUCB combines fitted reward estimates with an uncertainty bonus. Other supported bandit algorithms use different ways to select or explore actions.",
            "The logged reward belongs to the action taken. The reward and action columns must be excluded from the features available before the decision.",
        ),
        adapt=(
            (
                "Match the outcome and decision timing",
                "Define one reward for the immediate decision horizon and only use context known at that time.",
            ),
            (
                "Check new contexts",
                "Use a holdout from another period and inspect weakly represented groups or actions separately.",
            ),
        ),
        pitfalls=(
            (
                "Treating missing action outcomes as failures",
                "Use the logged actions and an evaluation design that handles absent counterfactuals.",
            ),
            (
                "Including outcomes as context",
                "Keep later information outside the features used to select actions.",
            ),
        ),
        exercise=(
            "If all long forms received B, can the log directly compare A and B there?",
            "No. It contains outcomes for B only. An estimate for A would need extrapolation or new evidence.",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Observed success fraction for short forms given A",
                    "Four successes divided by five observations equals zero point eight.",
                    fraction("4", "5"),
                    "=",
                    "0.8",
                ),
            ),
        ),
        python=(
            "Calculate the observed means and the resulting candidate choices.",
            """success = {"Short": {"A": 4, "B": 2}, "Long": {"A": 1, "B": 3}}
for context, counts in success.items():
    rate = {action: hits / 5 for action, hits in counts.items()}
    print(context, rate, "choice:", max(rate, key=rate.__getitem__))""",
        ),
    ),
    "rl-offline-metrics": reviewed_lesson(
        question="Can two matching rows carry an estimate based on many logged decisions?",
        meaning=(
            "The direct method predicts the reward of the candidate action from a fitted reward model. Inverse propensity scoring (IPS) uses the logged rewards where the candidate and logged actions agree.",
            "IPS divides each matching reward by the chance that its action was logged, then averages over the full evaluation population. Rare matches can receive a lot of influence.",
        ),
        case=WorkedCase(
            "One low-probability match accounts for most of the weighted reward",
            "Four logs contain scaled rewards. The logging action had probabilities 0.50 and 0.25 on the two rows where it matched the candidate.",
            ("Log row", "Match", "Reward", "Weighted contribution"),
            (
                ("1", "Yes", "1", "2"),
                ("2", "Yes", "1", "4"),
                ("3", "No", "0", "0"),
                ("4", "No", "0", "0"),
            ),
            "The IPS estimate is 1.5 even though observed rewards lie between zero and one. A small, highly weighted sample can produce estimates outside that interval.",
        ),
        walkthrough=(
            (
                "Mark matching decisions",
                "Rows one and two agree with the candidate and contribute observed rewards.",
            ),
            (
                "Weight by logged-action probabilities",
                "The weights are 2 and 4 for the two matches.",
            ),
            (
                "Divide by all four rows",
                "Rows that disagree contribute zero. The IPS average is 6 divided by 4, or 1.5.",
            ),
        ),
        why=(
            "Offline estimates can help decide which policies are worth evaluating further. Their assumptions matter most when candidate choices differ from the logging policy.",
            "Direct-method and IPS disagreement can expose model error or weak overlap. Examine match counts and weight concentration before trusting either estimate.",
        ),
        read=(
            (
                "Check the match population",
                "Read matched rows, total evaluated rows and context coverage alongside the estimate.",
            ),
            (
                "Check where propensities came from",
                "Distinguish recorded probabilities from estimated behaviour and inspect extreme weights.",
            ),
        ),
        technical=(
            "BuildML's Session path fits a propensity model on training logs. It floors the probability used in IPS to avoid division by tiny values. This numerical guard cannot create evidence for an action that was never taken.",
            "The direct method depends on reward-model generalization. IPS needs overlap and credible behaviour probabilities, and unobserved confounding can bias both.",
        ),
        adapt=(
            (
                "Check decision context",
                "Include context that affected logging choices where it was available before the action.",
            ),
            (
                "Report sensitivity",
                "Show how the estimate changes with overlap restrictions or alternate propensity models on development data.",
            ),
        ),
        pitfalls=(
            (
                "Dividing by matches alone",
                "Ordinary IPS uses the total row count. A normalized weighting estimator is a different quantity.",
            ),
            (
                "Treating the estimate as a live experiment",
                "Use the estimate to prioritize a direct evaluation and report the assumptions.",
            ),
        ),
        exercise=(
            "What is the IPS estimate if both matched logging probabilities are 0.5?",
            "Each match contributes 2. Dividing 4 by all four rows gives 1.0.",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Mean inverse-propensity contribution",
                    "Two plus four divided by four equals one point five.",
                    fraction(parens("2", "+", "4"), "4"),
                    "=",
                    "1.5",
                ),
            ),
        ),
        python=(
            "Reproduce the four-row estimate.",
            """logged = ["A", "B", "A", "B"]
candidate = ["A", "B", "B", "A"]
rewards, propensities = [1, 1, 0, 0], [0.5, 0.25, 0.5, 0.5]
matches = [a == b for a, b in zip(logged, candidate)]
contributions = [r / p if match else 0 for r, p, match in zip(rewards, propensities, matches)]
print("Matched rows:", sum(matches))
print("IPS:", sum(contributions) / len(logged))""",
        ),
    ),
    "rl-gym-reinforce": reviewed_lesson(
        question="How does a finished episode change a linear policy's preferences?",
        meaning=(
            "REINFORCE updates a policy from rewards observed after its sampled actions. BuildML's small Gymnasium path uses a linear softmax policy for discrete actions.",
            "At the end of an episode it computes discounted returns from each step, then centres them by the episode's mean return to form the update weights.",
        ),
        case=WorkedCase(
            "Two steps in the same rollout receive different update signs",
            "Two actions produce rewards 0 and 2. With discount 0.5 their returns are 1 and 2. Subtract the mean return of 1.5 from both.",
            ("Step", "Return from step", "Centred weight"),
            (("First", "1", "−0.5"), ("Second", "2", "0.5")),
            "The gradient for the first sampled action is weighted negatively. The second gets a positive weight in its own state. Neither sign alone establishes the action's long-term value.",
        ),
        walkthrough=(
            ("Finish the rollout", "Keep the observations, sampled actions and rewards in order."),
            (
                "Compute the returns",
                "The second return is 2. The first is zero plus half of 2, giving 1.",
            ),
            (
                "Centre the weights",
                "Subtract 1.5 from each return. The resulting weights multiply the sampled actions' log-probability gradients.",
            ),
        ),
        why=(
            "A reward received late in an episode can influence the update for earlier decisions. Centring the returns changes the update balance within a rollout.",
            "A single trajectory gives a noisy signal. Separate seeded evaluation episodes help judge whether a policy improved.",
        ),
        read=(
            (
                "Read the return and episode cap",
                "Check the discount, reward scale and reason the recorded rollout ended.",
            ),
            (
                "Read how the policy is evaluated",
                "Record whether evaluation samples actions or chooses the highest probability action.",
            ),
        ),
        technical=(
            "BuildML's REINFORCE-lite implementation uses within-episode mean centring. It does not fit a separate state-value critic.",
            "The linear policy maps a flattened observation to logits. It needs suitable input representation and a discrete output action space.",
        ),
        adapt=(
            (
                "Set a practical episode horizon",
                "Check how the cap interacts with delayed rewards and the task's termination condition.",
            ),
            (
                "Compare with a simple policy",
                "Measure held-out rollouts against a fixed baseline over the same seeds and wrappers.",
            ),
        ),
        pitfalls=(
            (
                "Treating episode score as the weight of every action",
                "Compute each step's own return, then apply the selected baseline.",
            ),
            (
                "Interpreting one good rollout as stable improvement",
                "Compare a distribution of out-of-training rollouts.",
            ),
        ),
        exercise=(
            "If the two returns are equal, what weights does mean centring produce?",
            "Both weights are zero for that episode.",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Centred weight for step two",
                    "Two minus the average of one and two equals zero point five.",
                    "2",
                    "−",
                    fraction(parens("1", "+", "2"), "2"),
                    "=",
                    "0.5",
                ),
            ),
        ),
        python=(
            "Check the same centring used by the optional training loop.",
            """from statistics import mean

rewards, gamma = [0, 2], 0.5
returns = [rewards[0] + gamma * rewards[1], rewards[1]]
centre = mean(returns)
print("Returns:", returns)
print("Update weights:", [value - centre for value in returns])""",
        ),
    ),
    "rl-sb3-industry": reviewed_lesson(
        question="What evidence would justify switching to PPO, A2C or DQN?",
        meaning=(
            "BuildML's optional Stable-Baselines3 backend trains policies through a compatible Gymnasium environment. PPO and A2C use an actor and a critic, while DQN estimates action values.",
            "Compare candidate policies with matched interaction budgets and independent seeded evaluation. Save the environment and wrapper settings along with the algorithm choice.",
        ),
        case=WorkedCase(
            "Equal mean return can hide different performance on difficult seeds",
            "After equal simulator steps, compare two frozen policies on three evaluation seeds. The returns are illustrative and use the same reward and episode cap.",
            ("Policy", "Seed 1", "Seed 2", "Seed 3", "Mean"),
            (("Baseline", "110", "20", "110", "80"), ("Candidate", "75", "80", "85", "80")),
            "The candidate is steadier on these three seeds, while the baseline has two higher episodes and one much lower result. More seeds are needed to estimate either distribution reliably.",
        ),
        walkthrough=(
            (
                "Fix the evaluation setup",
                "Give both frozen policies the same environment, wrappers, seeds and cap.",
            ),
            ("Check paired results", "Each mean is 80. The observed minima are 20 and 75."),
            (
                "Match a deployment metric",
                "Record how frequently the policy falls below an operating threshold as well as the mean return.",
            ),
        ),
        why=(
            "A more flexible backend adds compute and more training choices. It pays to check whether it improves the failure mode that prompted the switch.",
            "Training returns include exploration and changing weights. They do not describe a frozen policy under a comparison protocol.",
        ),
        read=(
            (
                "Confirm the fitted mode",
                "Read the backend, algorithm, discrete action space and fitted observation contract.",
            ),
            (
                "Check the evaluation distribution",
                "Track mean, spread and low-return episodes across matched seeds.",
            ),
        ),
        technical=(
            "This BuildML route supports a bounded set of Gymnasium observations and discrete actions. It uses optional packages and delegates PPO, DQN and A2C training to SB3.",
            "The selected backend and algorithm affect saved artifacts and scoring. A change in wrappers or normalization may invalidate a direct replay.",
        ),
        adapt=(
            (
                "Agree on the budget",
                "Compare environment interactions and record training and prediction costs.",
            ),
            (
                "Choose seeds before the comparison",
                "Keep separate development and final evaluation collections, and record per-seed results.",
            ),
        ),
        pitfalls=(
            (
                "Comparing only best training return",
                "Score frozen policies with the same evaluation procedure.",
            ),
            (
                "Using a higher mean as a safety guarantee",
                "Investigate failures and check the application limits directly.",
            ),
        ),
        exercise=(
            "At a return threshold of 60, how often did each policy fall short in this small sample?",
            "The baseline fell short once in three episodes. The candidate never did in these three episodes.",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Mean baseline return",
                    "One hundred ten plus twenty plus one hundred ten divided by three equals eighty.",
                    fraction(parens("110", "+", "20", "+", "110"), "3"),
                    "=",
                    "80",
                ),
            ),
        ),
        python=(
            "Summarize each policy without hiding its lowest episode.",
            """from statistics import mean

returns = {"Baseline": [110, 20, 110], "Candidate": [75, 80, 85]}
for policy, values in returns.items():
    print(policy, "mean:", mean(values), "min:", min(values),
          "under 60:", sum(value < 60 for value in values))""",
        ),
    ),
    "rl-bundle-boundary": reviewed_lesson(
        question="What should an RL replay reproduce after restoring a fitted policy?",
        meaning=(
            "A reinforcement-learning bundle saves the fitted policy and its input contract. Logged bandits and simulator policies have different consumers, so choose a replay that exercises the one you use.",
            "A Session checkpoint and the bundle serve separate parts of the workflow. Provide the prepared replay inputs and the right observation space or contexts when loading the policy.",
        ),
        case=WorkedCase(
            "A restored bandit recommends the same actions and yields the same offline score",
            "Train a two-action bandit on a balanced synthetic log where a useful action depends on the context. Both Sessions then read the same prepared test rows.",
            ("Replay check", "Expected"),
            (
                ("Deterministic decisions", "Same decoded action labels"),
                ("Offline metrics", "Same direct-method estimate"),
                ("Population", "Same held-out rows"),
            ),
            "Matching the actions checks the fitted policy and action encoding. Matching the estimate additionally exercises the saved scoring state and the log.",
        ),
        walkthrough=(
            (
                "Fix the input contract",
                "Keep the context columns in the same order and identify the actions and reward column.",
            ),
            (
                "Save and restore the fitted policy",
                "Write the RL bundle. Load it into a Session with the same test fixture.",
            ),
            (
                "Compare serving and evaluation",
                "Check deterministic action labels and compare the offline metrics on the same held-out rows.",
            ),
        ),
        why=(
            "A policy can load successfully but act differently if the receiver changes feature order, labels or observation preprocessing.",
            "A replay catches incompatibility before a policy is evaluated in a simulator or used to make a new recommendation.",
        ),
        read=(
            (
                "Check bundle and backend",
                "Read mode, algorithm, action encoding and the required runtime.",
            ),
            (
                "Match the consumer",
                "Check context-based actions and offline scores for a bandit. Check observations, wrappers and seeded rollouts for an environment policy.",
            ),
        ),
        technical=(
            "A bandit plan includes fitted policy and any fitted evaluation models. The bundle does not supply the receiver's execution environment or evaluation log.",
            "Deterministic action selection makes the replay easy to compare. Use repeatable seeds and distribution checks for stochastic decisions.",
        ),
        adapt=(
            (
                "Prepare a small replay fixture",
                "Include several contexts and actions and keep a reference of row IDs and policy outputs.",
            ),
            (
                "Verify the appropriate dependency stack",
                "Exercise inference and evaluate in the environment where the bundle will run.",
            ),
        ),
        pitfalls=(
            (
                "Loading a bundle from an unknown source",
                "Confirm its origin before loading serialized policy state.",
            ),
            (
                "Comparing aggregate results across different logs",
                "Pin the rows, supported actions and evaluation assumptions before comparing metrics.",
            ),
        ),
        exercise=(
            "The offline estimate matches but the action labels differ. Is replay complete?",
            "No. Different policies can share a metric. Check each action ID and its decoded label.",
        ),
        python=(
            "Check a native bandit after restoring its artifact.",
            """from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from buildml import Session

frame = pd.DataFrame(
    [(context, action, float(action == expected))
     for _ in range(8) for context, expected in [(-1, "left"), (1, "right")]
     for action in ("left", "right")],
    columns=["context", "action", "reward"],
)

def make_session():
    s = Session.ingest(frame).set_roles({"context": "feature", "action": "target"})
    return s.inject_split(train_indices=range(24), test_indices=range(24, 32))

first = make_session()
first.rl.fit(mode="contextual_bandit", algorithm="linucb", action_column="action",
             reward_column="reward", columns=["context"], random_state=0)
with TemporaryDirectory() as directory:
    bundle = first.rl.save_bundle(Path(directory) / "policy")
    replay = make_session()
    replay.rl.load_bundle(bundle, trusted=True)
    expected = first.rl.act(partition="test", deterministic=True)
    restored = replay.rl.act(partition="test", deterministic=True)
    print("Matched actions:", expected.actions == restored.actions)
    print("Matched offline score:", first.rl.evaluate(partition="test").metrics["direct_method"]
          == replay.rl.evaluate(partition="test").metrics["direct_method"])""",
        ),
    ),
}
