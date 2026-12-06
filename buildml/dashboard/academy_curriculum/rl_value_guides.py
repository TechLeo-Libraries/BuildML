"""Worked Academy cases for temporal-difference targets and finite state."""

from buildml.dashboard.academy_curriculum.equations import equation, parens, sup
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

RL_VALUE_LESSONS = {
    "rl-tabular-q-learning": reviewed_lesson(
        question="How far does one transition move a table entry toward a better estimate?",
        meaning=(
            "A Q-table keeps a separate estimate of discounted future reward for each state and action. Q-learning revises the current entry using the observed reward and the best estimated next action.",
            "The action that produced the transition may have been exploratory. The maximum in the target evaluates a greedy next choice, which makes this off-policy control.",
        ),
        case=WorkedCase(
            "A warehouse routing trial updates one action from 2 to 3.1",
            "At the loading bay, choose aisle A. Receive reward 1. The next location has available action values 6 and 3. Use discount 0.9 and learning rate 0.25.",
            ("Quantity", "Value"),
            (
                ("Current entry", "2"),
                ("Best next value", "6"),
                ("TD target", "6.4"),
                ("Updated entry", "3.1"),
            ),
            "Only the current state-action entry changes in this update. If the transition ends the task, the reward alone determines the target.",
        ),
        walkthrough=(
            ("Choose the continuation value", "At the new state take the larger of 6 and 3."),
            (
                "Include the current reward",
                "Discount the continuation and add reward 1, giving target 6.4.",
            ),
            (
                "Take part of the error",
                "The target exceeds the current entry by 4.4. Add a quarter of that difference to get 3.1.",
            ),
        ),
        why=(
            "Step size and discount determine how quickly observed rewards affect earlier decisions. The update explains why one successful trajectory rarely settles a table.",
            "State coverage matters. If the table rarely sees an action, its estimate can remain near initialization even where the greedy policy appears confident.",
        ),
        read=(
            (
                "Read terminal and cutoff semantics",
                "Check whether an episode truly ended or hit a time limit and how the backend handles either case.",
            ),
            (
                "Compare results across seeds",
                "Inspect evaluation returns and visitation, and check the exploration schedule used during fitting.",
            ),
        ),
        technical=(
            "A TD target uses an existing value estimate, which is what bootstrapping means here. The maximum can favor optimistic errors over repeated updates.",
            "A table grows with state count times action count. Ensure its state encoding and action order stay consistent when replaying it.",
        ),
        adapt=(
            (
                "Set a reward and discount for the horizon",
                "Decide how much a distant outcome should count relative to a nearer outcome.",
            ),
            (
                "Keep comparable rollouts",
                "Use the same environment and seeded evaluation protocol when comparing step sizes or algorithms.",
            ),
        ),
        pitfalls=(
            (
                "Bootstrapping beyond a terminal state",
                "Use the final immediate reward when the underlying process has ended.",
            ),
            (
                "Treating an unvisited entry as known",
                "Read visitation and validation returns before depending on a rarely tried action.",
            ),
        ),
        exercise=(
            "What is the updated value if the reward 1 terminates the route?",
            "The target is 1, so the updated entry is 1.75.",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Nonterminal target",
                    "One plus zero point nine times six equals six point four.",
                    "1",
                    "+",
                    "0.9",
                    "×",
                    "6",
                    "=",
                    "6.4",
                ),
            ),
            (
                equation(
                    "Updated Q entry",
                    "Two plus a quarter of six point four minus two equals three point one.",
                    "2",
                    "+",
                    "0.25",
                    "×",
                    parens("6.4", "−", "2"),
                    "=",
                    "3.1",
                ),
            ),
        ),
        python=(
            "Run the nonterminal and terminal versions of the same update.",
            """current, reward, gamma, rate = 2.0, 1.0, 0.9, 0.25
next_values = [6.0, 3.0]
for ended in (False, True):
    target = reward if ended else reward + gamma * max(next_values)
    updated = current + rate * (target - current)
    print(f"Ended {ended}: target {target:g}, updated {updated:g}")""",
        ),
    ),
    "rl-sarsa-on-policy": reviewed_lesson(
        question="What changes when your next action can still be exploratory?",
        meaning=(
            "SARSA uses the estimated value of the next action selected by the behaviour policy. Expected SARSA uses the average next value under that same policy.",
            "Both include the policy's exploration behaviour in the target. Q-learning uses the best next action even if exploration would pick something else.",
        ),
        case=WorkedCase(
            "The sampled next action is worth 1 although the best is worth 5",
            "Receive reward 2 with discount 0.9. On this trial the policy samples the action worth 1. Overall it picks the better action with probability 0.8 and the other with probability 0.2.",
            ("Update", "Continuation value", "Target"),
            (("Q-learning", "5", "6.5"), ("SARSA", "1", "2.9"), ("Expected SARSA", "4.2", "5.78")),
            "All three updates see the same immediate reward. They differ in how they represent the next choice. The expectation removes variation from drawing that action.",
        ),
        walkthrough=(
            (
                "Use the chosen action for SARSA",
                "The sampled value is 1. Add its discounted value to the immediate reward.",
            ),
            (
                "Form a probability-weighted value",
                "Expected SARSA weights the value 5 by 0.8 and the value 1 by 0.2, giving 4.2.",
            ),
            (
                "Compare with a greedy target",
                "Q-learning bootstraps from 5. The difference depends on the action values and behaviour probabilities.",
            ),
        ),
        why=(
            "A policy may continue exploring in operation. Its expected outcomes can differ from outcomes under a greedy policy, especially where some actions have large costs.",
            "Using an expectation reduces one source of update variance. Rewards and next states can still vary.",
        ),
        read=(
            (
                "Read the behaviour probabilities",
                "Use the implemented exploration and tie handling when reconstructing an expected target.",
            ),
            (
                "Report the evaluation policy",
                "Record whether it acts greedily or with exploration and keep it fixed across comparisons.",
            ),
        ),
        technical=(
            "An epsilon-greedy policy spreads exploration across its eligible actions. The probabilities shown in the table are already the resulting action probabilities.",
            "Differences in targets alone make no guarantee about safety or final reward. Compare actual rollouts under the behaviour you intend to use.",
        ),
        adapt=(
            (
                "Test the exploration conditions you intend to use",
                "Compare performance across matched seeds and report which actions produce costly outcomes.",
            ),
            (
                "Track absolute and averaged errors",
                "Check update stability alongside return rather than drawing a conclusion from a single transition.",
            ),
        ),
        pitfalls=(
            (
                "Averaging action values uniformly by default",
                "Weight continuation values by the actual policy probabilities.",
            ),
            (
                "Equating on-policy learning with guaranteed safety",
                "Evaluate the required limits and observed outcomes directly.",
            ),
        ),
        exercise=(
            "What happens to all three targets if the policy always selects the action valued at 5?",
            "They agree at 6.5 because they now use the same continuation value.",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Expected continuation",
                    "Zero point eight times five plus zero point two times one equals four point two.",
                    "0.8",
                    "×",
                    "5",
                    "+",
                    "0.2",
                    "×",
                    "1",
                    "=",
                    "4.2",
                ),
            ),
        ),
        python=(
            "Compare the three targets using the same transition.",
            """reward, gamma = 2, 0.9
values = [5, 1]
probabilities = [0.8, 0.2]
expected = sum(p * value for p, value in zip(probabilities, values))
for name, continuation in [("Q-learning", max(values)), ("SARSA", values[1]), ("Expected SARSA", expected)]:
    print(f"{name}: {reward + gamma * continuation:g}")""",
        ),
    ),
    "rl-state-discretization": reviewed_lesson(
        question="What information do you lose when two measurements land in the same bin?",
        meaning=(
            "A tabular policy can represent finitely many states. Discretization maps continuous measurements to a bin for each dimension, so a tuple of bins indexes the table.",
            "Measurements in the same cell get the same action values. Finer bins can preserve important boundaries but leave more cells with little or no experience.",
        ),
        case=WorkedCase(
            "Two readings near an operating threshold share a cell",
            "Divide temperature from 0 to 40 into four bins and load from 0 to 100 into two. A process changes behaviour around temperature 16.",
            ("Temperature", "Load", "Bin pair"),
            (("12", "60", "(1, 1)"), ("18", "60", "(1, 1)"), ("20", "60", "(2, 1)")),
            "The table cannot distinguish 12 from 18 even though the process threshold lies between them. At temperature 20 the digitized observation moves to the next cell.",
        ),
        walkthrough=(
            (
                "Make the boundaries",
                "The temperature edges are 10, 20 and 30. The load edge is 50.",
            ),
            (
                "Locate the observations",
                "Use zero-based indices. With BuildML's binning, a value exactly on an internal edge enters the higher bin.",
            ),
            (
                "Count the cells",
                "Four by two gives eight state cells. Each needs an action value for every eligible action.",
            ),
        ),
        why=(
            "The table can learn a consistent policy only from information present in its encoded state. Bins crossing a meaningful threshold can conceal the deciding signal.",
            "More cells also spread training interactions thinly. The right granularity depends on decision sensitivity and observations per cell.",
        ),
        read=(
            (
                "Check where limits came from",
                "Read the recorded bounds, bin counts and any estimates used when the environment supplied an infinite bound.",
            ),
            ("Check visitation", "Inspect occupied cells and boundary cases in later rollouts."),
        ),
        technical=(
            "BuildML's n_bins setting uses the same bin count in each Box dimension. This example varies the counts to show how discrete state spaces multiply. BuildML digitizes each observation against the saved edges.",
            "The Cartesian product drives state count. Values beyond the outer edges fall in the outside bins, which can hide excursions when bounds are poorly chosen.",
        ),
        adapt=(
            (
                "Select ranges that match operation",
                "Use sensible bounds and check observations outside them.",
            ),
            (
                "Compare a smaller and a larger table",
                "Report distinct occupied cells and held-out score under equal interaction budgets.",
            ),
        ),
        pitfalls=(
            (
                "Recomputing edges during evaluation",
                "Use the same edges and feature order as the fitted policy.",
            ),
            (
                "Adding bins everywhere",
                "Increase resolution where relevant differences are currently collapsed.",
            ),
        ),
        exercise=(
            "How many states would result from adding a third measurement with three bins?",
            "Twenty-four. Multiply the current eight cells by three.",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Number of state cells",
                    "Four temperature bins times two load bins equals eight.",
                    "4",
                    "×",
                    "2",
                    "=",
                    "8",
                ),
            ),
        ),
        python=(
            "Match the bin assignment, including the exact edge.",
            """from bisect import bisect_right

temperature_edges, load_edges = [10, 20, 30], [50]
for temperature in (12, 18, 20):
    cell = bisect_right(temperature_edges, temperature), bisect_right(load_edges, 60)
    print(temperature, cell)
print("State cells:", (len(temperature_edges) + 1) * (len(load_edges) + 1))""",
        ),
    ),
    "rl-monte-carlo-returns": reviewed_lesson(
        question="How much credit does an earlier action get for rewards after it?",
        meaning=(
            "A reward is the immediate outcome from a transition. A return adds that reward and the discounted rewards that follow it.",
            "A Monte Carlo update uses an observed episode ending to calculate the return. It does not need a model's estimate of future value at an intermediate state.",
        ),
        case=WorkedCase(
            "A late reward of 4 contributes 1 to the first action's return",
            "Three transitions earn rewards 1, 0 and 4 in order. Set the discount to 0.5 and treat the third transition as terminal.",
            ("Action position", "Rewards still to count", "Return"),
            (("Last", "4", "4"), ("Middle", "0 then 4", "2"), ("First", "1 then 0 then 4", "2")),
            "The first and middle returns are both 2 here, although the initial rewards differ. Changing the discount changes how much the delayed reward matters.",
        ),
        walkthrough=(
            (
                "Start at the end",
                "There is no later return after the final transition. Its return is 4.",
            ),
            (
                "Move one step back",
                "The middle transition has reward zero plus half of the last return.",
            ),
            (
                "Include the first reward",
                "The first return is 1 plus half of the middle return, giving 2.",
            ),
        ),
        why=(
            "Delaying reward is common in sequential decisions. Comparing the return with immediate reward helps explain what the training signal values.",
            "Complete rollouts give observed outcomes but can vary substantially. Check several evaluations before interpreting a return difference.",
        ),
        read=(
            (
                "Read the return definition",
                "Distinguish discounted training returns from the logged total episode reward.",
            ),
            (
                "Read when the episode ends",
                "A time limit can stop collection before the underlying task ends. Check what rewards the metric actually covers.",
            ),
        ),
        technical=(
            "The backward recurrence adds each immediate reward and the discounted return of the following step. A complete episodic return uses no bootstrap term.",
            "A simulator wrapper can modify rewards or termination. Match wrappers when comparing training and evaluation.",
        ),
        adapt=(
            (
                "Choose a time scale",
                "Choose gamma with the value of delayed outcomes in mind and document it.",
            ),
            (
                "Inspect trajectories",
                "Look at where reward is received and check that episodes end where your task definition says they should.",
            ),
        ),
        pitfalls=(
            (
                "Using the same total as the return at every action",
                "Compute the return from each action's position.",
            ),
            (
                "Counting reward before the action",
                "Include the transition reward and later rewards only.",
            ),
        ),
        exercise=(
            "With discount zero, what returns would these three actions receive?",
            "They receive only their immediate rewards: 1, 0 and 4.",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Return at the first transition",
                    "One plus half times zero plus half squared times four equals two.",
                    "1",
                    "+",
                    "0.5",
                    "×",
                    "0",
                    "+",
                    sup("0.5", "2"),
                    "×",
                    "4",
                    "=",
                    "2",
                ),
            ),
        ),
        python=(
            "Compute returns from the last reward backward.",
            """rewards, gamma = [1, 0, 4], 0.5
running = 0.0
returns = []
for reward in reversed(rewards):
    running = reward + gamma * running
    returns.append(running)
print("Returns:", list(reversed(returns)))""",
        ),
    ),
    "rl-n-step-td": reviewed_lesson(
        question="What can you use before a long episode is finished?",
        meaning=(
            "An n-step target combines several observed rewards with a discounted value estimate at the end of that span.",
            "More observed steps can carry delayed rewards to an earlier update. They also delay the update and expose it to more variability in the measured rewards.",
        ),
        case=WorkedCase(
            "A two-step target incorporates the reward after the first transition",
            "Two observed rewards are 2 and 3. After the second transition the estimated remaining value is 8. Use discount 0.5.",
            ("Situation", "Reward evidence", "Target"),
            (
                ("Continuing after step two", "2 now, 3 next, estimated value 8", "5.5"),
                ("Terminal after step two", "2 now, 3 next", "3.5"),
            ),
            "The discounted continuation contributes 2 only in the continuing case. The two rewards contribute 3.5 in both cases.",
        ),
        walkthrough=(
            (
                "Sum the observed rewards",
                "Use weight 1 for the first reward and 0.5 for the second.",
            ),
            (
                "Determine whether continuation exists",
                "At a true terminal transition there is no remaining value.",
            ),
            (
                "Discount the bootstrap by both steps",
                "In the continuing case, multiply 8 by 0.5 squared, giving 2.",
            ),
        ),
        why=(
            "One-step TD responds immediately but depends more on its current value estimate. Observing several steps can give a stronger signal about rewards the agent actually received.",
            "Choosing the update horizon changes that trade-off. Long rollouts with noisy rewards can give variable targets.",
        ),
        read=(
            (
                "Read the target span",
                "Count actual transitions before the estimate and check how truncated episodes are handled.",
            ),
            (
                "Read the continuation policy",
                "Check what the bootstrapped value represents and whether it is evaluated under the observed policy.",
            ),
        ),
        technical=(
            "Each reward receives one power of the discount per preceding step. The bootstrapped term receives one power for each observed transition.",
            "The built-in tabular Q-learning and SARSA updates are one-step. The two-step arithmetic illustrates the general idea used by other algorithms.",
        ),
        adapt=(
            (
                "Match the update to reward delay",
                "Compare outcomes with the same interaction budget and check how many steps pass before meaningful reward arrives.",
            ),
            (
                "Check boundaries by hand",
                "Include a continuing trajectory and one ending before the requested number of observed steps.",
            ),
        ),
        pitfalls=(
            (
                "Applying the discount only once to the continuation",
                "Count the number of observed transitions before that value.",
            ),
            (
                "Continuing to bootstrap after a true end",
                "Exclude continuation when the environment's terminal condition was met.",
            ),
        ),
        exercise=(
            "What is the continuing target with a remaining value of 4 instead of 8?",
            "It is 4.5. The observed rewards still contribute 3.5 and the continuation contributes 1.",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Continuing two-step target",
                    "Two plus half times three plus half squared times eight equals five point five.",
                    "2",
                    "+",
                    "0.5",
                    "×",
                    "3",
                    "+",
                    sup("0.5", "2"),
                    "×",
                    "8",
                    "=",
                    "5.5",
                ),
            ),
        ),
        python=(
            "Compare the same rewards with and without continuation.",
            """rewards, gamma = [2, 3], 0.5
observed = sum(gamma ** step * reward for step, reward in enumerate(rewards))
for future_value in (8, 0):
    target = observed + gamma ** len(rewards) * future_value
    print(f"Future value {future_value}: target {target:g}")""",
        ),
    ),
    "rl-actor-critic": reviewed_lesson(
        question="Why might a positive reward still reduce the preference for an action?",
        meaning=(
            "The actor chooses actions. The critic estimates value, giving the actor a reference for how good the observed result was in that state.",
            "An advantage estimate can be negative even with a positive reward if the state was expected to yield more. It helps train decisions in context.",
        ),
        case=WorkedCase(
            "A reward of 2 is below the critic's predicted value of 5",
            "The critic values the current state at 5 and the next at 2. After taking one action, observe reward 2 with discount 0.9.",
            ("Quantity", "Value"),
            (
                ("Observed reward", "2"),
                ("Discounted next value", "1.8"),
                ("One-step target", "3.8"),
                ("Target minus current value", "−1.2"),
            ),
            "The one-step advantage estimate is negative. A simple actor update would make the sampled action less likely in that state. The critic also has a target for its own update.",
        ),
        walkthrough=(
            (
                "Ask what the state was expected to yield",
                "The critic estimates value 5 before the action.",
            ),
            ("Build the observed target", "Add reward 2 and the discounted next-state value 1.8."),
            (
                "Read the difference",
                "Subtract 5 from the target 3.8. The negative sign means the outcome fell below the critic's expectation.",
            ),
        ),
        why=(
            "Rewards vary across states even when an agent performs well. Comparing against a state-specific value can give a more informative training signal.",
            "A critic can carry systematic error. Use independent rollouts to judge whether the learned actor actually improves.",
        ),
        read=(
            (
                "Read which advantage estimate is used",
                "Check whether the algorithm uses one-step TD, multiple steps or a weighted sum of TD errors.",
            ),
            (
                "Inspect both the policy and value evidence",
                "Track evaluation return separately from actor loss and critic diagnostics.",
            ),
        ),
        technical=(
            "A one-step advantage uses the reward plus discounted next value minus current value. PPO and A2C can use broader estimates and additional loss terms.",
            "In the optional SB3 pathway, PPO and A2C train an actor and critic. DQN learns action values and selects actions from them.",
        ),
        adapt=(
            (
                "Match comparisons by rollout budget",
                "Use the same environment, wrappers and evaluation policy when comparing architectures.",
            ),
            (
                "Check advantage stability",
                "Inspect signs, terminal cases and magnitude on development trajectories before changing the optimizer.",
            ),
        ),
        pitfalls=(
            (
                "Interpreting every positive reward as praise for the action",
                "Compare it with the state-specific value before judging the sampled outcome.",
            ),
            (
                "Judging policy success from training loss",
                "Measure independent returns and any application-specific limits directly.",
            ),
        ),
        exercise=(
            "If the critic instead estimated the current state value at 3, what is the one-step advantage?",
            "It is positive 0.8 because the target is still 3.8.",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "One-step advantage estimate",
                    "Two plus zero point nine times two minus five equals negative one point two.",
                    "2",
                    "+",
                    "0.9",
                    "×",
                    "2",
                    "−",
                    "5",
                    "=",
                    "−1.2",
                ),
            ),
        ),
        python=(
            "Check the sign of one observed actor update signal.",
            """reward, gamma = 2, 0.9
current_value, next_value = 5, 2
target = reward + gamma * next_value
print(f"Value target: {target:.1f}")
print(f"Advantage: {target - current_value:.1f}")""",
        ),
    ),
}
