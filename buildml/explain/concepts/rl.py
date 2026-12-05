# ruff: noqa: E501
"""Imitation learning + reinforcement learning concept notes."""

from __future__ import annotations

from buildml.explain.concepts._builder import _note
from buildml.explain.schemas import ConceptNote

RL_NOTES: dict[str, ConceptNote] = {
    note.key: note
    for note in (
        _note(
            key="imitation-behavioral-cloning",
            title="Behavioral cloning from demonstration tables",
            summary="BC fits a supervised state→action policy on Session train demonstrations only.",
            definition=(
                "Behavioral cloning treats expert demonstrations as supervised "
                "examples: features are states, the target is the demonstrated "
                "action. session.rl.fit_imitation trains on the train partition only."
            ),
            intuition=(
                "Watch an expert's (state, action) pairs and imitate the mapping "
                "with a classifier or regressor."
            ),
            formal_idea="π_θ ≈ argmin_θ Σ_{(s,a)∈D_train} ℓ(π_θ(s), a).",
            why_it_matters=(
                "Train-only cloning preserves holdout independence for imitation metrics.",
                "Simple, Session-shaped entry point before online RL.",
            ),
            how_buildml_uses=(
                "session.rl.fit_imitation → session.rl.predict_imitation / session.rl.evaluate_imitation.",
            ),
            interpretation_rules=(
                "accuracy/macro_f1 (discrete) or rmse/mae/r2 (continuous) vs demos.",
                "train_score is in-sample: prefer holdout session.rl.evaluate_imitation.",
            ),
            assumptions=("Non-null state features and actions on train; split present.",),
            failure_modes=(
                "Covariate shift vs expert; compounding errors (DAgger not default).",
            ),
            anti_patterns=(
                "Fitting BC on the full frame before split.",
                "Calling BC a robotics / MuJoCo platform.",
            ),
            worked_example_pattern=(
                "Train a policy on demonstrated moves from recorded simulator episodes and hold "
                "out entire episodes. Compare action agreement before trying a rollout.",
                "A model can agree on familiar states and still make errors that take it into "
                "states the expert never visited.",
                "Report held-out agreement separately from rollout performance. Collect "
                "representative recovery examples when the policy repeatedly leaves the "
                "demonstrated region.",
            ),
            related_concepts=(
                "imitation-bundle-boundary",
                "rl-contextual-bandit",
                "leakage-boundary",
            ),
        ),
        _note(
            key="imitation-bundle-boundary",
            title="Imitation bundle vs Session checkpoint",
            summary="buildml.imitation_bundle.v1 stores ImitationPlan; checkpoints do not embed the policy.",
            definition=(
                "An imitation bundle directory holds meta.json + imitation_plan.joblib "
                "under schema buildml.imitation_bundle.v1."
            ),
            intuition="Save the cloned policy separately from workflow resume state.",
            formal_idea="ImitationPlan is not embedded in a Session checkpoint payload.",
            why_it_matters=("Reload the cloned policy before evaluation so actions come from the learned demonstrations.",),
            how_buildml_uses=("session.rl.save_imitation_bundle / session.rl.load_imitation_bundle.",),
            interpretation_rules=(
                "Reload policy via session.rl.load_imitation_bundle after checkpoint_load.",
            ),
            assumptions=("Bundle format matches buildml.imitation_bundle.v1.",),
            failure_modes=("Mixing imitation bundles with RL / CBR / RAG bundles.",),
            anti_patterns=("Expecting checkpoint_load to restore the BC policy.",),
            worked_example_pattern=(
                "Save a cloned policy and compare predictions on a fixed batch of ordinary and "
                "recovery states before and after reload.",
                "Check feature order and the mapping from predicted class to simulator action. A "
                "reordering of actions could leave labels looking plausible while changing "
                "behavior.",
                "Keep the observation and action contracts with the policy and recheck them when "
                "the simulator changes.",
            ),
            related_concepts=("imitation-behavioral-cloning", "rl-bundle-boundary"),
        ),
        _note(
            key="rl-contextual-bandit",
            title="Contextual bandits on logged tables",
            summary="LinUCB / epsilon-greedy / softmax policies learn from train (context, action, reward) only.",
            definition=(
                "A contextual bandit observes context x, chooses arm a, and receives "
                "reward r. BuildML fits offline from logged train rows and evaluates "
                "with disclosed offline estimators (direct method, IPS)."
            ),
            intuition=(
                "Given features about a user/context, pick an action that maximizes "
                "expected reward: learned from historical logs."
            ),
            formal_idea=(
                "LinUCB: a_hat = argmax_a [theta_a·x + alpha*sqrt(x⊤A_a^{-1}x)]. "
                "Offline: DM = E[r_hat(x,π(x))]; IPS = E[r 1[π=a]/π_b(a|x)]."
            ),
            why_it_matters=(
                "Train-only updates preserve holdout independence.",
                "Offline metrics must not be confused with online A/B lifts.",
            ),
            how_buildml_uses=(
                "session.rl.fit(mode='contextual_bandit') → session.rl.act / session.rl.evaluate.",
            ),
            interpretation_rules=(
                "Read session.rl.evaluate.offline=True and DM/IPS disclosures.",
                "IPS needs a propensity model; treat confounding cautiously.",
            ),
            assumptions=("Logged actions + numeric rewards on train; discrete arms.",),
            failure_modes=(
                "Confounded logs; support mismatch; empty arms in train.",
            ),
            anti_patterns=(
                "Reporting IPS as online A/B.",
                "Updating the bandit from validation/test.",
            ),
            worked_example_pattern=(
                "Use past help-centre impressions to choose between two support prompts. Each "
                "record contains its context, the prompt shown, and one immediate outcome.",
                "The model estimates which prompt would work in each context from logged data. "
                "Sparse records for one prompt leave that estimate weak in some contexts.",
                "Check action support and use an offline estimate with the logged propensities "
                "where available before planning a controlled comparison.",
            ),
            related_concepts=(
                "rl-offline-metrics",
                "rl-gym-reinforce",
                "rl-bundle-boundary",
                "leakage-boundary",
            ),
        ),
        _note(
            key="rl-offline-metrics",
            title="Offline bandit evaluation (DM / IPS)",
            summary="Estimate a candidate policy's rewards from held-out logs and check the evidence for its actions.",
            definition=(
                "Direct method uses predicted rewards under the learned policy. "
                "IPS reweights logged rewards by inverse propensity when the "
                "policy action matches the logged action."
            ),
            intuition=(
                "Estimate how a new policy would have done on historical logs "
                "without deploying it."
            ),
            formal_idea=(
                "DM = (1/n)Σ r_hat(x_i, π(x_i)); "
                "IPS = (1/n)Σ r_i 1[π(x_i)=a_i] / π_b(a_i|x_i)."
            ),
            why_it_matters=("Checks whether a policy has enough logged evidence to justify a direct evaluation.",),
            how_buildml_uses=("session.rl.evaluate for contextual_bandit sets offline=True.",),
            interpretation_rules=(
                "Prefer reporting both DM and IPS with caveats.",
                "action_match_rate shows overlap with the logging policy.",
            ),
            assumptions=("Propensity model fitted on train; positivity roughly holds.",),
            failure_modes=(
                "Extreme propensities; distribution shift; unobserved confounders.",
            ),
            anti_patterns=("Calling offline IPS 'production lift'.",),
            worked_example_pattern=(
                "Your policy matches the logged action on one of two rows. The matching action "
                "had reward 1 and a logged probability of 0.25.",
                "Dividing its reward by the logging probability gives a contribution of 4. Averaging across both "
                "logged rows gives an estimate of 2, illustrating how one weighted row can "
                "dominate a small sample.",
                "Check overlap, propensity quality, and the weight distribution. Report why a "
                "direct-model estimate may differ.",
            ),
            related_concepts=("rl-contextual-bandit",),
        ),
        _note(
            key="rl-gym-reinforce",
            title="Gymnasium REINFORCE-lite (optional buildml[rl])",
            summary="Linear softmax REINFORCE on small discrete Gymnasium envs; core never requires gymnasium.",
            definition=(
                "session.rl.fit(mode='gym_reinforce') trains a linear softmax policy with "
                "REINFORCE returns-to-go inside a Gymnasium env loop. Requires "
                "optional extra buildml[rl]."
            ),
            intuition=(
                "Play episodes in a small env, reinforce actions that led to "
                "higher returns."
            ),
            formal_idea="The update uses each action's discounted return minus the episode's mean return as its policy-gradient weight.",
            why_it_matters=(
                "Optional depth without weighing the core install.",
                "Lets you inspect the policy update and compare it with a simple baseline on the same environment.",
            ),
            how_buildml_uses=(
                "session.rl.fit(mode='gym_reinforce', env_id='CartPole-v1') → "
                "session.rl.evaluate / session.rl.act(observations=...).",
            ),
            interpretation_rules=(
                "mean_return from env rollouts; offline=False for this mode.",
            ),
            assumptions=(
                "Discrete action space; Box-like observations; gymnasium installed.",
            ),
            failure_modes=(
                "Under-trained CartPole; continuous-action envs unsupported.",
            ),
            anti_patterns=(
                "Claiming BuildML is a MuJoCo / robotics platform.",
                "Importing gymnasium into core paths.",
            ),
            worked_example_pattern=(
                "Train a policy on CartPole and examine two completed episodes of different "
                "lengths. Assign each step the rewards that follow it in its own episode.",
                "An action sampled in a long episode can receive a larger return than one in a "
                "short episode. Single episodes give noisy policy updates.",
                "Compare multiple held-out evaluation seeds and report the spread of episode "
                "returns before choosing settings.",
            ),
            related_concepts=(
                "rl-contextual-bandit",
                "rl-tabular-q-learning",
                "rl-bundle-boundary",
            ),
        ),
        _note(
            key="rl-tabular-q-learning",
            title="Tabular Q-learning (off-policy TD control)",
            summary="Learn Q[s,a] by bootstrapping from max_a' Q[s',a']: the foundation DQN scales up with a neural network.",
            definition=(
                "Q-learning is off-policy temporal-difference control. It stores "
                "one action-value per (state, action) pair and moves each entry "
                "toward the observed reward plus the discounted value of the best available next action, "
                "regardless of which action the exploring behaviour policy took. "
                "session.rl.fit(mode='tabular_q', algorithm='q_learning') runs this loop "
                "on a discrete-action Gymnasium env behind buildml[rl]."
            ),
            intuition=(
                "Keep a lookup table of 'how good is this action in this "
                "situation'. After every step, nudge the entry you just used "
                "toward the reward you got plus the best value you believe is "
                "available next."
            ),
            formal_idea=(
                "Q(s,a) ← Q(s,a) + α[r + γ max_a' Q(s',a') − Q(s,a)]; "
                "terminal transitions use the target r with no bootstrap. "
                "Double Q-learning keeps Q_A / Q_B and evaluates "
                "argmax_a Q_A(s',a) with Q_B to cancel maximisation bias."
            ),
            why_it_matters=(
                "It is the reference point for value-based RL: DQN is Q-learning "
                "with a neural network, a replay buffer, and a target network.",
                "The Q-table is fully inspectable: greedy_policy_table() and "
                "state_value_table() show exactly what was learned.",
                "Compare the observed exploration and learning-rate schedules before drawing conclusions about convergence.",
            ),
            how_buildml_uses=(
                "session.rl.fit(mode='tabular_q', algorithm='q_learning') → "
                "session.rl.evaluate / session.rl.act(observations=...).",
                "Continuous Box observations are uniformly discretized first; "
                "Discrete spaces (FrozenLake / Taxi / CliffWalking) index directly.",
            ),
            interpretation_rules=(
                "mean_return from env rollouts; offline=False for this mode.",
                "state_coverage shows how much of the table was ever updated.",
                "unseen_state_rate at eval time shows how often the greedy policy "
                "acted from an untrained Q-row.",
            ),
            assumptions=(
                "Discrete action space; discrete or discretizable observations.",
                "gymnasium installed (buildml[rl]).",
                "Enough episodes for repeated (state, action) visits.",
            ),
            failure_modes=(
                "State-space blow-up: n_bins ** obs_dim grows exponentially.",
                "Maximisation bias with noisy rewards (use double_q_learning).",
                "Aliasing: two genuinely different states share a discretized bin.",
            ),
            anti_patterns=(
                "Using tabular Q-learning on high-dimensional observations "
                "instead of gym_reinforce / gym_sb3 function approximation.",
                "Calling off-policy TD control 'offline RL': tabular_q is an "
                "online env loop, not batch RL from a fixed dataset.",
            ),
            worked_example_pattern=(
                "From one grid state an action gives reward 2. The next state's best estimated "
                "action value is 5 and gamma is 0.9.",
                "Adding the immediate reward and the discounted next value gives a target of 6.5. The update moves the current estimate "
                "toward that target by the learning rate.",
                "Check whether the next state is terminal. Evaluate the learned policy separately "
                "from the exploratory training runs.",
            ),
            related_concepts=(
                "rl-sarsa-on-policy",
                "rl-state-discretization",
                "rl-gym-reinforce",
                "rl-sb3-industry",
                "rl-bundle-boundary",
            ),
        ),
        _note(
            key="rl-sarsa-on-policy",
            title="SARSA and Expected SARSA (on-policy TD control)",
            summary="SARSA uses the sampled next action. Expected SARSA uses the average value under the behaviour policy.",
            definition=(
                "SARSA uses the observed reward and the discounted value of the next action selected "
                "by the behaviour policy. "
                "Expected SARSA replaces that sample with its expectation under "
                "the behaviour policy, removing the variance of the a' draw."
            ),
            intuition=(
                "Q-learning learns the value of behaving optimally afterwards. "
                "SARSA learns the value of continuing to behave the way you "
                "actually behave: including your exploration mistakes."
            ),
            formal_idea=(
                "SARSA: Q(s,a) ← Q(s,a) + α[r + γ Q(s',a') − Q(s,a)]. "
                "Expected SARSA: Q(s,a) ← Q(s,a) + α[r + γ Σ_a' π(a'|s') Q(s',a') − Q(s,a)]."
            ),
            why_it_matters=(
                "Exploration affects the value learned by an on-policy update. If a wrong turn is costly, measure returns under the action probabilities you intend to use.",
            ),
            how_buildml_uses=(
                "session.rl.fit(mode='tabular_q', algorithm='sarsa') or "
                "algorithm='expected_sarsa'.",
            ),
            interpretation_rules=(
                "Compare mean_return against algorithm='q_learning' on the same "
                "env and seed; differences are about the exploration policy.",
                "Expected SARSA removes variation from sampling the next action. Compare both update errors and independent returns.",
            ),
            assumptions=(
                "Same discrete-action / discretizable-state assumptions as Q-learning.",
                "The epsilon schedule is part of the learned objective for on-policy control.",
            ),
            failure_modes=(
                "A fixed high epsilon continues exploratory actions, so the learned values describe that exploratory policy.",
                "Comparing on-policy and off-policy returns without matching seeds.",
            ),
            anti_patterns=(
                "Reporting SARSA values as optimal Q* values.",
                "Assuming SARSA and Q-learning must converge to the same policy.",
            ),
            worked_example_pattern=(
                "Suppose an exploratory policy selects a next action valued at 1 even though the "
                "best available action is valued at 5. The reward is 2 and gamma is 0.9.",
                "SARSA uses the selected value and targets 2.9. The difference from Q-learning "
                "comes from which next action enters the update.",
                "Compare under the exploration policy you intend to study and report the policy "
                "used for evaluation.",
            ),
            related_concepts=(
                "rl-tabular-q-learning",
                "rl-state-discretization",
                "rl-gym-reinforce",
            ),
        ),
        _note(
            key="rl-state-discretization",
            title="Discretizing continuous observations for tabular RL",
            summary="Tabular methods need finite states; BuildML bins Box observations uniformly and discloses where each bound came from.",
            definition=(
                "A discretizer maps a continuous observation vector to one "
                "integer state index by binning each dimension and combining the "
                "per-dimension buckets as a mixed-radix number. BuildML uses the "
                "declared space bounds where they are finite and a seeded "
                "random-policy probe (1st/99th percentile) where they are not."
            ),
            intuition=(
                "Turn a continuous dial into a small number of labelled notches "
                "so a lookup table can have one row per notch combination."
            ),
            formal_idea=(
                "state = Σ_d bucket_d · n_bins^(D−1−d), so the table has "
                "n_bins^D rows; BuildML refuses allocations above a hard state cap."
            ),
            why_it_matters=(
                "It makes the curse of dimensionality concrete: doubling bins or "
                "adding a dimension multiplies the table size.",
                "It is the honest reason function approximation (REINFORCE, DQN) "
                "exists at all.",
            ),
            how_buildml_uses=(
                "session.rl.fit(mode='tabular_q', n_bins=...) builds the discretizer and "
                "records it in RlPlan.config['discretizer'].",
            ),
            interpretation_rules=(
                "bound_sources tells you which dims used declared space bounds, "
                "which were probed, and which fell back to [-1, 1].",
                "Low state_coverage means most bins are unreachable: reduce n_bins.",
            ),
            assumptions=(
                "Box or Discrete observation space; MultiDiscrete is refused.",
                "Observations stay roughly inside the modelled range at eval time.",
            ),
            failure_modes=(
                "Too few bins → state aliasing; too many → no repeated visits.",
                "Distribution shift pushing observations outside the probed range "
                "(values are clipped into the edge bins).",
            ),
            anti_patterns=(
                "Cranking n_bins up until the state cap error appears instead of "
                "switching to function approximation.",
                "Comparing tabular returns across different n_bins as if the "
                "state space were the same.",
            ),
            worked_example_pattern=(
                "Bin position and velocity into five buckets each to construct a table for a "
                "simple simulator.",
                "The two indices form up to 25 combined states. Finer bins retain more "
                "distinctions and can leave many states rarely visited.",
                "Inspect bucket occupancy and observations beyond the fitted bounds. Compare "
                "coarser and finer grids under the same training budget.",
            ),
            related_concepts=(
                "rl-tabular-q-learning",
                "rl-sarsa-on-policy",
                "rl-gym-reinforce",
            ),
        ),
        _note(
            key="rl-sb3-industry",
            title="Stable-Baselines3 industry path (buildml[rl-industry])",
            summary="PPO/DQN/A2C on small Gymnasium envs via SB3; defaults when rl-industry is installed.",
            definition=(
                "session.rl.fit(backend='industry', mode='gym_sb3') trains Stable-Baselines3 "
                "policies on small discrete-action environments. Requires "
                "buildml[rl-industry] (SB3 + imitation + gymnasium + torch)."
            ),
            intuition=(
                "Train a policy or an action-value network on a compatible Gymnasium environment and compare the results under the same interaction budget."
            ),
            formal_idea=(
                "π_θ learned by PPO/DQN/A2C env interaction; evaluate via mean_return. "
                "DQN is tabular Q-learning scaled up: the Q-table becomes a network, "
                "plus a replay buffer and a target network for stability."
            ),
            why_it_matters=(
                "Compare actor-critic and value-based policies with a shared rollout and evaluation interface.",
                "Use rollouts of the fitted policy to measure returns in this mode.",
            ),
            how_buildml_uses=(
                "session.rl.fit(backend='industry', mode='gym_sb3', algorithm='ppo') → "
                "session.rl.evaluate / session.rl.act(observations=...).",
            ),
            interpretation_rules=(
                "mean_return from env rollouts; offline=False.",
                "Read session.rl.capability_matrix() for backend defaults and non-goals.",
            ),
            assumptions=(
                "Discrete action space; Box-like observations; rl-industry installed.",
            ),
            failure_modes=(
                "Under-trained CartPole; continuous-action envs unsupported.",
            ),
            anti_patterns=(
                "Claiming BuildML is a MuJoCo / AV / multi-agent platform.",
                "Confusing bandit offline IPS with SB3 online returns.",
            ),
            worked_example_pattern=(
                "Train an optional PPO policy and a small baseline policy on the same simulator "
                "with equal interaction budgets.",
                "Recorded training returns include the exploration and sampling behavior used "
                "during training. Separate seeded evaluation episodes give a comparable "
                "performance measure.",
                "Record the algorithm, environment, wrappers and seeds, then compare return "
                "distributions across multiple runs.",
            ),
            related_concepts=(
                "rl-gym-reinforce",
                "rl-tabular-q-learning",
                "rl-offline-metrics",
                "rl-bundle-boundary",
                "rl-monte-carlo-returns",
                "rl-actor-critic",
            ),
        ),
        _note(
            key="rl-monte-carlo-returns",
            title="Monte Carlo returns (full-episode credit assignment)",
            summary="Calculate each action's return from the rewards observed between that action and the episode end.",
            definition=(
                "Monte Carlo methods wait until an episode ends, then assign each "
                "step the actual return G_t from that step forward. BuildML's "
                "session.rl.fit(mode='gym_reinforce') uses returns-to-go Monte Carlo targets "
                "for a linear softmax policy."
            ),
            intuition=(
                "Only after seeing how the episode actually ended do you judge "
                "each action: no guessing about the future from a value table."
            ),
            formal_idea="Discount each observed reward by how far it lies after the current step. BuildML centres those returns by their episode mean for REINFORCE.",
            why_it_matters=(
                "Observed returns include delayed rewards and can vary between runs. Compare the variability of a complete-episode estimate with the error in a bootstrapped estimate.",
            ),
            how_buildml_uses=(
                "session.rl.fit(mode='gym_reinforce'): see rl-gym-reinforce concept.",
                "session.rl.fit(mode='gym_sb3', algorithm='ppo'|'a2c') uses industry "
                "actor-critic stacks instead of raw MC REINFORCE.",
            ),
            interpretation_rules=(
                "Compare variance and sample efficiency against tabular_q / gym_sb3 on the same env.",
            ),
            assumptions=("Episodic env with well-defined termination.",),
            failure_modes=("High-variance updates on long episodes without baseline.",),
            anti_patterns=(
                "Calling REINFORCE 'actor-critic': it is Monte Carlo policy gradient without a critic.",
            ),
            worked_example_pattern=(
                "An episode ends after rewards 1, 2 and 3. Use a discount factor of 0.5 to "
                "calculate the return from the first step.",
                "The first reward counts in full, the second at one half and the third at one quarter. The return is 2.75 using rewards observed "
                "before the episode ended.",
                "Check how terminal and time-limited episodes are handled, and compare "
                "variability across episodes before adjusting the training budget.",
            ),
            related_concepts=("rl-gym-reinforce", "rl-n-step-td", "rl-actor-critic"),
        ),
        _note(
            key="rl-n-step-td",
            title="n-step TD bootstrapping (between MC and one-step TD)",
            summary="Combine several observed rewards with an estimate of the return after the last observed transition.",
            definition=(
                "An n-step target discounts the rewards observed over several transitions, then adds a "
                "discounted estimate of what remains. The BuildML tabular Q-learning and SARSA "
                "paths use one transition per target."
            ),
            intuition=(
                "Look a few steps ahead with real rewards, then guess the rest "
                "from your value table: a middle ground between waiting for the "
                "episode end and updating from a single step."
            ),
            formal_idea=(
                "Target: Σ_{i=0}^{n−1} γⁱ r_{t+i} + γⁿ max_a Q(s_{t+n}, a) (off-policy) "
                "or γⁿ Q(s_{t+n}, a_{t+n}) (on-policy SARSA)."
            ),
            why_it_matters=(
                "Explains why tabular_q, SARSA, and REINFORCE sit on a spectrum.",
                "Use a multiple-step calculation to check the discount on any continuation estimate.",
            ),
            how_buildml_uses=(
                "algorithm='q_learning' | 'sarsa' | 'expected_sarsa' on mode='tabular_q'.",
                "The BuildML tabular call uses a one-step update. Its settings do not expose a general n-step horizon.",
            ),
            interpretation_rules=(
                "On-policy SARSA targets include the exploring action; Q-learning targets max over next actions.",
            ),
            assumptions=("Markov env; tabular or discretized states for BuildML tabular path.",),
            failure_modes=("n too large with inaccurate bootstrap values.",),
            anti_patterns=(
                "Confusing one-step tabular_q with Monte Carlo REINFORCE returns.",
            ),
            worked_example_pattern=(
                "For a two-step target, observe rewards 1 and 2, then estimate the following "
                "state's value at 4. Use a discount of 0.5.",
                "The two rewards contribute 2 and the discounted value contributes 1, so the target is 3. A terminal end after those rewards "
                "removes the bootstrapped value.",
                "Check which returns the selected algorithm actually implements. Treat this "
                "calculation as a way to understand the one-step case as well.",
            ),
            related_concepts=(
                "rl-tabular-q-learning",
                "rl-sarsa-on-policy",
                "rl-monte-carlo-returns",
                "rl-actor-critic",
            ),
        ),
        _note(
            key="rl-actor-critic",
            title="Actor-critic (policy + value together)",
            summary="Learn a policy (actor) and a value baseline (critic) jointly: SB3 PPO/A2C path; contrasts with REINFORCE and pure Q-learning.",
            definition=(
                "Actor-critic methods update a policy and a value function together. The critic "
                "provides a reference for the actor's update. BuildML exposes this via "
                "session.rl.fit(mode='gym_sb3', "
                "algorithm='ppo'|'a2c') when buildml[rl-industry] is installed."
            ),
            intuition=(
                "The actor chooses actions; the critic scores how good states look "
                "so the actor gets smoother feedback than raw episode returns."
            ),
            formal_idea=(
                "Advantage A_t ≈ G_t − V(s_t) or TD residual δ_t; actor update uses "
                "∇ log π(a_t|s_t) · A_t; critic fits V or Q with TD/MSE losses."
            ),
            why_it_matters=(
                "Bridges Monte Carlo REINFORCE and value-based DQN in one framework.",
                "BuildML exposes actor-critic through PPO and A2C for supported discrete-action environments.",
            ),
            how_buildml_uses=(
                "session.rl.fit(backend='industry', mode='gym_sb3', algorithm='ppo').",
                "Contrast with mode='gym_reinforce' (MC, no critic) and mode='tabular_q'.",
            ),
            interpretation_rules=(
                "Read session.rl.capability_matrix() for backend defaults and non-goals.",
                "mean_return from env rollouts; offline=False.",
            ),
            assumptions=("Discrete small Gymnasium env; rl-industry extra for SB3 path.",),
            failure_modes=("Under-trained policies on CartPole-class envs.",),
            anti_patterns=(
                "Calling tabular Q-learning actor-critic: it is pure value-based control.",
                "Claiming SB3 path equals production robotics stack.",
            ),
            worked_example_pattern=(
                "A critic predicts return 5 for a state. The observed return estimate for the "
                "chosen action is 7.",
                "An advantage estimate of 2 provides evidence for increasing the action's "
                "probability under the policy update. A poor critic can make the signal "
                "unreliable.",
                "Inspect value errors and episode returns together. Compare across seeds before "
                "treating a training improvement as a stable policy gain.",
            ),
            related_concepts=(
                "rl-sb3-industry",
                "rl-monte-carlo-returns",
                "rl-n-step-td",
                "rl-gym-reinforce",
            ),
        ),
        _note(
            key="rl-bundle-boundary",
            title="RL bundle vs Session checkpoint",
            summary="buildml.rl_bundle.v1 stores RlPlan; checkpoints do not embed the policy.",
            definition=(
                "An RL bundle directory holds meta.json + rl_plan.joblib under "
                "schema buildml.rl_bundle.v1 (bandit or gym policy)."
            ),
            intuition="Save the RL policy separately from workflow resume state.",
            formal_idea="RlPlan is not embedded in a Session checkpoint payload.",
            why_it_matters=("Keep the fitted policy so the next evaluation of rewards uses the same action rule.",),
            how_buildml_uses=("session.rl.save_bundle / session.rl.load_bundle.",),
            interpretation_rules=(
                "Reload policy via session.rl.load_bundle after checkpoint_load.",
            ),
            assumptions=("Bundle format matches buildml.rl_bundle.v1.",),
            failure_modes=("Mixing RL bundles with imitation / CBR / RAG bundles.",),
            anti_patterns=("Expecting checkpoint_load to restore the RL policy.",),
            worked_example_pattern=(
                "Save a simulator policy and replay a fixed set of recorded observations after "
                "loading.",
                "Check both the observation transformation and action mapping, along with any "
                "discretizer or policy settings. A saved policy needs the same environment "
                "contract.",
                "Record the environment version and evaluate fresh episodes before replacing a "
                "deployed policy.",
            ),
            related_concepts=(
                "rl-contextual-bandit",
                "rl-gym-reinforce",
                "imitation-bundle-boundary",
            ),
        ),
    )
}
