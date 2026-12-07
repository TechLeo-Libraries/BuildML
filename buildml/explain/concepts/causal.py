# ruff: noqa: E501
"""Causal ML concept notes (assumptions-required identification)."""

from __future__ import annotations

from buildml.explain.concepts._builder import _note
from buildml.explain.schemas import ConceptNote

CAUSAL_NOTES: dict[str, ConceptNote] = {
    note.key: note
    for note in (
        _note(
            key="causal-assumptions",
            title="CausalAssumptions are mandatory for estimation",
            summary="Causal APIs refuse to run without an explicit treatment, outcome, confounders, estimand, and unconfoundedness/positivity acknowledgements.",
            definition=(
                "CausalAssumptions is a caller-declared identification contract: "
                "treatment, outcome, confounders (or an explicit empty-confounder "
                "waiver), estimand (ATE), identification strategy (backdoor), "
                "and boolean acknowledgements that unconfoundedness and "
                "positivity are assumed."
            ),
            intuition=(
                "You cannot get causality from a correlation heatmap. You must "
                "write down what you are assuming before BuildML will estimate "
                "an effect."
            ),
            formal_idea=(
                "Backdoor adjustment: if W blocks all backdoor paths from T to Y "
                "and positivity holds, ATE = E[E[Y|T=1,W] − E[Y|T=0,W]]."
            ),
            why_it_matters=(
                "Without declared assumptions, 'causal' numbers are marketing.",
                "EDA associations must never be silently upgraded to effects.",
            ),
            how_buildml_uses=(
                "session.causal.declare_assumptions → session.causal.fit / session.causal.estimate.",
                "Incomplete objects raise ValidationError.",
            ),
            interpretation_rules=(
                "Read disclosures: acknowledgements are necessary, not sufficient.",
                "Empty confounders require allow_empty_confounders=True (strong).",
            ),
            assumptions=(
                "Caller-supplied domain knowledge about confounding and overlap.",
            ),
            failure_modes=(
                "Unmeasured confounding; positivity violations; wrong estimand.",
            ),
            anti_patterns=(
                "Treating EDA correlation / MI / importance as identification.",
                "Omitting acknowledgements and expecting defaults to invent causality.",
            ),
            worked_example_pattern=(
                "You want the effect of a reminder on appointment attendance. People with prior "
                "missed visits may be more likely to receive reminders and less likely to attend.",
                "Prior attendance is a candidate confounder. If everyone with a certain history "
                "received the reminder, the data give little comparison for that group.",
                "Describe the causal assumptions, check overlap, and report which groups support "
                "the estimate before treating it as an effect.",
            ),
            related_concepts=(
                "causal-ate-backdoor",
                "causal-aipw",
                "causal-eda-boundary",
                "causal-bundle-boundary",
                "leakage-boundary",
            ),
        ),
        _note(
            key="causal-ate-backdoor",
            title="Average treatment effect under backdoor adjustment",
            summary="This surface identifies ATE under a declared backdoor adjustment set: not IV, not front-door, not causal discovery.",
            definition=(
                "The average treatment effect is the mean difference between each case's two potential "
                "outcomes. Backdoor adjustment can identify it when the chosen covariates block "
                "confounding, both treatments have support and outcomes are measured consistently."
            ),
            intuition=(
                "Compare outcomes as if everyone were treated vs untreated, "
                "after adjusting for the covariates you claim block confounding."
            ),
            formal_idea=(
                "Identification via backdoor functional; estimation via "
                "T-learner, IPW, or AIPW."
            ),
            why_it_matters=("ATE is the shipped estimand; other estimands are out of scope.",),
            how_buildml_uses=(
                "assumptions.estimand='ATE'; assumptions.identification='backdoor'.",
            ),
            interpretation_rules=(
                "CIs quantify sampling uncertainty under the estimator: not "
                "uncertainty about whether assumptions are true.",
            ),
            assumptions=("No unmeasured confounding given W; positivity; SUTVA-style consistency.",),
            failure_modes=("Hidden confounders; poor overlap; interference.",),
            anti_patterns=("Claiming discovery of the causal graph from Session data.",),
            worked_example_pattern=(
                "For a target population split evenly into two age groups, suppose adjusted "
                "attendance effects are 4 and 10 percentage points.",
                "Standardizing over the target mix gives an average effect of 7 points under the "
                "stated assumptions. A population with a different mix can have a different "
                "average.",
                "Name the target population and check that both treatment options occur in the "
                "confounder groups used for adjustment.",
            ),
            related_concepts=("causal-assumptions", "causal-aipw", "causal-t-learner"),
        ),
        _note(
            key="causal-t-learner",
            title="T-learner outcome regression ATE",
            summary="Fit separate outcome models in treated and control arms; ATE is the mean predicted difference.",
            definition=(
                "A T-learner fits separate models to the treated and untreated training groups. "
                "It predicts an outcome under each model for each row and averages the paired differences."
            ),
            intuition=(
                "Two outcome regressions: one per treatment arm: then average "
                "how much the predictions differ."
            ),
            formal_idea="ATÊ = n⁻¹ Σᵢ (μ̂1(Wᵢ) − μ̂0(Wᵢ)).",
            why_it_matters=("Complete, honest outcome-regression path without heavy deps.",),
            how_buildml_uses=("session.causal.fit(method='t_learner').",),
            interpretation_rules=("Sensitive to outcome-model misspecification.",),
            assumptions=("Correct outcome regressions + CausalAssumptions.",),
            failure_modes=("Extrapolation when arms have different W support.",),
            anti_patterns=("Skipping propensity diagnostics entirely when overlap is thin.",),
            worked_example_pattern=(
                "Fit separate outcome models for patients who did and did not receive a reminder. "
                "For one profile, their predicted attendance is 0.72 and 0.62.",
                "The estimated difference for that profile is 0.10. Average differences across "
                "target profiles to summarize the effect for that population.",
                "Check model fit by treatment arm and inspect regions with few treated or "
                "untreated examples before interpreting large differences.",
            ),
            related_concepts=("causal-aipw", "causal-assumptions"),
        ),
        _note(
            key="causal-ipw",
            title="Inverse propensity weighting ATE",
            summary="Weight outcomes by inverse propensity of observed treatment; clip propensities for stability.",
            definition=(
                "Inverse probability weighting divides each observed outcome by the estimated chance of "
                "receiving its observed treatment. BuildML fits and clips those probabilities and takes "
                "the mean signed contribution from both groups."
            ),
            intuition=(
                "Up-weight rare treatment/confounder combinations so the "
                "weighted population looks exchangeable."
            ),
            formal_idea="Horvitz–Thompson-style IPW functional with clipped ê(W).",
            why_it_matters=("Makes overlap failures visible via extreme weights / clips.",),
            how_buildml_uses=("session.causal.fit(method='ipw'); evaluate reports propensity AUC/Brier.",),
            interpretation_rules=("Clip hits are positivity warnings, not proof of ATE.",),
            assumptions=("Correct propensity + CausalAssumptions.",),
            failure_modes=("Near-violations of positivity; propensity misspecification.",),
            anti_patterns=("Ignoring propensity_min/max disclosures.",),
            worked_example_pattern=(
                "A treated row has estimated treatment probability 0.05. Its inverse probability "
                "weight is 20 before any clipping.",
                "A few rows with weights this large can dominate the estimated effect. Clipping "
                "reduces that influence and can change the estimate.",
                "Inspect overlap and report the clipping rule. Compare estimates under plausible "
                "clipping choices and describe where data are sparse.",
            ),
            related_concepts=("causal-aipw", "causal-assumptions"),
        ),
        _note(
            key="causal-aipw",
            title="Augmented IPW (doubly robust) ATE",
            summary="Combine outcome regression and IPW so the ATE remains consistent if either nuisance is correct.",
            definition=(
                "AIPW uses the doubly robust score "
                "μ1−μ0 + T(Y−μ1)/e − (1−T)(Y−μ0)/(1−e)."
            ),
            intuition=(
                "Start from the T-learner difference, then add an IPW correction "
                "for outcome-model mistakes."
            ),
            formal_idea="Efficient influence-function / AIPW estimator for ATE.",
            why_it_matters=("Default method: more robust than pure regression or pure IPW.",),
            how_buildml_uses=("session.causal.fit(method='aipw') is the Session default.",),
            interpretation_rules=(
                "Double robustness is about consistency under correct nuisances: "
                "not immunity to false assumptions.",
            ),
            assumptions=("At least one of {outcome models, propensity} correct + CausalAssumptions.",),
            failure_modes=("Both nuisances wrong; severe overlap failure.",),
            anti_patterns=("Calling AIPW 'assumption-free'.",),
            worked_example_pattern=(
                "For a treated row, suppose the outcome is 1, predicted treated outcome is 0.8, "
                "predicted untreated outcome is 0.6, and propensity is 0.5.",
                "The model difference is 0.2. The treated observation is 0.2 above its fitted mean. "
                "Dividing that residual by the propensity gives a correction of 0.4 and a row score of 0.6.",
                "Average scores over the target rows. Inspect both nuisance models and overlap "
                "since extreme propensities can magnify residual errors.",
            ),
            related_concepts=("causal-t-learner", "causal-ipw", "causal-assumptions"),
        ),
        _note(
            key="causal-eda-boundary",
            title="EDA stays associational; causal is a separate path",
            summary="Teaching Studio / EDA / importance diagnostics refuse causal claims; only the assumption-declared causal path estimates effects.",
            definition=(
                "BuildML keeps association surfaces (EDA, MI, permutation "
                "importance, unsupervised labels) linguistically and API-wise "
                "separate from CausalAssumptions-backed estimation."
            ),
            intuition=(
                "Correlation screens help you ask questions; they do not answer "
                "counterfactual ones."
            ),
            formal_idea="Association ≠ identification.",
            why_it_matters=("Prevents silent upgrading of exploratory plots into policy effects.",),
            how_buildml_uses=(
                "EDA text remains non-causal; causal methods require session.causal.declare_assumptions.",
            ),
            interpretation_rules=("Never paste an EDA finding into a causal claim without new assumptions.",),
            assumptions=("N/A: this note is a product boundary.",),
            failure_modes=("Stakeholder slides that equate MI with ATE.",),
            anti_patterns=("Asking the AI operator to 'infer causality from eda()'.",),
            worked_example_pattern=(
                "A chart shows that shops with more advertising also sell more. Large shops may "
                "have both bigger advertising budgets and more visitors.",
                "EDA shows the two measures move together across these shops. A causal estimate "
                "needs a stated intervention and an adjustment argument for common causes such as "
                "shop size.",
                "Use the EDA result to identify confounders and study design questions before "
                "fitting a causal model.",
            ),
            related_concepts=("causal-assumptions", "feature-importance", "mutual-information"),
        ),
        _note(
            key="causal-bundle-boundary",
            title="Causal bundles vs Session checkpoints",
            summary="buildml.causal_bundle.v1 stores assumptions + nuisances + estimates; checkpoints do not embed CausalPlan.",
            definition=(
                "Causal bundles persist CausalPlan (assumptions, mu0/mu1/"
                "propensity, train ATE/CI). Session checkpoints store data/"
                "roles/splits/history without the causal learner."
            ),
            intuition=("Reload the table with a checkpoint; reload the effect model with a bundle."),
            formal_idea="Distinct artifact kinds with an explicit compatibility boundary string.",
            why_it_matters=("Mixing artifact kinds causes silent missing-learner failures.",),
            how_buildml_uses=("session.causal.save_bundle / session.causal.load_bundle.",),
            interpretation_rules=("meta.json disclosures restate assumption requirements.",),
            assumptions=("Bundle format buildml.causal_bundle.v1.",),
            failure_modes=("Expecting checkpoint_load to restore CausalPlan.",),
            anti_patterns=("Treating causal bundles as interchangeable with probabilistic bundles.",),
            worked_example_pattern=(
                "Save the causal model for a reminder study and later reopen the Session data. "
                "Load the causal bundle to reproduce a prediction on fixed rows.",
                "The model and declared treatment, outcome, and confounders must agree with the "
                "original study. A different confounder set would change the interpretation of "
                "the estimate.",
                "Check the saved assumptions and scope along with the numerical result before "
                "reusing it on another population.",
            ),
            related_concepts=("causal-assumptions", "leakage-boundary"),
        ),
        _note(
            key="causal-dowhy",
            title="DoWhy backend: graph, identification, refutation",
            summary="When buildml[causal-industry] is installed, backend='dowhy' builds a DAG from declared confounders, identifies ATE, and exposes DoWhy refuters.",
            definition=(
                "DoWhy CausalModel with treatment, outcome, common_causes=confounders, "
                "and a caller-declared DAG (confounders→treatment/outcome, treatment→outcome). "
                "Not causal discovery: the graph encodes assumptions only."
            ),
            intuition=(
                "Industry-standard identification + refutation layered on the same "
                "CausalAssumptions gate as native sklearn."
            ),
            formal_idea="Backdoor identification via DoWhy; estimation via backdoor.linear_regression or propensity methods.",
            why_it_matters=("Refutation suite (placebo, random common cause, unobserved confounder) beyond native disclosures.",),
            how_buildml_uses=(
                "session.causal.fit(backend='dowhy', method='backdoor_linear'); "
                "session.causal.refute(kind='random_common_cause')."
            ,),
            interpretation_rules=(
                "Passing refutation is not proof of identification; failing refutation is a warning.",
            ),
            assumptions=("Same CausalAssumptions gate as native; graph reflects declared confounders only.",),
            failure_modes=("Misspecified graph; refutation false negatives.",),
            anti_patterns=("Treating DoWhy refutation p-values as assumption validation.",),
            worked_example_pattern=(
                "Draw a graph in which prior appointment history affects both the reminder and "
                "attendance. Fit the declared backdoor model and run a random-common-cause "
                "refutation.",
                "The graph expresses assumptions you supplied. A stable estimate under this "
                "refutation is one check of the analysis.",
                "Document why the proposed common causes are sufficient and review other "
                "plausible graphs or study designs.",
            ),
            related_concepts=("causal-assumptions", "causal-ate-backdoor", "causal-eda-boundary"),
        ),
        _note(
            key="causal-econml",
            title="EconML backend: DML, CausalForest, policy learning",
            summary="When buildml[causal-industry] is installed, backend='econml' runs DML/CausalForestDML/PolicyTree on declared backdoor confounders.",
            definition=(
                "EconML double/debiased ML estimators with sklearn first-stage models "
                "on Session train. causal_forest exposes CATE heterogeneity std; "
                "policy_tree learns a treatment assignment rule: not a deployment product."
            ),
            intuition=(
                "Industry DML for ATE with optional heterogeneity; still requires "
                "explicit CausalAssumptions: no EDA shortcut."
            ),
            formal_idea="DML orthogonal scores for ATE; forest variants for CATE surfaces.",
            why_it_matters=("Heterogeneous effects and policy exploration beyond scalar ATE.",),
            how_buildml_uses=(
                "session.causal.fit(backend='econml', method='dml'); "
                "session.causal.fit(backend='econml', method='causal_forest')."
            ,),
            interpretation_rules=(
                "CATE std describes estimated heterogeneity: not proof of true effect variation.",
            ),
            assumptions=("CausalAssumptions + correct nuisance models under DML theory.",),
            failure_modes=("Weak overlap; forest overfit on small n.",),
            anti_patterns=("Shipping policy_tree output without domain review.",),
            worked_example_pattern=(
                "Estimate whether a reminder has a different effect for people with and without a "
                "previous missed visit.",
                "A causal forest can estimate differences across profiles. Weak overlap or a "
                "small subgroup can make large differences unreliable.",
                "Check treatment support and evaluation quality within each subgroup before using "
                "the estimates for a decision.",
            ),
            related_concepts=("causal-assumptions", "causal-ate-backdoor", "causal-aipw"),
        ),
    )
}
