# ruff: noqa: E501
"""Adaptive teaching depth for Readiness Gates deep-dive sidebar.

Each gate row can carry beginner→advanced pedagogy, session-number
calculations when relevant, and copy-paste Session API examples that name
columns from *this* report. Human marks stay UI-only; copy never implies
persistence to session or disk.
"""

from __future__ import annotations

import json
import math
from typing import Any

STATUS_MEANINGS: dict[str, str] = {
    "clear": "The reported check found no issue in the scope it measured. Repeat the check when the data changes.",
    "open": "The report found a concern or needs more evidence. Read the suggested next step before moving on.",
    "human": "Someone who knows the data or the intended use needs to make this decision. Record the reason with your project notes.",
    "na": "This check does not apply to the current data or task. Revisit it if either changes.",
    "session_mark": "A reminder lasts until you refresh or close this browser tab. The report status stays the same.",
}


def _fmt_n(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_pct(rate: float, digits: int = 1) -> str:
    return f"{rate * 100:.{digits}f}%"


def _names(items: list[Any], limit: int = 3) -> list[str]:
    out: list[str] = []
    for item in items:
        if isinstance(item, dict):
            name = str(item.get("name") or item.get("column") or item.get("feature") or "")
        else:
            name = str(item)
        if name and name not in out:
            out.append(name)
        if len(out) >= limit:
            break
    return out


def _quote_list(names: list[str]) -> str:
    return json.dumps(names, ensure_ascii=False)


def _target_name(ctx: dict[str, Any]) -> str | None:
    target = ctx.get("target")
    if isinstance(target, dict) and target.get("name"):
        return str(target["name"])
    return None


def _task(ctx: dict[str, Any]) -> str | None:
    target = ctx.get("target")
    if isinstance(target, dict):
        return str(target.get("task") or "") or None
    return None


def _feature_sample(ctx: dict[str, Any], limit: int = 3) -> list[str]:
    excluded = {_target_name(ctx), *(ctx.get("idLike") or []), *(ctx.get("constants") or [])}
    roles = ctx.get("roles") or {}
    candidates = ctx.get("eligibleColumns")
    if candidates is None:
        candidates = _names(ctx.get("cols") or [], len(ctx.get("cols") or []))
    return [
        name for name in candidates
        if name not in excluded and roles.get(name, "feature") == "feature"
    ][:limit]


def _roles_snippet(ctx: dict[str, Any]) -> str:
    roles = {
        name: role for name, role in (ctx.get("roles") or {}).items()
        if role in {"group", "time", "id", "ignore"}
    }
    roles.update(dict.fromkeys(_feature_sample(ctx), "feature"))
    if target := _target_name(ctx):
        roles[target] = "target"
    return json.dumps(roles, ensure_ascii=False, indent=4)


def _ingest_header() -> str:
    return (
        "from buildml import Session\n"
        "# Use your dataset as a pandas DataFrame named frame.\n"
    )


def _split_call(ctx: dict[str, Any], *, stratify: bool = True) -> str:
    roles = ctx.get("roles") or {}
    time = next((name for name, role in roles.items() if role == "time"), None)
    if time:
        return f".time_split(test_size=0.25, time_column={time!r})"
    group = next((name for name, role in roles.items() if role == "group"), None)
    if group:
        return f".group_split(test_size=0.25, group_column={group!r}, random_state=0)"
    classes = (ctx.get("target") or {}).get("classes") or []
    separate_classes = stratify and len(classes) >= 2 and min(c["count"] for c in classes) >= 4
    return f".split(test_size=0.25, stratify={separate_classes}, random_state=0)"


def _calc(
    *,
    label: str,
    formula: str,
    inputs: dict[str, Any],
    result: str,
    reading: str,
) -> dict[str, Any]:
    return {
        "label": label,
        "formula": formula,
        "inputs": inputs,
        "result": result,
        "reading": reading,
    }


def _example(
    *,
    summary: str,
    code: str,
    change_these: list[str],
    flexible: list[str],
    reading: str,
) -> dict[str, Any]:
    return {
        "summary": summary,
        "code": code.rstrip() + "\n",
        "change_these": change_these,
        "flexible": flexible,
        "reading": reading,
    }


def _levels(beginner: str, intermediate: str, advanced: str) -> dict[str, str]:
    return {
        "beginner": beginner,
        "intermediate": intermediate,
        "advanced": advanced,
    }


# Per-gate static pedagogy (what / why / advanced). Adaptive fields fill at build time.
_CURRICULUM: dict[str, dict[str, Any]] = {
    "00.1": {
        "beginner": "Write down who will use the result and the action it should help them take.",
        "why": "The action tells you what the model needs to predict and how much time it has to help.",
        "levels": _levels(
            "Name the person/role, the action, and the moment (e.g. “loan officer reviews score before offer”).",
            "Tie the sentence to an output type (rank, probability, class) and a review cadence.",
            "State the fallback when the model is unavailable and who can override it.",
        ),
        "next": [
            "Draft the decision sentence in your runbook (outside BuildML).",
            "Confirm the output form matches that decision (class vs probability vs rank).",
        ],
    },
    "00.2": {
        "beginner": "Say whether a row is a visit, a person, an order or something else. Check which fields identify that observation.",
        "why": "Several rows may come from the same person or event. That matters when counting records and checking model performance.",
        "levels": _levels(
            "Write “one row = …” and name the candidate key column.",
            "Run a uniqueness check on that key before any split.",
            "Document composite keys and slowly-changing entities if the grain is temporal.",
        ),
        "next": [
            "Assign id role to the key with session.set_roles.",
            "Deduplicate before split if exact duplicate rows exist.",
        ],
    },
    "00.3": {
        "beginner": "Find the date range and the rules that decided which records made it into the report.",
        "why": "The results only describe the records that could be included. Missing groups may need a separate check.",
        "levels": _levels(
            "Ask for the extract query and date window.",
            "List inclusion/exclusion rules and null-drop policies.",
            "Compare extract counts to the operational source of truth.",
        ),
        "next": [
            "Record the extract SQL / job id next to the pinned dataset.",
            "Note whether sampling was applied in this EDA pass.",
        ],
    },
    "00.4": {
        "beginner": "Name the outcome column and how its values were assigned. For future events, write down the start of the prediction and how far ahead it looks.",
        "why": "A clear outcome rule lets people agree on what a correct prediction is and keeps later information out of training inputs.",
        "levels": _levels(
            "Name the target column and whether the task is classification or regression.",
            "Write anchor time, horizon, and censoring/exclusion rules.",
            "Version the label definition with the extract so retrains stay comparable.",
        ),
        "next": [
            "Declare the target with session.set_roles before modeling.",
            "Keep post-outcome columns out of the feature matrix.",
        ],
    },
    "00.5": {
        "beginner": "Record the source of each field and when its value first becomes available.",
        "why": "A useful-looking field may arrive after the decision. A model cannot rely on it when predicting earlier.",
        "levels": _levels(
            "List source system per column family.",
            "Mark known-at-prediction-time vs post-outcome fields.",
            "Attach refresh cadence and late-arriving data policies.",
        ),
        "next": [
            "Build a known-at-time inventory before feature selection.",
            "Drop or ignore columns that only exist after the outcome.",
        ],
    },
    "00.6": {
        "beginner": "Identify data about people, fields that need restricted access and fields you will keep only for evaluating outcomes.",
        "why": "The same column can be unsuitable as a predictor and still help you investigate whether decisions work well for different groups.",
        "levels": _levels(
            "Tag columns as personal, protected, or neither.",
            "Decide which stay for fairness evaluation only.",
            "Document retention and access controls for sensitive fields.",
        ),
        "next": [
            "Set ignore roles for columns that must not train the model.",
            "Keep evaluation-only attributes available for slice checks later.",
        ],
    },
    "01.1": {
        "beginner": "Check whether each column holds numbers, names, dates or another type of value. An identifier can look like a number.",
        "why": "The wrong type can remove leading zeros, put dates in the wrong order or change how a model uses a field.",
        "levels": _levels(
            "Confirm numeric vs categorical vs datetime for every column.",
            "Parse dates and categoricals at load with explicit dtypes.",
            "Assert dtypes in CI so schema drift fails loudly.",
        ),
        "next": [
            "Fix dtypes before session.impute / session.encode.",
            "Re-run EDA after schema corrections.",
        ],
    },
    "01.2": {
        "beginner": "Count missing values by column. Decide whether to leave the input blank, fill it using training data or investigate the source. Check missing outcome labels separately.",
        "why": "A blank can have several causes. Choosing the wrong fill can teach the model a pattern that is not present in real use.",
        "levels": _levels(
            "List columns with missing cells and their rates.",
            "Choose a strategy (median/mode/constant) per column family.",
            "Add missingness indicators when the gap itself may be informative.",
        ),
        "next": [
            "Call session.impute after session.split.",
            "Prefer PreprocessRecipe inside CV so each fold refits.",
        ],
    },
    "01.3": {
        "beginner": "Look for groups, time periods or collection steps where blanks are more common. Ask someone who knows how the data was collected.",
        "why": "The cause of missing values affects whose records you can learn from and how well a simple fill will work.",
        "levels": _levels(
            "Compare missing rates across groups.",
            "Relate missingness to other observed columns.",
            "Treat MNAR as a modeling/domain problem, not only a fill trick.",
        ),
        "next": [
            "Plot missingness vs candidate drivers before choosing a strategy.",
            "Document the mechanism judgment outside the App (not persisted here).",
        ],
    },
    "01.4": {
        "beginner": "Count identical rows, then compare repeats against the fields that identify one real event.",
        "why": "Copying an event can give it extra weight. Deleting a genuine repeat can remove a record the model should learn from.",
        "levels": _levels(
            "Count exact duplicate rows on the analysis frame.",
            "Check uniqueness on the entity key.",
            "Deduplicate before split; define near-duplicate rules after text cleaning.",
        ),
        "next": [
            "Drop exact duplicates at the stated grain before splitting.",
            "Keep an audit count of removed rows.",
        ],
    },
    "01.5": {
        "beginner": "Check inputs that always have the same value or almost always do. Review the few different cases before deciding what to keep.",
        "why": "A fixed field adds little to training. Rare values may still point to unusual but important events.",
        "levels": _levels(
            "List constant and near-constant columns from quality screens.",
            "Drop pure constants; decide for near-constants with domain input.",
            "Re-check after filtering - rarity can change.",
        ),
        "next": [
            "session.drop_columns([...]) for confirmed constants.",
            "Coarsen rare levels before one-hot encoding.",
        ],
    },
    "01.6": {
        "beginner": "Count the different labels and decide how to represent rare values and new labels before fitting.",
        "why": "Too many new columns can slow fitting. An unseen category needs a defined treatment when someone uses the model.",
        "levels": _levels(
            "Flag categoricals above ~20 levels.",
            "Choose group-rare, target encoding, or attributes instead of raw one-hot.",
            "Fit encodings in-fold; define an explicit unknown bucket.",
        ),
        "next": [
            "Try session.encode(method='infrequent', min_frequency=...) before one-hot.",
            "For supervised target encoding, keep it fold-local via PreprocessRecipe.",
        ],
    },
    "01.7": {
        "beginner": "Compare the observed limits with the way the measurements were recorded. Check unusual codes against the source.",
        "why": "A negative value may be correct, a missing-value code or a mistake. The right action depends on what the number means.",
        "levels": _levels(
            "Scan for negatives and impossible ranges.",
            "Convert domain sentinels to null before imputation.",
            "Assert ranges on every new extract.",
        ),
        "next": [
            "Replace sentinels upstream, then re-run session.eda.",
            "Document unit systems (currency, minutes, meters).",
        ],
    },
    "01.8": {
        "beginner": "Check spaces, spelling and letter case where they could turn one category into several.",
        "why": "Combining variants can make counts clearer. Only combine values that people use to mean the same thing.",
        "levels": _levels(
            "Strip whitespace and unify case before nunique counts.",
            "Normalize punctuation variants that mean the same level.",
            "Apply the same transform at prediction time.",
        ),
        "next": [
            "Normalize strings before session.encode.",
            "Re-profile cardinality after cleaning.",
        ],
    },
    "01.9": {
        "beginner": "Compare the counts before and after each join and check whether the key should have one match or many.",
        "why": "A join can quietly give some cases extra weight or leave them out altogether.",
        "levels": _levels(
            "Record expected cardinality (1:1, 1:N).",
            "Track match rates and unmatched keys.",
            "Fail the pipeline when match rate falls below a floor.",
        ),
        "next": [
            "Log pre/post join counts in the extract job.",
            "Investigate fan-out before modeling.",
        ],
    },
    "01.10": {
        "beginner": "Check rules that need more than one field, such as an end time coming after its start.",
        "why": "A value can look reasonable alone and be wrong when read with the rest of the row.",
        "levels": _levels(
            "List known logical constraints from the domain.",
            "Run assertions on every extract.",
            "Decide repair vs drop vs flag for each violation class.",
        ),
        "next": [
            "Add domain assertions next to ingest.",
            "Keep a violation rate KPI in monitoring.",
        ],
    },
    "01.11": {
        "beginner": "Check the source date format, time zone and first and last dates. Decide whether dates matter to the prediction.",
        "why": "Mixing formats or time zones can move a record to the wrong day or across a train/test boundary.",
        "levels": _levels(
            "Identify datetime columns and their observed span.",
            "Parse with format + timezone; refuse silent coercion.",
            "Validate against business calendars and coverage gaps.",
        ),
        "next": [
            "Assign time role when rows are ordered by event time.",
            "Prefer chronological split helpers over random split.",
        ],
    },
    "01.12": {
        "beginner": "Look for repeated round numbers or readings that collect at the lowest or highest possible value.",
        "why": "Rounding can hide small differences. A value at the limit may mean the instrument could not measure any farther.",
        "levels": _levels(
            "Look for spikes at round numbers and policy caps.",
            "Separate true tails from censoring.",
            "Model censored outcomes explicitly when needed.",
        ),
        "next": [
            "Inspect histograms for edge masses before transforms.",
            "Document caps in the assumptions ledger.",
        ],
    },
    "02.1": {
        "beginner": "Look at a range and a plot to see where most values fall and where the extremes are.",
        "why": "Two columns can share an average while having very different spreads, gaps or unusually large values.",
        "levels": _levels(
            "Check min/median/max and missingness per numeric column.",
            "Name the shape (skewed, zero-inflated, multimodal).",
            "Tie shape to transform and model-family decisions.",
        ),
        "next": [
            "Open the Features / Visuals boards for histograms.",
            "Decide transforms only after naming the shape.",
        ],
    },
    "02.2": {
        "beginner": "Look for long tails or very uneven shapes. Decide with the chosen model in mind before changing the scale.",
        "why": "Some models are sensitive to large values. A change of scale can help, but it can also make a useful pattern harder to read.",
        "levels": _levels(
            "Flag |skew| > 1 as a review cue (not a law).",
            "Choose log/Yeo-Johnson only if the model family benefits.",
            "Fit transforms in-fold so test rows do not set parameters.",
        ),
        "next": [
            "Compare model families before committing to a transform.",
            "Keep the decision in your run notes (not persisted as a gate mark).",
        ],
    },
    "02.3": {
        "beginner": "Look for pairs that move together and check whether one is a copy, a unit conversion or calculated from the other.",
        "why": "Repeated clues can complicate interpretation. A strong correlation is a reason to inspect the pair before removing anything.",
        "levels": _levels(
            "Screen absolute Pearson pairs near 1.0.",
            "Keep the measured member; drop the derived twin.",
            "Recompute associations after drops.",
        ),
        "next": [
            "session.drop_columns on confirmed derived twins.",
            "Re-check VIF and importance after pruning.",
        ],
    },
    "02.4": {
        "beginner": "Check whether one numeric input can be predicted from the others. The variance inflation score helps find this overlap.",
        "why": "An overall model can predict well while the fitted coefficient for one input is unstable.",
        "levels": _levels(
            "Read VIF against the session threshold (often 5).",
            "Remove one member of a collinear set at a time.",
            "Prefer domain choice over automated deletion alone.",
        ),
        "next": [
            "Drop or combine collinear features, then re-run multivariate EDA.",
            "For trees, treat VIF as interpretation risk more than fit risk.",
        ],
    },
    "02.5": {
        "beginner": "Plot the outcome across the range of an input. If useful, group nearby values and compare their outcomes and counts.",
        "why": "A single number can give a weak result for a relationship that is strong only in part of its range.",
        "levels": _levels(
            "Plot target mean by feature decile for top candidates.",
            "Name monotone vs saturating vs reversing shapes.",
            "Choose binning / splines / trees accordingly.",
        ),
        "next": [
            "Use session plots / bivariate boards for top MI features.",
            "Avoid assuming linearity from a single r value.",
        ],
    },
    "02.6": {
        "beginner": "Repeat the comparison inside groups that make sense for the task and show how many rows are in each group.",
        "why": "A pooled average can hide or reverse the pattern seen in a group.",
        "levels": _levels(
            "Pick at least one plausible stratifier.",
            "Recompute the relationship within levels.",
            "Escalate reversals to causal / product review.",
        ),
        "next": [
            "Slice key metrics by major categorical columns.",
            "Check subgroup differences and confounding before using a pooled association to inform policy.",
        ],
    },
    "02.7": {
        "beginner": "Count the fitting rows and check how many columns you expect after transforming the data.",
        "why": "A small fitting set and many inputs leave room for accidental patterns. A ratio can guide review but does not prove the model will generalize.",
        "levels": _levels(
            "Compute rows / eligible features before encoding.",
            "Aim roughly ≥10 rows per feature after encoding as a starting cue.",
            "Reduce width via dropping redundancy and coarsening categories first.",
        ),
        "next": [
            "Drop id-like and constant columns before encoding.",
            "Prefer infrequent encoding over raw one-hot for high cardinality.",
        ],
    },
    "02.8": {
        "beginner": "Compare the units and ranges of numeric inputs. Choose scaling based on how the model uses distances, weights or splits.",
        "why": "A difference in units can dominate a distance or penalty. Fit any scaler on the training rows.",
        "levels": _levels(
            "Compare numeric ranges across features.",
            "Pick standard/minmax/robust - or document “no scaler”.",
            "Fit scalers in-fold after the split.",
        ),
        "next": [
            "session.scale(method='standard') after impute/encode when needed.",
            "Skip scaling for pure tree pipelines if that is the recorded decision.",
        ],
    },
    "03.1": {
        "beginner": "If predicting later events, keep future rows for testing. If evaluating new people or machines, keep each one in a single partition.",
        "why": "A random split can make performance look better by sharing time or entity clues with the test set.",
        "levels": _levels(
            "Detect time or repeated-entity structure.",
            "Choose random, stratified, group, or chronological split accordingly.",
            "Touch the final test partition once.",
        ),
        "next": [
            "Use session.split(...) with the matching strategy.",
            "For time-ordered rows, prefer chronological helpers / time role.",
        ],
    },
    "03.2": {
        "beginner": "Check class counts after splitting. Use balancing only when it fits the time and group rules of the task.",
        "why": "A model can score well on a test set that contains too few examples of a costly rare class.",
        "levels": _levels(
            "Measure class counts before splitting.",
            "Enable stratify=True for classification.",
            "Verify post-split shares match the plan.",
        ),
        "next": [
            "session.split(test_size=..., stratify=True, random_state=...).",
            "For regression, consider binning the target only for stratification.",
        ],
    },
    "03.3": {
        "beginner": "Split first, then learn fill values, category maps and scales from the training portion. Repeat inside each validation fold.",
        "why": "Using test data to decide how to prepare training data gives the model information it would not have in use.",
        "levels": _levels(
            "Create the split before fitting imputers, encoders, scalers, or other data-dependent preprocessing.",
            "Inside CV, use PreprocessRecipe so each fold refits.",
            "Treat descriptive EDA on all analysis rows as triage, not as fitted prep.",
        ),
        "next": [
            "Order: set_roles → split → impute/encode/scale → fit.",
            "Read guides/leakage-cv-recipes.md before nested search.",
        ],
    },
    "03.4": {
        "beginner": "Check the time when each input becomes available and remove fields that arrive after the prediction deadline.",
        "why": "Data created after the event can seem very predictive during training and be unavailable when needed.",
        "levels": _levels(
            "Review id-like and target-derived columns.",
            "Assign ignore/id roles to non-features.",
            "Verify known-at time per column family.",
        ),
        "next": [
            "Keep identifiers in id role, not feature.",
            "Drop columns created after the outcome is known.",
        ],
    },
    "03.5": {
        "beginner": "Check that an input built for a date uses only records known by that date. Keep later examples for evaluation.",
        "why": "Even one later observation in a rolling average can make a forecast look more accurate than it really is.",
        "levels": _levels(
            "Identify the time column and span.",
            "Use forward-chaining splits with a horizon gap.",
            "Close every window before the prediction moment.",
        ),
        "next": [
            "Assign time role and use chronological split patterns.",
            "Refuse random split for forecasting-style problems.",
        ],
    },
    "03.6": {
        "beginner": "Identify which rows belong to the same person, site, machine or other group. Check whether the task must work on new groups.",
        "why": "Holding out whole groups tests whether the model learned a pattern it can carry to a new group.",
        "levels": _levels(
            "Name the group/entity column.",
            "Use group-aware split / CV.",
            "Or record a justified independence assumption.",
        ),
        "next": [
            "session.group_split(group_column=...) when rows share an entity.",
            "Audit near-unique id columns that should not be features.",
        ],
    },
    "03.7": {
        "beginner": "Use training or validation to choose the model and its settings. Save fresh rows for the final score.",
        "why": "Trying many settings can create a lucky winner. A separate test gives a fairer estimate of the selected model.",
        "levels": _levels(
            "Prefer nested CV or a three-way split.",
            "Report the outer-fold / final holdout number only once.",
            "Keep Session test untouched during search.",
        ),
        "next": [
            "Use session.nested_cv_score or an explicit validation partition.",
            "Do not call evaluate on test while searching hyperparameters.",
        ],
    },
    "03.8": {
        "beginner": "Decide which change would matter. Check how many independent cases you have, including in the smallest groups you will interpret.",
        "why": "A small or dependent sample can miss real differences or make chance differences look large.",
        "levels": _levels(
            "State the smallest actionable lift.",
            "Compare it to rough sampling uncertainty.",
            "Collect more data or simplify the claim if intervals are wider than the effect.",
        ),
        "next": [
            "Write the actionable effect size before model bake-offs.",
            "Prefer uncertainty intervals on headline metrics.",
        ],
    },
    "03.9": {
        "beginner": "Keep track of how many tests you ran and how you adjusted them. Recheck important findings on independent data.",
        "why": "Some tests will appear convincing by chance when you look in many places.",
        "levels": _levels(
            "Count how many associations were screened.",
            "Apply FDR/Bonferroni on reported p-values when used.",
            "Confirm survivors out of sample.",
        ),
        "next": [
            "Treat EDA association boards as hypotheses, not conclusions.",
            "Pre-register the primary metric for modeling.",
        ],
    },
    "03.10": {
        "beginner": "Record the data version, split, package versions and any seeds used for sampling or fitting.",
        "why": "A repeatable run helps someone tell whether an unexpected change came from new data, different settings or the code.",
        "levels": _levels(
            "Set random_state on split and stochastic steps.",
            "Pin package versions and the extract id.",
            "Sensitivity-check across a few seeds.",
        ),
        "next": [
            "Pass random_state into session.split and search APIs.",
            "Checkpoint the Session when results matter.",
        ],
    },
    "03.11": {
        "beginner": "Compare the same fields across the two sets. Check for changes in preparation or which records were included before interpreting a flag.",
        "why": "A model may be used on a different population from the one it learned on. Knowing what shifted helps decide what to retest.",
        "levels": _levels(
            "Read which columns crossed thresholds.",
            "Check split leakage and preprocessing differences first.",
            "Name population vs ingestion vs concept shift.",
        ),
        "next": [
            "Inspect validation.drift findings on the cockpit.",
            "Compare train vs test distributions for flagged columns.",
        ],
    },
    "03.12": {
        "beginner": "Look at a few flagged records and check whether they are measurement mistakes, special codes or genuine rare cases.",
        "why": "Removing a real rare event can make the model worse at the event you most need to find.",
        "levels": _levels(
            "Review univariate fence rates and multivariate flags.",
            "Classify flags with domain rules.",
            "Choose winsorize / drop / keep / separate model per class.",
        ),
        "next": [
            "Use session outlier tools only after classification of flags.",
            "Document contamination settings when anomaly detectors run.",
        ],
    },
    "04.1": {
        "beginner": "Choose the main score before looking at candidate results. State whose rows count and which errors matter.",
        "why": "An average score may value errors differently from the people who act on the prediction.",
        "levels": _levels(
            "Match metric to task and decision costs.",
            "Name one headline metric plus diagnostics.",
            "Freeze population and threshold assumptions with the metric.",
        ),
        "next": [
            "Pass the metric explicitly into evaluate / search APIs.",
            "Keep a diagnostic suite (calibration, slices) beside the headline.",
        ],
    },
    "04.2": {
        "beginner": "Score a simple rule fitted using training data, and compare it with the current way of making the decision.",
        "why": "A model should improve on a useful baseline under the same test conditions before you spend more to use it.",
        "levels": _levels(
            "Majority class / median predictors are the floor.",
            "Score them on the same rows and metric.",
            "Compare against the production process when one exists.",
        ),
        "next": [
            "Use session.evaluate baselines for the task.",
            "Record the baseline number next to every model claim.",
        ],
    },
    "04.3": {
        "beginner": "Count examples of each class and report performance by class as well as the overall score.",
        "why": "A high overall score can hide failures on rare cases, including those with the highest cost.",
        "levels": _levels(
            "Report class shares.",
            "Prefer ranking metrics plus precision/recall at a stated threshold.",
            "Compare weighting and resampling within validation when justified by the task's costs.",
        ),
        "next": [
            "Set scoring to ROC-AUC / average precision / F1 as appropriate.",
            "Inspect confusion matrices at the operating threshold.",
        ],
    },
    "04.4": {
        "beginner": "Choose when a score should trigger action using the costs of the two mistakes and the number of cases people can review.",
        "why": (
            "Moving the decision threshold changes who receives an alert. The cost formula assumes calibrated probabilities. "
            "For example, among cases scored near 20%, the event should occur about one time in five. "
            "Compare costs and alert volume on separate validation data before choosing a threshold."
        ),
        "levels": _levels(
            "Estimate relative costs C_FP and C_FN.",
            "Tune threshold on validation; freeze for test.",
            "Revisit when base rates shift.",
        ),
        "next": [
            "Use session threshold tools after a probabilistic model exists.",
            "Document the frozen cut in the handoff.",
        ],
    },
    "04.5": {
        "beginner": "Alongside the estimate, report how many independent observations support it and how much it could move.",
        "why": "People can tell a small uncertain change from a steadier improvement and avoid acting on noise.",
        "levels": _levels(
            "Report intervals at the independence level of the rows.",
            "Round to the precision the interval supports.",
            "Avoid overclaiming tiny lifts inside wide intervals.",
        ),
        "next": [
            "Bootstrap or use CV fold spreads for headline metrics.",
            "Show intervals on slice metrics too.",
        ],
    },
    "04.6": {
        "beginner": "Choose the groups before comparing results. Show group sizes, group scores and which differences need follow-up.",
        "why": "An overall result can look good while the model fails more often for one group or time period.",
        "levels": _levels(
            "Predefine slices with enough support.",
            "Report metrics + intervals per slice.",
            "Name a response when a material gap appears.",
        ),
        "next": [
            "Use error-slice / evaluation partition tools after fit.",
            "Include fairness-sensitive segments when applicable.",
        ],
    },
    "04.7": {
        "beginner": "For predictions shown as probabilities, group similar predicted chances and compare them with observed outcomes.",
        "why": "A score used to rank cases can still give misleading chances. Check probabilities before using them to make a decision.",
        "levels": _levels(
            "Decide whether ranking alone is enough.",
            "If probabilities matter, plot reliability on held-out data.",
            "Recalibrate with a method fitted only on validation rows.",
        ),
        "next": [
            "Use session calibration diagnostics after fit.",
            "Mark the product decision locally if ranking suffices (not saved).",
        ],
    },
    "05.1": {
        "beginner": "Name the checklist or importance method, and test how the result changes when a clue is removed or shuffled.",
        "why": "A high rank can expose a useful clue or a shortcut the model should not depend on.",
        "levels": _levels(
            "Prefer permutation importance on holdout.",
            "Repeat and show spread.",
            "Note redundant groups that share credit.",
        ),
        "next": [
            "session.permutation_importance (or equivalent) on held-out rows.",
            "Cross-check with correlated-pair lists from EDA.",
        ],
    },
    "05.2": {
        "beginner": "Show where the feature values occur and be careful when several inputs rarely appear together.",
        "why": "Curves on combinations the model seldom saw may look clear while giving little evidence about real cases.",
        "levels": _levels(
            "Clip to empirical percentiles.",
            "Show density under the curve.",
            "Be careful with skewed features that thin the tails.",
        ),
        "next": [
            "Request partial-dependence / ICE within observed ranges.",
            "Annotate sparse regions as unsupported.",
        ],
    },
    "05.3": {
        "beginner": "Compare performance across training sizes using the same validation design. Check how training and validation results change.",
        "why": "The pattern can help you decide whether to collect more examples or change the inputs or model first.",
        "levels": _levels(
            "Draw a learning curve with fold error bars.",
            "Read high variance vs high bias patterns.",
            "Search hyper-parameters only after the curve justifies it.",
        ),
        "next": [
            "session.learning_curve (or nested diagnostics) before large HPO budgets.",
            "Invest in features/data when variance dominates.",
        ],
    },
    "05.4": {
        "beginner": "State what moves together, and check what would justify claiming that changing one thing changes the other.",
        "why": "If the cause is wrong, acting on the association may fail to improve the outcome.",
        "levels": _levels(
            "Use association language in reports.",
            "List unmeasured confounders.",
            "Escalate to causal methods only with identification assumptions.",
        ),
        "next": [
            "Keep EDA MI/correlation claims descriptive.",
            "Use session.causal tools only when the design supports them.",
        ],
    },
    "05.5": {
        "beginner": "Keep the decisions, limits, inputs and monitoring owners together so someone else can use the result safely.",
        "why": "A clear handoff helps new owners know what to watch and when a problem needs a response.",
        "levels": _levels(
            "Write assumptions and chosen thresholds.",
            "Name monitoring owners and review dates.",
            "Pin the extract and decision log.",
        ),
        "next": [
            "Export briefing PDF / offline HTML for reviewers.",
            "Attach owners in your external runbook (marks here stay local).",
        ],
    },
}


def _calculation_for(gate_id: str, ctx: dict[str, Any]) -> dict[str, Any] | None:
    rows = max(1, int(ctx.get("rows") or 1))
    eligible = max(1, int(ctx.get("eligible") or 1))
    target = ctx.get("target") if isinstance(ctx.get("target"), dict) else None

    if gate_id == "01.2":
        missing = ctx.get("missing") or []
        if ctx.get("missingCells") is None:
            return _calc(
                label="Missing cell rate",
                formula="Divide the missing-cell count by the number of cells across all report rows and columns.",
                inputs={"missing_cells": None, "rows": ctx.get("rowsTotal"), "columns": ctx.get("colCount")},
                result="Unavailable",
                reading="Run the quality screen; this report contains no total missing-cell count.",
            )
        cells = int(ctx.get("missingCells") or 0)
        if cells <= 0:
            return _calc(
                label="Missing cell rate",
                formula="Divide the missing-cell count by the number of cells across all report rows and columns.",
                inputs={"missing_cells": 0, "rows": ctx.get("rowsTotal"), "columns": ctx.get("colCount")},
                result="0%",
                reading="No imputation decision is forced by gaps in this extract.",
            )
        if not missing:
            total_rows = int(ctx.get("rowsTotal") or 0)
            columns = int(ctx.get("colCount") or 0)
            denominator = total_rows * columns
            return _calc(
                label="Missing cell rate",
                formula="Divide the missing-cell count by the number of cells across all report rows and columns.",
                inputs={"missing_cells": cells, "rows": total_rows, "columns": columns},
                result=_fmt_pct(cells / denominator) if denominator > 0 else "Unavailable",
                reading="Quality counts cover the full frame; per-column rates are unavailable, so no worst column is identified.",
            )
        worst = missing[0]
        return _calc(
            label="Worst-column missing rate",
            formula="Divide the blank values in the named column by the total rows in the report.",
            inputs={
                "column": worst.get("name"),
                "rows_in_report": ctx.get("rowsTotal"),
                "missing_rate": float(worst.get("missingRate") or 0),
                "missing_cells": cells,
                "gappy_columns": len(missing),
            },
            result=_fmt_pct(float(worst.get("missingRate") or 0)),
            reading=(
                f"{worst.get('name')} has the highest missing rate at "
                f"{_fmt_pct(float(worst.get('missingRate') or 0))}. "
                "Check why values are missing before choosing how to handle them."
            ),
        )

    if gate_id == "01.6":
        high = ctx.get("highCard") or []
        if not high or any(x.get("distinct") is None for x in high):
            return None
        added = sum(int(x.get("distinct") or 0) for x in high)
        return _calc(
            label="One-hot width estimate",
            formula="Add the distinct value counts for the flagged category columns.",
            inputs={"columns": len(high), "estimated_dummy_columns": added},
            result=_fmt_n(added),
            reading="That is the approximate width added if each level becomes its own column.",
        )

    if gate_id == "02.2" and ctx.get("skewCount"):
        skewed = ctx.get("skewed") or []
        if not skewed:
            return _calc(
                label="Skew screen",
                formula="Flag a numeric distribution if its skewness is below −1 or above 1.",
                inputs={"threshold": 1.0, "columns_measured": ctx["skewCount"], "flagged": 0},
                result="0 columns",
                reading="No distribution with a measured skewness reached the review threshold.",
            )
        top = skewed[0]
        return _calc(
            label="Skew screen",
            formula="Flag a numeric distribution if its skewness is below −1 or above 1.",
            inputs={
                "threshold": 1.0,
                "columns_measured": ctx["skewCount"],
                "flagged": len(skewed),
                "top_column": top.get("name"),
                "top_skew": float(top.get("skew") or 0),
            },
            result=f"{len(skewed)} columns; lead {top.get('name')} = {float(top.get('skew') or 0):.2f}",
            reading="Treat the threshold as a review cue; decide transforms against the model family.",
        )

    if gate_id == "02.4":
        vif = ctx.get("vif") or []
        threshold = float(ctx.get("vifThreshold") or 5)
        if not vif:
            return None
        over = [v for v in vif if float(v.get("vif") or 0) >= threshold]
        lead = vif[0]
        return _calc(
            label="Variance inflation",
            formula="Divide one by the fraction of this feature's variation left unexplained by the other numeric features.",
            inputs={
                "threshold": threshold,
                "features_scored": len(vif),
                "above_threshold": len(over),
                "highest_feature": lead.get("name"),
                "highest_vif": float(lead.get("vif") or 0),
            },
            result=(
                f"{len(over)} above {threshold:.1f}; "
                f"max {lead.get('name')} = {float(lead.get('vif') or 0):.2f}"
            ),
            reading="Remove one collinear member at a time and recompute before reading coefficients.",
        )

    if gate_id == "02.7" and ctx.get("eligible"):
        ratio = rows / eligible
        return _calc(
            label="Rows per eligible feature",
            formula="Divide detailed analysis rows by the number of eligible inputs before encoding.",
            inputs={"rows": rows, "eligible_features": eligible, "ratio": round(ratio, 2)},
            result=f"≈ {round(ratio)} rows / feature (before encoding)",
            reading=(
                "Use this rough ratio to guide review. Count the final model inputs and validate on independent rows."
                if ratio >= 10
                else "The rough ratio is below 10. Examine the final input count, dependency and validation results."
            ),
        )

    if gate_id == "02.8":
        spans: list[float] = []
        for item in ctx.get("profiledNumeric") or []:
            try:
                span = abs(float(item["max"]) - float(item["min"]))
            except (TypeError, ValueError, KeyError):
                continue
            if span > 0:
                spans.append(span)
        if not spans:
            return None
        factor = max(spans) / max(min(spans), 1e-12)
        return _calc(
            label="Numeric range factor",
            formula="Divide the largest measured range by the smallest positive range.",
            inputs={
                "min_span": min(spans),
                "max_span": max(spans),
                "factor": round(factor, 2),
                "numeric_columns": len(ctx.get("numeric") or []),
            },
            result=f"≈ {factor:,.1f}×",
            reading="Large factors push linear/distance models toward scaling; trees may still skip it.",
        )

    if gate_id == "03.2" and target and target.get("classes"):
        small = min(int(k["count"]) for k in target["classes"])
        return _calc(
            label="Unstratified rare-class test count",
            formula="Multiply the smallest observed class count by the fraction assigned to test.",
            inputs={"min_class_count": small, "test_size": 0.2, "expected_in_test": round(small * 0.2)},
            result=f"≈ {_fmt_n(round(small * 0.2))} rare-class rows in a 20% test slice",
            reading="This is an expected count for an illustrative random split. Check actual counts and respect time or group boundaries.",
        )

    if gate_id == "03.8":
        se = 1.96 * math.sqrt(0.25 / rows) * 100
        return _calc(
            label="Rough proportion margin (Wald 95%)",
            formula="For a simple 95% approximation, use the largest possible binomial variance and the number of independent observations.",
            inputs={"n": rows, "z": 1.96, "p_worst": 0.5},
            result=f"±{se:.1f} percentage points before splitting",
            reading="Compare this width to the smallest lift you would act on.",
        )

    if gate_id == "03.9":
        tests = len(ctx.get("corrPairs") or []) + len(ctx.get("mi") or [])
        return _calc(
            label="Screening multiplicity",
            formula="Count the correlation pairs and mutual information scores displayed in this report.",
            inputs={
                "corr_pairs": len(ctx.get("corrPairs") or []),
                "mi_estimates": len(ctx.get("mi") or []),
                "tests": tests,
                "columns": ctx.get("colCount"),
            },
            result=f"{tests} reported scores and pairs",
            reading="The visible list can be shorter than the number of tests run. Check adjustment within the actual testing family.",
        )

    if gate_id == "04.2" and target:
        if target.get("task") == "regression" and target.get("stats"):
            med = target["stats"].get("median")
            return _calc(
                label="Observed target median (descriptive)",
                formula="Find the middle outcome among measurements in this report.",
                inputs={"target": target.get("name"), "median": med},
                result=str(med) if med is not None else "unavailable",
                reading="Fit a training median for MAE or a training mean for MSE, then score on held-out rows using the chosen metric.",
            )
        if target.get("classes"):
            labeled = sum(int(k["count"]) for k in target["classes"])
            maj = max(int(k["count"]) for k in target["classes"]) / max(1, labeled)
            return _calc(
                label="Observed majority-class share (descriptive)",
                formula="Divide the largest class count by the number of rows with observed labels.",
                inputs={"target": target.get("name"), "majority_share": maj, "labeled_rows": labeled},
                result=_fmt_pct(maj),
                reading="This describes labeled EDA rows. Fit the majority rule on training labels, then compare with the model on the same held-out rows.",
            )

    if gate_id == "04.3" and target and target.get("classes"):
        labeled = sum(int(k["count"]) for k in target["classes"])
        shares = {
            str(k["label"]): int(k["count"]) / max(1, labeled) for k in target["classes"]
        }
        return _calc(
            label="Class balance",
            formula="Divide each class count by the total rows that have an observed class label.",
            inputs={"target": target.get("name"), "shares": shares, "labeled_rows": labeled},
            result=", ".join(f"{lab} {_fmt_pct(rate)}" for lab, rate in shares.items()),
            reading="When shares are uneven, accuracy alone is usually the wrong headline.",
        )

    if gate_id == "04.4" and target and target.get("classes") and len(target["classes"]) == 2:
        return _calc(
            label="Calibrated binary cost threshold",
            formula="Divide the false-alarm cost by the sum of the false-alarm and missed-event costs. This figure assumes calibrated probabilities and zero cost for correct decisions.",
            inputs={"positive_label": None, "C_FP": None, "C_FN": None, "equal_cost_threshold": 0.5},
            result="Equal-cost threshold 0.5; positive label and costs require a decision.",
            reading="Declare the positive label and costs, check calibration, then validate and freeze the operating threshold.",
        )

    if gate_id == "05.3" and ctx.get("eligible"):
        ratio = rows / eligible
        return _calc(
            label="Capacity regime cue",
            formula="Divide the rows analysed by the number of inputs eligible for analysis.",
            inputs={"rows": rows, "eligible_features": eligible, "ratio": round(ratio, 2)},
            result=f"≈ {round(ratio)} rows / feature",
            reading="The ratio alone cannot show whether extra data would help. Compare independent validation scores at different training sizes.",
        )

    return None


def _worked_example_for(
    gate_id: str,
    ctx: dict[str, Any],
    status: str,
) -> dict[str, Any]:
    header = _ingest_header()
    roles = _roles_snippet(ctx)
    target = _target_name(ctx)
    task = _task(ctx)
    feats = _feature_sample(ctx, 3)
    missing_cols = _names(ctx.get("missing") or [], 3)
    constants = _names(ctx.get("constants") or [], 3)
    high = _names(ctx.get("highCard") or [], 3)
    skewed = _names(ctx.get("skewed") or [], 3)
    id_like = _names(ctx.get("idLike") or [], 2)
    time_col = (ctx.get("timeCol") or {}).get("name")
    split = _split_call(ctx)
    vif_over = [
        str(v.get("name"))
        for v in (ctx.get("vif") or [])
        if float(v.get("vif") or 0) >= float(ctx.get("vifThreshold") or 5)
    ][:3]

    common_change = ["Set frame to the table you want to check."]
    common_flex: list[str] = []

    if gate_id in {"00.1", "00.3", "00.5", "00.6", "01.9", "01.10", "05.5"}:
        code = (
            f"{header}"
            "session = (\n"
            "    Session.ingest(frame)\n"
            f"    .set_roles({roles})\n"
            ")\n"
            "report = session.eda(include_plots=False, show=False)\n"
            "print(report.findings[:8])\n"
            "# Write the human answer (decision sentence / lineage / sensitivity inventory)\n"
            "# in your runbook. Do not expect the Gates UI to persist that judgment.\n"
        )
        return _example(
            summary=(
                f"Profile this extract ({_fmt_n(ctx.get('rows'))} analysis rows) and keep the "
                "decision with your project notes."
            ),
            code=code,
            change_these=common_change
            + ["Swap the printed findings slice for the keys you care about."],
            flexible=common_flex
            + ["Export PDF/offline HTML for reviewers; marks still do not persist."],
            reading="Compare the findings with what you know about the source. Record the decision and its owner.",
        )

    if gate_id == "00.2":
        key = id_like[0] if id_like else None
        return _example(
            summary="Check whether the candidate key identifies one observation.",
            code=(
                f"{header}"
                f"key = {key!r}\n"
                "print('Rows:', len(frame))\n"
                "if key is None:\n"
                "    print('Choose the field or fields that identify one observation.')\n"
                "else:\n"
                "    print('Missing keys:', int(frame[key].isna().sum()))\n"
                "    print('Rows in repeated keys:', int(frame[key].duplicated(keep=False).sum()))\n"
            ),
            change_these=common_change + ["Use the key that matches a real observation, even when it needs more than one field."],
            flexible=["For a key with several fields, use frame.duplicated(subset=key_columns, keep=False)."],
            reading="Being unique makes a field a possible key. Verify what it means and whether it stays unique across batches.",
        )

    if gate_id == "00.4":
        if target:
            code = (
                f"{header}"
                "session = (\n"
                "    Session.ingest(frame)\n"
                f"    .set_roles({roles})\n"
                ")\n"
                "# Document how the outcome is recorded.\n"
                "# positive definition, anchor time, horizon, censoring.\n"
                "report = session.eda(include_plots=False, show=False)\n"
                "print(report.to_dict().get('target'))\n"
            )
            summary = f"Check how the values in “{target}” were assigned."
        else:
            code = (
                f"{header}"
                "print('Columns available:', list(frame.columns))\n"
                "# If you have an outcome column, assign its target role with session.set_roles.\n"
            )
            summary = "Identify an outcome column if you plan to predict one."
        return _example(
            summary=summary,
            code=code,
            change_these=common_change + ["Set the real label column name and task assumptions."],
            flexible=common_flex,
            reading="Target definition is a product rule, not something EDA can invent.",
        )

    if gate_id in {"01.1", "01.8", "01.12"}:
        code = (
            f"{header}"
            "session = Session.ingest(frame).set_roles("
            + roles.replace("\n", "\n    ")
            + ")\n"
            "report = session.eda(include_plots=False, show=False)\n"
            "overview = report.to_dict()['overview']\n"
            "print(overview.get('dtypes'))\n"
            "# Fix dtypes / string normalization on `frame` upstream, then re-ingest.\n"
        )
        return _example(
            summary="Inspect loaded dtypes from this report, then correct the frame before prep.",
            code=code,
            change_these=common_change + ["Apply explicit pandas/polars dtype parses at load."],
            flexible=common_flex,
            reading="Gates read storage as loaded; assertions belong in your ingest code.",
        )

    if gate_id in {"01.2", "01.3"}:
        inputs = [
            name for name in missing_cols
            if name != target and (ctx.get("roles") or {}).get(name, "feature") == "feature"
        ]
        return _example(
            summary="Measure missing values before choosing how to handle them.",
            code=(
                f"{header}"
                "session = Session.ingest(frame)\n"
                f"session.set_roles({roles})\n"
                "quality = session.eda(include_plots=False, show=False).to_dict()['quality']\n"
                "print(quality['missing_rate_by_column'])\n"
                f"missing_inputs = {inputs!r}\n"
                "for column in missing_inputs:\n"
                "    print(column, frame[column].isna().sum())\n"
            ),
            change_these=common_change + ["Look at missing values separately for your target and your inputs."],
            flexible=["When filling an input is appropriate, learn the fill value on training rows or inside each cross-validation fold."],
            reading="A blank can have different causes. Use the rates to guide investigation before deciding whether to fill or remove a value.",
        )

    if gate_id == "01.4":
        return _example(
            summary="Count exact copies and check which records repeat.",
            code=(
                f"{header}"
                "session = Session.ingest(frame)\n"
                "quality = session.eda(include_plots=False, show=False, check_duplicates=True).to_dict()['quality']\n"
                "print('extra exact copies:', quality.get('duplicate_row_count'))\n"
            ),
            change_these=common_change + ["Check the columns that identify one real event before removing repeated rows."],
            flexible=["For repeated records from one person or machine, keep the group together when splitting."],
            reading="A repeated event can be real even if two rows contain the same values. Confirm the identity before removing a copy.",
        )

    if gate_id == "01.5":
        return _example(
            summary="List columns with one value or one very common value before choosing inputs.",
            code=(
                f"{header}"
                "session = Session.ingest(frame)\n"
                "quality = session.eda(include_plots=False, show=False).to_dict()['quality']\n"
                "print('constant:', quality.get('constant_columns'))\n"
                "print('almost constant:', quality.get('quasi_constant_columns'))\n"
            ),
            change_these=common_change + ["Check whether the values can vary later and whether rare values signal something important."],
            flexible=["If you choose to drop a column, verify the choice on training data before evaluation."],
            reading="A constant input offers no variation for the model to learn. One with a few unusual values may still be useful.",
        )

    if gate_id == "01.6":
        cats = [
            name for name in (high or ctx.get("categorical") or [])
            if name in (ctx.get("eligibleColumns") or [])
        ][:3]
        return _example(
            summary="Check the number of different values in each eligible category column.",
            code=(
                f"{header}"
                f"columns = {cats!r}\n"
                "for column in columns:\n"
                "    print(column, frame[column].nunique(dropna=True))\n"
                "if not columns:\n"
                "    print('This report has no eligible category columns to encode.')\n"
            ),
            change_these=common_change + ["Review rare values and decide what to do when a new value appears."],
            flexible=["Fit an encoder on training data. Use an explicit policy for rare and unseen levels."],
            reading="Giving each value a column is simple for a short list. Check the size before doing that for many rare values.",
        )

    if gate_id == "01.7":
        numeric = _names(ctx.get("profiledNumeric") or [], 1)
        source = (
            f"{header}"
            f"columns = {numeric!r}\n"
            "for column in columns:\n"
            "    values = frame[column].dropna()\n"
            "    print(column, values.min(), values.max())\n"
        )
        return _example(
            summary="Compare the measured range of a numeric column with its allowed range.",
            code=source,
            change_these=common_change + ["Choose the numeric columns and check their units against the source."],
            flexible=["Replace a special code with a missing value only after confirming what the code means."],
            reading="A negative reading can be valid. Agree on limits and special codes before changing values.",
        )

    if gate_id == "01.11":
        return _example(
            summary="Check the time span and number of valid timestamps.",
            code=(
                f"{header}"
                "import pandas as pd\n"
                f"time_column = {time_col!r}\n"
                "if time_column is None:\n"
                "    print('Choose a time column if the row order matters for this task.')\n"
                "else:\n"
                "    # Confirm the source format and time zone before converting text.\n"
                "    dates = pd.to_datetime(frame[time_column], errors='coerce')\n"
                "    print('First and last:', dates.min(), dates.max())\n"
                "    print('Missing or unparsed:', dates.isna().sum())\n"
            ),
            change_these=common_change + ["Specify the source format and time zone for the date values you intend to use."],
            flexible=["Use a chronological split if the model predicts later records."],
            reading="Compare both endpoints with the period you expect. Inspect the original values if the conversion cannot read some of them.",
        )

    if gate_id in {"02.1", "02.2"}:
        focus = skewed[:2] or feats[:2]
        code = (
            f"{header}"
            "session = Session.ingest(frame).set_roles("
            + roles
            + f"){split}\n"
            "uni = session.eda(include_plots=True, show=False).to_dict()['univariate']['per_column']\n"
            f"for col in {_quote_list(list(focus))}:\n"
            "    s = uni.get(col) or {}\n"
            "    print(col, 'skew', s.get('skew'), 'min', s.get('min'), 'max', s.get('max'))\n"
            "# Transform only if the chosen model family needs it; fit in-fold.\n"
        )
        return _example(
            summary=f"Read distribution summaries for {_quote_list(list(focus))} from this session’s univariate profile.",
            code=code,
            change_these=common_change + ["Add/remove columns in the print loop."],
            flexible=common_flex + ["include_plots=True when exploring shapes visually."],
            reading="Skew flags are review cues; model family decides the transform.",
        )

    if gate_id in {"02.3", "02.4", "02.5"}:
        drop_candidates = vif_over or feats[:1]
        code = (
            f"{header}"
            "session = (\n"
            "    Session.ingest(frame)\n"
            f"    .set_roles({roles})\n"
            f"    {split}\n"
            ")\n"
            "rep = session.eda(include_plots=False, show=False).to_dict()\n"
            "print(rep.get('bivariate', {}).get('top_abs_pearson_pairs', [])[:5])\n"
            "print(rep.get('multivariate', {}).get('vif', [])[:5])\n"
            f"# If a derived twin or collinear member is confirmed, drop it:\n"
            f"# session.drop_columns({_quote_list(drop_candidates)})\n"
        )
        return _example(
            summary="Inspect pairwise correlations and VIF from this report, then drop confirmed redundancy.",
            code=code,
            change_these=common_change
            + [f"Edit drop_columns list (suggested from this profile: {_quote_list(drop_candidates)})."],
            flexible=common_flex,
            reading="Re-run EDA after drops; importance and VIF both move.",
        )

    if gate_id in {"02.6", "04.6"}:
        cats = [str(x) for x in (ctx.get("categorical") or [])[:2]] or ["segment"]
        code = (
            f"{header}"
            "session = Session.ingest(frame).set_roles("
            + roles
            + f"){split}\n"
            "# After fit/evaluate, request slice metrics for predefined segments, e.g.\n"
            f"# slices = {_quote_list(cats)}\n"
            "for column in frame.select_dtypes(exclude='number'):\n"
            "    print(column, frame[column].value_counts(dropna=False).head())\n"
            "# Also recompute key EDA relationships inside each segment during triage.\n"
        )
        return _example(
            summary=f"Plan segment checks using categoricals present here: {_quote_list(cats)}.",
            code=code,
            change_these=common_change + ["Choose segments with enough support.", "Swap evaluate kwargs for your API metric."],
            flexible=common_flex,
            reading="Pooled metrics hide reversals; slices are part of readiness, not polish.",
        )

    if gate_id in {"02.7", "05.3"}:
        code = (
            f"{header}"
            "session = (\n"
            "    Session.ingest(frame)\n"
            f"    .set_roles({roles})\n"
            f"    {split}\n"
            ")\n"
            "overview = session.eda(include_plots=False, show=False).to_dict()['overview']\n"
            "rows = overview.get('analysis_rows')\n"
            "eligible = len(overview.get('eligible_feature_columns') or [])\n"
            "print('rows_per_feature', rows / max(1, eligible))\n"
            "# Reduce width before heavy one-hot: drop ids/constants, encode infrequent levels.\n"
            "# Review this list before removing any column.\n"
            f"print('candidate exclusions', {id_like or constants!r})\n"
            "# learning curve after a model path exists:\n"
            "# session.learning_curve()  # or project equivalent diagnostic\n"
        )
        return _example(
            summary=(
                f"This extract has {_fmt_n(ctx.get('rows'))} rows over {ctx.get('eligible')} eligible "
                "features - compute the ratio before encoding expands width."
            ),
            code=code,
            change_these=common_change + ["Update drop_columns to your idle columns."],
            flexible=common_flex,
            reading="If the ratio is low, spend on features/data before large HPO budgets.",
        )

    if gate_id == "02.8":
        code = (
            f"{header}"
            "session = (\n"
            "    Session.ingest(frame)\n"
            f"    .set_roles({roles})\n"
            f"    {split}\n"
            ")\n"
            f"numeric = [name for name in {feats!r} if name in frame.select_dtypes(include='number')]\n"
            "if numeric:\n"
            "    session.impute(strategy='median', columns=numeric)\n"
            "    session.scale(method='standard', columns=numeric)\n"
        )
        return _example(
            summary="Record a scaling decision for this frame’s numeric ranges; fit scalers after the split.",
            code=code,
            change_these=common_change
            + ["method='robust' / 'minmax' as needed.", "Omit scale() when the written decision says trees-only."],
            flexible=["Fold-local scaling via PreprocessRecipe inside CV."] + common_flex,
            reading="Scaling is a model-family decision documented beside the pipeline.",
        )

    if gate_id in {"03.1", "03.2", "03.5", "03.6"}:
        code = (
            f"{header}"
            f"session = Session.ingest(frame).set_roles({roles})\n"
            f"session{split}\n"
            "print(session.split_plan)\n"
        )
        return _example(
            summary="Create a split that takes the roles in this report into account.",
            code=code,
            change_these=common_change + ["Set the holdout size to match how many independent cases you need to score."],
            flexible=["When both dates and repeated groups matter, check both boundaries and supply a split that respects both."],
            reading="Check which records ended up on each side. Using a split method by itself does not establish that it matches the future task.",
        )

    if gate_id in {"03.3", "03.4", "03.7", "03.10"}:
        code = (
            f"{header}"
            "session = (\n"
            "    Session.ingest(frame)\n"
            f"    .set_roles({roles})\n"
            f"    {split}\n"
            ")\n"
            "# Safe order: split first, then fit prep on Session train only.\n"
            "numeric = [name for name in session.partition('train').select_dtypes(include='number') if name in "
            f"{feats!r}]\n"
            "if numeric:\n"
            "    session.impute(strategy='median', columns=numeric).scale(method='standard', columns=numeric)\n"
            "# For model selection without touching Session test, prefer nested CV:\n"
            "# session.nested_cv_score(estimator=..., scoring='...', recipe=...)\n"
            "report = session.eda(include_plots=False, show=False)\n"
            "print('id_like', report.to_dict()['quality'].get('id_like_columns'))\n"
        )
        return _example(
            summary="Keep prep below the split, keep test untouched during selection, pin random_state.",
            code=code,
            change_these=common_change
            + ["Select scoring to match the pre-written metric.", "Put leakage-prone columns in id/ignore roles."],
            flexible=["PreprocessRecipe for fold-local prep", "Optuna/grid search APIs"] + common_flex,
            reading="EDA on all analysis rows is triage; fitted steps must respect partitions.",
        )

    if gate_id in {"03.8", "03.9", "03.11", "03.12"}:
        code = (
            f"{header}"
            "session = Session.ingest(frame).set_roles("
            + roles
            + f"){split}\n"
            "rep = session.eda(include_plots=False, show=False).to_dict()\n"
            "print('drift', rep.get('drift'))\n"
            "print('outliers', rep.get('outliers', {}).get('multivariate'))\n"
            "print('corr_pairs', len(rep.get('bivariate', {}).get('top_abs_pearson_pairs') or []))\n"
            "print('n', rep.get('overview', {}).get('analysis_rows'))\n"
        )
        return _example(
            summary="Pull drift, outlier, and association counts from this report before acting on flags.",
            code=code,
            change_these=common_change + ["Classify outlier flags with domain rules before deletion."],
            flexible=common_flex,
            reading="Flags are hypotheses: rule out split/pipeline artifacts first.",
        )

    if gate_id.startswith("04.") and (not target or not feats or (ctx.get("target") or {}).get("labeledRows") == 0):
        return _example(
            summary="Check what data would be available for supervised evaluation.",
            code=(
                f"{header}"
                f"target = {target!r}\n"
                "print('Rows loaded:', len(frame))\n"
                "if target is None:\n"
                "    print('Choose an outcome column if this is a supervised task.')\n"
                "else:\n"
                "    print('Observed target rows:', frame[target].notna().sum())\n"
            ),
            change_these=common_change + ["Confirm the outcome and which inputs will be available when predicting."],
            flexible=[],
            reading="To score predictions, you need usable outcome values from cases held out of fitting.",
        )

    if gate_id.startswith("04."):
        if gate_id == "04.2":
            estimator = (
                "DummyClassifier(strategy='most_frequent')" if task == "classification"
                else "DummyRegressor(strategy='median')"
            )
            estimator_import = "from sklearn.dummy import DummyClassifier, DummyRegressor"
        else:
            estimator = "LogisticRegression(max_iter=500, random_state=0)" if task == "classification" else "Ridge()"
            estimator_import = "from sklearn.linear_model import LogisticRegression, Ridge"
        labeled_frame = f"frame.loc[frame[{target!r}].notna()].copy()" if target else "frame.copy()"
        code = (
            f"{header}"
            "import pandas as pd\n"
            f"{estimator_import}\n"
            f"labeled = {labeled_frame}\n"
            "# This example evaluates observed labels; review labeling and sampling bias.\n"
            "print('observed-label rows', len(labeled), 'of', len(frame))\n"
            "session = (\n"
            "    Session.ingest(labeled)\n"
            f"    .set_roles({roles})\n"
            f"    {split}\n"
            ")\n"
            f"features = {_feature_sample(ctx)!r}\n"
            "numeric = [name for name in features if pd.api.types.is_numeric_dtype(labeled[name])]\n"
            "categorical = [name for name in features if name not in numeric]\n"
            "if numeric:\n"
            "    session.impute(strategy='median', columns=numeric)\n"
            "if categorical:\n"
            "    session.impute(strategy='most_frequent', columns=categorical)\n"
            "    session.encode(method='onehot', columns=categorical)\n"
            "session.scale(method='standard')\n"
            f"session.fit({estimator}, task={task or 'auto'!r})\n"
            "evaluation = session.evaluate(partition='test')\n"
            "print(evaluation)\n"
            "# Add threshold/calibration/slice diagnostics when the product uses probabilities.\n"
        )
        return _example(
            summary=(
                f"Evaluate with a pre-written metric on this "
                f"{task or 'supervised'} target"
                + (f" `{target}`" if target else "")
                + "."
            ),
            code=code,
            change_these=common_change
            + ["Choose a frozen headline metric from evaluation.metrics before comparing models.", "Supply your configured estimator instance to fit()."],
            flexible=["Baselines inside evaluate", "Threshold tools", "Calibration plots"] + common_flex,
            reading="Choose the score before comparing models. Compare the models on the same held-out rows.",
        )

    if gate_id.startswith("05."):
        code = (
            f"{header}"
            "session = (\n"
            "    Session.ingest(frame)\n"
            f"    .set_roles({roles})\n"
            f"    {split}\n"
            ")\n"
            "numeric = [name for name in session.partition('train').select_dtypes(include='number') if name in "
            f"{feats!r}]\n"
            "if numeric:\n"
            "    session.impute(strategy='median', columns=numeric).scale(method='standard', columns=numeric)\n"
            "print(session.partition('train').describe())\n"
            "# Once you have a fitted supervised model, compare permuted features on held-out rows.\n"
            "# session.permutation_importance(partition='test', n_repeats=5, random_state=0)\n"
            "# learning_curve / partial dependence: use the Session diagnostics your install exposes.\n"
            "# Keep causal language off unless identification assumptions are written down.\n"
        )
        return _example(
            summary="Interpretation tools run on held-out rows from this Session - not on train memorization.",
            code=code,
            change_these=common_change
            + ["Adjust n_repeats / partition.", "Clip effect plots to empirical percentiles."],
            flexible=common_flex + ["Export briefing PDF for the monitoring handoff."],
            reading="Check feature dependence and repeat importance measurements on independent rows.",
        )

    # Fallback - still adaptive scaffolding, never demo-dataset narrative.
    code = (
        f"{header}"
        "session = Session.ingest(frame).set_roles("
        + roles
        + ")\n"
        "report = session.eda(include_plots=False, show=False)\n"
        f"print('gate', '{gate_id}', 'status', '{status}')\n"
        "print(report.findings[:5])\n"
    )
    return _example(
        summary=f"Re-profile the active extract and inspect findings tied to gate {gate_id}.",
        code=code,
        change_these=common_change,
        flexible=common_flex,
        reading="Use these findings as a starting point for checking the underlying records.",
    )




def build_gate_teaching(
    *,
    gate_id: str,
    concept: str,
    status: str,
    evidence: str,
    closes: str,
    ctx: dict[str, Any],
    findings: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build adaptive teaching payload for one readiness gate."""
    curr = _CURRICULUM.get(gate_id) or {
        "beginner": "Settle this readiness question using the evidence from this extract.",
        "why": "Unresolved gates leave modeling decisions under-specified.",
        "levels": _levels(
            "Read the question in plain language.",
            "Connect the evidence line to a concrete check.",
            "Automate the check in your pipeline where possible.",
        ),
        "next": ["Re-run EDA after the next extract.", "Record human judgments outside the App."],
    }
    calculation = _calculation_for(gate_id, ctx)
    worked = _worked_example_for(gate_id, ctx, status)
    cited = findings or []

    return {
        "beginner": curr["beginner"],
        "why_before_modeling": curr["why"],
        "how_derived": evidence,
        "levels": dict(curr["levels"]),
        "closes_when": closes,
        "calculation": calculation,
        "worked_example": worked,
        "status_meanings": dict(STATUS_MEANINGS),
        "status_meaning": STATUS_MEANINGS.get(status, status),
        "session_mark_note": STATUS_MEANINGS["session_mark"],
        "next_checks": list(curr.get("next") or []),
        "findings_cited": cited,
        "concept": concept,
        "adaptivity": {
            "task": _task(ctx),
            "target": _target_name(ctx),
            "rows": ctx.get("rows"),
            "columns": ctx.get("colCount"),
            "has_datetime": bool(ctx.get("timeCol")),
            "has_vif": bool(ctx.get("vif")),
            "has_corr": bool(ctx.get("hasCorr")),
            "missing_cells": ctx.get("missingCells"),
            "engine": (ctx.get("ds") or {}).get("engine"),
        },
        "completeness": {
            "has_beginner": True,
            "has_why": True,
            "has_levels": True,
            "has_how_derived": True,
            "has_worked_example": bool(worked.get("code")),
            "has_change_guidance": bool(worked.get("change_these")),
            "has_calculation": calculation is not None,
            "has_next_checks": bool(curr.get("next")),
            "adaptive": True,
            "persistence_claimed": False,
        },
    }


def enrich_gate_row(
    row: dict[str, Any],
    ctx: dict[str, Any],
) -> dict[str, Any]:
    """Attach teaching payload onto a gates payload row (pure, returns new dict)."""
    teaching = build_gate_teaching(
        gate_id=str(row["id"]),
        concept=str(row.get("concept") or ""),
        status=str(row.get("status") or ""),
        evidence=str(row.get("evidence") or ""),
        closes=str(row.get("closes") or ""),
        ctx=ctx,
        findings=list(row.get("findings") or []),
    )
    enriched = dict(row)
    enriched["teaching"] = teaching
    return enriched
