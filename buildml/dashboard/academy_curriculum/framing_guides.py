"""Worked examples for defining the population, prediction and dataset."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction, word
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

FRAMING_LESSONS = {
    "population-and-sampling-frame": reviewed_lesson(
        question="Who could have appeared in this extract?",
        meaning=(
            "The target population is the group you want to make a claim about. The sampling frame is the list or process that could put members in your data. A sample can be large and accurate for its frame while leaving part of the target population out.",
            "Separate coverage from sampling. Count the people, devices or events eligible to appear before calculating a rate. Where the frame has no coverage, you need another source or a narrower claim.",
        ),
        case=WorkedCase(
            "An app survey misses people who use only stores",
            "A retailer wants to estimate delivery satisfaction among all 1,000 recent customers. Invitations go to the 800 with app accounts. Of those invited, 400 respond and 300 report satisfaction.",
            ("Population", "People", "What was observed"),
            (
                ("All recent customers", "1,000", "The target population"),
                ("App account holders", "800", "Could receive an invitation"),
                ("Respondents", "400", "300 reported satisfaction"),
            ),
            "The respondent satisfaction rate is 75%. The frame covered 80% of customers, and only half of the invited people responded. Neither number tells you the satisfaction of customers who never replied.",
        ),
        walkthrough=(
            (
                "Check frame coverage",
                "Divide the 800 people who could be invited by the 1,000 customers in scope. The remaining 200 had no route into this survey.",
            ),
            (
                "Use the right response denominator",
                "Four hundred responses out of 800 invitations give a 50% response rate. Among respondents, 300 of 400 give 75% satisfied. These are different rates.",
            ),
            (
                "Bound the population claim",
                "If all 600 unobserved customers were dissatisfied, 30% of all customers would be satisfied. If all were satisfied, the rate would be 90%. This range uses only the known headcount and responses.",
            ),
        ),
        why=(
            "An invitation can reach every account and still leave store-only customers invisible. If only app users can report poor delivery, a decision based on the survey may overlook the very people the service needs to reach.",
            "A larger survey of the same frame reduces sampling error within the frame. It does not give excluded people a chance to appear.",
        ),
        read=(
            (
                "Name the denominator",
                "Read out who appears in each count and the window covered. For this survey, distinguish eligible customers, invited app users and responders.",
            ),
            (
                "Inspect missing groups",
                "Compare the frame with an independent customer list. Look for groups with zero coverage as well as groups with a low response rate.",
            ),
            (
                "Limit the claim",
                "Report a respondent estimate unless you can justify how the sample stands in for the broader population.",
            ),
        ),
        technical=(
            "Coverage bias and nonresponse bias are separate. A weighting procedure can adjust for measured differences only when the relevant groups have a usable chance of observation and the adjustment assumptions fit. Without any store-only responses, their outcomes cannot be recovered from this file alone.",
            "A confidence interval around the respondent rate describes sampling uncertainty under its statistical assumptions. It does not capture uncertainty from people who had no route to respond.",
        ),
        adapt=(
            (
                "Replace the roster",
                "Use the actual eligible registry and a key that counts each unit once across channels.",
            ),
            (
                "Keep separate counts",
                "Record eligible, reachable, invited and observed people by relevant subgroup and dates.",
            ),
        ),
        pitfalls=(
            (
                "Calling respondents representative",
                "Check the invitation and response process before generalizing to everyone.",
            ),
            (
                "Treating the absence of a group as zero events",
                "Mark it as unobserved and collect from a source that reaches it.",
            ),
        ),
        exercise=(
            "Does 300 satisfied out of 1,000 mean the population satisfaction rate is 30%?",
            "Thirty percent is the lower bound here. Six hundred customer responses are unknown.",
        ),
        python=(
            "Calculate coverage, response and observed satisfaction separately. They are 80%, 50% and 75%.",
            """eligible, reached, replied, satisfied = 1000, 800, 400, 300
print(f"Coverage: {reached / eligible:.0%}")
print(f"Response: {replied / reached:.0%}")
print(f"Satisfaction among respondents: {satisfied / replied:.0%}")""",
        ),
        worked_equations=(
            (
                equation(
                    "Frame coverage",
                    "Eight hundred divided by one thousand is eighty percent.",
                    fraction("800", "1000"),
                    "=",
                    "80%",
                ),
            ),
            (
                equation(
                    "Invitation response",
                    "Four hundred divided by eight hundred is fifty percent.",
                    fraction("400", "800"),
                    "=",
                    "50%",
                ),
                equation(
                    "Observed satisfaction",
                    "Three hundred divided by four hundred is seventy-five percent.",
                    fraction("300", "400"),
                    "=",
                    "75%",
                ),
            ),
        ),
    ),
    "problem-framing": reviewed_lesson(
        question="What decision will a prediction change?",
        meaning=(
            "Start with the action someone can take. Record who takes it, what they know at the time and when the outcome becomes observable. Those facts determine the prediction unit, horizon and useful evaluation.",
            "The model can rank or estimate risk. The workflow turns that output into an action. A score evaluated in isolation does not tell you whether the team can act on it.",
        ),
        case=WorkedCase(
            "Pick ten parcels for a morning delivery review",
            "At 8 a.m., dispatch can investigate ten of 100 parcels. Twenty will arrive more than 24 hours late. Compare dispatch's current queue with a proposed ranking, each evaluated at ten reviews.",
            ("Queue", "Reviews used", "Late parcels caught", "Late parcels missed"),
            (("Current rule", "10", "4", "16"), ("Model ranking", "10", "7", "13")),
            "The model surfaces three more late parcels at the same review capacity. Check whether the new cases can still be rerouted at 8 a.m. before claiming an operational benefit.",
        ),
        walkthrough=(
            (
                "Specify the decision",
                "Each parcel receives one score at 8 a.m. Review the highest ten. Use information logged by that time and assess arrivals against the same deadline.",
            ),
            (
                "Compare at equal workload",
                "The current rule catches four of twenty late parcels. The model catches seven of twenty. At ten reviews this changes recall from 20% to 35%.",
            ),
            (
                "Observe whether intervention helps",
                "A timely reroute may prevent a late delivery and thereby change the outcome you measure. Track interventions and use a suitable comparison before attributing fewer late parcels to the model.",
            ),
        ),
        why=(
            "The same model can look strong under a ranking metric while doing little for a ten-item queue. Reporting recall at the actual capacity measures the set of cases dispatch can reach.",
            "A label defined after the action reflects the process in place. Changing that process can change which cases become labelled late, so model evaluation and intervention evaluation answer different questions.",
        ),
        read=(
            (
                "Find the action window",
                "Check that each prediction comes early enough for dispatch to do something useful.",
            ),
            (
                "Compare with the current rule",
                "Evaluate both policies on the same historical cases and capacity. Report review counts alongside caught and missed cases.",
            ),
            (
                "Examine the new cases",
                "Inspect the three extra cases and ask whether the action was available in time.",
            ),
        ),
        technical=(
            "Recall at capacity is conditional on the observed outcome labels and the review limit. Prediction alone does not identify which parcels would benefit from intervention. If dispatch historically acted on some cases, those outcomes may already reflect the old policy.",
            "Evaluate chronology and capacity together. An average across all days can hide that a ten-item review budget is exceeded on individual busy mornings.",
        ),
        adapt=(
            (
                "Write down one decision",
                "Name the user, item, time, horizon and action. Use them to define the evaluation row and exclude later inputs.",
            ),
            (
                "Use the actual constraint",
                "Replace ten with the reviews available per shift and retain a comparable current-policy baseline.",
            ),
        ),
        pitfalls=(
            (
                "Optimizing whichever metric is highest",
                "Choose the performance measure from the operational decision before comparing models.",
            ),
            (
                "Treating a detected case as a prevented failure",
                "Measure interventions and their consequences separately.",
            ),
        ),
        exercise=(
            "The team can see the model's score only after the truck leaves. What is the practical issue?",
            "The score may accurately rank late parcels, but dispatch loses the chance to reroute them. Move the prediction earlier or choose a different action.",
        ),
        python=(
            "Compare both queues at ten reviews. The model catches 35% of late parcels versus 20%.",
            """late_parcels = 20
for policy, caught in {"Current": 4, "Model": 7}.items():
    print(f"{policy}: {caught / late_parcels:.0%} of late parcels")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Additional late parcels caught",
                    "Seven caught by the model minus four by the current rule gives three additional cases.",
                    "7",
                    "−",
                    "4",
                    "=",
                    "3",
                ),
            ),
        ),
    ),
    "provenance-and-lineage": reviewed_lesson(
        question="Can you trace a surprising number to the file and rule that produced it?",
        meaning=(
            "Provenance records where data came from and when they were pulled. Lineage follows the joins, filters and derived fields that carry those data into a report or model. Keep enough detail to reproduce an earlier result after a source changes.",
            "A file name can remain the same when its contents change. Use an immutable identifier or digest alongside extraction logic, date windows and the versions of referenced inputs.",
        ),
        case=WorkedCase(
            "Three order totals from two export manifests",
            "Two imports share the name orders.csv. The second was regenerated after four late order records arrived. Compare the recorded extract, cutoff and preprocessing result.",
            ("Extract", "Cutoff", "Rows", "After requiring a customer key"),
            (
                ("First snapshot", "Monday 09:00", "120", "114"),
                ("Regenerated snapshot", "Tuesday 09:00", "124", "118"),
            ),
            "Both imports lose six rows under the customer-key filter. The four-row difference comes from the extraction window. Keep both snapshot identifiers to reproduce either result.",
        ),
        walkthrough=(
            (
                "Compare input identities",
                "The same name points to different row counts because the extraction windows differ. Record the file digest and interval as part of the report's inputs.",
            ),
            (
                "Reconcile the transformation",
                "Each input loses six rows. The outputs also differ by four rows. This count check narrows down the likely change. Compare actual record identifiers to prove which orders account for it.",
            ),
            (
                "Record the external dependencies",
                "If a customer lookup is used downstream, store its snapshot identifier too. Changing that lookup can alter joined values without changing the orders file at all.",
            ),
        ),
        why=(
            "When a metric changes unexpectedly, an input manifest and row counts let you isolate the change before retuning a model. That saves time and helps readers reproduce the original result.",
            "Historical inputs are also a guard against leakage. A lookup that was valid on Tuesday might contain facts that were unavailable for a prediction made on Monday.",
        ),
        read=(
            (
                "Find the extraction boundary",
                "Check the timezone, query and timestamp or partition covered by each input.",
            ),
            (
                "Trace a row",
                "Choose a changed output, locate its source identifiers and replay the relevant join or filter.",
            ),
            (
                "Separate byte identity and meaning",
                "A digest confirms byte equality. A different digest could reflect row order or formatting, so compare schema and key values to understand the change.",
            ),
        ),
        technical=(
            "Record deterministic fingerprints over bytes when a file can be frozen. Store meaningful logical checks alongside them, such as identifiers, schema and partition counts. A stable digest alone does not describe label availability, sampling policy or the reason a column changed.",
            "The result depends on every upstream source and code version used in the transform. Use manifests with referential links rather than a single filename attached to the final table.",
        ),
        adapt=(
            (
                "Create an input manifest",
                "Record source snapshot IDs, query version, time window, row count and key coverage for each input.",
            ),
            (
                "Record transformations",
                "Save the role declarations, filter rules and code versions needed to explain each reported row count.",
            ),
        ),
        pitfalls=(
            (
                "Keeping only the latest copy",
                "Retain an immutable version or a reliable way to recreate it.",
            ),
            (
                "Assuming equal row counts mean equal data",
                "Compare key membership and values when a change can replace rows in place.",
            ),
        ),
        exercise=(
            "Both output tables contain 118 rows after a later change. Is that enough evidence they are identical?",
            "No. A row may have been replaced or a field may have changed. Compare the source versions, record keys and values.",
        ),
        python=(
            "Reconcile rows and compare two toy snapshots by content.",
            """from hashlib import sha256

old, new = b"order_ids: 1,2", b"order_ids: 1,3"
print("Same content:", sha256(old).digest() == sha256(new).digest())
for before, after in [(120, 114), (124, 118)]:
    print("Rows removed:", before - after)""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Filter removes six rows in each extract",
                    "One hundred and twenty minus one hundred and fourteen equals one hundred and twenty-four minus one hundred and eighteen.",
                    "120",
                    "−",
                    "114",
                    "=",
                    "124",
                    "−",
                    "118",
                    "=",
                    "6",
                ),
            ),
        ),
    ),
    "sensitive-attributes": reviewed_lesson(
        question="Which columns does the model use, and which do auditors need?",
        meaning=(
            "An audit attribute describes a group used to review who is affected by a decision. That may be a field the model never sees. Separate the prediction feature list from the data authorized for evaluating outcomes by group.",
            "Removing an attribute from the model input does not remove related information. Geography or service channel can still be associated with group membership. Assess the decisions and label coverage on a representative audit population.",
        ),
        case=WorkedCase(
            "The audit table keeps a field outside the model",
            "A team predicts whether a service request needs expedited review. Service region is available for aggregate audit. The model uses elapsed time and request type. Of 100 evaluation requests, audit region is recorded on 90.",
            ("Audit membership", "Requests", "Escalated"),
            (("Region A", "50", "20"), ("Region B", "40", "12"), ("Unknown", "10", "5")),
            "The known-region selection rates are 40% and 30%. Ten requests lack an audit region. Report their coverage separately and investigate why membership is missing before treating the known groups as representative.",
        ),
        walkthrough=(
            (
                "Keep the audit attribute separate",
                "Score every evaluation row using the agreed feature list. Attach region for audit through stable evaluation row identifiers.",
            ),
            (
                "Compare within-group shares",
                "Divide escalations by group size, giving 20 of 50 and 12 of 40. Report the ten unmatched memberships as unknown.",
            ),
            (
                "Check whether the outcomes support error rates",
                "The table only counts escalations. Measuring missed urgent requests requires an outcome label for requests that did not get escalated as well.",
            ),
        ),
        why=(
            "Look at who gets access and which mistakes happen to each group. An overall metric can be stable even if service worsens for a small group.",
            "Separating input access from audit access allows teams to monitor outcomes without giving a model or every operator the underlying audit fields.",
        ),
        read=(
            (
                "Check which rows match",
                "Compare the scored rows with the audit table after the join. One missing audit field does not remove a prediction from the overall denominator.",
            ),
            (
                "Keep the group sizes visible",
                "Report the counts and the outcome coverage beside each group rate. Small groups need more evidence.",
            ),
            (
                "Review output and data collection separately",
                "Check who receives the action and how outcomes are assessed. A different label process can imitate an error disparity.",
            ),
        ),
        technical=(
            "The selection rate conditions on group membership. Error rates also condition on observed outcome classes. If membership or outcomes are missing selectively, the rates for the observed subset can differ from the ones for the intended audit population.",
            "Proxy associations can persist after a column is removed. Test model outputs and features with a documented audit design and use approved access controls for any sensitive audit data.",
        ),
        adapt=(
            (
                "Define purpose and access",
                "Use approved audit attributes, a documented reason for each group comparison and a join key intended for audit.",
            ),
            (
                "Measure unknown membership",
                "Track missing or unmatched group values by period and report them with any aggregated figures.",
            ),
        ),
        pitfalls=(
            (
                "Guessing group membership from unrelated columns",
                "Keep unknown membership explicit unless a separately reviewed method is appropriate.",
            ),
            (
                "Claiming parity from excluded inputs",
                "Review outcomes and selection rates. Input exclusion alone gives no guarantee about decisions.",
            ),
        ),
        exercise=(
            "Can this table establish which region has a higher false positive rate?",
            "No. It has selections and group counts but no actual outcomes. You need negative outcome counts and their selected subsets.",
        ),
        python=(
            "Report the known-group selection rates and the audit membership coverage.",
            """requests = {"A": (50, 20), "B": (40, 12)}
for group, (total, selected) in requests.items():
    print(f"{group}: {selected / total:.0%}")
print(f"Audit coverage: {sum(total for total, _ in requests.values()) / 100:.0%}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Audit membership coverage",
                    "Ninety recorded memberships out of one hundred requests is ninety percent.",
                    fraction("90", "100"),
                    "=",
                    "90%",
                ),
            ),
        ),
    ),
    "target-definition": reviewed_lesson(
        question="When can you safely assign a negative label?",
        meaning=(
            "A target is an observable outcome defined for one unit and one time window. For a 30-day failure label, a machine needs 30 days of follow-up after its prediction timestamp unless you already observed the event.",
            "A row can be negative, positive or unresolved. Teach the model with labels that represent what is known. Short or interrupted follow-up deserves separate treatment.",
        ),
        case=WorkedCase(
            "A thirty-day fault label with incomplete follow-up",
            "At the inspection timestamp, predict whether the machine will fail within the next 30 days. The end of the extract leaves several machines with short follow-up.",
            ("Machine", "Days observed", "Failure day", "Label"),
            (
                ("A", "30", "8", "Positive"),
                ("B", "30", "—", "Negative"),
                ("C", "12", "—", "Unresolved"),
                ("D", "12", "7", "Positive"),
            ),
            "Three labels are known. Machine C has too little follow-up to call it negative. Machine D's failure is observed inside the window, so its positive label is known.",
        ),
        walkthrough=(
            (
                "Mark confirmed events",
                "A and D fail before day 30. Their labels are known even when the rest of the window has not elapsed.",
            ),
            (
                "Check complete non-events",
                "B has 30 days of observation and no failure. C has only 12 observed days, leaving 18 days in which a relevant event could still occur.",
            ),
            (
                "Read the reporting population",
                "Among the three known labels, two are positive. The resulting 66.7% describes the known labels in this example. It is not a corrected estimate for all four machines.",
            ),
        ),
        why=(
            "Assigning a negative label to every machine without a recorded failure can teach the model to predict the follow-up process. Recently inspected machines would appear artificially safer.",
            "The window also determines when an evaluation is ready. A recent test split may need time to mature before you report an error rate.",
        ),
        read=(
            (
                "Read the outcome rule",
                "Verify the event definition, start time, endpoint convention and observation record.",
            ),
            (
                "Find incomplete follow-up",
                "Report the unresolved count by period and group. Check whether missingness is associated with the risk being predicted.",
            ),
            (
                "Reconcile evaluated rows",
                "Verify that the test labels follow the same eligibility rule as training and that unresolved cases did not become negatives.",
            ),
        ),
        technical=(
            "Right censoring occurs when follow-up ends before an event can be observed or ruled out. Restricting to complete and observed cases can induce selection bias when censoring depends on risk. Consider a suitable survival analysis when time to event and censoring are central to the question.",
            "Freeze both the observation timestamp and the label horizon. A feature dated after the prediction time is a leak even if it was written before the eventual label was assigned.",
        ),
        adapt=(
            (
                "Set the prediction timestamp",
                "Choose the business trigger and document which events are observable from that point forward.",
            ),
            (
                "Set the cutoff and eligibility",
                "Count complete follow-up and confirmed positives, keep unresolved labels explicit and evaluate after labels mature.",
            ),
        ),
        pitfalls=(
            (
                "Assuming missing events mean no event",
                "Use observation coverage and distinguish unknown labels.",
            ),
            (
                "Moving the horizon between splits",
                "Changing the target window creates a different task. Use the intended horizon throughout evaluation.",
            ),
        ),
        exercise=(
            "A machine has no recorded failure by day 29. Can it join the 30-day negative class?",
            "Wait for the final day or keep the row unresolved. A recorded failure within the window would establish a positive earlier.",
        ),
        python=(
            "Apply the three-way label rule to all four machines.",
            """machines = {"A": (30, 8), "B": (30, None), "C": (12, None), "D": (12, 7)}
for machine, (days, failure_day) in machines.items():
    if failure_day is not None and failure_day <= 30:
        label = "positive"
    elif days >= 30:
        label = "negative"
    else:
        label = "unresolved"
    print(machine, label)""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Positive share among known labels",
                    "Two positive labels out of three known labels is about sixty-six point seven percent.",
                    fraction("2", "3"),
                    "≈",
                    "66.7%",
                ),
            ),
        ),
    ),
    "unit-of-analysis": reviewed_lesson(
        question="What does one evaluation row represent?",
        meaning=(
            "The unit of analysis is what one observation represents in the question you want to answer. A file can have one row per visit while the decision is about one customer. The resulting measures give different weight to people with different numbers of visits.",
            "Choose the unit before defining labels, counting errors or splitting data. Use a key that identifies one unit at the intended time, and include the date or period when the same person can receive repeated predictions.",
        ),
        case=WorkedCase(
            "Frequent visitors change the reported rate",
            "The monitoring team wants the share of customers with any complaint. Three customers make the visits below. A visit may have at most one complaint.",
            ("Customer", "Visits", "Complaints"),
            (("A", "8", "2"), ("B", "1", "1"), ("C", "1", "0")),
            "Three of ten visits had a complaint. Two of three customers had at least one. Use 66.7% to answer the customer question and 30% to describe visits.",
        ),
        walkthrough=(
            (
                "Count the event-level rate",
                "Add the visit and complaint counts across customers. This gives three complaints over ten visits, so A's eight visits contribute much of the denominator.",
            ),
            (
                "Reduce to the intended unit",
                "Create one record per customer and set their flag if any visit had a complaint. There are two flagged customers out of three.",
            ),
            (
                "Keep related observations together",
                "If the model must generalize to new customers, put all visits from one customer in one partition. The row format can remain one visit per row while the split is grouped.",
            ),
        ),
        why=(
            "A visit-level score can look excellent because the same customers recur. It may give the team little evidence about performance for a new customer.",
            "If one group visits more often, aggregating by row changes its influence. Match the rate to the decision or show both numbers and explain their denominators.",
        ),
        read=(
            (
                "Identify the key",
                "Check what identifies a customer, visit and customer-period. Compare those distinct counts before interpreting a summary.",
            ),
            (
                "Check weighting",
                "Describe whether each row, person, site or duration counts once. If you use weights, say what they represent.",
            ),
            (
                "Track repeated observations",
                "Check whether one customer appears in both fitting and evaluation when they should be held together.",
            ),
        ),
        technical=(
            "Aggregating at the customer level changes the estimand to the proportion of customers with any complaint. It is not just rescaling the visit rate. Even an uncertainty calculation needs a unit because visits within a customer can share conditions.",
            "A grouped split can protect customer independence while a time split protects chronology. Apply both if the task requires a different time window and unfamiliar customers.",
        ),
        adapt=(
            (
                "Write a row contract",
                "State what one record means and the time at which you count it.",
            ),
            (
                "Validate multiplicity",
                "Check distinct keys, explain repeated records and decide how to aggregate when there are multiple events per unit.",
            ),
        ),
        pitfalls=(
            (
                "Dropping repeated customers as duplicates",
                "Their visits are legitimate events. Use an aggregation that preserves the information needed for the question.",
            ),
            (
                "Comparing rates at different grains",
                "Bring counts to the same unit or explicitly describe how the measures differ.",
            ),
        ),
        exercise=(
            "Customer C makes nine more visits without a complaint. Which rate changes?",
            "The visit complaint rate falls to 3 of 19. The customer complaint rate stays at two of three.",
        ),
        python=(
            "Compute the visit rate and the customer rate from the same records.",
            """visits = [(8, 2), (1, 1), (1, 0)]
print(f"Visits: {sum(c for _, c in visits) / sum(n for n, _ in visits):.1%}")
print(f"Customers: {sum(c > 0 for _, c in visits) / len(visits):.1%}")""",
        ),
        worked_equations=(
            (
                equation(
                    "Visits with a complaint",
                    "Three of ten visits had a complaint.",
                    fraction("3", "10"),
                    "=",
                    "30%",
                ),
            ),
            (
                equation(
                    "Customers with a complaint",
                    "Two of three customers had at least one complaint.",
                    fraction("2", "3"),
                    "≈",
                    "66.7%",
                ),
            ),
        ),
    ),
    "dry-run-plans": reviewed_lesson(
        question="What does a dry run tell you before a method changes your session?",
        meaning=(
            "A dry run checks an intended operation against the current Session. It explains prerequisites, blockers and expected effects while leaving the rows and operation history alone.",
            "Read availability as a check of the current workflow. A method can be available even when its assumptions or the proposed split are a poor fit for the question.",
        ),
        case=WorkedCase(
            "Review imputation before setting the split",
            "A session contains an incomplete measurement and a target, but its rows have not been assigned to training or test. Ask it to preview imputation and inspect the prerequisites.",
            ("State", "What to inspect", "Action"),
            (
                (
                    "Loaded and unsplit",
                    "Imputation's split prerequisite",
                    "Choose a split before fitting",
                ),
                (
                    "Split recorded",
                    "Current imputation preview",
                    "Check inputs and expected effects",
                ),
                (
                    "Imputation completed",
                    "New history entry and fitted state",
                    "Review what actually ran",
                ),
            ),
            "The preview is evidence about the loaded state. Use it to find the next requirement. Compare the updated preview with the recorded operation after execution.",
        ),
        walkthrough=(
            (
                "Preview one intended call",
                "Ask for imputation and read what the resolver expects. If it requires a split, decide whether rows, groups or time should define the partitions.",
            ),
            (
                "Change the workflow deliberately",
                "Once the split exists, request a fresh preview of the same operation. Check whether the old blocker remains and whether a different requirement now matters.",
            ),
            (
                "Check the actual execution",
                "Run only after deciding that the plan fits the dataset. Read the recorded call afterward to learn the configured strategy and real effects.",
            ),
        ),
        why=(
            "A useful preview tells you why a call would fail before an expensive workflow starts. It also gives a reviewer the chance to spot train/test boundary mistakes while they are easy to fix.",
            "The plan lets you discuss changes to a Session without changing the dataset or adding a new operation-history entry each time you inspect it.",
        ),
        read=(
            (
                "Read each step's status",
                "Check the name, parameters and any blocked reasons. An unknown operation name is a distinct case from a known operation with unmet requirements.",
            ),
            (
                "Check estimated effects",
                "Find out which rows, features or state the preview expects the operation to touch.",
            ),
            (
                "Look at the leakage risks",
                "Trace where parameters are fitted. A passing API prerequisite does not establish that time or group isolation is correct.",
            ),
        ),
        technical=(
            "The dry run uses the workflow resolver and operation specifications. It reports requirements and estimated effects from the current state. The actual call can still fail on input values, estimator settings or dependencies that the preview does not execute.",
            "When a preview is stored on the session as the latest preview, that record is separate from applying a transformation or appending a runtime history entry.",
        ),
        adapt=(
            (
                "Use your actual operation and options",
                "Preview the intended call, including parameters when relevant. Replace this tiny table with your Session.",
            ),
            (
                "Refresh after prerequisite changes",
                "Choose a split suitable for repeated entities or timestamps, then ask for a fresh preview.",
            ),
        ),
        pitfalls=(
            (
                "Treating a preview as a numeric analysis",
                "Use real fitted output and held-out data to confirm performance.",
            ),
            (
                "Assuming a ready operation is the recommended one",
                "Review the modelling assumptions and data availability even when the status is available.",
            ),
        ),
        exercise=(
            "The unsplit preview is blocked. Should you pick a random split just to clear it?",
            "Choose the split that reflects what will be unseen when predicting. A grouped or time-based split may be necessary.",
        ),
        python=(
            "Preview imputation without creating a split or applying the transformation.",
            """import pandas as pd
from buildml import Session

frame = pd.DataFrame({"reading": [1.0, None, 3.0, 4.0], "outcome": [0, 0, 1, 1]})
session = Session.ingest(frame)
session.set_roles({"reading": "feature", "outcome": "target"})
step = session.dry_run("impute").steps[0]
print("Available:", step.available)
print("Has a blocked reason:", bool(step.blocked_reasons))""",
        ),
    ),
    "engine-choice": reviewed_lesson(
        question="Which operations need a full table in memory?",
        meaning=(
            "The engine determines how table operations are evaluated. The execution mode controls whether supported work is performed immediately or deferred. Choose with the operations and memory limit in mind.",
            "Projection and filtering can reduce the data read by a lazy query. The final estimator may still need its complete feature matrix in memory. Inspect that boundary instead of assuming a lazy input makes fitting out-of-core.",
        ),
        case=WorkedCase(
            "Read the columns needed for a maintenance model",
            "A Parquet file contains 150,000 rows and 127 columns. The model recipe needs six sensor fields plus a label. Consider the size of a plain numeric array at eight bytes per value before accounting for any overhead.",
            ("Shape", "Values", "Array bytes"),
            (
                ("Full input", "19,050,000", "152,400,000"),
                ("Six sensors plus label", "1,050,000", "8,400,000"),
            ),
            "Projecting to seven columns reduces this simple array estimate by about eighteen times. A real fit may allocate extra copies and store other values, so measure peak memory.",
        ),
        walkthrough=(
            (
                "Count the full shape",
                "Multiply 150,000 rows by 127 columns. At eight bytes per cell, this hypothetical dense numeric input would use 152.4 MB in decimal units.",
            ),
            (
                "Count the projected shape",
                "Keep the six sensors and the label. Their 1.05 million values take 8.4 MB in the same arithmetic. The label may be moved to its own array for training.",
            ),
            (
                "Identify materialization",
                "Inspect the plan and measure the fit. A late conversion into memory could include extra columns or copies if projection happens too late.",
            ),
        ),
        why=(
            "Avoiding unnecessary columns can reduce input I/O and memory before training. It also makes the data contract clearer and reduces the chance of including a post-outcome field by accident.",
            "An engine that handles the source efficiently may still differ in type conversion, null handling or representation. Verify that those differences do not change the inputs you intended to train on.",
        ),
        read=(
            (
                "Read the shape at each boundary",
                "Record source and projected rows and columns, then inspect the actual matrix produced for the estimator.",
            ),
            (
                "Check where operations run",
                "Save the engine and mode alongside the recipe. Confirm whether filtering, joining and projecting run before a full materialization.",
            ),
            (
                "Compare sample records",
                "Check units, missing values, timestamp semantics and ordering assumptions when moving between engines.",
            ),
        ),
        technical=(
            "The byte estimate counts only fixed-width values. Strings, null masks, indexes, categoricals and sparse formats need different estimates. Peak process memory can exceed the size of the final table when multiple representations or temporary arrays coexist.",
            "Lazy execution describes when a query is evaluated. It does not prescribe the estimator's training interface or prove that a conversion is streaming.",
        ),
        adapt=(
            (
                "Use your source and workflow",
                "List which columns and rows the review and model each need. Benchmark the actual read, projection and fit separately.",
            ),
            (
                "Record peak memory and compatibility",
                "Use a representative file and check numerical and schema agreement before switching production workflows.",
            ),
        ),
        pitfalls=(
            (
                "Estimating fit memory from compressed file size",
                "A compressed file and a materialized array have different layouts. Measure the actual fit.",
            ),
            (
                "Assuming a lazy dataset stays lazy throughout",
                "Find the method that requires a materialized table and measure it explicitly.",
            ),
        ),
        exercise=(
            "You project seven columns but keep every row. Which part of the size calculation changed?",
            "The number of columns changed. The projected table still represents all 150,000 rows, so projection was not row sampling.",
        ),
        python=(
            "Calculate the same lower-level array estimates using decimal megabytes.",
            """rows, bytes_per_value = 150_000, 8
for columns in (127, 7):
    megabytes = rows * columns * bytes_per_value / 1_000_000
    print(f"{columns} columns: {megabytes:.1f} MB")""",
        ),
        worked_equations=(
            (
                equation(
                    "Full array bytes",
                    "One hundred fifty thousand times one hundred twenty-seven times eight gives one hundred fifty-two million four hundred thousand bytes.",
                    "150000",
                    "×",
                    "127",
                    "×",
                    "8",
                    "=",
                    "152400000",
                ),
            ),
            (
                equation(
                    "Projected array bytes",
                    "One hundred fifty thousand times seven times eight gives eight million four hundred thousand bytes.",
                    "150000",
                    "×",
                    "7",
                    "×",
                    "8",
                    "=",
                    "8400000",
                ),
            ),
        ),
    ),
    "feature-schema": reviewed_lesson(
        question="Would the same trained model receive the same inputs tomorrow?",
        meaning=(
            "A feature schema says which inputs a fitted workflow expects and how they are represented. Names and dtypes are a start. Units, allowed categories, missing-value handling and the order consumed by a positional estimator can also affect the result.",
            "Keep the raw input contract separate from the transformed feature list. A one-hot encoder can remove the raw field and replace it with several model features. Validate both sides of that boundary.",
        ),
        case=WorkedCase(
            "The same column name arrives with the wrong unit",
            "A fitted maintenance model expects a pressure column in kilopascals, a machine-type category, and a count of recent faults. A new feed converts pressure to pascals and adds a new machine type.",
            ("Field", "Training contract", "New feed", "Check"),
            (
                ("pressure", "Numeric kilopascals", "Numeric pascals", "Convert units explicitly"),
                ("machine_type", "A or B", "C", "Apply the encoder's unknown policy"),
                (
                    "recent_faults",
                    "Nonnegative integer",
                    "Missing field",
                    "Reject or use a documented fallback",
                ),
            ),
            "All three checks matter even if the input has familiar names. A column can pass a dtype check while its values are multiplied by a thousand.",
        ),
        walkthrough=(
            (
                "Compare the raw contract",
                "Confirm the required columns, types and units. Convert 110,000 pascals to 110 kilopascals before applying the fitted preprocessing.",
            ),
            (
                "Apply the frozen vocabulary",
                "Use the fitted category policy for C. Creating a new dummy column at prediction time changes the model's inputs.",
            ),
            (
                "Validate the transformed record",
                "Check that feature names, order and width match what was used to train. Stop if a required input is absent and no approved fallback exists.",
            ),
        ),
        why=(
            "Wrong inputs can still produce a prediction. A numeric value in the wrong unit is often more dangerous than a type error because the model accepts it without a warning.",
            "A stable feature schema helps independent scoring jobs apply the saved recipe consistently. It also tells reviewers what a model can reasonably expect to see.",
        ),
        read=(
            (
                "Check differences by field",
                "List missing required fields, extra fields, dtype changes and value constraints. Treat unit changes as semantic changes.",
            ),
            (
                "Inspect a few transformed rows",
                "Compare known cases against previous expected outputs before trusting new batch predictions.",
            ),
            (
                "Measure fallback use",
                "Record missing, unknown and rejected inputs. An increasing fallback rate can indicate an upstream contract break.",
            ),
        ),
        technical=(
            "The pipeline may align named columns, while an array-based estimator often consumes features by position. Persist transformed order even when raw columns are named.",
            "Schema validation and distribution checks answer different questions. Valid input can still come from an unfamiliar population, and an unchanged distribution in other columns cannot excuse a missing required field.",
        ),
        adapt=(
            (
                "Save an explicit input contract",
                "List names, units, representable missing values, allowed levels and the policy for unfamiliar inputs.",
            ),
            (
                "Test the boundary",
                "Score a small known batch. Add checks for reordered input, unknown categories and unit changes when those failures are possible.",
            ),
        ),
        pitfalls=(
            (
                "Using a dtype check as a unit check",
                "Compare a meaningful range or explicit unit metadata.",
            ),
            (
                "Fitting the encoder again on the incoming batch",
                "Use the saved transform and its unknown-category rule.",
            ),
        ),
        exercise=(
            "The raw columns arrive in a different order. When is that a problem?",
            "A positional consumer can receive the wrong values. Align raw inputs by name where supported and compare the transformed order with the fitted contract.",
        ),
        python=(
            "Convert the raw unit and check required columns before scoring.",
            """new_record = {"pressure": 110_000, "machine_type": "C"}
required = {"pressure", "machine_type", "recent_faults"}
print("Pressure in kPa:", new_record["pressure"] / 1_000)
print("Missing:", sorted(required - new_record.keys()))""",
        ),
        worked_equations=(
            (
                equation(
                    "Pressure in kilopascals",
                    "One hundred ten thousand pascals divided by one thousand gives one hundred ten kilopascals.",
                    fraction("110000", "1000"),
                    "=",
                    "110",
                    word(" kPa"),
                ),
            ),
        ),
    ),
    "explain-learning-levels": reviewed_lesson(
        question="Do you need the signature, your Session's status, or a lesson?",
        meaning=(
            "Use describe_method to look up an operation's signature and preferred path. Use explain to see what that operation needs in the current Session or what its last recorded run did. Use learn to study the concept or operation, including what to read next.",
            "Beginner, intermediate and advanced change the depth of a lesson or explanation. They do not change the operation or run it. An advanced operation lesson can include a method specification while keeping the same topic.",
        ),
        case=WorkedCase(
            "Choose a tool before running cross-validation",
            "A reader has never evaluated a model in folds and has not prepared a Session yet. They want to learn the method, identify how to call BuildML and see what their workflow still needs.",
            ("Reader's question", "Call", "Useful result"),
            (
                (
                    "What does cross-validation mean?",
                    'session.learn("cross-validation", level="beginner")',
                    "Concept note and suggested reading",
                ),
                (
                    "Which arguments does the method accept?",
                    'Session.describe_method("cv_score")',
                    "Signature and reference details",
                ),
                (
                    "What do I need to run it here?",
                    'session.explain("cv_score", moment="before")',
                    "Current prerequisites and workflow context",
                ),
            ),
            "Use the concept lesson to decide what must be held out. Check the API signature and then read the Session-specific explanation before running the method.",
        ),
        walkthrough=(
            (
                "Learn the method first",
                "Read the concept note's example of fitting on one portion and evaluating on another. Move to advanced reading when you need assumptions about dependence or grouped folds.",
            ),
            (
                "Check the exact call",
                "Look up cv_score when you need argument names rather than more theory. Keep the returned signature visible while choosing options.",
            ),
            (
                "Check your own session",
                "Ask for the before explanation to find prerequisites. After a real run, request the after explanation to inspect its recorded context.",
            ),
        ),
        why=(
            "A signature alone cannot explain why keeping related records together matters. A concept lesson can teach that choice, while a state-aware explanation can tell you whether the necessary workflow is in place.",
            "The roles of these tools stay distinct even when each mentions the same method. Use the one that answers the next question you need to resolve.",
        ),
        read=(
            (
                "Open the content fields",
                "Read concept for a concept lesson, or operation for an operation primer. Printing only a topic or kind tells you what the object holds, so open the content to see the lesson.",
            ),
            (
                "Read prerequisites against the Session",
                "When explain describes a missing step, check which option matches your data rather than blindly applying the first available one.",
            ),
            (
                "Change reading depth as needed",
                "Start with the beginner explanation for the workflow, then look at assumptions and interpretation when selecting or validating the method.",
            ),
        ),
        technical=(
            "The method reference is callable on Session without a dataset. The before and after explanations are scoped to an instance and its state or recorded history. The lesson artifact can also lead from a concept to related operations and prerequisites.",
            "Reader level and concept difficulty are separate. A foundation topic can still have advanced considerations. A deeper explanation does not validate your split or replace the method's execution.",
        ),
        adapt=(
            (
                "Replace the operation name",
                "Use the public method or facade path you intend to call. Check its preferred path in the reference.",
            ),
            (
                "Use the active workflow",
                "Explain from the Session you are working on. Use learn on the concept that would help you understand the operation's assumptions.",
            ),
        ),
        pitfalls=(
            (
                "Inspecting only the object's label",
                "Open the concept, operation or specification fields to read the actual content.",
            ),
            (
                "Using an after explanation for a call that never ran",
                "Run the operation after reviewing prerequisites, then inspect the recorded result.",
            ),
        ),
        exercise=(
            "You need to know whether the current Session has the prerequisites for cv_score. Which tool fits?",
            'Use session.explain("cv_score", moment="before"). The method reference gives the signature and learn gives background reading.',
        ),
        python=(
            "Print a lesson definition and find the method's callable signature.",
            """from buildml import Session

session = Session()
brief = session.learn("cross-validation", level="beginner")
print(brief.concept.title)
print(brief.concept.definition)
print(Session.describe_method("cv_score")["signature"])""",
        ),
    ),
}
