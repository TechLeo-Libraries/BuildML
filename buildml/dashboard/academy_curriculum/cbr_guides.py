"""Worked Academy cases for using labelled precedents and inspecting retrieval."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction, sup
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

CBR_LESSONS = {
    "cbr-case-memory": reviewed_lesson(
        question="What makes a past case both valid and useful as a precedent?",
        meaning=(
            "A case memory keeps eligible past examples with their confirmed solutions. The feature recipe and distance decide which examples the workflow retrieves for a new query.",
            "Set the training boundary before building memory. A future or held-out case could otherwise retrieve itself and make the workflow appear more accurate than it is.",
        ),
        case=WorkedCase(
            "Unscaled usage overwhelms a difference in temperature",
            "Query an asset at temperature 20 and 1,000 operating hours. Compare training case A at 21 and 1,150 hours with B at 24 and 1,020 hours. The team considers 1 degree and 100 hours comparable reference scales.",
            ("Case", "Raw differences", "Raw Euclidean distance", "Scaled distance"),
            (
                ("A", "1 degree, 150 hours", "About 150", "About 1.80"),
                ("B", "4 degrees, 20 hours", "About 20.40", "About 4.00"),
            ),
            "B is nearer in the raw units and A is nearer with the stated scales. Use scales that match meaningful similarities and check that retrieved cases have useful precedents.",
        ),
        walkthrough=(
            (
                "Check memory membership",
                "Use labelled training cases and preserve identities. Exclude held-out records even if they look relevant.",
            ),
            (
                "Compute the scaled differences",
                "Divide hour differences by 100, leaving degrees in their stated scale. A's differences become one and 1.5.",
            ),
            (
                "Inspect what the new neighbours mean",
                "Look at stored outcomes and verify that the proposed closeness reflects the real maintenance context.",
            ),
        ),
        why=(
            "Euclidean distance counts a numeric unit the same way in each column. Raw units can therefore determine neighbours without scientific justification.",
            "The stored memory contains evidence the analyst can inspect. Recording why a case was retrieved helps identify unsupported analogies.",
        ),
        read=(
            (
                "Inspect the train memory and distance inputs",
                "Read eligible cases, units, feature list and normalization. Compare dates and support around the query.",
            ),
            (
                "Review source outcome quality",
                "Do not assume a historical solution still applies if operating conditions or labels changed.",
            ),
        ),
        technical=(
            "Distances depend on features selected before the query, their preprocessing and the metric. Fit learned scale and category mappings within the training boundary.",
            "A query far from training can still receive nearest neighbours. Monitor distances and evidence before accepting reuse.",
        ),
        adapt=(
            (
                "Choose case features tied to the decision",
                "Remove accidental IDs and choose scales that reflect what should count as a meaningful change.",
            ),
            (
                "Review nearest cases on independent examples",
                "Compare distance options and inspect features that dominate observed rankings.",
            ),
        ),
        pitfalls=(
            (
                "Building memory from all rows before a split",
                "Use fit-time training cases only and preserve the held-out frame.",
            ),
            (
                "Treating the smallest available distance as proof of a good match",
                "Check absolute distance and whether any precedent makes sense.",
            ),
        ),
        exercise=(
            "If A and B are both far outside the recent operating range, must you reuse the closer one?",
            "No. Decide when to abstain and seek more evidence. Nearest only compares available cases.",
        ),
        python=(
            "Compare the same points in raw and scaled feature units.",
            """from math import hypot

for case, degrees, hours in [("A", 1, 150), ("B", 4, 20)]:
    print(f"{case}: raw {hypot(degrees, hours):.2f}, scaled {hypot(degrees, hours / 100):.2f}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Squared scaled distance for A",
                    "One squared plus one point five squared equals three point two five.",
                    sup("1", "2"),
                    "+",
                    sup("1.5", "2"),
                    "=",
                    "3.25",
                ),
            ),
        ),
    ),
    "cbr-retrieve-reuse": reviewed_lesson(
        question="Should two distant precedents outweigh one much nearer case?",
        meaning=(
            "Case-based reasoning first retrieves neighbours, then applies a reuse rule to their outcomes. The result can depend on both the neighbourhood and how the rule weights it.",
            "After getting a verified outcome, consider retaining the new case with clear provenance and outside evaluation partitions. Retention changes the memory used for later queries.",
        ),
        case=WorkedCase(
            "Distance weighting gives the single nearest case most influence",
            "Three eligible repair cases have distances 0.2, 1 and 2. Their outcomes are B, A and A. Compare a majority vote with an approximate inverse-distance vote.",
            ("Precedent", "Outcome", "Distance", "Approximate weight"),
            (
                ("Closest", "B", "0.2", "5.0"),
                ("Second", "A", "1.0", "1.0"),
                ("Third", "A", "2.0", "0.5"),
            ),
            "Majority picks A by two votes to one. Weighting picks B with about five units of influence versus 1.5 for A. Inspect neighbours and compare both rules on held-out cases.",
        ),
        walkthrough=(
            (
                "Review the neighbour set",
                "Check the three source cases and distances. Confirm that the closest case is trustworthy and distinct from the query.",
            ),
            (
                "Apply the selected reuse rule",
                "Count labels equally for majority. For inverse distance, add the weights separately by label.",
            ),
            (
                "Consider retention after outcome verification",
                "A reliable new outcome can extend memory if its identity and provenance are safe. Do not retain evaluation cases and then score them again as independent evidence.",
            ),
        ),
        why=(
            "A changed reuse rule can change the output without changing the retrieved records.",
            "Near duplicates can dominate inverse-distance decisions. Verify identities, labels and feature relevance when a single case is decisive.",
        ),
        read=(
            (
                "Read both distances and vote contributions",
                "Check whether one extremely close case drives the outcome and whether the rule considers that desirable.",
            ),
            (
                "Read adaptation and retention state",
                "Check whether an offset or local model changed the reused value and which new cases entered memory.",
            ),
        ),
        technical=(
            "BuildML's distance weight is the reciprocal of distance plus a small positive constant. The constant bounds the weight of an exact match. The values above are rounded.",
            "Memory updates preserve the fitted transforms. A persistent change in input distribution can require a new fit and a fresh independent evaluation.",
        ),
        adapt=(
            (
                "Choose a reuse rule using validation",
                "Compare methods under a common query set and inspect disagreements, ties and small-distance behaviour.",
            ),
            (
                "Keep a retention policy",
                "Require stable identity, confirmed labels and distinguishable training or new sources. Reserve final evaluation cases.",
            ),
        ),
        pitfalls=(
            (
                "Retaining the system's own predicted label as new evidence",
                "Verify the outcome before using it to extend memory.",
            ),
            (
                "Reporting metrics from the old memory after extending it",
                "Evaluate the updated memory on independent cases.",
            ),
        ),
        exercise=(
            "What does a distance near zero do under this weighting rule?",
            "It can dominate the contribution. Read the identity and label, and verify the match is meaningful and not the query itself.",
        ),
        python=(
            "Compare equal and inverse-distance voting on the three neighbours.",
            """from collections import Counter, defaultdict
from buildml.cbr.cases import distance_weights

labels = ["B", "A", "A"]
totals = defaultdict(float)
for label, weight in zip(labels, distance_weights([.2, 1, 2])):
    totals[label] += weight
print("Majority:", Counter(labels).most_common(1)[0][0])
print("Distance vote:", max(totals, key=totals.get))""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Approximate weight of the nearest case",
                    "The inverse of zero point two is five.",
                    fraction("1", "0.2"),
                    "≈",
                    "5",
                ),
            ),
        ),
    ),
    "cbr-vs-rag": reviewed_lesson(
        question="Should the user receive a prediction from precedents or evidence from documents?",
        meaning=(
            "Case-based reasoning retrieves similar past examples with known outcomes and reuses those outcomes through a specified rule. Retrieval-augmented generation supplies document passages as evidence for a textual answer.",
            "Both can retrieve neighbours, but the objects and outputs differ. Choose the workflow and evaluation based on the user decision.",
        ),
        case=WorkedCase(
            "Repair history and the official procedure answer different questions",
            "A maintenance engineer wants an expected time for a repair and also wants to know which verification step the service manual requires.",
            ("Question", "Retrieved evidence", "Output to check"),
            (
                (
                    "Expected repair duration",
                    "Comparable past repairs with measured duration",
                    "A reused numeric estimate and the contributing cases",
                ),
                (
                    "Required verification step",
                    "Current manual passages",
                    "An answer grounded in the applicable passage",
                ),
            ),
            "Use the case memory for an evidence-based duration estimate. Retrieve and inspect authoritative text for the procedural step. Similar prior repairs cannot replace a current rule.",
        ),
        walkthrough=(
            (
                "Identify the decision",
                "For a numeric estimate, decide what makes a past case comparable. For the procedure, identify authoritative guidance and its version.",
            ),
            (
                "Keep source identities visible",
                "Record case IDs and distance for the duration estimate. Record document title and passage for the current procedure.",
            ),
            (
                "Evaluate each answer on its own terms",
                "Score estimated duration against later measured durations and check the generated explanation against the retrieved policy.",
            ),
        ),
        why=(
            "A relevant document can explain a rule without supplying a numeric precedent. A similar past case can estimate an outcome without stating the current requirement.",
            "Separate evaluations show whether the system retrieves the needed material and whether its reuse or answer follows from it.",
        ),
        read=(
            (
                "Check what the retrieval object represents",
                "Read the fields and provenance of the past case or text passage. Confirm the output is based on the source the task requires.",
            ),
            (
                "Check what was evaluated",
                "Look for predictive error on held-out cases or passage relevance and answer support on held-out questions.",
            ),
        ),
        technical=(
            "BuildML's case workflows can use numeric, categorical or text-derived similarity depending on their settings. The output reuse still operates on recorded case solutions.",
            "A document retrieval system can use similar vector search mechanics, then pass text to another answer stage. Retrieval metrics alone do not verify the resulting answer.",
        ),
        adapt=(
            (
                "Select evidence that matches the task",
                "Keep policy documents current and curated, and store verified past outcomes with feature and time provenance.",
            ),
            (
                "Compare and report separately",
                "Report case prediction utility, retrieval relevance and answer quality only for the workflows you actually evaluate.",
            ),
        ),
        pitfalls=(
            (
                "Using past examples as authoritative current policy",
                "Read the official approved source for requirements.",
            ),
            (
                "Reading a generated answer as a measured outcome prediction",
                "Use a verified predictive workflow when the decision requires an estimate.",
            ),
        ),
        exercise=(
            "If a duration estimate cites a paragraph but uses no measured past durations, has it demonstrated case-based prediction?",
            "No. It may explain the procedure. The estimate still needs suitable observed precedents or another predictive model.",
        ),
        python=(
            "Match each decision with its evidence and evaluation task.",
            """tasks = {"Expected duration": "held-out numeric error",
         "Required procedure": "answer support in the current manual"}
for question, check in tasks.items():
    print(f"{question} -> {check}")""",
        ),
    ),
    "cbr-bundle-boundary": reviewed_lesson(
        question="Does the restored case memory retrieve the same precedents?",
        meaning=(
            "A CBR bundle preserves the fitted case memory and the recipe used to retrieve and reuse examples. A Session checkpoint preserves tabular data and workflow state separately.",
            "Check returned case identities and distances after restoration. The same predicted label can come from different precedents and fail an audit that depends on traceability.",
        ),
        case=WorkedCase(
            "An unchanged label hides a change in the nearest cases",
            "Two runs both recommend inspection for a fixed query. The reference uses case A followed by B. The replay returns C followed by B.",
            ("Run", "First neighbour", "Second neighbour", "Decision"),
            (("Reference", "A", "B", "Inspect"), ("Replay", "C", "B", "Inspect")),
            "A result-level check passes and the neighbour replay fails. Investigate memory membership, input prep and the selected retrieval settings.",
        ),
        walkthrough=(
            (
                "Save the case artifact and replay context",
                "Record the memory version, feature contract and the query identifiers and permitted input fields.",
            ),
            (
                "Compare neighbour output before the decision",
                "Check case IDs, ordering and approximate distances under the same retrieval settings.",
            ),
            (
                "Verify the reuse result and accepted differences",
                "An intentional index rebuild or tie policy may change order. Review and document any difference before treating the bundle as equivalent.",
            ),
        ),
        why=(
            "A named neighbour can be supporting evidence for an operational choice. Matching the output alone cannot confirm its provenance.",
            "Changes to case retention or normalization can alter recommendations later even when a small fixture still returns the same labels.",
        ),
        read=(
            (
                "Check memory metadata and flags",
                "Confirm bundle format, available cases, distance metric and reuse strategy.",
            ),
            (
                "Inspect replay row by row",
                "Compare ordered neighbours and outputs for stable queries including boundary cases.",
            ),
        ),
        technical=(
            "The bundle can contain data from the recorded case memory as well as serialized fitted state. Limit access and load only artifacts from a trusted source.",
            "An approximate retrieval backend may reorder close neighbours. Decide what tolerance and tie handling are acceptable for the downstream use.",
        ),
        adapt=(
            (
                "Choose queries with known and distinct neighbours",
                "Retain reference ranks and distances along with predictions for the replay.",
            ),
            (
                "Version the memory and use consistent identities",
                "Ensure a case ID refers to the same example and outcome after restore.",
            ),
        ),
        pitfalls=(
            (
                "Checking the bundle only by its final class label",
                "Review trace details and whether they support the same reason.",
            ),
            (
                "Sharing a bundle as if it were metadata only",
                "Treat retained case content according to its data permissions.",
            ),
        ),
        exercise=(
            "If A and C are tied at the same distance, what should an acceptance run compare?",
            "Read the documented tie policy, check whether the neighbours satisfy it and inspect whether the selected precedent is acceptable for the workflow.",
        ),
        python=(
            "Save and restore a tiny regression case memory and compare its neighbours.",
            """from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from buildml import Session

frame = pd.DataFrame({"reading": list(range(12)), "duration": [2 * n for n in range(12)]})
def prepared():
    s = Session.ingest(frame).set_roles({"duration": "target"})
    return s.inject_split(train_indices=list(range(10)), test_indices=[10, 11])

s = prepared()
s.cbr.fit(task="regression", metric="euclidean", k=2)
reference = s.cbr.retrieve(partition="test", k=2).traces[0]
with TemporaryDirectory() as directory:
    path = s.cbr.save_bundle(Path(directory) / "cases")
    restored = prepared().cbr.load_bundle(path, trusted=True)
    replay = restored.cbr.retrieve(partition="test", k=2).traces[0]
    print("Neighbour replay matches:", reference.neighbor_case_ids == replay.neighbor_case_ids)
    print("Neighbours:", len(replay.neighbor_case_ids))""",
        ),
    ),
}
