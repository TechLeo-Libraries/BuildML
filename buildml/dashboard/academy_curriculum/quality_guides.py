"""Worked examples for reviewing data quality before model fitting."""

from buildml.dashboard.academy_curriculum.equations import (
    equation,
    fraction,
    parens,
    root,
    row,
    word,
)
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

QUALITY_LESSONS = {
    "column-roles": reviewed_lesson(
        question="What job does each column have in this workflow?",
        meaning=(
            "A role tells the workflow how to use a field. A feature may enter the model. A target is the outcome. An identifier lets you link rows, and a group or time field can define how records are held out.",
            "Decide roles from how the model will be used. A numeric ID may look like a feature to a dtype check while carrying no legitimate information about a new customer.",
        ),
        case=WorkedCase(
            "One maintenance table serves three jobs",
            "Predict a machine's next-week failure using its latest vibration reading. Hold out whole machines. Keep inspection time for ordering and the eventual failure flag for evaluation.",
            ("Column", "Role", "Use"),
            (
                ("machine_id", "group", "Keep a machine's rows together"),
                ("inspection_time", "time", "Order records and enforce the forecast boundary"),
                ("vibration", "feature", "Use as a model input"),
                ("failed_next_week", "target", "Train or evaluate after the label is known"),
            ),
            "There is one model input in this design. The other columns still matter for splitting and evaluation. Declaring a role does not by itself create a group or time split.",
        ),
        walkthrough=(
            (
                "Read the prediction contract",
                "At inspection time, vibration is known. Next week's failure is the outcome. Keep it outside the model input.",
            ),
            (
                "Use auxiliary roles where they belong",
                "Split using machine membership. Retain the inspection timestamp for chronology checks and for recreating the input as it was known then.",
            ),
            (
                "Inspect the actual feature list",
                "Confirm that only vibration is sent to this estimator. Keep machine and time available for evaluation and operational joins.",
            ),
        ),
        why=(
            "Treating every numeric field as a feature can leak a target, fit repeated identities or make predictions depend on a value unavailable at the point of use.",
            "Role metadata also helps other people see why columns that do not enter the model are still needed by the workflow.",
        ),
        read=(
            (
                "Review declared roles",
                "Check role assignments against the data dictionary and confirm that identifiers or ignored fields do not enter preprocessing as features.",
            ),
            (
                "Review each consumer",
                "Confirm that the split uses the intended groups, dates or both. Confirm which fields the estimator sees.",
            ),
            (
                "Check weights explicitly",
                "If a weight column exists, verify whether the operation consumes it and what the weight represents.",
            ),
        ),
        technical=(
            "A role is metadata consulted by compatible operations. A group field can be necessary for a split even though it does not appear in the feature matrix. If a timestamp is a legitimate modelling input, derive only features available at the prediction time and review them separately.",
            "Do not infer one universal use from a column name. An ID used to keep an entity together and an explicitly justified historical feature about that entity are different inputs.",
        ),
        adapt=(
            (
                "Assign roles before fitting",
                "Write down the outcome and prediction timestamp. Identify feature, key, group and time fields explicitly.",
            ),
            (
                "Check the model input",
                "Inspect the feature list after preprocessing and verify that ID, time and target values did not enter by accident.",
            ),
        ),
        pitfalls=(
            (
                "Assuming a group role creates a grouped split",
                "Verify the splitter and test that the group identifiers are disjoint.",
            ),
            (
                "Using the target as a feature after a merge",
                "Validate names, lineage and roles on the assembled input.",
            ),
        ),
        exercise=(
            "Machine IDs are integers. Should they be scaled and used as a measurement?",
            "No. Here they represent entities and define the split. A difference of one in the identifier has no physical meaning.",
        ),
        python=(
            "List the features in the same role map as the example.",
            """roles = {
    "machine_id": "group", "inspection_time": "time",
    "vibration": "feature", "failed_next_week": "target",
}
print("Inputs:", [name for name, role in roles.items() if role == "feature"])""",
        ),
    ),
    "cross-field-consistency": reviewed_lesson(
        question="Which rows have individually valid values that cannot be true together?",
        meaning=(
            "A cross-field rule checks a relationship across columns. Two dates may parse correctly even if the return predates shipment. A rule needs both a condition and the population for which it applies.",
            "Count violations separately from rows you could not check. A missing shipment date leaves the order of events unknown. It does not establish that the dates agree.",
        ),
        case=WorkedCase(
            "Three returns and one impossible sequence",
            "A return date must be on or after the shipment date for completed returns. Pending requests are outside this rule. Some completed records have a missing shipment date.",
            ("Return", "Status", "Shipped", "Returned", "Rule result"),
            (
                ("R1", "Complete", "May 1", "May 3", "Pass"),
                ("R2", "Complete", "May 5", "May 2", "Violation"),
                ("R3", "Complete", "Missing", "May 6", "Unresolved"),
                ("R4", "Pending", "May 4", "Pending", "Outside rule"),
            ),
            "One of the two checkable completed returns violates the rule. One further completed return cannot be checked. Show both counts so the 50% figure is interpretable.",
        ),
        walkthrough=(
            (
                "Choose the applicable rows",
                "Restrict to completed returns. R4 is pending and does not require a return date yet.",
            ),
            (
                "Check data availability",
                "R3 is applicable but lacks shipment time. Track it as unresolved rather than quietly treating the comparison as false.",
            ),
            (
                "Evaluate the sequence",
                "R1 passes and R2 fails. One violation out of two checkable returns gives 50%. Coverage is two of three applicable returns.",
            ),
        ),
        why=(
            "A contradiction can create negative turnaround times and misleading service metrics. Fixing it before aggregating helps preserve the meaning of reports and labels.",
            "The unresolved records can matter as much as the failures. A warehouse migration may remove the very timestamps needed to test consistency.",
        ),
        read=(
            (
                "Read the rule and scope",
                "Confirm status, time zone and exceptions before interpreting a count of failures.",
            ),
            (
                "Check coverage",
                "Read passed, failed, unresolved and outside-scope counts separately. Compare those categories by source.",
            ),
            (
                "Inspect upstream records",
                "Look at lifecycle events and field definitions before choosing which value to repair.",
            ),
        ),
        technical=(
            "A predicate with a null input may yield unknown. Build explicit applicability and completeness masks before applying the logical test. This keeps unknown values from being silently dropped or counted as violations.",
            "Some business rules change over time. Record the rule version and effective dates, and test the check against legitimate boundary cases such as same-day returns.",
        ),
        adapt=(
            (
                "Write the condition with its domain owner",
                "List the applicable states and the required fields. Include explicit exceptions.",
            ),
            (
                "Retain review evidence",
                "Output the row key and both source fields for failures and unresolved cases so a reviewer can reconcile them.",
            ),
        ),
        pitfalls=(
            (
                "Counting every blank as a failure",
                "Check whether the rule applies and whether the fields are available before judging.",
            ),
            (
                "Swapping both dates automatically",
                "Investigate event order and source ownership. A repair can introduce a different error.",
            ),
        ),
        exercise=(
            "A completed return has both dates on the same day. Does it fail this rule?",
            "It passes this on-or-after rule. A stricter elapsed-time rule would need timestamps and a separately agreed condition.",
        ),
        python=(
            "Count checkable, failed and unresolved completed returns.",
            """complete_returns = [(1, 3), (5, 2), (None, 6)]
checkable = [(sent, received) for sent, received in complete_returns if sent is not None]
failed = sum(received < sent for sent, received in checkable)
print(f"Failed: {failed}/{len(checkable)}")
print("Unresolved:", len(complete_returns) - len(checkable))""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Violation rate among checkable returns",
                    "One failed check divided by two completed checks equals fifty percent.",
                    fraction("1", "2"),
                    "=",
                    "50%",
                ),
            ),
        ),
    ),
    "datetime-parsing": reviewed_lesson(
        question="Could two identical clock readings be an hour apart?",
        meaning=(
            "Parsing converts timestamp text into a time value with defined semantics. A date string can be ambiguous about day and month. A clock reading can also be ambiguous without the time zone or offset.",
            "Choose a format and preserve the raw value when parsing. Convert to a common time line for ordering. Use local time for features such as business hours only when you know which local clock is relevant.",
        ),
        case=WorkedCase(
            "The clock repeats during the autumn shift",
            "Two records from a London system both say 01:30 on 27 October 2024. The records carry different offsets because the first occurs before the clock changes and the second after.",
            ("Event", "Source clock time", "Offset", "UTC"),
            (
                ("First reading", "01:30", "+01:00", "00:30"),
                ("Second reading", "01:30", "+00:00", "01:30"),
            ),
            "The events are 60 minutes apart. Retaining the offset preserves their order. The local timestamp alone cannot tell the events apart.",
        ),
        walkthrough=(
            (
                "Read the offsets",
                "The first source record is one hour ahead of UTC. Subtract that offset to get 00:30 UTC. The second record is already at UTC offset zero.",
            ),
            (
                "Compute elapsed time",
                "Compare the normalized times. The elapsed interval from 00:30 to 01:30 is one hour.",
            ),
            (
                "Check downstream windows",
                "A split or rolling feature that sorts naive local strings could put these records in the same instant. Use timezone-aware ordering and keep local hours available for calendar features.",
            ),
        ),
        why=(
            "Timestamp errors can shift events across train/test boundaries or create a rolling feature that uses future values. Both affect evaluation even if each string parses.",
            "Different sources often record event time, processing time or local display time. Choosing the wrong one can change the real prediction boundary.",
        ),
        read=(
            (
                "Inspect failures and ambiguity",
                "Compare raw and parsed values, and count invalid strings and ambiguous local times.",
            ),
            (
                "Check actual chronology",
                "Review time ranges by source and inspect known ordering or durations around clock changes.",
            ),
            (
                "Distinguish local features from elapsed time",
                "Compute durations on a common time line. Use the appropriate local zone to ask whether a store was open.",
            ),
        ),
        technical=(
            "Localizing assigns a zone to a naive clock reading, while converting represents an existing instant in another zone. Autumn transitions can repeat a local time and spring transitions can skip one. Use explicit resolution policies and retain the affected-row counts.",
            "A fixed offset identifies the instant here. An IANA zone is useful for calendar features because offsets can change with date and location.",
        ),
        adapt=(
            (
                "Define each source format",
                "Record day/month order, offset rules, event field and timestamp precision before merging feeds.",
            ),
            (
                "Test boundary records",
                "Include ambiguous autumn times, skipped spring times and events exactly at the split cutoff.",
            ),
        ),
        pitfalls=(
            (
                "Assuming naive values are UTC",
                "Confirm the producer's clock before assigning an offset.",
            ),
            (
                "Sorting formatted strings from mixed sources",
                "Parse and normalize before relying on chronology.",
            ),
        ),
        exercise=(
            "The first timestamp loses its offset. Can you reconstruct its instant from 01:30 alone?",
            "No. The local time occurs twice in that zone on that date. Recover the offset or another ordering signal from the source.",
        ),
        python=(
            "Use offset-aware times to compute the elapsed minutes.",
            """from datetime import datetime

first = datetime.fromisoformat("2024-10-27T01:30:00+01:00")
second = datetime.fromisoformat("2024-10-27T01:30:00+00:00")
print(f"Elapsed: {(second - first).total_seconds() / 60:.0f} minutes")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Elapsed minutes",
                    "Three thousand six hundred seconds divided by sixty seconds per minute equals sixty minutes.",
                    fraction("3600", "60"),
                    "=",
                    "60",
                ),
            ),
        ),
    ),
    "dtypes-and-storage": reviewed_lesson(
        question="Will parsing preserve the meaning of each value?",
        meaning=(
            "A dtype controls representation and operations. Values made of digits can be codes, amounts, counts or dates. A type inference rule cannot tell from the digits alone which meaning applies.",
            "Choose types at ingestion when a conversion could erase distinctions. A shipment code with leading zeros is text. A count with a missing value may need a nullable integer.",
        ),
        case=WorkedCase(
            "Two shipment IDs collapse when read as numbers",
            "An input file uses codes 0012 and 12 for different shipments. The weight column is numeric and the item count can be missing.",
            ("Field", "Original values", "Desired representation"),
            (
                ("Shipment code", "0012 and 12", "Text with two distinct IDs"),
                ("Weight", "3.5 and 4.0", "Numeric measurement"),
                ("Item count", "2 and blank", "Nullable integer"),
            ),
            "Parse the shipment code as text first. Once both values have been converted to integer 12, making them strings again cannot recover the leading zeros.",
        ),
        walkthrough=(
            (
                "Identify which values should compare equal",
                "The source defines 0012 and 12 as distinct. Check that the ingested key still has two unique values.",
            ),
            (
                "Choose the numeric types separately",
                "Keep the fractional weight. Preserve an unknown item count as missing, since zero would mean that no items were present.",
            ),
            (
                "Verify the round trip",
                "Compare the saved dataset with the source contract. Check distinct counts, missing counts, units and representative values after export and reloading.",
            ),
        ),
        why=(
            "Coercing codes to numbers can create duplicate join keys and attach information to the wrong record.",
            "A dtype change can also change the cost of materializing or training on a dataset. Verify semantic correctness before optimizing storage size.",
        ),
        read=(
            (
                "Check representative records",
                "Inspect leading zeros, trailing codes, extreme magnitudes and missing values against the source text.",
            ),
            (
                "Read the distinct counts",
                "If the number of unique identifiers falls after parsing, locate the collisions before joining tables.",
            ),
            (
                "Check downstream arithmetic",
                "Verify missing and overflow behavior under the type the consuming code actually uses.",
            ),
        ),
        technical=(
            "Integer width limits matter when downcasting. Check extrema and missing values before shrinking numeric storage. Floating-point values have finite precision, so large integer identifiers should stay in an exact representation.",
            "Category or dictionary encoding can reduce repeated strings in memory. It does not make a nominal category an ordered number or guarantee that another engine uses the same vocabulary.",
        ),
        adapt=(
            (
                "Write types from the schema",
                "Declare key fields explicitly and audit conversion failures in numeric or date fields.",
            ),
            (
                "Measure after validating",
                "Compare memory usage and the resulting feature schema only after proving values survive the conversion.",
            ),
        ),
        pitfalls=(
            (
                "Converting a number back to text to restore an ID",
                "Reload the raw field as text so the original format is available.",
            ),
            (
                "Filling missing integer values with zero to satisfy a type",
                "Use a nullable representation and choose any fill rule separately.",
            ),
        ),
        exercise=(
            "What does a distinct-count drop from two to one tell you in this case?",
            "It shows that parsing merged two codes. Fix the type at the source boundary before using it as a key.",
        ),
        python=(
            "Check how parsing a code as an integer changes its uniqueness.",
            """codes = ["0012", "12"]
print("Text keys:", len(set(codes)))
print("Numeric keys:", len({int(code) for code in codes}))""",
        ),
        worked_equations=(
            (
                equation(
                    "Distinct codes lost",
                    "Two distinct text keys minus one distinct numeric key leaves one lost distinction.",
                    "2",
                    "−",
                    "1",
                    "=",
                    "1",
                ),
            ),
        ),
    ),
    "measurement-units-and-ranges": reviewed_lesson(
        question="Is an extreme value a real measurement or a unit mismatch?",
        meaning=(
            "A unit defines what a number measures. Two sources can use the same field name for readings in different units. Convert values to a common scale before comparing distributions or applying rules.",
            "A valid range also needs context. Equipment can have different operating envelopes. Keep hard physical constraints separate from ranges that describe normal process conditions.",
        ),
        case=WorkedCase(
            "A feed switches from Celsius to Fahrenheit",
            "A cold-room alert fires above 10 degrees Celsius. Two probes transmit readings with explicit units. The alert input expects Celsius.",
            ("Probe", "Raw", "Unit", "In Celsius", "Above alert threshold"),
            (
                ("A", "8", "°C", "8", "No"),
                ("B", "50", "°F", "10", "No, at the boundary"),
                ("C", "68", "°F", "20", "Yes"),
            ),
            "The raw readings 50 and 68 look unusually high on a Celsius scale. After conversion, only probe C is above the stated threshold.",
        ),
        walkthrough=(
            (
                "Read the original unit",
                "The first probe already uses Celsius. Confirm the unit per feed, batch or row before applying the conversion.",
            ),
            (
                "Convert the Fahrenheit readings",
                "Subtract 32 from the Fahrenheit value, then multiply by five ninths. Fifty gives ten Celsius and 68 gives twenty.",
            ),
            (
                "Apply the exact boundary",
                "The alert uses strictly above ten. A value equal to ten stays below the action threshold in this rule.",
            ),
        ),
        why=(
            "A unit mismatch can turn normal readings into alerts or make genuine failures look ordinary. It can also shift training scales and hide a data pipeline change behind an apparent drift flag.",
            "Preserving the original reading and unit gives reviewers a way to reproduce the converted value and investigate odd records.",
        ),
        read=(
            (
                "Compare sources",
                "Check units, metadata changes and representative readings by sensor or supplier.",
            ),
            (
                "Inspect range boundaries",
                "Distinguish a physical impossibility from an alert based on normal operation. Check whether the boundary is inclusive.",
            ),
            (
                "Review outliers after conversion",
                "Verify whether extreme values persist and compare them with source logs before dropping or clipping rows.",
            ),
        ),
        technical=(
            "A temperature conversion can require an offset as well as a scale. Temperature differences transform differently from absolute temperatures because offsets cancel between two measurements.",
            "For floating-point unit conversions, define the tolerance or rounding rule only if the decision requires one. Keep the effect on observations near thresholds visible.",
        ),
        adapt=(
            (
                "List source and canonical units",
                "Document conversions and identify records with absent or contradictory units.",
            ),
            (
                "Test thresholds in canonical units",
                "Include converted values below, equal to and above the intended boundary.",
            ),
        ),
        pitfalls=(
            (
                "Clipping before unit normalization",
                "A legitimate measurement can be clipped only because it was recorded on a different scale.",
            ),
            (
                "Guessing the unit from the magnitude alone",
                "Use source evidence. Legitimate extremes and incorrectly scaled values can overlap.",
            ),
        ),
        exercise=(
            "A sensor reports 50 with no unit. Can you safely apply the Celsius alert?",
            "No. The reading might be 10 Celsius or 50 Celsius depending on the missing unit. Recover its source metadata or quarantine it.",
        ),
        python=(
            "Convert the two Fahrenheit readings and evaluate the strict alert boundary.",
            """for fahrenheit in (50, 68):
    celsius = (fahrenheit - 32) * 5 / 9
    print(f"{celsius:g} Celsius, alert {celsius > 10}")""",
        ),
        equations=(
            equation(
                "Celsius from Fahrenheit",
                "Subtract thirty-two from Fahrenheit and multiply by five ninths.",
                word("Celsius"),
                "=",
                parens(word("Fahrenheit"), "−", "32"),
                "×",
                fraction("5", "9"),
            ),
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Boundary reading",
                    "Fifty minus thirty-two times five ninths gives ten Celsius.",
                    parens("50", "−", "32"),
                    "×",
                    fraction("5", "9"),
                    "=",
                    "10",
                ),
            ),
        ),
    ),
    "categorical-encoding": reviewed_lesson(
        question="How can a model use categories without inventing an order?",
        meaning=(
            "Categorical encoding turns labels into numeric inputs. One-hot encoding creates a separate indicator for each known label. Ordinal encoding assigns one integer to each label, which can imply an order and distance to some estimators.",
            "Fit the mapping on training data. Then reuse it on validation and new rows. Decide what to do when a label was absent at fit time before you evaluate.",
        ),
        case=WorkedCase(
            "A new service channel arrives at scoring time",
            "Training contains email and phone requests. A full one-hot encoder keeps both columns and is configured to ignore unknown categories. The next batch includes chat.",
            ("Channel", "Email indicator", "Phone indicator"),
            (("Email", "1", "0"), ("Phone", "0", "1"), ("Chat", "0", "0")),
            "The model still receives two features for every row. The all-zero row has no known channel. If you also dropped a reference category, an unseen label could share its code and would need separate monitoring.",
        ),
        walkthrough=(
            (
                "Learn the vocabulary",
                "Fit on the two training channels. Keep one output column for each label, in the order recorded by the encoder.",
            ),
            (
                "Use the mapping as fitted",
                "A known email sets only the email indicator. Chat sets neither known indicator under the chosen ignore rule.",
            ),
            (
                "Audit new values",
                "Count unknown channels separately. Evaluate how the model behaves for them. The encoded row does not teach the model anything about chat by itself.",
            ),
        ),
        why=(
            "A model using a numeric distance can mistake labels coded as 1, 2 and 3 for ordered quantities. One-hot encoding avoids that artificial ordering for nominal categories.",
            "Unseen values are normal in many live systems. A fixed vocabulary protects the shape of the model input and makes the handling of new labels testable.",
        ),
        read=(
            (
                "Read the emitted feature names",
                "Check the feature for each known label and verify whether a level was dropped.",
            ),
            (
                "Inspect one input per case",
                "Check a known level, an unseen level and a missing value. They need an explicit interpretation.",
            ),
            (
                "Check feature width",
                "Compare width with the planned number of encoded levels and what the downstream estimator supports.",
            ),
        ),
        technical=(
            "Full dummy encoding with an intercept introduces linear dependence for mutually exclusive levels. Some linear workflows drop a reference level or regularize. Dropping a reference changes how to interpret coefficients and the all-zero vector.",
            "For ordered categories, declare the order and check whether the estimator treats the integer distances as meaningful. Unknown and missing categories have different meanings even if a chosen encoder maps them together.",
        ),
        adapt=(
            (
                "Classify levels by meaning",
                "Use one-hot for nominal values unless there is a better validated alternative. Use declared order when it carries real information.",
            ),
            (
                "Freeze and test the vocabulary",
                "Fit inside training folds. Add a sample with an unseen value and compare both the shape and the resulting feature names.",
            ),
        ),
        pitfalls=(
            (
                "Recomputing categories on every scoring file",
                "Reuse the fitted encoder so label codes and output columns stay aligned.",
            ),
            (
                "Interpreting arbitrary category IDs as quantities",
                "Use an encoding appropriate to the estimator and the real semantics.",
            ),
        ),
        exercise=(
            "What does an all-zero row mean when email was dropped as the reference and unknowns are ignored?",
            "It can describe email or an unknown value. Keep the unknown-status count or choose a different policy if you need to distinguish them.",
        ),
        python=(
            "Transform one known category and one unknown category using the same fitted encoder.",
            """from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(handle_unknown="ignore").fit([["email"], ["phone"]])
print(encoder.get_feature_names_out().tolist())
print(encoder.transform([["email"], ["chat"]]).toarray().tolist())""",
        ),
    ),
    "high-cardinality": reviewed_lesson(
        question="When will distinct category counts make an encoding too large or too sparse?",
        meaning=(
            "Cardinality is the number of distinct values. A high-cardinality feature can produce thousands of one-hot columns even when only one new column is active per row. Rare levels may supply too little evidence to learn from.",
            "A large count can also mean the field is an identifier. Check whether the repeated labels describe a useful grouping before investing in an encoding.",
        ),
        case=WorkedCase(
            "An ID dominates the estimated feature width",
            "There are 10,000 training rows. The recipe considers full one-hot encoding of region, product family and account ID before an estimator that expects a dense matrix.",
            ("Input", "Training levels", "Full one-hot columns"),
            (
                ("Region", "4", "4"),
                ("Product family", "12", "12"),
                ("Account ID", "8,000", "8,000"),
                ("Total", "Not applicable", "8,016"),
            ),
            "The three fields yield 8,016 columns under full encoding. Account ID accounts for nearly all of that width. Test whether any legitimate account information remains useful for unfamiliar accounts.",
        ),
        walkthrough=(
            (
                "Estimate the encoded width",
                "For full one-hot encoding, add the training category counts. The result is 8,016 columns before any other features.",
            ),
            (
                "Estimate a dense representation",
                "A dense array with 10,000 rows, 8,016 columns and eight bytes per value uses about 641.3 MB before overhead.",
            ),
            (
                "Explain the width by field",
                "If you hold out whole accounts and remove raw account ID, the remaining two fields yield 16 columns. Compare accuracy, unknown rates and memory using the intended prediction boundary.",
            ),
        ),
        why=(
            "Sparse encoding can store mostly nonzero entries, but parts of a workflow may densify it. Wide features can make fitting expensive even when input files are modest.",
            "A flexible model can memorize accounts observed in training. That can look useful in a random split and fail on the next set of new accounts.",
        ),
        read=(
            (
                "Look at the count distribution",
                "Read distinct counts and how many levels occur once or rarely. A thousand well-supported categories differ from a thousand one-off keys.",
            ),
            (
                "Estimate the resulting design",
                "Check drop rules, rare-level grouping, unknown handling and the storage format passed to the estimator.",
            ),
            (
                "Compare on holdout",
                "Evaluate alternatives on group- or time-aware holdouts if future labels will be unfamiliar.",
            ),
        ),
        technical=(
            "Full one-hot width is the sum of represented levels. Dropped levels, infrequent grouping and reserved unknown buckets change it. In a sparse representation, data and index arrays determine memory in addition to nonzero counts.",
            "Hashing caps width but permits collisions. Target encoding can reduce width but needs training-side fitting and a clear fallback for unseen levels. Validate whichever assumptions the method introduces.",
        ),
        adapt=(
            (
                "Measure actual training vocabulary",
                "Use training rows for per-field counts and compare them with expected future categories.",
            ),
            (
                "Start with an interpretable alternative",
                "Drop inappropriate IDs, group justifiable rare categories or compare a fixed-width representation with a realistic holdout.",
            ),
        ),
        pitfalls=(
            (
                "Equating high cardinality with a bad feature",
                "A productive feature can have many levels. Decide with domain evidence and held-out results.",
            ),
            (
                "Estimating from the full dataset",
                "Future vocabulary can make the estimate and evaluation look better than the production contract.",
            ),
        ),
        exercise=(
            "What would dropping one level per field give in this example?",
            "Three fewer columns, or 8,013. That barely changes the dominant cost. Reconsider the account field and sparse compatibility.",
        ),
        python=(
            "Estimate full width and the size of a dense array in decimal megabytes.",
            """levels = [4, 12, 8000]
width = sum(levels)
print("Columns:", width)
print(f"Dense MB: {10_000 * width * 8 / 1_000_000:.1f}")""",
        ),
        worked_equations=(
            (
                equation(
                    "Full encoded width",
                    "Four plus twelve plus eight thousand equals eight thousand and sixteen.",
                    "4",
                    "+",
                    "12",
                    "+",
                    "8000",
                    "=",
                    "8016",
                ),
            ),
            (
                equation(
                    "Dense bytes",
                    "Ten thousand times eight thousand and sixteen times eight equals six hundred and forty-one million two hundred and eighty thousand bytes.",
                    "10000",
                    "×",
                    "8016",
                    "×",
                    "8",
                    "=",
                    "641280000",
                ),
            ),
        ),
    ),
    "nested-and-multivalued": reviewed_lesson(
        question="Should a list of values create new rows or new features?",
        meaning=(
            "A multivalued field stores several items inside one original observation, such as product tags per order. Exploding a list makes an order–tag table. Aggregating flags or counts preserves one row per order.",
            "Use the representation that matches the task. Explode to study individual tag memberships. Keep the original order grain for predictions about orders unless the label and evaluation are defined at the finer grain.",
        ),
        case=WorkedCase(
            "A three-tag order would receive three rows",
            "Three orders carry lists of tags. The modelling target is defined once per order. An empty list means the order was checked and had no tags.",
            ("Order", "Tags", "Tag memberships", "Travel flag"),
            (
                ("A", "travel, electronics, gift", "3", "1"),
                ("B", "home", "1", "0"),
                ("C", "Empty list", "0", "0"),
            ),
            "There are four tag memberships and three orders. One order has a travel tag, so order-level prevalence is one third. One of four memberships is travel, which answers a different question.",
        ),
        walkthrough=(
            (
                "Count the members",
                "A has three tags and B has one. C contributes no memberships, so the order–tag table contains four nonempty rows.",
            ),
            (
                "Compare the denominators",
                "One out of four tag memberships is travel. One of three orders has a travel tag. Both are correct when named with their own units.",
            ),
            (
                "Choose the prediction shape",
                "Keep an order-level travel flag, a tag count or another justified aggregate. If you do explode, preserve the order key and keep each order's rows together in a split.",
            ),
        ),
        why=(
            "Exploding replicates the order's target on each child row. An order with more tags can then receive extra weight, and copies can leak across a row-level split.",
            "Empty and missing lists carry different information. A missing tag field might mean never measured, even though both situations produce no known tag memberships.",
        ),
        read=(
            (
                "Identify the parent and child keys",
                "Check the expected multiplicity and count rows before and after reshaping.",
            ),
            (
                "Audit empties and missing values",
                "Decide whether a blank means no items, missing data or a parsing failure.",
            ),
            (
                "Check one parent end to end",
                "Trace the records and evaluation membership before treating the exploded table as independent observations.",
            ),
        ),
        technical=(
            "Membership prevalence weights parents in proportion to their number of members. Aggregating a parent-level flag changes the weighting to one vote per parent.",
            "If list vocabulary, sequence features or count caps are learned from data, fit the rules on training only. Retain whether list order and repeated member values have meaning.",
        ),
        adapt=(
            (
                "Use a representation tied to the target",
                "Choose event rows, flags, counts or sequence features. Preserve parent identifiers and document how repeated members are treated.",
            ),
            (
                "Test empty and very large lists",
                "Verify rows created, memory impact, and how a parent with no children participates in evaluation.",
            ),
        ),
        pitfalls=(
            (
                "Fitting after exploding and splitting child rows",
                "Hold out whole parents when evaluating new orders.",
            ),
            (
                "Counting missing arrays as verified empty",
                "Keep unknown lists explicit unless the source semantics establish an empty value.",
            ),
        ),
        exercise=(
            "Order A gains three non-travel tags. What changes?",
            "There are now seven tag memberships and still one travel membership. The order-level travel share stays one in three.",
        ),
        python=(
            "Compare a count of memberships with a count based on original orders.",
            """orders = [["travel", "electronics", "gift"], ["home"], []]
members = [tag for tags in orders for tag in tags]
print(f"Memberships: {members.count('travel')}/{len(members)}")
print(f"Orders: {sum('travel' in tags for tags in orders)}/{len(orders)}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Travel membership share",
                    "One of four tag memberships is travel.",
                    fraction("1", "4"),
                    "=",
                    "25%",
                ),
                equation(
                    "Orders with travel",
                    "One of three orders is tagged travel.",
                    fraction("1", "3"),
                    "≈",
                    "33.3%",
                ),
            ),
        ),
    ),
    "precision-and-heaping": reviewed_lesson(
        question="Do repeated round values describe the process or how people enter data?",
        meaning=(
            "Precision describes the resolution at which the data are recorded. Heaping happens when values cluster at preferred numbers, such as reported durations ending in zero or five. It can result from rounding, a form default or a genuine operating schedule.",
            "Inspect the acquisition process before interpreting a pile-up. A continuous-looking column can contain far less information about small differences than its dtype suggests.",
        ),
        case=WorkedCase(
            "Two dispatchers record the same kind of duration differently",
            "Compare four durations per dispatcher, all in whole minutes. Dispatcher A estimated times on a form. Dispatcher B copied device readings.",
            ("Source", "Recorded minutes", "Ending in zero or five"),
            (
                ("Form estimates", "10, 10, 15, 20", "4 of 4"),
                ("Device readings", "17, 19, 20, 20", "2 of 4"),
                ("Both sources", "8 readings", "6 of 8"),
            ),
            "Three quarters of the observed readings end in zero or five. The fraction differs by source, but this small table alone cannot establish whether rounding or a real timetable caused it.",
        ),
        walkthrough=(
            (
                "Identify which digits to inspect",
                "Whole-minute recording means the final decimal digit is meaningful here. Choose the correct resolution before comparing digit frequencies.",
            ),
            (
                "Calculate within-source shares",
                "Four form readings and two device readings end in zero or five. That gives 100% and 50% within the respective four-row groups.",
            ),
            (
                "Check a reference",
                "Ask whether the form rounds or defaults to common durations. Compare similar tasks or paired readings before concluding that source A has a measurement defect.",
            ),
        ),
        why=(
            "A model can learn which device or worker generated an input from the rounding pattern. That signal can change when the collection process changes.",
            "A threshold close to a rounded value can make many otherwise similar records switch decisions together. Compare results using the actual recorded resolution.",
        ),
        read=(
            (
                "Plot counts and record resolution",
                "Use histograms or digit counts that fit the measurement scale. Compare source and date groups.",
            ),
            (
                "Examine likely defaults",
                "Look for unusually common boundary or placeholder values and read the contract for the input form.",
            ),
            (
                "Compare affected decisions",
                "Check how many rows land exactly at a threshold and whether legitimate values could have rounded to either side.",
            ),
        ),
        technical=(
            "The expected last-digit distribution need not be uniform. The process may naturally use five-minute schedules or stepped settings. For a formal comparison, choose a reference justified by measurement and handle dependence near repeated sources.",
            "Rounding can create ties and interval uncertainty around observed values. Adding random noise may change rank or threshold behaviour and should be justified by a defensible error model.",
        ),
        adapt=(
            (
                "Use the field's real resolution",
                "Convert units first and choose relevant rounding multiples or boundary values.",
            ),
            (
                "Compare equivalent conditions",
                "Compare sources on similar work or use paired measurements before attributing differences to one source.",
            ),
        ),
        pitfalls=(
            (
                "Assuming round values are errors",
                "Verify operating schedules and defaults before discarding observations.",
            ),
            (
                "Treating floats as high-precision measurements",
                "The recorded value may have been rounded before the file was created.",
            ),
        ),
        exercise=(
            "A field is stored as a decimal and every value is a multiple of five. Does the decimal type prove precise measurement?",
            "No. The stored type permits fractions, but the source may round or use a stepped process. Inspect the measurement procedure.",
        ),
        python=(
            "Count the fraction of readings at five-minute multiples.",
            """sources = {"Form": [10, 10, 15, 20], "Device": [17, 19, 20, 20]}
for source, readings in sources.items():
    heaped = sum(value % 5 == 0 for value in readings)
    print(f"{source}: {heaped}/{len(readings)}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Pooled fraction at five-minute multiples",
                    "Six readings of eight are multiples of five.",
                    fraction("6", "8"),
                    "=",
                    "75%",
                ),
            ),
        ),
    ),
    "text-hygiene": reviewed_lesson(
        question="Which text differences are noise for this field?",
        meaning=(
            "Text hygiene fixes representational differences that do not change the meaning you care about. Case and outer spaces may be noise for a category. They can matter for identifiers or free text.",
            "Keep the original text and define a field-level policy. Look at the values that merge after cleaning before using the cleaned form as a category or key.",
        ),
        case=WorkedCase(
            "Normalize status labels without changing ticket IDs",
            "The status field is case-insensitive by definition. Ticket IDs are case-sensitive. A proposed cleaner strips outer whitespace and case-folds both fields.",
            ("Raw text", "Field", "Approved result"),
            (
                ("OPEN", "Status", "open"),
                (" open ", "Status", "open"),
                ("Closed", "Status", "closed"),
                ("Ab12 and AB12", "Ticket ID", "Preserve both IDs"),
            ),
            "The three distinct raw status strings resolve to two categories. Applying the same case rule to ticket IDs would merge two real records.",
        ),
        walkthrough=(
            (
                "Define text equivalence",
                "Confirm with the source that opening case and outer spacing are irrelevant to status. Record which fields are exceptions.",
            ),
            (
                "Apply only the approved operations",
                "Strip outer spaces and case-fold the status. Keep position, case and leading zeros in ticket IDs if the source treats them as meaningful.",
            ),
            (
                "Inspect the collisions",
                "Compare unique values before and after. Review all raw variants for each cleaned value and leave missing entries explicit.",
            ),
        ),
        why=(
            "Unclean categories can inflate distinct counts and create unstable feature vocabularies. Over-cleaning can break joins or erase distinctions you need for analysis.",
            "Keeping raw values makes changes auditable. A field-specific recipe is easier to maintain when one feed changes its formatting.",
        ),
        read=(
            (
                "Look at the raw variant list",
                "Print representative values with visible whitespace or code points when strings look identical.",
            ),
            (
                "Inspect many-to-one mappings",
                "Check what merges and whether any names, codes or outcomes lose meaningful distinctions.",
            ),
            (
                "Check missingness separately",
                "An empty string can be defined as missing in one field and valid in another. Record how the rule treats it.",
            ),
        ),
        technical=(
            "Unicode normalization can combine text that has multiple code-point forms. Compatibility normalization can also change the appearance or distinctions of some text. Case folding is more extensive than lowercase for some languages.",
            "A deterministic text cleaner can be applied consistently without fitting. A vocabulary, frequency filter or learned token rule still needs to be built from the training population.",
        ),
        adapt=(
            (
                "Keep per-field rules",
                "Use known semantics to decide case, whitespace, accents, punctuation and empty-value handling.",
            ),
            (
                "Test collisions before rollout",
                "Compare raw-to-clean mappings and check representative records from every source and language.",
            ),
        ),
        pitfalls=(
            (
                "Cleaning every string with one rule",
                "Status labels and identifiers can need opposite policies.",
            ),
            (
                "Trusting an unexpected count drop",
                "Inspect which values merged and verify they really are equivalent.",
            ),
        ),
        exercise=(
            "Should you case-fold the value Open in a free-text note as well?",
            "Decide based on the task. For case-insensitive keyword matching it can help, while preserving case can matter for quoted text, codes and downstream analysis.",
        ),
        python=(
            "Clean statuses and check that the number of distinct labels changes from three to two.",
            """statuses = ["OPEN", " open ", "Closed"]
cleaned = [status.strip().casefold() for status in statuses]
print("Raw:", len(set(statuses)))
print("Cleaned:", len(set(cleaned)))
print(cleaned)""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Fewer status labels after approved normalization",
                    "Three distinct raw statuses become two cleaned levels.",
                    "3",
                    "−",
                    "2",
                    "=",
                    "1",
                ),
            ),
        ),
    ),
    "anomaly-eda-boundary": reviewed_lesson(
        question="When is an unusual-row score a finding, and when is it an evaluation?",
        meaning=(
            "An exploratory anomaly screen looks for unusual rows in the data you opened. A deployed detector learns a reference on training rows and uses the saved reference on new rows. These procedures can produce different flags for the same incoming observation.",
            "Identify which procedure generated the score. An EDA flag is evidence for inspection. To measure detection behaviour on new data, preserve the fit boundary and evaluate the resulting flags separately.",
        ),
        case=WorkedCase(
            "A high value becomes normal when it enters the reference",
            "For a small illustration, flag readings more than 25 units above the median. Training contains 9, 10, and 11. The incoming batch contains 50, 52 and 54.",
            ("Procedure", "Median used", "Upper threshold", "Incoming readings flagged"),
            (
                ("Fit on training, score incoming", "10", "35", "3"),
                ("Screen the pooled table", "30.5", "55.5", "0"),
            ),
            "The pooled exploratory screen includes future values when it sets its reference. The saved training rule would flag every new reading. Use the saved rule when evaluating how a detector behaves in deployment.",
        ),
        walkthrough=(
            (
                "Fit the reference without the incoming batch",
                "The three training values have median ten. Adding the 25-unit allowance gives an upper threshold of 35.",
            ),
            (
                "Compare with a pooled screen",
                "The two central values after pooling are 11 and 50. The pooled median is 30.5, so the cutoff rises to 55.5 and none of the incoming values crosses it.",
            ),
            (
                "Follow up on the meaning of a flag",
                "These counts reflect a reference rule. Check the acquisition process or labels to determine whether an alert is a fault, a regime change or ordinary variation.",
            ),
        ),
        why=(
            "Fitting on the rows you later call a holdout can absorb a genuine distribution change. A detector may appear quiet because the change redefines its normal range.",
            "Exploration is still useful for understanding the uploaded data. Keep its evidence distinct from claims about detection performance on future arrivals.",
        ),
        read=(
            (
                "Find the fitting population",
                "Check whether the score used a full table, a sample or frozen training data.",
            ),
            (
                "Read the score convention",
                "Confirm which direction is more unusual and which threshold rule produced the flags.",
            ),
            (
                "Check detection outcomes",
                "Where possible, evaluate labelled cases or audited alerts on an untouched period.",
            ),
        ),
        technical=(
            "This median rule illustrates the boundary and is not an isolation forest or another model. Fitted anomaly algorithms depend on estimator settings, reference data and score orientation.",
            "With an adaptive detector, recent data may legitimately update the reference. Keep update windows and evaluation windows distinct so you can reproduce what the detector knew at each prediction.",
        ),
        adapt=(
            (
                "Choose the reference window",
                "Record the training population and how it will be updated.",
            ),
            (
                "Save the detector and alert policy",
                "Score an untouched window before resetting any parameters. Inspect both unusual values and false alerts.",
            ),
        ),
        pitfalls=(
            (
                "Scoring test rows with a detector fitted to those same rows",
                "Fit on eligible training rows and score new rows without re-estimating.",
            ),
            (
                "Equating unusualness with a fault",
                "Review verified examples and operating regimes before assigning an outcome.",
            ),
        ),
        exercise=(
            "Three readings are flagged against the saved reference. Does that prove three faults?",
            "No. It shows a change relative to the reference. Use engineering records or later observations to determine what the change represents.",
        ),
        python=(
            "Compare a frozen reference with a pooled exploratory reference.",
            """from statistics import median

training = [9, 10, 11]
incoming = [50, 52, 54]
for name, reference in (("Frozen", training), ("Pooled", training + incoming)):
    cutoff = median(reference) + 25
    print(f"{name}: {cutoff:g}, flags {sum(value > cutoff for value in incoming)}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Pooled cutoff",
                    "The two middle values average to thirty point five. Then add twenty-five.",
                    fraction(row("11", "+", "50"), "2"),
                    "+",
                    "25",
                    "=",
                    "55.5",
                ),
            ),
        ),
    ),
    "custom-transforms": reviewed_lesson(
        question="Does this transform learn from data or use a fixed rule?",
        meaning=(
            "A custom transform changes how inputs are represented. A fixed transform can apply a known unit conversion independently to any row. A fitted transform estimates an artifact such as a center, category list or cutoff before use.",
            "For fitted transforms, separate the fit inputs from later rows. Reapply the saved artifact to validation, test and production data.",
        ),
        case=WorkedCase(
            "Store a baseline from training, then reuse it",
            "An analyst subtracts the mean training speed from every reading. Training contains 12 and 18. One future reading is 30.",
            ("Rows", "Reference", "Input readings", "Transformed readings"),
            (("Training", "15", "12, 18", "−3, 3"), ("Future", "15", "30", "15")),
            "The 15-unit reference is part of the fitted transform. A pooled center of 20 would reduce the future residual to 10 using information from the evaluation row.",
        ),
        walkthrough=(
            (
                "Fit the artifact",
                "Average the training readings to obtain 15. Save the reference together with the feature name and expected units.",
            ),
            (
                "Apply the stored rule",
                "Subtract 15 from each future value. The speed of 30 becomes 15 even when a different mix of rows arrives.",
            ),
            (
                "Verify replay",
                "Run the transform twice on a known row using the same artifact. Also test a missing or renamed speed field so errors are clear.",
            ),
        ),
        why=(
            "A transform can hide leakage because it looks like convenience code rather than model training. Any statistic estimated from evaluation rows can influence the model input.",
            "A persisted transform also needs enough information to reproduce it. A function name alone does not retain the fitted reference or its input contract.",
        ),
        read=(
            (
                "Identify fitted state",
                "Look for means, cutoffs, selected columns and learned vocabularies. Trace which rows contribute to each.",
            ),
            (
                "Inspect input and output schema",
                "Record names, units, dtypes and rows retained. Verify the same rules when applying the fitted artifact.",
            ),
        ),
        technical=(
            "A registered fitted transform needs a replayable artifact and a compatible transform implementation. For row-dependent features, verify what information is available when a single new observation is scored.",
            "If the workflow performs cross-validation, a fitted custom step belongs inside each fold. Serialized artifacts should be loaded only through the trusted workflow that produced them.",
        ),
        adapt=(
            (
                "Define the fit and apply parts",
                "Write down inputs the fit is allowed to see and exactly what it stores.",
            ),
            (
                "Test unseen data",
                "Use one known fixture and one malformed or unfamiliar input to check results and failure messages.",
            ),
        ),
        pitfalls=(
            (
                "Recomputing batch summary statistics during apply",
                "Reuse the fitted state when scoring future rows.",
            ),
            (
                "Relying on mutable external state",
                "Persist identifiers, values and configuration needed for repeatable transformation.",
            ),
        ),
        exercise=(
            "Should 30 get a different output if its scoring batch contains 40 as well?",
            "No. The saved centering rule uses 15 for every subsequent row.",
        ),
        python=(
            "Fit one training center and apply the same reference to future readings.",
            """from statistics import mean

center = mean([12, 18])
print("Stored center:", center)
print("Transformed:", [value - center for value in [30, 40]])""",
        ),
        worked_equations=(
            (
                equation(
                    "Fit the saved center",
                    "The mean of twelve and eighteen is fifteen.",
                    fraction(row("12", "+", "18"), "2"),
                    "=",
                    "15",
                ),
            ),
            (
                equation(
                    "Future measurement relative to center",
                    "Thirty minus fifteen is fifteen.",
                    "30",
                    "−",
                    "15",
                    "=",
                    "15",
                ),
            ),
        ),
    ),
    "feature-binning": reviewed_lesson(
        question="What information is kept when a numeric measurement becomes a bin?",
        meaning=(
            "Binning maps ranges of a numeric variable to categories. It can make a rule easier to explain or handle a nonlinear pattern. The result loses differences within each bin and can create abrupt changes at boundaries.",
            "Document how edges are chosen and how values equal to an edge are assigned. Freeze learned edges on training before transforming other partitions.",
        ),
        case=WorkedCase(
            "Keep the same duration bands on future visits",
            "A workflow uses fixed service bands starting at 15 and 30 minutes. A visit that reaches an edge moves into the higher band.",
            ("Visit duration", "Band", "Reason"),
            (
                ("14", "Short", "Below 15 minutes"),
                ("15", "Medium", "At the start of the middle band"),
                ("29", "Medium", "Below 30 minutes"),
                ("30", "Long", "At the start of the upper band"),
                ("65", "Long", "Upper band is open-ended"),
            ),
            "The two inclusive lower edges handle exact boundaries consistently. The long band retains a total count of long visits but does not distinguish a 30-minute visit from a 65-minute one.",
        ),
        walkthrough=(
            (
                "Choose an edge policy",
                "Assign values at each edge to the higher bin. Keep the last interval open for future extremes.",
            ),
            (
                "Check values on each side",
                "Fourteen is short and fifteen is medium. Twenty-nine is still medium, while thirty starts the long band.",
            ),
            (
                "Inspect the information lost",
                "If service risk rises across very long visits, a single long bin may hide that gradient. Compare the binned feature with the original number on held-out data.",
            ),
        ),
        why=(
            "Binning can make changes around an agreed operational threshold visible. It can also smooth away variation that an analyst needs to see.",
            "Relearning bins on evaluation data changes what a category means. A fixed band should describe the same duration in both training and test.",
        ),
        read=(
            (
                "Check observed counts by bin",
                "Look for sparse or empty bands and whether future values have a defined location.",
            ),
            (
                "Check the boundary cases",
                "Test a value immediately below, exactly at and above each cut.",
            ),
        ),
        technical=(
            "Quantile edges aim for roughly equal representation in training. Ties can make proposed edges identical. Uniform-width bins preserve range differences but may produce sparse bins in a skewed distribution.",
            "A numeric bin code is an ordering, but code distance need not represent duration distance. Use a categorical encoding if that assumption would mislead the estimator.",
        ),
        adapt=(
            (
                "Choose the purpose first",
                "Use service bands for operational thresholds or learn edges on training for a modelling comparison.",
            ),
            (
                "Handle unknown values deliberately",
                "Keep missing values and out-of-range cases visible and test them before deployment.",
            ),
        ),
        pitfalls=(
            (
                "Letting each partition define its own quantiles",
                "Fit boundaries once in the training partition and apply them elsewhere.",
            ),
            (
                "Treating the bin number as an exact measurement",
                "Retain raw values for diagnostics and test whether the lost variation matters.",
            ),
        ),
        exercise=(
            "If the policy changes to include 30 minutes in the medium band, which example row changes?",
            "The 30-minute row moves from long to medium. Document the change and compare affected decisions at the changed boundary.",
        ),
        python=(
            "Assign all five readings using a right-side search on the fixed edges.",
            """from bisect import bisect_right

edges = [15, 30]
bands = ["short", "medium", "long"]
for duration in (14, 15, 29, 30, 65):
    print(duration, bands[bisect_right(edges, duration)])""",
        ),
        equations=(
            equation(
                "Middle band",
                "At least fifteen minutes and strictly less than thirty minutes.",
                "15",
                "≤",
                "t",
                "<",
                "30",
            ),
        ),
    ),
    "encoding-imputation-scaling": reviewed_lesson(
        question="Why does the order of preprocessing steps change the model input?",
        meaning=(
            "Preprocessing combines steps with different inputs and outputs. Numeric imputation creates complete values for a scaler. Categorical imputation or a missing category gives an encoder a defined input.",
            "Fit each step in the order used by the model. A later fit sees the earlier step's transformed training values, so reversing two steps can change the learned parameters.",
        ),
        case=WorkedCase(
            "Filling a gap changes the scale learned from training",
            "A numeric training feature has 0, 4 and one missing value. Impute with the median, then standardize with a population standard deviation. The first evaluation reading is 8.",
            ("Step", "Training evidence", "Saved value"),
            (
                ("Median fill", "0 and 4", "2"),
                ("Center after fill", "0, 4 and 2", "2"),
                ("Scale after fill", "0, 4 and 2", "About 1.633"),
            ),
            "The transformed evaluation reading is about 3.67 after the intended pipeline. Fitting scale on only the observed values would use a standard deviation of two and give a different result.",
        ),
        walkthrough=(
            (
                "Fit the fill value",
                "The observed training center is two. Fill the missing training value with two.",
            ),
            (
                "Fit on the actual training representation",
                "The squared deviations are four, four and zero. Average all three and take the square root to obtain approximately 1.633.",
            ),
            (
                "Apply the frozen sequence",
                "The evaluation reading has no missing value. Subtract the stored center, then divide by the saved scale. Do not update either statistic from the evaluation set.",
            ),
        ),
        why=(
            "Fitting steps against different representations can create training and serving differences even when both scripts list the same operations.",
            "Saving the whole pipeline clarifies which columns were transformed, in what order and using which fitted settings. It also makes leakage inside cross-validation easier to prevent.",
        ),
        read=(
            (
                "Trace one row through each step",
                "Record the raw value, imputed value and transformed value. Do the same for a category.",
            ),
            (
                "Check where fitting happened",
                "Ensure every fitted step saw only the allowed training partition.",
            ),
            (
                "Compare the feature schema",
                "Check order, width and treatment of unknown or missing fields against the trained model.",
            ),
        ),
        technical=(
            "Median imputation can reduce variance because filled observations sit near the center. The example uses a population variance convention and an imputed center equal to the observed center.",
            "Keep numeric and categorical paths explicit. Some choices, such as centering a sparse one-hot matrix, can force a dense materialization or be incompatible with the estimator.",
        ),
        adapt=(
            (
                "Group features by input type",
                "Set the fill and encoding rules per feature family, fit the pipeline inside training, and inspect actual transformed features.",
            ),
            (
                "Add boundary fixtures",
                "Test missing numeric input, missing categories and new labels with the saved recipe.",
            ),
        ),
        pitfalls=(
            (
                "Learning fill or scale from the full dataset",
                "Fit within each training fold so evaluation rows do not change the transformation.",
            ),
            (
                "Reordering steps during deployment",
                "Load and apply the fitted pipeline in the same order.",
            ),
        ),
        exercise=(
            "What scale would be fit if the missing training value were ignored instead of imputed first?",
            "The two observed values are two units from their center, so the population standard deviation is two rather than about 1.633.",
        ),
        python=(
            "Fit a median imputer followed by a scaler and transform the evaluation reading.",
            """from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
pipe.fit([[0.0], [4.0], [float("nan")]])
print(f"Transformed: {pipe.transform([[8.0]])[0, 0]:.2f}")""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Apply the training scale",
                    "Six divided by the square root of eight thirds is about three point six seven.",
                    fraction("6", root(fraction("8", "3"))),
                    "≈",
                    "3.67",
                ),
            ),
        ),
    ),
    "normality-screens": reviewed_lesson(
        question="Which distribution are you checking, and what decision depends on it?",
        meaning=(
            "A normality screen asks whether observed values resemble a particular bell-shaped distribution. Start by deciding what needs that assumption. For a regression uncertainty calculation, the relevant question may concern residuals rather than each input feature.",
            "Use plots and context alongside a test. A small sample offers little evidence about a tail. A large sample can detect departures too small to change the analysis you care about.",
        ),
        case=WorkedCase(
            "A symmetric residual sample can still have a pile-up",
            "A small held-out review gives the observed residual counts below. Both sets are centered at zero and symmetric, but the second set has more zero readings.",
            ("Residual set", "Values", "Mean", "Exactly zero"),
            (("A", "−3, −2, 0, 2, 3", "0", "1 of 5"), ("B", "−5, 0, 0, 0, 5", "0", "3 of 5")),
            "The shared mean and symmetry cannot explain the extra zeros or long tails in B. Investigate rounding or the underlying process. Neither five-value sample can establish normality.",
        ),
        walkthrough=(
            (
                "Check what the center says",
                "Both lists sum to zero, so the mean provides no way to distinguish their shapes.",
            ),
            (
                "Inspect the distribution",
                "Three of five B residuals are zero, and the extremes sit five units away. An empirical quantile plot or sorted values shows what an average misses.",
            ),
            (
                "Connect to the intended method",
                "If you need prediction intervals, measure their held-out coverage. If you are just comparing prediction errors, read the applicable error metric and its uncertainty.",
            ),
        ),
        why=(
            "Testing normality on a raw input can lead to unnecessary transformations. Some estimators make no assumption about the input's marginal distribution.",
            "Heavy-tailed or dependent residuals can affect interval coverage. Check whether the departure matters to the downstream inference.",
        ),
        read=(
            (
                "Use the intended quantity",
                "Choose residuals, grouped errors or inputs according to the method's assumption.",
            ),
            (
                "Read the screen with plots",
                "Check skew, tail departures, ties and the number of observations. A Q–Q plot compares empirical quantiles with a reference.",
            ),
        ),
        technical=(
            "A normality test p-value depends on the test's null, sample size and observation assumptions. Failure to reject that null does not validate a fitted model or prove that unseen tails are normal.",
            "Residual variation can differ by fitted value or group. A pooled normal-looking histogram can conceal conditional structure or time dependence. Inspect both.",
        ),
        adapt=(
            (
                "Name the planned inference",
                "Identify the assumptions that actually matter and the subset of observations used to check them.",
            ),
            (
                "Check the result that users rely on",
                "Review interval coverage, robust summaries or an appropriate alternative model on held-out data.",
            ),
        ),
        pitfalls=(
            (
                "Transforming every nonnormal input",
                "Base each change on the estimator and the consequences of the distribution, then validate.",
            ),
            (
                "Treating a small p-value as the size of the departure",
                "Read the plotted deviation and the practical effect on results.",
            ),
        ),
        exercise=(
            "Does a zero mean prove the residuals are normal?",
            "No. It only describes the center. Check the shape, spread, tails and the assumptions needed for your analysis.",
        ),
        python=(
            "Compare means and exact-zero counts for the two residual sets.",
            """from statistics import mean

samples = {"A": [-3, -2, 0, 2, 3], "B": [-5, 0, 0, 0, 5]}
for name, residuals in samples.items():
    print(f"{name}: mean {mean(residuals):g}, zeros {residuals.count(0)}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Zero observations in sample B",
                    "Three zeros among five residuals make sixty percent.",
                    fraction("3", "5"),
                    "=",
                    "60%",
                ),
            ),
        ),
    ),
    "outlier-handling": reviewed_lesson(
        question="What should happen after a value has been flagged?",
        meaning=(
            "A flag asks you to review a value. Correct a confirmed measurement error when the true value is known. Keep or model a legitimate rare event if it belongs in the prediction task.",
            "Clipping keeps the row and changes its value. Dropping removes the row and potentially its outcome. Compare the effects before choosing between them.",
        ),
        case=WorkedCase(
            "Clipping cuts the extreme without removing its row",
            "The measurements are 10, 12, 20 and 120. An illustrative upper cap of 40 was fixed before evaluating these records. The 120 reading is unknown until checked at the source.",
            ("Policy", "Rows used", "Values used", "Mean"),
            (
                ("Retain", "4", "10, 12, 20, 120", "40.5"),
                ("Cap at 40", "4", "10, 12, 20, 40", "20.5"),
                ("Drop flagged row", "3", "10, 12, 20", "14"),
            ),
            "The summary changes under every policy. Preserve the original value for review. If the large reading is a genuine example the model needs, clipping or dropping it can hide relevant behavior.",
        ),
        walkthrough=(
            (
                "Reconcile the original summary",
                "The measurements sum to 162. Dividing by four gives the original mean of 40.5.",
            ),
            (
                "Apply the two interventions",
                "Capping deducts 80 from the sum while preserving four rows. Dropping deducts 120 and changes the denominator to three.",
            ),
            (
                "Review the decision consequence",
                "Check whether the flagged case contains a valid fault or severe event. Evaluate any trained treatment on a later period that includes such cases.",
            ),
        ),
        why=(
            "Rare events may be what a model exists to detect. A policy based only on the training summary can remove important examples.",
            "Dropping also changes the population described by model metrics. Report the number and kinds of excluded cases so the evaluation remains interpretable.",
        ),
        read=(
            (
                "Trace the evidence",
                "Verify units, acquisition limits and neighbouring observations before choosing an intervention.",
            ),
            (
                "Compare both value and coverage",
                "Read counts, distributions and outcome rates before and after a treatment.",
            ),
        ),
        technical=(
            "Clipping introduces a point mass at the threshold. Dropping can bias estimates by excluding specific parts of the outcome or feature distribution. Consider robust estimators when the problem is sensitivity to influence rather than confirmed data corruption.",
            "Estimate learned cutoffs on training data. Save the rule and inspect how often future values trigger it.",
        ),
        adapt=(
            (
                "Define treatment per feature",
                "Separate impossible values, confirmed errors and real extremes. Retain raw and treated values where appropriate.",
            ),
            (
                "Validate the resulting model",
                "Compare error by operating regime on an untouched evaluation set and report exclusions.",
            ),
        ),
        pitfalls=(
            (
                "One rule for all tails",
                "Use domain evidence, especially where one tail represents a meaningful event.",
            ),
            (
                "Silently removing rows from evaluation",
                "Report which examples were excluded and why.",
            ),
        ),
        exercise=(
            "If a source log proves the 120 reading should have been 12, which of the three policies matches the evidence?",
            "None. Correct the measurement to 12, retain the original for audit and recalculate the result.",
        ),
        python=(
            "Compare summary means after retaining, clipping and dropping the flagged reading.",
            """from statistics import mean

values = [10, 12, 20, 120]
print(f"Keep: {mean(values):g}")
print(f"Cap: {mean(min(value, 40) for value in values):g}")
print(f"Drop: {mean(value for value in values if value <= 40):g}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Mean after capping",
                    "Eighty-two divided by four gives twenty point five.",
                    fraction("82", "4"),
                    "=",
                    "20.5",
                ),
                equation(
                    "Mean after dropping",
                    "Forty-two divided by three gives fourteen.",
                    fraction("42", "3"),
                    "=",
                    "14",
                ),
            ),
        ),
    ),
    "text-features": reviewed_lesson(
        question="What happens to words the model never saw in training?",
        meaning=(
            "A text vectorizer turns a document into a fixed set of numeric inputs. A count vectorizer records token counts. TF–IDF can reduce the influence of broadly common tokens. A hashing vectorizer uses fixed positions without a learned word list.",
            "Fit any vocabulary and document-frequency statistics on training text. Reuse the transformation on new text so the columns have the same meaning.",
        ),
        case=WorkedCase(
            "The word leak arrives after vocabulary fitting",
            "Train a count vectorizer on the phrases pump seal and pump alarm. Its ordered vocabulary is alarm, pump, seal. Inspect how it represents two new reports.",
            ("Report", "alarm count", "pump count", "seal count"),
            (
                ("Training · pump seal", "0", "1", "1"),
                ("Training · pump alarm", "1", "1", "0"),
                ("New · leak pump", "0", "1", "0"),
                ("New · leak", "0", "0", "0"),
            ),
            "Leak has no trained column. A document containing only that unseen term becomes an all-zero vector, so track empty encodings before trusting the downstream prediction.",
        ),
        walkthrough=(
            (
                "Fit the training vocabulary",
                "Each of the three tokens gets one fixed output position. Counts for each training report are written in that order.",
            ),
            (
                "Transform the new text",
                "Leak is absent from the saved vocabulary. Pump remains a known feature, so leak pump still has one nonzero entry.",
            ),
            (
                "Inspect an empty encoding",
                "The report containing only leak has no known token. The model can use its intercept or other inputs, but these text features supply no evidence for that report.",
            ),
        ),
        why=(
            "Building a vocabulary over all partitions can leak the terms and document frequencies seen during evaluation. Keeping it inside training makes the check more representative.",
            "A changing vocabulary can reduce text coverage over time even while shape and dtype stay valid. Track that change at scoring.",
        ),
        read=(
            (
                "Inspect representative tokens",
                "Check the effect of lowercase, token boundaries and vocabulary filtering.",
            ),
            (
                "Measure coverage and shape",
                "Review the fraction of documents with zero recognized terms and the width and density of the matrix.",
            ),
        ),
        technical=(
            "Count and TF–IDF feature positions depend on a fitted vocabulary. A hashing vectorizer keeps width fixed but allows collisions and normally cannot trace one column to a unique token.",
            "Tokenization and document frequency affect comparisons across languages and sources. Keep all fitted steps inside the validation fold and test sparse compatibility.",
        ),
        adapt=(
            (
                "Choose a text field available at prediction time",
                "Exclude notes written after the outcome and protect any sensitive content according to the data policy.",
            ),
            (
                "Test the fitted representation",
                "Include a familiar report, an unfamiliar term and a blank report. Track their transformed shape and recognized tokens.",
            ),
        ),
        pitfalls=(
            (
                "Refitting on the new document batch",
                "This changes the feature columns and can invalidate the trained estimator.",
            ),
            (
                "Treating unrecognized text as meaningful zeros",
                "A fitted zero-count vector says nothing about words outside the vocabulary.",
            ),
        ),
        exercise=(
            "Would fitting again with leak in the batch fix this without changing the model?",
            "It can add a feature the trained model never saw. Refresh and validate the vectorizer and model together when needed.",
        ),
        python=(
            "Fit a small vocabulary and inspect two new reports.",
            """from sklearn.feature_extraction.text import CountVectorizer

vectorizer = CountVectorizer().fit(["pump seal", "pump alarm"])
print(vectorizer.get_feature_names_out().tolist())
print(vectorizer.transform(["leak pump", "leak"]).toarray().tolist())""",
        ),
    ),
}
