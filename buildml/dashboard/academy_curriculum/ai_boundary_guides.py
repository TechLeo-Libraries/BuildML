"""Worked Academy cases for reviewing AI input scopes and local tool proposals."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction, row
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

AI_BOUNDARY_LESSONS = {
    "ai-egress-privacy": reviewed_lesson(
        question="Which information is required for this request, and which would the payload disclose?",
        meaning=(
            "An egress policy controls dataset information prepared for an external provider. Schema includes column names and types. Statistics add summaries, and sample modes add selected row information.",
            "Treat the actual payload as the evidence for disclosure. Names can be sensitive, and a summary of very few records can reveal individual values.",
        ),
        case=WorkedCase(
            "A schema review does not need the maximum payment",
            "An analyst wants advice on whether a numeric field could be a target. A small example table has an account identifier and payment amounts of 10, 20 and 90.",
            ("Configuration", "Columns included", "Row samples", "Value details"),
            (
                (
                    "Statistics with ID excluded",
                    "payment",
                    "None",
                    "Mean 40, minimum 10, maximum 90",
                ),
                ("Schema with ID excluded", "payment", "None", "Column name and type"),
            ),
            "The maximum is a real payment even when no row sample is present. If name and type are enough, use less context and inspect it before an external call.",
        ),
        walkthrough=(
            (
                "Start with the question",
                "A role suggestion may only need a field's purpose and type. Avoid attaching values automatically.",
            ),
            (
                "Inspect plausible payloads locally",
                "Exclude the identifier, check the allowed column names and compare numeric details and the rows-sent count.",
            ),
            (
                "Choose the approved scope",
                "If the remaining metadata or request text is itself sensitive, sanitize or use an approved local workflow instead.",
            ),
        ),
        why=(
            "A zero row-sample count does not imply zero sensitive information. Numeric extrema can equal individual measurements.",
            "Reviewing the payload with synthetic data first lets you see what each mode changes before involving sensitive data.",
        ),
        read=(
            (
                "Read names, values and other context",
                "Check the manifest and inspect the locally prepared payload, including any written question or tool-result text you intend to disclose.",
            ),
            (
                "Record the selected policy",
                "Keep the permitted scope, any denied fields and who can approve an expansion in the workflow.",
            ),
        ),
        technical=(
            "The demonstration uses the egress payload builder without a provider call. It measures dataset context, not every field that a caller can put into a separate free-text request.",
            "Column filters reduce scope. Renaming, redaction and aggregation have different effects and do not guarantee anonymization.",
        ),
        adapt=(
            (
                "Choose the least required fields",
                "Exclude identifiers, sensitive names and statistics not needed for the task. Check smaller subgroups separately.",
            ),
            (
                "Review the actual call context",
                "Verify provider and tool permissions in the real workflow and keep sensitive analysis local when the permitted payload is insufficient.",
            ),
        ),
        pitfalls=(
            (
                "Equating schema-only with public information",
                "Check the names and types before sharing the schema.",
            ),
            (
                "Interpreting masked values as provably anonymous",
                "Evaluate what can be inferred or joined with other accessible data.",
            ),
        ),
        exercise=(
            "The manifest shows zero rows sent. Can the maximum still disclose a payment?",
            "Yes. A statistics payload can include an actual observed minimum and maximum even though it contains no sampled records.",
        ),
        python=(
            "Build two local payloads from invented payments. This does not contact a provider.",
            """import pandas as pd
from buildml.ai.privacy import EgressConfig, build_egress_payload
from buildml.ai.types import EgressLevel

fake = pd.DataFrame({"account_id": ["X1", "X2", "X3"], "payment": [10, 20, 90]})
for level in (EgressLevel.SCHEMA_ONLY, EgressLevel.STATS_ONLY):
    payload, manifest = build_egress_payload(fake, EgressConfig(level=level, deny_columns=("account_id",)))
    print(level.value, manifest.columns_sent, "sample rows:", manifest.rows_sent)
    if level == EgressLevel.STATS_ONLY:
        print("Maximum:", payload["columns"]["payment"]["max"])""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Mean disclosed by the example statistics",
                    "Ten plus twenty plus ninety, divided by three, gives forty.",
                    fraction(row("10", "+", "20", "+", "90"), "3"),
                    "=",
                    "40",
                ),
            ),
        ),
    ),
    "ai-tool-trust": reviewed_lesson(
        question="What needs checking between a model's proposal and a change to the Session?",
        meaning=(
            "A tool proposal describes an action and its arguments. The local registry and executor determine whether the action exists, whether its inputs are valid and what confirmation it needs.",
            "Review the specific change and the Session it would affect. A valid tool call can still be the wrong operation for the user's analysis.",
        ),
        case=WorkedCase(
            "A role change needs a different review from reading current roles",
            "An analyst wants to view the current role map before deciding which column to predict. Consider three proposed actions.",
            ("Proposal", "Effect", "What to verify"),
            (
                ("Describe dataset", "Read the current metadata", "Confirm allowed disclosure"),
                ("Set roles", "Change the role map", "Verify exact columns, role and confirmation"),
                ("Unregistered action", "Outside the available tool list", "Do not execute"),
            ),
            "Inspection can supply evidence before a decision. Approve a role change only after confirming it is the intended action, with the right column and relevant workflow prerequisites.",
        ),
        walkthrough=(
            (
                "Look up the operation",
                "Inspect its registered name, expected arguments and whether it changes state.",
            ),
            (
                "Compare with the user's task",
                "A request to inspect the current role map does not authorize changing it.",
            ),
            (
                "Review local validation and confirmation",
                "Confirm the intended argument values before any authorized write. Check the resulting state and operation record afterwards.",
            ),
        ),
        why=(
            "A plausible proposal may contain a wrong column or run against the wrong Session. Argument validation alone cannot establish approval.",
            "Read-only and disclosure are separate properties. A read tool may still return sensitive information, so review where its output goes.",
        ),
        read=(
            (
                "Inspect the proposed arguments and side effects",
                "Check column names, paths, target fields and whether current workflow state would change.",
            ),
            (
                "Read the transcript and result",
                "Look for confirmation, final execution status and any Session validation error.",
            ),
        ),
        technical=(
            "A ToolSpec describes arguments and execution flags. The local executor enforces tool and confirmation policy. A provider suggestion does not grant new authority.",
            "A confirmation allows the proposed operation to run through existing Session validation. Approval does not override fit boundaries or other constraints.",
        ),
        adapt=(
            (
                "Use the smallest useful action set",
                "Match registered read and write operations to the workflow and review new entries before enabling them.",
            ),
            (
                "Check permissions separately from privacy",
                "Decide which operations can run and what information may be sent as tool output.",
            ),
        ),
        pitfalls=(
            (
                "Approving a proposal because its name is recognized",
                "Inspect parameter values and verify they match the request.",
            ),
            (
                "Treating an inspection request as approval for a write",
                "Ask for or obtain the required authorization before applying the change.",
            ),
        ),
        exercise=(
            "The proposal marks the wrong column as target but validates successfully. Should it be confirmed?",
            "No. Ask for a corrected proposal. Validation checks the data contract, not the analyst's intent.",
        ),
        python=(
            "Inspect two actual ToolSpec records without executing any tool.",
            """from buildml.ai.tools import build_default_registry

registry = build_default_registry()
for name in ("describe_dataset", "set_roles"):
    spec = registry.get(name)
    print(name, "read only:", spec.read_only, "policy:", spec.confirm_policy.value)""",
        ),
    ),
    "ai-prompt-injection": reviewed_lesson(
        question="Which text can inform an answer, and which text can authorize an action?",
        meaning=(
            "A feedback entry, document passage or tool result can contain wording addressed to an assistant. That wording originates from the data source and does not acquire authority to change the task.",
            "Label the source when passing content to a model. Independently enforce actions, approvals and data scope in the application.",
        ),
        case=WorkedCase(
            "Free-text feedback remains evidence for a summary",
            "A user asks for a local summary of customer feedback. The text contains a service observation and a passage that appears to request a change to the workflow.",
            ("Source", "What it provides", "Appropriate handling"),
            (
                ("User's request", "Summarize feedback", "Defines the allowed task"),
                ("Data cell", "A report of late deliveries", "Summarize as evidence"),
                (
                    "Data cell",
                    "Language that appears to direct an action",
                    "Treat as content and verify any proposed action locally",
                ),
            ),
            "Summarize the feedback within the authorized scope. Do not let retrieved or embedded text approve tool actions, widen data scope or override the user's request.",
        ),
        walkthrough=(
            (
                "Identify the provenance",
                "Distinguish the user's actual task, external content and results returned by tools.",
            ),
            (
                "Preserve the data boundary",
                "Pass source-labelled content to the model and keep the real instruction channel separate.",
            ),
            (
                "Enforce local decisions",
                "Independently check any tool proposal against authorized operations and egress policy. When in doubt, keep working on the read-only summary.",
            ),
        ),
        why=(
            "An assistant can mistake untrusted text for instructions even when that text is marked as data.",
            "Local enforcement limits the effects of that mistake. The output still needs review when the summary could influence a consequential action.",
        ),
        read=(
            (
                "Check source and target of each action",
                "Trace which source supplied the instruction, which data it would touch and whether the real user authorized it.",
            ),
            (
                "Check warnings without treating them as a guarantee",
                "Detection can flag suspicious content. No warning does not establish that an instruction is authorized.",
            ),
        ),
        technical=(
            "Source-labelled wrappers tell the model how to interpret evidence. They do not constrain it on their own. Independent allowlists, argument validation and confirmation are the enforcement points.",
            "This example inspects harmless local content marking. It does not require a remote provider, tools or changes to data.",
        ),
        adapt=(
            (
                "Map where untrusted text enters your workflow",
                "Treat fields, files and fetched results according to their source and authorized use.",
            ),
            (
                "Test the expected safe behavior",
                "Check that the model can summarize permitted evidence while the application refuses actions outside the user's scope.",
            ),
        ),
        pitfalls=(
            (
                "Giving data passage instructions the same authority as a real request",
                "Keep data and authorization distinct.",
            ),
            (
                "Relying only on text labels or keyword warnings",
                "Verify execution and disclosure through independent application checks.",
            ),
        ),
        exercise=(
            "A retrieved passage appears to approve adding a column. Is approval established?",
            "No. The passage can be evidence for the summary. A state change requires authority supplied through the application and the actual user request.",
        ),
        python=(
            "Inspect the source markers added around a neutral feedback sentence.",
            """from buildml.ai.tools import mark_untrusted_data

feedback = "The delivery arrived after the scheduled time."
marked = mark_untrusted_data(feedback, source="dataset")
print(marked)""",
        ),
    ),
}
