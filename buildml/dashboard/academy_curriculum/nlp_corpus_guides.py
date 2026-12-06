"""Worked Academy cases for descriptive analyses of text corpora."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

NLP_CORPUS_LESSONS = {
    "nlp-topic-models": reviewed_lesson(
        question="What does a topic's list of terms let you say about the corpus?",
        meaning=(
            "A topic model learns patterns of words across documents. Its topics are weighted term patterns and each document may load on one or several of them.",
            "A descriptive topic name is a reader's interpretation. Inspect representative documents and note where a short label fails to capture the variation.",
        ),
        case=WorkedCase(
            "A topic about delivery may also include checkout complaints",
            "A text analyst reads a fitted component with prominent terms delivery, address and late. Three documents have weights 0.80, 0.70 and 0.65 for that component.",
            ("Document", "Topic weight", "Observed content"),
            (
                ("A", "0.80", "Parcel delivered late"),
                ("B", "0.70", "Delivery address could not be edited at checkout"),
                ("C", "0.65", "Late notification after an address change"),
            ),
            "Delivery issues is a plausible label. It does not make all three documents examples of the same cause or of delayed shipping.",
        ),
        walkthrough=(
            (
                "Read several high-weight terms together",
                "The recurring words point toward a shared subject but do not specify a single issue.",
            ),
            (
                "Inspect high- and medium-weight documents",
                "B concerns an address change and C concerns a notification. Check whether the topic is useful at that level of specificity.",
            ),
            (
                "Check stability and use",
                "Fit alternative seeds or topic counts on development data and inspect whether the topic distinctions are consistent.",
            ),
        ),
        why=(
            "A convenient topic label can be mistaken for a verified class or a complete description of a document.",
            "Reviewing examples reduces the chance of drawing decisions from lexical overlap unrelated to the intended issue.",
        ),
        read=(
            (
                "Read ranked terms and representative documents",
                "Check whether common words, templates or named entities dominate.",
            ),
            (
                "Read the chosen topic representation",
                "Confirm method, topic count and whether document weights are normalized in this path.",
            ),
        ),
        technical=(
            "LDA and NMF assign term patterns by different objectives. Their weights are not interchangeable and a component number has no invariant meaning across refits.",
            "Compare vocabulary restrictions, fits and reference texts when looking for a stable pattern. A named topic does not establish a labelled detection metric.",
        ),
        adapt=(
            (
                "Use language and terminology checks before topic fitting",
                "Confirm tokenization and recurring templates do not dominate the learned representation.",
            ),
            (
                "Review the number of topics and useful detail",
                "Choose enough variety to represent distinct needs without reading every unstable small component as a theme.",
            ),
        ),
        pitfalls=(
            (
                "Reporting topics as verified classes",
                "Use representative evidence and label names as descriptive summaries.",
            ),
            (
                "Assuming topic numbers match across fits",
                "Align on terms and document support before comparing.",
            ),
        ),
        exercise=(
            "If two high-weight documents mention late payments and late deliveries, what should you inspect?",
            "Inspect other top terms and sample documents. A common word may be joining distinct themes in the same component.",
        ),
        python=(
            "Order the illustrative documents for manual review.",
            """weight = {"A": .8, "B": .7, "C": .65}
print("Review order:", sorted(weight, key=weight.get, reverse=True))
print("Documents above .7:", [doc for doc, score in weight.items() if score > .7])""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Weight difference in the example",
                    "Zero point eight minus zero point six five is zero point one five.",
                    "0.80",
                    "−",
                    "0.65",
                    "=",
                    "0.15",
                ),
            ),
        ),
    ),
    "nlp-keyphrases-vs-topics": reviewed_lesson(
        question="Do you need to describe one document or a common pattern across the corpus?",
        meaning=(
            "Keyphrase extraction ranks noteworthy terms or phrases for a document or a set of texts. A topic model learns recurring term patterns across the corpus.",
            "A highly ranked phrase in one document can be distinctive without representing a shared topic. Evaluate each output with the question it is meant to answer.",
        ),
        case=WorkedCase(
            "A specific phrase is important once and a broader issue recurs",
            "Three service reports mention a delivery issue. Only one discusses a postcode validation form. The analyst wants an individual summary and a corpus-level view.",
            ("View", "Evidence", "Candidate description"),
            (
                (
                    "Individual document",
                    "Postcode validation form appears in one detailed report",
                    "postcode validation",
                ),
                (
                    "Across reports",
                    "Delivery and address terms appear widely",
                    "Delivery and address issues",
                ),
            ),
            "The specific phrase helps locate the individual report. The recurring topic helps describe the collection. Neither is automatically a verified class label.",
        ),
        walkthrough=(
            (
                "Identify the unit of the question",
                "Read one document for local evidence and the collection for patterns that recur across documents.",
            ),
            (
                "Inspect ranked phrases and support",
                "A rare phrase can have high prominence in one document even with little corpus support.",
            ),
            (
                "Name topics from representative documents",
                "Check recurring terms and examples together before assigning a broad description.",
            ),
        ),
        why=(
            "Collapsing a corpus into its most frequent words can hide rare but actionable document details.",
            "Treating every interesting phrase as a topic can inflate perceived prevalence and distort prioritization.",
        ),
        read=(
            (
                "Read whether scores are per-document or corpus-level",
                "Check the method and what it weights, such as rarity, phrase patterns or word co-occurrence.",
            ),
            (
                "Read occurrence support",
                "Verify how many documents share the signal and how it varies by source.",
            ),
        ),
        technical=(
            "TF–IDF, RAKE and TextRank rank content differently. A topic model instead assigns documents and terms to latent patterns under its training objective.",
            "Unsupervised outputs need independent judgments for classification-style precision or recall claims.",
        ),
        adapt=(
            (
                "Set the intended granularity",
                "Use per-document phrases for inspection and repeated patterns for corpus organization.",
            ),
            (
                "Review high-ranked results with readers",
                "Check whether the outputs are interpretable in the real language and domain.",
            ),
        ),
        pitfalls=(
            (
                "Counting a rare keyphrase as evidence of a common issue",
                "Check document-level support before describing prevalence.",
            ),
            (
                "Using one top word to label an entire topic",
                "Read representative documents and other weighted terms.",
            ),
        ),
        exercise=(
            "If a phrase appears in only one report but identifies the report precisely, is its narrow scope a failure?",
            "No. A keyphrase can be useful for that document. It should not be reported as a widespread theme without more evidence.",
        ),
        python=(
            "Measure the support of the terms across these example documents.",
            """reports = [{"delivery", "address", "postcode validation"}, {"delivery", "address"}, {"delivery"}]
for phrase in ("delivery", "postcode validation"):
    count = sum(phrase in report for report in reports)
    unit = "document" if count == 1 else "documents"
    print(f"{phrase}: {count} {unit}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Document support for the specific phrase",
                    "One of the three reports contains the phrase.",
                    fraction("1", "3"),
                ),
            ),
        ),
    ),
    "nlp-lexicon-sentiment": reviewed_lesson(
        question="Does a neutral score reflect neutral opinion or no recognizable words?",
        meaning=(
            "Lexicon sentiment assigns valence from a word list and adjusts for patterns such as negation and intensifiers. It can score text without training labels.",
            "Read both the score and matched-term count. An unrecognized text can receive the same neutral label as a text with balancing positive and negative evidence.",
        ),
        case=WorkedCase(
            "Unrecognized domain jargon and explicit negation require different readings",
            "Compare three messages under the built-in English lexicon. Consider the status phrase “brindle sprocket offset” as domain jargon.",
            ("Text", "Term matches", "How to read it"),
            (
                ("good", "A known term", "Positive lexicon evidence"),
                ("not good", "A known term under negation", "Negative lexicon evidence"),
                ("brindle sprocket offset", "None", "Undetected sentiment"),
            ),
            "Inspect unmatched cases before treating neutral as verified. Confirm that the language and terminology suit the lexicon.",
        ),
        walkthrough=(
            ("Identify lexical coverage", "Check the matched term count for each message."),
            (
                "Check local modifier rules",
                "The preceding negator changes the known word's direction in this example.",
            ),
            (
                "Measure usefulness on real text",
                "Sample unmatched and neutral cases and compare projected labels with independent review or meaningful task outcomes.",
            ),
        ),
        why=(
            "A neutral share can hide poor language support or unfamiliar vocabulary.",
            "Transparent rules allow a reader to inspect a surprising result. They can still miss sarcasm, context or language-specific meanings.",
        ),
        read=(
            (
                "Read scores alongside term coverage",
                "Compare neutral results with and without matches and check the configured threshold.",
            ),
            (
                "Check source and language",
                "Review how support varies across channels, languages and jargon before using group comparisons.",
            ),
        ),
        technical=(
            "The shipped scorer adjusts matched valences using nearby modifiers and produces a bounded compound score. Its categories depend on the threshold and rule implementation.",
            "The score is not a confidence probability. There may be little evidence for texts with unmatched content.",
        ),
        adapt=(
            (
                "Build a reviewed sample of messages",
                "Include language and domain examples, negation and mixed or ambiguous cases.",
            ),
            (
                "Choose a suitable baseline and compare",
                "Use enough human-reviewed cases to assess whether changes to the lexicon or model help the intended task.",
            ),
        ),
        pitfalls=(
            (
                "Reporting unmatched texts as measured neutral attitudes",
                "Report the matched-term support and investigate poor coverage.",
            ),
            (
                "Ignoring modifiers during normalization",
                "Preserve words and punctuation relevant to the chosen sentiment rules.",
            ),
        ),
        exercise=(
            "Two comments both receive neutral labels, and only one has a match. Can they be interpreted the same way?",
            "No. Review the unmatched comment separately because this scorer found no lexical evidence for it.",
        ),
        python=(
            "Inspect the label and lexical coverage for three short messages.",
            """from buildml.nlp.sentiment import score_document

for text in ("good", "not good", "brindle sprocket offset"):
    _, label, matched = score_document(text)
    print(f"{text}: {label}, {matched} matched")""",
        ),
    ),
    "nlp-rule-vs-statistical-ner": reviewed_lesson(
        question="Which entity errors matter when extracting mentions from raw text?",
        meaning=(
            "A rule extractor finds patterns or listed phrases. A trained entity model can also use the surrounding text to predict names and types that do not match a known pattern.",
            "Do not assume one method always has higher precision or recall. Compare their exact labelled spans on documents that represent the extraction task.",
        ),
        case=WorkedCase(
            "An approved list catches the full known name but misses a new abbreviation",
            "The phrase list contains North Ridge and North Ridge Pump. Two maintenance records mention the full name and the shorthand NR Pump.",
            ("Text", "Gazetteer result", "Review"),
            (
                ("Replace North Ridge Pump.", "North Ridge Pump", "Check the full span and label"),
                ("Replaced NR Pump.", "No match", "A reviewer may need to add a justified alias"),
            ),
            "The known full mention is matched and the shorthand is not. Inspect false matches as well as missed mentions before expanding the rule or choosing a trained method.",
        ),
        walkthrough=(
            (
                "Define an acceptable mention",
                "Agree on exact text boundaries and labels, including which abbreviations refer to the asset.",
            ),
            (
                "Apply and inspect rules",
                "For overlapping configured phrases, verify the longer complete match. Check what the rule misses.",
            ),
            (
                "Compare an alternative on reviewed texts",
                "Measure exact-span precision and recall using independently checked entities. Track important false positives before replacing the extractor.",
            ),
        ),
        why=(
            "A wrong span can break highlighting, redaction or the downstream link to an entity record.",
            "Rules work well for known formats. Contextual models can broaden coverage but require evidence for the deployment language and domain.",
        ),
        read=(
            (
                "Read original text offsets",
                "Verify extracted spans against untouched source strings and inspect overlapping mentions.",
            ),
            (
                "Read error counts by type",
                "Check unsupported aliases, ambiguous matches and cases with no ground-truth evidence.",
            ),
        ),
        technical=(
            "BuildML rules use patterns and gazetteers with overlap handling. Statistical pipelines depend on installed model labels and their training distribution.",
            "Precision and recall depend on the judgement rules. A correct type with the wrong boundaries can count as a miss in an exact-span evaluation.",
        ),
        adapt=(
            (
                "Define a checked entity reference",
                "Start with a labelled sample and cover known names, aliases, noise and language variation.",
            ),
            (
                "Keep rules inspectable",
                "Record their version and verify both intended and unintended matches before expanding.",
            ),
        ),
        pitfalls=(
            (
                "Measuring entity detection using only recognized results",
                "Review some missing or unmarked documents to estimate misses.",
            ),
            (
                "Assuming every abbreviation identifies one asset",
                "Check ambiguity and require context or explicit mapping where needed.",
            ),
        ),
        exercise=(
            "If an alias appears in common text unrelated to this asset, should you add it globally?",
            "Review the false positives first. A narrower rule or contextual method may be needed.",
        ),
        python=(
            "Check which names the actual BuildML rule extractor finds.",
            """from buildml.nlp.entities import compile_gazetteers, extract_rule_entities

rules = compile_gazetteers({"asset": ["North Ridge", "North Ridge Pump"]})
for text in ("Replace North Ridge Pump.", "Replaced NR Pump."):
    entities = extract_rule_entities(text, labels=("ASSET",), gazetteers=rules)
    print("Names:", [entity.text for entity in entities])""",
        ),
    ),
    "nlp-extractive-summarization": reviewed_lesson(
        question="Which important sentence can disappear from a short extract?",
        meaning=(
            "An extractive summary returns selected original sentences. Selection can use lead position or relationships among sentences, such as repeated content and vector similarity.",
            "The returned words stay faithful to their source sentence, but the chosen combination can omit a condition, exception or preceding context.",
        ),
        case=WorkedCase(
            "A one-sentence summary misses the exception",
            "A service note says: the pump is ready. Use the reset after inspection. Do not reset when the pressure is high. Compare a one-sentence lead summary with a two-sentence evidence selection.",
            ("Candidate", "Sentences retained", "What is visible"),
            (
                ("One-sentence lead", "1", "Readiness only"),
                ("Condition-aware selection", "2 and 3", "Instruction and pressure exception"),
            ),
            "The shorter summary is a real sentence and misses the operational qualifier. Review whether the task requires the action and its condition together.",
        ),
        walkthrough=(
            (
                "Split and number the source sentences",
                "Keep original sentence boundaries and offsets so a reader can inspect omitted context.",
            ),
            (
                "Choose a compression budget",
                "A smaller limit can drop critical evidence. Compare lead and graph-based selection on real documents.",
            ),
            (
                "Review important omissions",
                "Check whether the displayed summary keeps prerequisites, caveats and relevant time or identity information.",
            ),
        ),
        why=(
            "A faithful quote can still be misleading if displayed without the condition that limits it.",
            "Checking extraction by source sentence gives a reader a way to assess which important information was missed.",
        ),
        read=(
            (
                "Read selected indices and compression",
                "Match each quoted sentence to the original and read nearby context.",
            ),
            (
                "Read known clipping boundaries",
                "Check input limits and whether useful material appeared after the part the method considered.",
            ),
        ),
        technical=(
            "TextRank and LexRank rank sentences using graph or similarity signals. The lead baseline selects early sentences. All can omit unique but decisive information.",
            "Summary evaluation can include position, coverage and human review for known facts. Similarity alone may not capture whether an exception was kept.",
        ),
        adapt=(
            (
                "Decide what must survive summary",
                "Identify information such as warnings and exceptions that cannot be omitted in the workflow.",
            ),
            (
                "Include representative document structures",
                "Test long, short and exception-heavy documents, and monitor input clipping.",
            ),
        ),
        pitfalls=(
            (
                "Equating copied sentences with a complete summary",
                "Review omitted context that changes meaning.",
            ),
            ("Trusting compression alone", "Check how many required facts remain readable."),
        ),
        exercise=(
            "Could a one-sentence summary be acceptable when the reader only needs readiness status?",
            "Yes, under that narrower question. When the reader will act on reset instructions, retain its associated condition.",
        ),
        python=(
            "Ask the actual lead baseline for one sentence.",
            """from buildml.nlp.normalize import build_normalize_plan
from buildml.nlp.summarize import summarize_document

text = "The pump is ready. Use the reset after inspection. Do not reset when the pressure is high."
summary, selected, count = summarize_document(
    text, method="lead", n_sentences=1,
    normalize_plan=build_normalize_plan(), max_input_sentences=10
)
print("Summary:", summary)
print("Selected indices:", selected)
print("Source sentences:", count)""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Share of statements in the lead summary",
                    "The lead summary preserves one of the three source sentences.",
                    fraction("1", "3"),
                ),
            ),
        ),
    ),
    "nlp-language-identification": reviewed_lesson(
        question="When should a text workflow decline to assign a language?",
        meaning=(
            "Language identification estimates a label from signals such as script or common words. Short or mixed text may leave too little evidence to distinguish languages.",
            "BuildML can return undetermined. That outcome is useful when a wrong language would send the record to an inappropriate lexicon or tokenizer.",
        ),
        case=WorkedCase(
            "A two-letter acknowledgement supplies too little language evidence",
            "The detector receives the string OK and a longer English sentence containing several common function words. Inspect the result using the default local method.",
            ("Text", "Signals available", "Appropriate result"),
            (
                ("OK", "Two characters and no useful context", "Undetermined"),
                (
                    "The quick brown fox jumps over the lazy dog and the cat.",
                    "Multiple common English markers",
                    "English",
                ),
            ),
            "Keep the short string outside language-specific scoring or use a verified surrounding context. Do not force a language from insufficient evidence.",
        ),
        walkthrough=(
            (
                "Check whether the input has enough text",
                "It takes more than two characters to apply a useful language rule in this configuration.",
            ),
            (
                "Interpret the longer result",
                "Read the detected language and the evidence. A large relative score does not establish a calibrated probability.",
            ),
            (
                "Plan for mixed or undetermined inputs",
                "Keep unknown counts and use a suitable fallback or a reviewed source label.",
            ),
        ),
        why=(
            "Wrong language routing can distort sentiment, stemming and document representation. Unknown handling makes that uncertainty visible.",
            "Language identification can also be affected by repeated boilerplate or names. Inspect cases where routing decisions have real consequences.",
        ),
        read=(
            (
                "Read evidence length and confidence semantics",
                "Check script and token coverage. Relative strength is different from a probability of being correct.",
            ),
            (
                "Read how many texts were undetermined",
                "Review that group by language, length and channel before comparing downstream metrics.",
            ),
        ),
        technical=(
            "The built-in method uses script and marker-word heuristics. Minimum length and evidence thresholds can cause an undetermined result.",
            "Different backends or resource versions can give different codes. Repeated boilerplate may dominate a short unique message.",
        ),
        adapt=(
            (
                "Choose a fallback that fits the task",
                "Use verified locale where appropriate or skip language-specific processing for uncertain messages.",
            ),
            (
                "Evaluate multilingual and mixed text",
                "Check early routing decisions and subsequent errors on a representative labelled sample.",
            ),
        ),
        pitfalls=(
            (
                "Reading confidence as a calibrated probability",
                "Compare with independent language labels before using confidence thresholds.",
            ),
            (
                "Dropping undetermined rows without reporting their count",
                "Disclose which observations are outside the measured population.",
            ),
        ),
        exercise=(
            "If adding a long English footer changes the language label of a short French message, what should you check?",
            "Check whether the footer dominated the evidence. Consider identifying the message body and removing genuine boilerplate under a documented rule.",
        ),
        python=(
            "Compare the local detector's outputs for a short and longer input.",
            """from buildml.nlp.language import detect_document_language

for name, text in [("Short", "OK"), ("Long", "The quick brown fox jumps over the lazy dog and the cat.")]:
    code, _ = detect_document_language(text)
    print(f"{name}: {code}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Input below the minimum character threshold",
                    "Two characters is below the default minimum of twelve.",
                    "2",
                    "<",
                    "12",
                ),
            ),
        ),
    ),
}
