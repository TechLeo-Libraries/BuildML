"""Worked Academy cases on text inputs, representations and fitted classifiers."""

from buildml.dashboard.academy_curriculum.equations import equation
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

NLP_REPRESENTATION_LESSONS = {
    "nlp-text-normalization": reviewed_lesson(
        question="Which parts of this sentence carry the signal you need to preserve?",
        meaning=(
            "Normalization applies defined transformations to raw text. Tokenization splits it into the units a representation will use. Lowercasing and whitespace cleanup are common, while punctuation, accents or numbers can carry useful meaning.",
            "Compare normalized text with the original under the task. A transformation appropriate for document matching may be inappropriate for identifiers, language or sentiment.",
        ),
        case=WorkedCase(
            "Removing negation turns a complaint into positive evidence",
            "An analyst models service feedback. Evaluate the sentence “Not helpful!” under two intended normalization policies.",
            ("Policy", "Tokens", "Information retained"),
            (
                ("Lowercase and keep negation", "not, helpful", "The judgement is negative"),
                ("Remove not as a stopword", "helpful", "The original judgement is ambiguous"),
            ),
            "The latter representation loses the negator. Keep it where the task depends on polarity, and validate the recipe on mixed examples before using it.",
        ),
        walkthrough=(
            (
                "Read the task and source text",
                "In this sentence, not changes the meaning of helpful. The exclamation mark also signals emphasis.",
            ),
            (
                "Examine token outputs",
                "Lowercasing makes the capitalization consistent. Removing not loses the distinction from positive feedback.",
            ),
            (
                "Check per-task sensitivity",
                "Review real short comments, domain IDs and other languages before applying punctuation or number removal everywhere.",
            ),
        ),
        why=(
            "Fit-free text cleanup can still erase evidence or merge categories that the downstream model needs.",
            "A replayable normalization policy helps explain why prediction changes when an input looks similar to the reader.",
        ),
        read=(
            (
                "Read steps in their applied order",
                "Check character cleanup, token rules, stopwords and the actual stemming or lemmatization backend.",
            ),
            (
                "Inspect paired raw and processed examples",
                "Look at negation, punctuation, ticket codes and language-specific markers.",
            ),
        ),
        technical=(
            "A fixed transformation can be applied to all documents without fitting vocabulary. Document-frequency filtering and fitted vectorization still belong inside the training boundary.",
            "The installed morphology tools can change resolved tokens. Record the plan and versions used in fitting and inference.",
        ),
        adapt=(
            (
                "Test a compact edge-case set",
                "Include examples whose meaning changes if a number, punctuation mark or negator disappears.",
            ),
            (
                "Compare downstream results",
                "Use a held-out task metric and check representative cases before adopting an aggressive cleanup recipe.",
            ),
        ),
        pitfalls=(
            (
                "Assuming stopwords are useless for every task",
                "Keep terms that carry meaning for the intended analysis.",
            ),
            (
                "Changing preprocessing between fit and scoring",
                "Use the fitted or resolved recipe consistently.",
            ),
        ),
        exercise=(
            "For matching support ticket IDs, should a normalization rule remove all digits?",
            "Usually no. The digits may distinguish the records. Test the intended identifier semantics before changing them.",
        ),
        python=(
            "Compare actual BuildML tokens with and without the selected negator.",
            """from buildml.nlp.normalize import build_normalize_plan, tokenize_document
from buildml.nlp.types import TextNormalizeConfig

for name, stopwords in [("Keep", ()), ("Remove", ("not",))]:
    config = TextNormalizeConfig(stopword_language=None, stopwords=stopwords)
    print(name, tokenize_document("Not helpful!", build_normalize_plan(config)))""",
        ),
    ),
    "nlp-document-representation": reviewed_lesson(
        question="Can a word-count representation distinguish two sentences with reverse order?",
        meaning=(
            "A document representation converts text into features. Word counts preserve occurrence, n-grams can preserve local order, and learned dense representations can capture broader patterns.",
            "Choose the representation based on the differences your model must notice and the explanations your audience needs.",
        ),
        case=WorkedCase(
            "Unigrams collide while bigrams distinguish direction",
            "Two short workflow comments say “train before test” and “test before train”. Compare counts of single words and two-word sequences.",
            ("Text", "Unigram count information", "Bigrams"),
            (
                ("train before test", "train, before and test once", "train before, before test"),
                ("test before train", "train, before and test once", "test before, before train"),
            ),
            "The unigram vectors are identical. The bigram vectors can differ if the vocabulary includes their terms. A classifier restricted to unigrams cannot distinguish these two rows.",
        ),
        walkthrough=(
            (
                "Count each token independently",
                "Both sentences have the same three tokens and frequencies.",
            ),
            (
                "Build local sequences",
                "Take each pair of consecutive tokens. Compare how they preserve ordering.",
            ),
            (
                "Test the downstream representation",
                "Fit the vocabulary inside train and compare validation examples that depend on order. Check how unseen phrases are treated.",
            ),
        ),
        why=(
            "A simple bag-of-words model can work well when term occurrence matters. It discards order information that some tasks depend on.",
            "Dense representations may improve similarity in tasks with paraphrases, but their coordinates do not give a named feature contribution per word.",
        ),
        read=(
            (
                "Read vocabulary, n-gram range and input length",
                "Check feature coverage for important phrases, text truncation and the normalization policy.",
            ),
            (
                "Read what you can explain",
                "A named vocabulary supports token-level evidence for a linear head. A hashing bucket or embedding coordinate has different interpretation.",
            ),
        ),
        technical=(
            "Count and TF–IDF vectorizers learn a vocabulary or weights from the fitting population. Hashing fixes the mapping but can collide. Embedders and contextual encoders map into a different feature space.",
            "Store the encoding and model versions to replay scores. Comparing different representations requires the same raw texts and held-out tasks.",
        ),
        adapt=(
            (
                "Choose the simplest representation that preserves signal",
                "Check order, rare words and terms omitted by preprocessing.",
            ),
            (
                "Make the fit boundary explicit",
                "Keep vocabulary and corpus statistics inside train and use the frozen representation for holdout.",
            ),
        ),
        pitfalls=(
            (
                "Fitting a vocabulary across train and test",
                "Fit only on the permitted training corpus.",
            ),
            (
                "Promising named-token coefficients for every model",
                "Check whether feature indices map to known terms.",
            ),
        ),
        exercise=(
            "Would sorting terms before creating bigrams distinguish the example sentences?",
            "No. Sorting removes the original order, so both would produce the same sorted sequences.",
        ),
        python=(
            "Compare unigram counts and bigram sets for the two comments.",
            """from collections import Counter

a = "train before test".split()
b = "test before train".split()
print("Same unigram counts:", Counter(a) == Counter(b))
print("Same bigrams:", set(zip(a, a[1:])) == set(zip(b, b[1:])))""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Number of bigrams in a three-token sentence",
                    "Three tokens give two consecutive pairs.",
                    "3",
                    "−",
                    "1",
                    "=",
                    "2",
                ),
            ),
        ),
    ),
    "nlp-token-attribution": reviewed_lesson(
        question="What did the displayed token actually contribute to this prediction?",
        meaning=(
            "A linear text classifier adds the intercept to the weighted feature values. Each named token feature contributes its coefficient multiplied by its value in this document.",
            "A large coefficient is a global property of the fitted model. A token absent from the current feature vector contributes zero.",
        ),
        case=WorkedCase(
            "An absent high-weight token contributes nothing",
            "For one class, the intercept is −0.2. Three token coordinates have coefficients 1.5, −1.0 and 3.0, with document values 0.4, 0.2 and zero.",
            ("Token", "Coefficient", "Document value", "Contribution"),
            (
                ("invoice", "1.5", "0.4", "0.6"),
                ("delay", "−1.0", "0.2", "−0.2"),
                ("refund", "3.0", "0", "0"),
            ),
            "Adding the contributions and the intercept gives a decision score of 0.2. Refund has the largest global weight and no effect on this document's score.",
        ),
        walkthrough=(
            (
                "Identify the class orientation",
                "Use the coefficient row and intercept for the class being explained.",
            ),
            (
                "Multiply each named feature value by its coefficient",
                "Invoice contributes 0.6. Delay contributes −0.2. Refund has a zero coordinate.",
            ),
            (
                "Reconstruct the score before probability conversion",
                "Add the intercept to the three terms. Read the final score using the head's own transformation or decision rule.",
            ),
        ),
        why=(
            "An exact decomposition lets you inspect which present words support the score and which push against it.",
            "Words can be correlated with the target for many reasons. A feature contribution alone does not show what changing the word would cause in the world.",
        ),
        read=(
            (
                "Check the representation and head type",
                "Use named count or TF–IDF features for exact token-level interpretation of supported linear heads.",
            ),
            (
                "Check whether the display shows contribution or weight",
                "Read actual feature values and class orientation alongside ranked words.",
            ),
        ),
        technical=(
            "The equality applies to the linear decision function. Probability conversion is a separate nonlinear step for logistic models, and an SVM margin is not a calibrated probability by default.",
            "Some reported text evidence uses another method, such as Naive Bayes term rankings. Check which implementation produced the output.",
        ),
        adapt=(
            (
                "Reconcile a small document by hand",
                "Check named features, coefficients and intercept and include both positive and negative terms.",
            ),
            (
                "Inspect unexpectedly strong terms",
                "Review duplicates, source boilerplate or shortcuts and verify class-specific errors on holdout.",
            ),
        ),
        pitfalls=(
            (
                "Using the global top token list as one prediction's explanation",
                "Use the token values and contributions for the specific document.",
            ),
            (
                "Reading contribution as a probability increment",
                "Interpret the contribution on the score scale.",
            ),
        ),
        exercise=(
            "If the invoice coordinate falls to zero and the other values stay the same, what is the score?",
            "The intercept and delay contribution sum to −0.4. The earlier 0.6 contribution is absent.",
        ),
        python=(
            "Reconstruct the displayed linear score.",
            """coefficients = {"invoice": 1.5, "delay": -1, "refund": 3}
values = {"invoice": .4, "delay": .2, "refund": 0}
contributions = {token: weight * values[token] for token, weight in coefficients.items()}
print("Unused refund contribution:", contributions["refund"])
print(f"Decision score: {-0.2 + sum(contributions.values()):.2f}")""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Linear decision score",
                    "Minus zero point two plus zero point six minus zero point two plus zero is zero point two.",
                    "−0.2",
                    "+",
                    "0.6",
                    "−",
                    "0.2",
                    "+",
                    "0",
                    "=",
                    "0.2",
                ),
            ),
        ),
    ),
    "nlp-corpus-contamination": reviewed_lesson(
        question="Did a later record repeat a document the model already saw?",
        meaning=(
            "Text contamination happens when related documents cross an evaluation boundary. An exact duplicate, revised ticket or template can carry repeated evidence even if its row ID differs.",
            "Choose a unit for generalization. If the task predicts outcomes for genuinely new tickets, place versions and near-identical copies of each ticket in the same partition.",
        ),
        case=WorkedCase(
            "A different record ID still contains the same support message",
            "Two records differ in capitalization and spacing. A third record describes another issue. Group text by a simple lowercase and whitespace-normalized key.",
            ("Record", "Text", "Normalized group"),
            (
                ("Ticket 1", "Payment posted twice", "payment posted twice"),
                ("Ticket 2", "PAYMENT posted  twice", "payment posted twice"),
                ("Ticket 3", "Package arrived late", "package arrived late"),
            ),
            "Tickets 1 and 2 produce the same key. Keeping one in train and one in test would measure recognition of repeated text, which does not answer the new-ticket question.",
        ),
        walkthrough=(
            (
                "Pick appropriate identity and similarity checks",
                "Check known ticket histories first. Compare normalized exact keys and review near matches.",
            ),
            (
                "Inspect groups before splitting",
                "Tickets 1 and 2 match after normalization. Decide whether that repetition comes from the same event or normal independent use.",
            ),
            (
                "Evaluate under the planned boundary",
                "Partition related records together when measuring performance on new material and report any remaining overlap.",
            ),
        ),
        why=(
            "Text models can learn recurring phrases, templates and labels that are linked to one source.",
            "Duplicate clusters can be large enough to dominate random row splits and hide errors on genuinely novel requests.",
        ),
        read=(
            (
                "Read overlap evidence by source",
                "Inspect exact and near-duplicate pairs with row identity and dates. Check which partitions they cross.",
            ),
            (
                "Read similarity as a flag",
                "Similarity does not prove two texts describe the same incident. Review policy for common templates.",
            ),
        ),
        technical=(
            "Exact matching depends on the normalization key. Near-duplicate screening can use n-gram or vector similarity, which has thresholds and computing costs.",
            "For real generalization, grouping should reflect collection and deployment. Do not remove or merge genuinely separate incidents just because they use the same template.",
        ),
        adapt=(
            (
                "Choose an appropriate grouping key",
                "Use account, ticket, source document or issue family when that matches the evaluation question.",
            ),
            (
                "Compare results under a robust boundary",
                "Review exact and approximate duplicates before reporting a holdout score.",
            ),
        ),
        pitfalls=(
            (
                "Trusting unique row IDs to prove independence",
                "Review content and source relationships.",
            ),
            (
                "Blindly dropping every approximate duplicate",
                "Check if repeated forms are legitimate observations and document the handling.",
            ),
        ),
        exercise=(
            "If a template is common across unrelated customers, must it always be dropped?",
            "No. It can be legitimate evidence when the same process occurs in production. Use a split that represents the intended kind of new cases.",
        ),
        python=(
            "Find repeated normalized text in the sample corpus.",
            """from collections import Counter

texts = ["Payment posted twice", "PAYMENT posted  twice", "Package arrived late"]
keys = [" ".join(text.lower().split()) for text in texts]
print("Repeated groups:", {text: count for text, count in Counter(keys).items() if count > 1})""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Number of records beyond one per group",
                    "Three records form two normalized groups, leaving one repeated record.",
                    "3",
                    "−",
                    "2",
                    "=",
                    "1",
                ),
            ),
        ),
    ),
    "nlp-vs-rag": reviewed_lesson(
        question="Are you classifying documents or finding source passages for a question?",
        meaning=(
            "A text analysis workflow represents, labels or summarizes a corpus. A retrieval-augmented workflow finds evidence for a query and can use it to support an answer.",
            "A classification model trained from labelled documents has a different fit and evaluation boundary from a searchable document index.",
        ),
        case=WorkedCase(
            "A support team needs both an intent label and an authoritative excerpt",
            "A customer asks about a replacement. The team wants to route the question by intent and display the relevant current policy.",
            ("Need", "Workflow", "Output to verify"),
            (
                ("Route the request", "Supervised text classification", "The correct intent label"),
                (
                    "Find supporting instructions",
                    "Text retrieval and optional answer generation",
                    "A relevant trusted policy passage",
                ),
            ),
            "Fit a classifier on verified intent labels for routing. Build a separate searchable corpus of current policies for evidence. Their scores report different kinds of success.",
        ),
        walkthrough=(
            (
                "State the required output first",
                "Choose a label or score when assigning a request category, and source evidence when answering a policy question.",
            ),
            (
                "Identify the source and fit boundary",
                "For classification use fit-time labelled examples. For retrieval prepare the approved document corpus and separate evaluation questions.",
            ),
            (
                "Compare each consumer with matching evidence",
                "Measure classifier errors against labels. For retrieval assess ranked sources and review any generated answer against its evidence.",
            ),
        ),
        why=(
            "A helpful category prediction does not prove that the system found an appropriate source.",
            "A retrieved passage does not by itself classify an input. Evaluating each boundary gives you a way to debug which operation failed.",
        ),
        read=(
            (
                "Read the artifact and model output type",
                "Check whether the workflow outputs labels, document embeddings, chunks or generated explanations.",
            ),
            (
                "Read the proper metric and scope",
                "Use holdout class evidence for classification and separate retrieval judgments for ranking quality.",
            ),
        ),
        technical=(
            "BuildML's NLP workflows can fit text classifiers or descriptive corpus methods. Its RAG index stores searchable passages with provenance. Their preprocessing and saved model state serve different consumers.",
            "A workflow can use both. Keep a versioned contract between intent routing and document retrieval if one chooses the other.",
        ),
        adapt=(
            (
                "Choose architecture by the user action",
                "For routing define a class vocabulary. For answering define required sources, update cycles and separate evaluations.",
            ),
            (
                "Compare combined decisions end to end",
                "Check misroutes even when retrieval works inside the selected category.",
            ),
        ),
        pitfalls=(
            (
                "Calling a classifier confidence a retrieval relevance score",
                "Read each score against its own observations and objective.",
            ),
            (
                "Using test answer notes as indexed documents",
                "Keep evaluation artifacts distinct from approved search sources.",
            ),
        ),
        exercise=(
            "If the intent is correct but the policy index is outdated, did the combined workflow pass?",
            "Only the routing step passed. Update or score the retrieval component against the current approved sources.",
        ),
        python=(
            "Associate each request with its own output to test.",
            """outputs = {"Routing": "intent label", "Policy lookup": "cited passage"}
for step, expected in outputs.items():
    print(f"{step}: {expected}")""",
        ),
    ),
    "nlp-bundle-boundary": reviewed_lesson(
        question="Does the restored text model apply the same vocabulary and preprocessing?",
        meaning=(
            "An NLP bundle can preserve a learned text representation and fitted classifier or topic model. It also needs the appropriate normalization and text-column contract for scoring.",
            "The source table and split belong to the separate Session workflow. A reliable replay uses the same raw texts and checks decoded outputs per document.",
        ),
        case=WorkedCase(
            "Keeping the coefficients without the vocabulary loses their meaning",
            "A classifier has learned a large positive coefficient for a billing phrase. If a new vectorizer assigns that same column to a shipping phrase, the fitted weight is applied to different evidence.",
            ("Replay input", "Expected check"),
            (
                ("Original model and vocabulary", "Same feature meaning and class result"),
                ("Freshly fitted vocabulary", "Feature order and membership may differ"),
            ),
            "Restore the matched representation with the classifier. Feed the same raw documents to the intended inference path and verify names and decoded labels.",
        ),
        walkthrough=(
            (
                "Inspect what was fitted",
                "Record normalization, vectorizer or embedder, labelled classes and downstream estimator.",
            ),
            (
                "Restore the approved model artifact",
                "Use the expected dependencies and repeat feature processing from raw texts.",
            ),
            (
                "Compare the intended application result",
                "Check named class predictions and their probabilities or margins where the workflow consumes them.",
            ),
        ),
        why=(
            "A successful load can still use mismatched representation metadata or wrong text columns.",
            "A repeatable text fixture helps detect vocabulary alignment and normalization changes before a model replacement.",
        ),
        read=(
            (
                "Read the saved strategy and input contract",
                "Verify which text column is required and whether topic or classifier state was stored.",
            ),
            (
                "Read replay with class identity and word order",
                "Compare outputs that reveal misalignment, including short texts and known rare phrases.",
            ),
        ),
        technical=(
            "The NLP bundle stores fitted state and metadata separately from Session data. Some optional models require matching external resources at inference.",
            "For replay portability, record resource versions and dependencies. Load serialized estimators only from a trusted source.",
        ),
        adapt=(
            (
                "Keep representative acceptance documents",
                "Include distinct classes, normalization edge cases and terms that should be unknown.",
            ),
            (
                "Choose tolerances for the relevant output",
                "Compare exact labels and compatible numerical values on the same document identities.",
            ),
        ),
        pitfalls=(
            (
                "Fitting a new vocabulary on replay inputs",
                "Use the fitted representation's vocabulary or embedding contract.",
            ),
            (
                "Comparing predictions only after shuffling rows",
                "Align the scored documents by identity for the acceptance check.",
            ),
        ),
        exercise=(
            "If the vocabulary order changes but the coefficient vector stays the same, can the same raw document receive a different score?",
            "Yes. The feature coordinates no longer refer to the terms the coefficients represent.",
        ),
        python=(
            "Fit and reload a small text model with its vocabulary.",
            """from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from buildml import Session

train = ["invoice charge", "payment receipt", "delivered parcel", "shipped package"] * 4
frame = pd.DataFrame({"text": train + ["invoice payment", "delivered package"],
                      "intent": ["billing", "billing", "delivery", "delivery"] * 4 + ["billing", "delivery"]})
def prepared():
    s = Session.ingest(frame).set_roles({"text": "feature", "intent": "target"})
    return s.inject_split(train_indices=list(range(16)), test_indices=[16, 17])

s = prepared()
s.nlp.fit_classifier(text_column="text", estimator="logistic", stopword_language=None)
before = s.nlp.predict(partition="test").predictions
with TemporaryDirectory() as directory:
    path = s.nlp.save_bundle(Path(directory) / "text")
    restored = prepared().nlp.load_bundle(path, trusted=True)
    after = restored.nlp.predict(partition="test").predictions
    print("Same decoded predictions:", tuple(before) == tuple(after))
    print("Predictions:", list(after))""",
        ),
    ),
}
