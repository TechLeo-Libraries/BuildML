"""Worked Academy cases for interaction data, recommendation and catalog replay."""

from buildml.dashboard.academy_curriculum.equations import equation, fraction, row
from buildml.dashboard.academy_curriculum.teaching import WorkedCase, reviewed_lesson

RECOMMENDER_LESSONS = {
    "recommender-collaborative-filtering": reviewed_lesson(
        question="Which patterns in the interaction history support a recommendation?",
        meaning=(
            "Collaborative filtering estimates item preferences from patterns across users and items. An item-based model can compare which users interacted with items and use that similarity to score candidates.",
            "An absence in the interaction log may mean no exposure, no recorded action or weak preference. Define observation and feedback semantics before interpreting scores.",
        ),
        case=WorkedCase(
            "Two items share one visitor and receive a cosine similarity of one-half",
            "Three users have binary training interaction vectors for manuals A and B. A is observed for users one and two. B is observed for users one and three.",
            ("Item", "User 1", "User 2", "User 3"),
            (("A", "1", "1", "0"), ("B", "1", "0", "1")),
            "The vectors overlap once. Each has norm equal to the square root of two, so their cosine similarity is 0.50. This is evidence about recorded co-interactions, not an established preference for user two.",
        ),
        walkthrough=(
            (
                "Define the interaction values",
                "Use one for observed activity and zero in the numeric interaction vectors.",
            ),
            (
                "Compute the item similarity",
                "The dot product is one. Divide it by the product of both vector lengths.",
            ),
            (
                "Apply the candidate policy",
                "If the person already interacted with A, consider B among eligible candidates and check how it ranks against other possible items.",
            ),
        ),
        why=(
            "Co-interaction patterns can recommend useful items even when item descriptions are sparse.",
            "Popularity and exposure can create overlap without direct relevance. Compare personalized ranking against a popularity baseline.",
        ),
        read=(
            (
                "Read the feedback definition",
                "Check implicit events, observed ratings, duplicate handling and the time window.",
            ),
            (
                "Read scored items and exclusions",
                "Inspect known-item coverage and verify whether already observed items were kept out of recommendations.",
            ),
        ),
        technical=(
            "The example uses binary item vectors. Explicit ratings can carry signs and magnitudes. An observed rating of zero can differ from an unobserved pair, so preserve the observation mask.",
            "Item-based, user-based and factorization methods learn different structures. Sparse overlap and rare catalog items can make ranking unstable.",
        ),
        adapt=(
            (
                "Choose reliable positive interactions",
                "Define what counts as a meaningful event and check for repeated sessions, accidental clicks or missing exposure data.",
            ),
            (
                "Evaluate against later interactions",
                "Keep future activity out of fit and compare ranking, catalog coverage and cold starts.",
            ),
        ),
        pitfalls=(
            (
                "Equating no recorded interaction with a negative rating",
                "Keep observation and preference meanings distinct.",
            ),
            (
                "Treating similarity as the probability of a future action",
                "Validate recommendation outcomes using the serving protocol.",
            ),
        ),
        exercise=(
            "If manual B were also observed for user two, would the item vectors overlap more?",
            "Yes. Two users would appear in both vectors. Recalculate both vector norms as well as the dot product.",
        ),
        python=(
            "Calculate cosine similarity for the observed interaction vectors.",
            """from math import sqrt

a, b = [1, 1, 0], [1, 0, 1]
dot = sum(x * y for x, y in zip(a, b))
similarity = dot / (sqrt(sum(x * x for x in a)) * sqrt(sum(y * y for y in b)))
print(f"Similarity: {similarity:.2f}")""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Cosine similarity of A and B",
                    "One shared interaction divided by the product of the two vector lengths equals one half.",
                    fraction("1", "2"),
                    "=",
                    "0.50",
                ),
            ),
        ),
    ),
    "recommender-content-based": reviewed_lesson(
        question="Which rated item features explain the ranking for this user?",
        meaning=(
            "A content recommender represents items using their own features and forms a user profile from previously observed interactions. It scores candidates by similarity to that profile.",
            "The definition of content and the handling of ratings matter. A profile built from the wrong features or from later interactions may give misleading results.",
        ),
        case=WorkedCase(
            "A liked repair guide influences the profile more than a routine checklist",
            "Two training items have feature vectors for repair and routine work. A user gives a repair guide rating three and a checklist rating one. Use a normalized weighted average in this example.",
            ("Input or candidate", "Repair feature", "Routine feature", "Rating"),
            (
                ("Repair guide", "1", "0", "3"),
                ("Checklist", "0", "1", "1"),
                ("User profile", "0.75", "0.25", "Not applicable"),
            ),
            "A new repair-heavy candidate in the known catalog has greater cosine alignment to this profile than a routine-heavy one. Confirm that the profile features reflect what the user wants next.",
        ),
        walkthrough=(
            (
                "Choose features available for every eligible item",
                "Use consistent encodings for repair and routine content and preserve the catalog mapping.",
            ),
            (
                "Combine the observed items",
                "The repair feature receives weight three and the routine feature receives one. Normalize by the total weight four.",
            ),
            (
                "Score eligible candidates",
                "Compare alignment with the fitted profile and apply any exclusions for previously observed items.",
            ),
        ),
        why=(
            "Item features can explain recommendations without requiring many people to share exactly the same interaction history.",
            "An overfocused profile can keep recommending near-identical content. Measure variety and usefulness if the workflow should surface new areas.",
        ),
        read=(
            (
                "Inspect item features and weight rules",
                "Check how missing content features, signs and weights affect the profile.",
            ),
            (
                "Check the catalog and evaluation boundary",
                "Use only side information available at scoring and report whether unseen catalog items are supported.",
            ),
        ),
        technical=(
            "A content model's geometry depends on feature encoding and scale. Cosine similarity compares direction, but excessively large arbitrary features can still dominate that direction.",
            "BuildML's known-item evaluation uses the training catalog. Content features alone do not add items outside that supported candidate set.",
        ),
        adapt=(
            (
                "Choose interpretable item attributes",
                "Use categories, text or numeric features available for production items and check that they align with real interests.",
            ),
            (
                "Compare personalized and non-personalized ranking",
                "Use the same held-out catalog and consider novelty or diversity alongside relevance.",
            ),
        ),
        pitfalls=(
            (
                "Building a user profile from its future activity",
                "Form the profile from past observed interactions only.",
            ),
            (
                "Assuming content similarity guarantees a useful recommendation",
                "Check actual held-out interactions and user goals.",
            ),
        ),
        exercise=(
            "If both observed items received rating one under this example rule, what would the profile be?",
            "Both coordinates would be one-half. The two candidates would be equally aligned if their features are the two unit vectors.",
        ),
        python=(
            "Compute the rating-weighted profile for the two training items.",
            """ratings = [3, 1]
features = [(1, 0), (0, 1)]
profile = [sum(r * v for r, v in zip(ratings, column)) / sum(ratings) for column in zip(*features)]
print("Content profile:", profile)""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Repair coordinate in the profile",
                    "Three rating units divided by four total rating units yields zero point seven five.",
                    fraction("3", "4"),
                    "=",
                    "0.75",
                ),
            ),
        ),
    ),
    "recommender-cold-start": reviewed_lesson(
        question="Whose outcomes disappear from a known-item recommendation metric?",
        meaning=(
            "A cold-start user has no training interactions. A cold-start item is absent from the training catalog. Predictions and metrics may handle these two situations differently.",
            "BuildML's known-item evaluation averages users with known held-out items and a training history. Cold users may receive a fallback in recommendation, with separate disclosure.",
        ),
        case=WorkedCase(
            "Three held-out interactions leave only one eligible evaluation user",
            "The train catalog contains items A and B. Ada and Bo have training history. Chen is a new user. The next interactions are listed below.",
            ("User", "Next item", "Training user", "Item in train", "Enters warm score"),
            (
                ("Ada", "B", "Yes", "Yes", "Yes"),
                ("Bo", "C", "Yes", "No", "No"),
                ("Chen", "A", "No", "Yes", "No"),
            ),
            "Only Ada has both required kinds of support. Even a perfect result for Ada would leave the new user and new item behaviour unmeasured by the warm-user score.",
        ),
        walkthrough=(
            (
                "Find the train user and item sets",
                "Identify eligible known users and candidate catalog items without consulting test to expand the catalog.",
            ),
            (
                "Determine evaluation scope",
                "Keep Ada and item B. Disclose Bo's unavailable catalog event and Chen's missing training history.",
            ),
            (
                "Evaluate a fallback separately",
                "A cold user can receive popular known items under a configured policy. Report what the fallback did and which outcomes were evaluable.",
            ),
        ),
        why=(
            "A coverage issue can dominate real service quality while remaining invisible in the measured warm-user average.",
            "Separate reports can show progress on cold starts without confusing them with improvements on known users.",
        ),
        read=(
            (
                "Read scored users and excluded events",
                "Check warm-user count, cold-user count and catalog exclusions before interpreting precision or recall.",
            ),
            (
                "Read the recommendation and scoring policies",
                "Check fallback behaviour and whether the intended evaluation includes new items or limits itself to the known catalog.",
            ),
        ),
        technical=(
            "Known-item evaluation intersects held-out relevant items with the train catalog and excludes users without training history from its averages.",
            "A different cold-start protocol can use permissible item metadata or explicit user preferences. Use suitable eligibility and relevance evidence for that separate protocol.",
        ),
        adapt=(
            (
                "Measure the size of each user and item population",
                "Track user history and catalog entry timing in the deployment period.",
            ),
            (
                "Evaluate cold-start policies explicitly",
                "Compare popularity, abstention or a compatible metadata-based approach with coverage and appropriate outcome evidence.",
            ),
        ),
        pitfalls=(
            (
                "Publishing a warm score as all-user performance",
                "Report coverage and relevant limitations, and measure the other groups separately.",
            ),
            (
                "Adding test-only items to training memory to improve coverage",
                "Use the allowed catalog for the evaluation and design a separately justified cold-item capability.",
            ),
        ),
        exercise=(
            "If C was added to the earlier training catalog and Bo had never consumed it, could Bo enter this metric?",
            "Yes. Bo is a known user with a relevant item in the known catalog. Re-evaluate using the correctly dated catalog snapshot.",
        ),
        python=(
            "Count which users remain eligible under the known-item rule.",
            """train_users = {"Ada", "Bo"}
catalog = {"A", "B"}
later = [("Ada", "B"), ("Bo", "C"), ("Chen", "A")]
eligible = sorted({user for user, item in later if user in train_users and item in catalog})
print("Warm scoring:", eligible)
print("Excluded interactions:", len(later) - len(eligible))""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Eligible interactions in this fixture",
                    "One eligible interaction out of three observed interactions.",
                    fraction("1", "3"),
                ),
            ),
        ),
    ),
    "recommender-ranking-metrics": reviewed_lesson(
        question="What changed when the same relevant item moved to the first slot?",
        meaning=(
            "Precision measures how many available ranking slots matched relevant items at the chosen cutoff. Recall measures how many known relevant items were retrieved. nDCG and average precision also reflect where the hits appeared.",
            "The metrics describe eligible held-out user–item observations. Report cutoff, catalog policy and how many users were scored.",
        ),
        case=WorkedCase(
            "The same two hits can yield different top-of-list quality",
            "A user has relevant known catalog items B, D and E. Compare lists A, B, D and B, A, D at cutoff three.",
            ("List", "Relevant ranks", "Precision", "Recall", "Average precision"),
            (
                ("A, B, D", "2 and 3", "2 of 3", "2 of 3", "About 0.389"),
                ("B, A, D", "1 and 3", "2 of 3", "2 of 3", "About 0.556"),
            ),
            "Precision and recall tie. AP improves when B moves first, because precision at the first relevant hit increases. E is still missed in both lists.",
        ),
        walkthrough=(
            (
                "Identify relevant eligible items",
                "Use the held-out set B, D and E from the known catalog.",
            ),
            (
                "Measure the two counts",
                "Both lists make two relevant recommendations across three displayed slots and cover two of three relevant items.",
            ),
            (
                "Calculate precision at the hit ranks",
                "For the first list, the hit-rank precisions are one-half and two-thirds. In the second they are one and two-thirds. Divide each sum by three under the example convention.",
            ),
        ),
        why=(
            "A user may see only the first few suggestions. Improving first positions can matter even when the same items appear later.",
            "Metrics can improve without increasing user or catalog coverage. Read the eligible population to understand the limits.",
        ),
        read=(
            (
                "Check cutoff and short-list handling",
                "BuildML divides precision by the requested k, including when fewer results are returned.",
            ),
            (
                "Read the average and its population",
                "The standard evaluator averages across scored warm users. Inspect cases where interactions or candidates are sparse.",
            ),
        ),
        technical=(
            "The recommender uses binary relevance for these ranking metrics. BuildML divides AP's precision sum by the smaller of k and the number of relevant items.",
            "nDCG compares discounted gain with an ideal ordering. It and AP both reward earlier hits but use different weighting.",
        ),
        adapt=(
            (
                "Set a user-facing cutoff",
                "Choose k to match the visible recommendations and measure whether lists are often short.",
            ),
            (
                "Compare users and catalog slices",
                "Report warm and cold user behaviour, relevant item coverage and differences by activity level or time.",
            ),
        ),
        pitfalls=(
            (
                "Using metrics with different candidate eligibility",
                "Keep the catalog and previously seen item rules common across comparisons.",
            ),
            (
                "Assuming offline interaction relevance captures all preferences",
                "Check exposure and ascertain how outcomes were collected.",
            ),
        ),
        exercise=(
            "If E replaces A at rank two in the second list, what happens to recall?",
            "All three relevant items are included, so recall reaches one.",
        ),
        python=(
            "Calculate precision, recall and average precision using the actual metric functions.",
            """from buildml.recommenders.features import average_precision_at_k, precision_at_k, recall_at_k

relevant = {"B", "D", "E"}
for name, ranking in [("First", list("ABD")), ("Second", list("BAD"))]:
    p, r, ap = [metric(ranking, relevant, 3) for metric in (precision_at_k, recall_at_k, average_precision_at_k)]
    print(f"{name}: precision {p:.3f}, recall {r:.3f}, AP {ap:.3f}")""",
        ),
        worked_equations=(
            (),
            (),
            (
                equation(
                    "Average precision of the second list",
                    "One plus two thirds, divided by three, gives approximately zero point five five six.",
                    fraction(row("1", "+", fraction("2", "3")), "3"),
                    "≈",
                    "0.556",
                ),
            ),
        ),
    ),
    "recommender-industry-backends": reviewed_lesson(
        question="How do implicit events and side features change what a factorization learns?",
        meaning=(
            "Implicit-feedback methods treat events such as saves or visits as evidence of interest. ALS and BPR use different learning objectives. A hybrid method can also connect learned representations to item information.",
            "Check model and dependency availability as well as which signals the chosen adapter uses. Feedback, features and the eligible catalog still define what can be evaluated.",
        ),
        case=WorkedCase(
            "The same event table supports different training questions",
            "Two users saved three manuals in total. Each manual also has category metadata. Compare possible recipes without changing the observed events.",
            ("Recipe", "Training information", "Comparison to make"),
            (
                (
                    "Implicit ALS",
                    "Sparse user–item event matrix",
                    "Evaluate ranking at the same held-out cutoff",
                ),
                (
                    "Implicit BPR",
                    "Observed preference events and sampled comparisons",
                    "Check how sampling and availability affect ranking",
                ),
                (
                    "LightFM hybrid",
                    "Events plus configured item features",
                    "Test changes among sparse but known catalog items",
                ),
            ),
            "Choose candidates based on the feedback and meaningful side features. Compare with a simple popularity baseline using the same eligible users and items.",
        ),
        walkthrough=(
            (
                "Define the event and candidate universe",
                "Use a known period and decide which events count as evidence. Include consistent item metadata.",
            ),
            (
                "Choose the actual backend recipe",
                "Inspect the selected method and its feedback regime. Check whether the feature matrix is provided and used.",
            ),
            (
                "Compare quality and resource use",
                "Measure held-out ranking, user coverage and train and serving costs. Keep the known-item evaluation boundary explicit.",
            ),
        ),
        why=(
            "A save or click is influenced by exposure and interface design. Sparse interaction evidence is not a complete record of preferences.",
            "Side features can help explain related known items, but irrelevant or late metadata can harm ranking or leak future information.",
        ),
        read=(
            (
                "Read the installed capability and actual fitted method",
                "Confirm which optional library, objective and feedback type the model used.",
            ),
            (
                "Read sparse-population evidence",
                "Check performance by interaction count and how many items were representable in the declared catalog.",
            ),
        ),
        technical=(
            "Implicit ALS fits factors to preferences under confidence weighting. BPR optimizes sampled relative orderings. LightFM can combine identity and metadata features under its configured loss.",
            "BuildML's known-item protocol still applies. A hybrid feature recipe does not send new unseen item IDs into that evaluation automatically.",
        ),
        adapt=(
            (
                "Define and audit confidence signals",
                "Check frequencies, duplicate events and whether popularity or position drives those observations.",
            ),
            (
                "Verify metadata availability",
                "Use feature values known at scoring time and compare the hybrid with the event-only approach on common groups.",
            ),
        ),
        pitfalls=(
            (
                "Treating missing events as observed explicit dislikes",
                "Use the chosen implicit learning and sampling conventions.",
            ),
            (
                "Assuming the optional backend ran because it was requested",
                "Read the returned method and installation diagnostics.",
            ),
        ),
        exercise=(
            "If item features are only collected after future sales, can you use them in a fit intended to forecast earlier interactions?",
            "No. Use the historical metadata available at the ranking time, or choose a recipe that does not depend on the late fields.",
        ),
        python=(
            "Inspect the observed and unobserved pairs before choosing an implicit recipe.",
            """users, catalog = ["U1", "U2"], ["A", "B", "C"]
observed = {("U1", "A"), ("U1", "B"), ("U2", "B")}
print("Known positive events:", len(observed))
print("Unobserved pairs:", [(u, i) for u in users for i in catalog if (u, i) not in observed])""",
        ),
        worked_equations=(
            (),
            (
                equation(
                    "Unobserved user–item pairs",
                    "Two users times three items minus three observed pairs gives three unobserved pairs.",
                    "2",
                    "×",
                    "3",
                    "−",
                    "3",
                    "=",
                    "3",
                ),
            ),
        ),
    ),
    "recommender-bundle-boundary": reviewed_lesson(
        question="Does a restored recommender preserve which items a person may see?",
        meaning=(
            "A recommender bundle saves fitted state and the interaction catalog it uses. It can preserve the user mapping and seen-item exclusions that determine which items may appear in a list.",
            "Restore the bundle itself for ranking. Keep the separate Session data if you need to reproduce fit or evaluation, and replay the same user IDs, candidate and fallback policy.",
        ),
        case=WorkedCase(
            "The scoring model stayed the same but an already seen item returned",
            "A known user previously opened manual A. The candidate order before seen-item filtering is A, B, C. Compare two policies at k equal to two.",
            ("Policy", "Shown items", "First item"),
            (("Exclude seen items", "B, C", "B"), ("Allow seen items", "A, B", "A")),
            "Changing exclusions changes what the user sees without changing the underlying scores. Validate the policy as well as fitted state.",
        ),
        walkthrough=(
            (
                "Preserve model and catalog state",
                "Record the bundle and configured user and item identifier types.",
            ),
            (
                "Repeat a controlled user request",
                "Pass the same user IDs, cutoff and seen-item policy. Check the order and item identities.",
            ),
            (
                "Review a cold or low-support case",
                "Verify how an unknown user is treated and confirm that unexpected items did not enter the returned catalog.",
            ),
        ),
        why=(
            "Item IDs and exclusions can be essential to serving. Correct scores joined to the wrong catalog entries or filtered differently yield a different experience.",
            "A bundle read can succeed without reproducing the application policy used when the reference list was generated.",
        ),
        read=(
            (
                "Inspect the saved model and catalog",
                "Read feature contract, feedback type, user and item support and fallback mode.",
            ),
            (
                "Read per-user replay outcomes",
                "Compare ranked item identities and any serving scores at the same cutoff and with the same exclusions.",
            ),
        ),
        technical=(
            "The fitted bundle contains recommender state, which is distinct from a Session data checkpoint and a text retrieval index. Load only from a trusted source.",
            "Bundled interactions and identifiers can be sensitive. Retain and share artifacts according to the same requirements as the underlying user data.",
        ),
        adapt=(
            (
                "Record acceptance requests",
                "Use representative warm and cold users and test the exclusion of known interactions.",
            ),
            (
                "Version the serving policy",
                "Track candidate filters, tie rules and what constitutes an already seen item. Compare with the intended reference before replacing the workflow.",
            ),
        ),
        pitfalls=(
            (
                "Only checking that the first user receives a list",
                "Check the ordered IDs, cold fallback and exclusions.",
            ),
            (
                "Expecting a new catalog item to appear automatically after load",
                "Check whether the model and serving policy support that item.",
            ),
        ),
        exercise=(
            "If the reference filtered A out and the replay does not, should you declare a change in ranking quality?",
            "First reconcile the filter settings. Then compare ordering over the same eligible candidates.",
        ),
        python=(
            "Replay the illustrated serving policy against the same reference scores.",
            """ranked = ["A", "B", "C"]
already_seen = {"A"}
print("Exclude seen:", [item for item in ranked if item not in already_seen][:2])
print("Allow seen:", ranked[:2])""",
        ),
    ),
}
