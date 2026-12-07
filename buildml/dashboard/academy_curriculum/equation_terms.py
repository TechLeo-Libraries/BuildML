"""Reader-facing definitions and sources for symbols used in Academy formulas."""

Terms = tuple[tuple[str, str], ...]

QUARTILES: Terms = (
    ("Q₁", "The 25th percentile. Sort the measured values for the column and find the point a quarter of the way through, interpolating if needed."),
    ("Q₃", "The 75th percentile. Use the same values and percentile rule three quarters of the way through."),
)
OUTLIER_QUARTILES: Terms = (
    ("Q₁ and Q₃", "The 25th and 75th percentiles of the finite training values for this column. Sort the values and use the percentile rule to find each point."),
    ("IQR", "The distance from Q₁ to Q₃. Subtract the smaller quartile from the larger."),
)
FENCE_ENDPOINTS: Terms = (
    ("L and U", "The lower and upper boundaries. Values below L or above U are flagged for review."),
)
CONFUSION: dict[str, str] = {
    "TP": "True positives. Count rows predicted positive whose observed label was positive.",
    "FP": "False positives. Count rows predicted positive whose observed label was negative.",
    "FN": "False negatives. Count rows predicted negative whose observed label was positive.",
    "TN": "True negatives. Count rows predicted negative whose observed label was negative.",
}
PREDICTION_ERRORS: Terms = (
    ("i", "One row being evaluated."),
    ("yᵢ", "The recorded outcome for row i."),
    ("ŷᵢ", "The fitted model's prediction for that same row."),
)
Q_TARGET: Terms = (
    ("r", "The reward recorded for this transition."),
    ("γ", "The discount you choose for future rewards."),
    ("s′", "The next state observed after the action."),
)
FEDERATED_AVERAGE: Terms = (
    ("k", "One client that participated in the round."),
    ("nₖ", "The number of fitting rows that client contributed to this average."),
    ("wₖ", "The client's locally fitted value for the same model parameter."),
)
RECONSTRUCTION: Terms = (
    ("d", "Count the features included in the reconstruction."),
    ("j", "One of those features."),
    ("xⱼ and x̂ⱼ", "Take the measured feature value and the model's reconstruction of that feature for the same input."),
)

EQUATION_TERMS: dict[str, Terms] = {
    "Precision": tuple((name, CONFUSION[name]) for name in ("TP", "FP")),
    "Recall": tuple((name, CONFUSION[name]) for name in ("TP", "FN")),
    "False positive rate": tuple((name, CONFUSION[name]) for name in ("FP", "TN")),
    "Interquartile range": QUARTILES + (
        ("IQR", "The width of the middle half of the measurements, expressed in the same units as the column."),
    ),
    "IQR fences": OUTLIER_QUARTILES + (
        ("k", "The number of interquartile ranges added on each side. Set it with iqr_multiplier, which defaults to 1.5."),
    ) + FENCE_ENDPOINTS,
    "Lower and upper fences": OUTLIER_QUARTILES + (
        ("1.5", "The multiplier selected for this example. It sets the width of the review interval."),
    ) + FENCE_ENDPOINTS,
    "Standard deviation fences": (
        ("μ̂", "The training mean. Add the finite training values for the column and divide by their count."),
        ("σ̂", "The training standard deviation. Square each distance from the mean, average those squares and take the square root. BuildML divides by the number of values here."),
        ("τ", "The number of standard deviations allowed on each side. Set it with zscore_threshold, which defaults to 3."),
        ("±", "Subtract for the lower fence and add for the upper fence."),
    ),
    "Mutual information": (
        ("X and Y", "Read the feature and outcome from corresponding rows."),
        ("H(Y)", "Uncertainty in the outcomes before seeing the feature. For a discrete outcome, use the observed label proportions."),
        ("H(Y | X)", "Average uncertainty remaining after seeing the feature. For a discrete feature, calculate outcome uncertainty within each feature value and weight by its frequency."),
        ("I(X; Y)", "How much knowing the feature reduces uncertainty about the outcome. BuildML estimates this from the paired observations."),
    ),
    "Variance inflation factor": (
        ("j", "The numeric feature being checked."),
        ("Rⱼ²", "The coefficient of determination when predicting feature j from the other inputs. Fit that regression on the same eligible, complete rows."),
        ("VIFⱼ", "The multiplier on the variance of the fitted coefficient for feature j in an ordinary least-squares model."),
    ),
    "Standardization": (
        ("x", "The original value you want to transform."),
        ("μₜᵣₐᵢₙ and σₜᵣₐᵢₙ", "The mean and standard deviation of this column, computed on the training rows."),
        ("z", "The transformed value, in training standard deviations from the mean."),
    ),
    "Positive prevalence": (
        ("π", "The observed share of the class you have chosen as positive."),
        ("Positive and labelled counts", "Count the observed positive labels, then count every row in scope with a usable label."),
    ),
    "Calibration target": (
        ("X and s(X)", "Take the input rows and ask the fitted model for their positive-class probabilities."),
        ("p", "The probability level being checked. In a diagram, gather a band of nearby scores."),
        ("Y = 1", "An observed positive outcome. Count these outcomes among the rows with similar scores to estimate their observed positive rate."),
    ),
    "Brier score": (
        ("i and n", "One evaluated row and the total number of evaluated rows with usable outcomes and predictions."),
        ("pᵢ and yᵢ", "Read the fitted model's positive-class probability and the actual label recorded as zero or one for row i."),
    ),
    "Feature columns": (
        ("C and c", "Use the columns in the current table. Each c is one of those columns."),
        ("r(c) and F", "Read each column's declared role and collect the columns marked as features into F."),
    ),
    "Missing rate in a group": (
        ("g", "The group being checked, such as a site or collection period."),
        ("Missing and expected counts", "Count missing readings among the records in scope for that group and divide by the number that should have a reading."),
        ("p_g", "The fraction missing within that group."),
    ),
    "Smoothed category rate": (
        ("c", "The feature category being encoded."),
        ("a_c and n_c", "In the fitting rows for category c, count positive labels and count all usable labels."),
        ("pₜᵣₐᵢₙ", "Count positives among all labelled fitting rows and divide by their count."),
        ("α and p_c", "Choose the smoothing weight α. The resulting p_c is the category's rate after pulling it toward the overall training rate."),
    ),
    "Two-sample Kolmogorov–Smirnov statistic": (
        ("x", "A threshold considered across both samples."),
        ("F training and F later", "For each threshold, count values at or below it separately in each sample, then divide by the respective sample size."),
        ("D", "The largest absolute difference between those two shares."),
    ),
    "Uniqueness check": (
        ("Rows", "Count the rows at the unit you expect to represent once."),
        ("Distinct valid keys", "Count the unique non-missing keys for that unit. For a compound key, count unique combinations of its fields."),
    ),
    "Column missing rate": (
        ("Missing values", "Count the missing cells in this column in the checked rows."),
        ("Rows checked", "Count all rows in the same scope, including those where the value is missing."),
        ("Missing rate", "The fraction of checked rows missing a value for this column."),
    ),
    "Table completeness": (
        ("Missing cells", "Count blank or missing entries across all the rows and columns in the report's quality check."),
        ("Rows × columns", "Multiply the number of rows by the number of columns in that same check."),
        ("Completeness", "The fraction of those cells with a recorded value."),
    ),
    "Extra rows": (
        ("Rows", "Count every row in the table."),
        ("Distinct rows", "Count each distinct combination of values once across the fields compared."),
        ("Extra rows", "The number of copies beyond the first occurrence of each combination."),
    ),
    "Extra rows per key": (
        ("Rows and distinct keys", "Count all rows, then count the distinct values or combinations of the agreed key in those same rows."),
        ("Extra rows per key", "The total number of extra records across those keys. Check invalid or absent keys separately."),
    ),
    "Dominant value rate": (
        ("Mode count", "Count each value in the column, including the missing-value level used for this screen. Take the largest count."),
        ("Row count", "Count every row included in that same screen."),
    ),
    "BuildML's near-constant screen": (
        ("Dominant value rate", "Find the most common value and divide its count by the number of screened rows."),
        ("0.95", "The screen's threshold. A share of 95% meets this rule."),
    ),
    "Full one-hot width": (
        ("j and kⱼ", "For each encoded column j, count the categories the fitted encoder allocates a slot to, including any explicit unknown or missing category."),
        ("Encoded width", "The total number of output indicators when each represented category gets its own column."),
    ),
    "Left key match rate": (
        ("Distinct left keys", "Count each valid join key from the left table once."),
        ("Matched left keys", "Count those same keys that also occur on the right."),
    ),
    "Rows contributed by a key in a left join": (
        ("Left and right row counts", "Count records with the given key separately on each side of the join."),
        ("Joined rows", "Each left row pairs with every right match. One row survives for each left row when there is no right match."),
    ),
    "Population skewness": (
        ("X and μ", "X is the measured variable. μ is its population mean."),
        ("σ", "The population standard deviation of X. A zero spread makes the standardized moment undefined."),
        ("E[(X − μ)³]", "Average the cubed deviations from the mean over the population. A sample estimator uses the observed values."),
        ("γ₁", "Skewness. The sign describes the direction of the longer or more influential tail."),
    ),
    "Pearson correlation": (
        ("X and Y", "Use paired values measured on the same rows."),
        ("Covariance", "Average the products of the two variables' deviations from their means."),
        ("σₓ and σᵧ", "Compute both standard deviations over the same pairs, using the same denominator convention as the covariance."),
        ("r", "The resulting correlation, defined when both standard deviations are positive."),
    ),
    "Pearson range": (
        ("r", "Pearson correlation for a pair of variables. Compute it from paired observations with variation in both variables."),
    ),
    "Discrete entropy in bits": (
        ("y and pᵧ", "For each distinct outcome y, divide its count by the total outcome count. A zero-probability term contributes zero."),
        ("H(Y)", "Uncertainty in the outcome distribution, in bits because the logarithm uses base two."),
    ),
    "Product interaction": (
        ("x₁ and x₂", "Read the two input values from the same row."),
        ("Interaction value", "Their product becomes one additional value for that row."),
    ),
    "PCA reconstruction": (
        ("Centered X", "Subtract each feature's fitted mean from the input values."),
        ("T", "Project the centered rows onto the retained principal components to get their scores."),
        ("Pᵀ", "Transpose the retained component directions to map those scores back into the original feature space."),
    ),
    "Density of a matrix": (
        ("n and p", "Count the rows and columns in the matrix being summarized."),
        ("Nonzero count", "Count entries whose value is different from zero, then divide by the number of positions."),
    ),
    "Test rows for a fractional size": (
        ("n", "Count the eligible rows before splitting."),
        ("Test fraction", "The fraction chosen for the test set."),
        ("⌈ ⌉", "Round any noninteger result up. The result is the target test size for this fractional row split."),
    ),
    "Mean fold score": (
        ("K and i", "K is the number of validation folds. i identifies one fold."),
        ("sᵢ", "Fit on the training rows for fold i and score its held-out rows."),
        ("s̄", "The arithmetic mean, giving every fold equal weight."),
    ),
    "Fit on training data": (
        ("X training", "Select the rows assigned to the training partition."),
        ("θ̂", "Learn the transform settings from those rows, such as medians used to fill missing values."),
    ),
    "Apply to held-out rows": (
        ("X test", "Read the untouched held-out inputs."),
        ("g and θ̂", "Use the chosen transformation g with the settings θ̂ learned on the training rows."),
        ("Z test", "The resulting transformed test rows."),
    ),
    "Binary majority baseline": (
        ("π and 1 − π", "Count the positive and negative shares in the same labelled population."),
        ("Baseline accuracy", "The larger share is the accuracy of the majority rule on that population. For evaluation, choose the class on training rows, then score it on held-out rows."),
    ),
    "Error cost at threshold tau": (
        ("τ", "Choose the probability cutoff used to assign a positive decision."),
        ("FN(τ) and FP(τ)", "Apply the cutoff to held-out scores and count missed positives and false alarms from the labels."),
        ("Costs per error", "Use the agreed costs for one miss and one false alarm in the same units."),
        ("C(τ)", "The total cost of the decisions for the rows being evaluated."),
    ),
    "Residual": PREDICTION_ERRORS + (("eᵢ", "The signed prediction error for that row."),),
    "Selection rate in group g": (
        ("g and n_g", "Pick a group and count all of its scored rows."),
        ("TP_g and FP_g", "Within the group, count positive predictions with positive labels and with negative labels."),
        ("Selection rate", "The fraction of scored rows that received a positive decision. If labels are absent, count positive decisions directly."),
    ),
    "Selection gap and ratio": (
        ("Largest and smallest selection rates", "Compute a positive-decision share in each group and take the largest and smallest shares."),
        ("Δ and ρ", "The absolute gap and the smaller-to-larger ratio. The ratio requires a positive larger share."),
    ),
    "Approximate standard error": (
        ("p̂", "Divide the observed event count by the number of eligible observations used for that rate."),
        ("n", "The number of independent observations in that denominator. For recall, use actual positives."),
        ("SE", "The estimated sampling variation of that rate under an independent binomial model."),
    ),
    "Median fill for column j": (
        ("j", "The column being filled."),
        ("Observed training values", "Take the training values in that column that are present."),
        ("mⱼ", "Sort those values and take the middle value, averaging the middle two for an even count."),
    ),
    "Backdoor-adjusted mean difference": (
        ("Y and T", "Read the outcome Y and the treatment indicator T. Use one for treated and zero for untreated."),
        ("W", "Measure the pre-treatment variables chosen to adjust for confounding."),
        ("Inner averages", "Estimate the outcome mean for each treatment at the same W, using group means or a fitted outcome model."),
        ("ATE", "Average the differences over the target population's distribution of W to estimate the average treatment effect under the adjustment assumptions."),
    ),
    "T-learner mean effect estimate": (
        ("Wᵢ and n", "Read the pre-treatment features for each of the n rows in the target population."),
        ("Two fitted means", "Fit separate outcome models to treated and untreated training rows. Ask each model for a prediction on the same Wᵢ."),
        ("Estimated ATE", "Average the treated prediction minus the untreated prediction across the target rows."),
    ),
    "Total allocation benefit": (
        ("i and vᵢ", "List each candidate item i and estimate the benefit from one unit of its allocation."),
        ("xᵢ", "The amount allocated to item i. For an all-or-nothing choice, use one if selected and zero otherwise."),
    ),
    "Budget constraint": (
        ("cᵢ and xᵢ", "Use the cost per allocated unit of item i and the number of units allocated."),
        ("B", "Set the total available budget in the same units as the costs."),
    ),
    "Best epoch under a validation loss": (
        ("t", "One completed pass through the training data."),
        ("Validation loss", "Score the model saved at each epoch on the same validation rows."),
        ("t∗", "The evaluated epoch with the lowest validation loss."),
    ),
    "Combiner prediction from two base predictions": (
        ("x", "The input row for this prediction."),
        ("f₁ and f₂", "Run the two fitted base models on x."),
        ("g and ŷ", "Pass those scores to the fitted combiner g to get the final prediction. Train the combiner on out-of-fold base scores."),
    ),
    "New shared model parameter": FEDERATED_AVERAGE + (
        ("New shared parameter", "The row-weighted average after this round. Sum over participating clients only."),
    ),
    "Row-weighted model parameter": FEDERATED_AVERAGE + (
        ("Global parameter", "The weighted result for that parameter across participating clients."),
    ),
    "Example ARIMA with one difference and one lag": (
        ("t and yₜ", "Read the series value at the current time index."),
        ("Δyₜ and its lag", "Subtract the previous observation from yₜ. Repeat one step earlier for the lagged difference."),
        ("φ", "Estimate the lag coefficient by fitting the model to training history."),
        ("εₜ", "The current innovation. In fitted data it is the part of this difference left unexplained by the lag."),
    ),
    "Graph components": (
        ("V", "List the entities included as nodes."),
        ("E", "List the edges that join those nodes using the relation you selected."),
        ("G", "The graph formed by that node set and those edges."),
    ),
    "Sum of pointwise training losses": (
        ("xᵢ and yᵢ", "Take the feature row and relevance label for judged item i."),
        ("f(xᵢ)", "Get that item's score from the fitted or current ranking model."),
        ("ℓ", "Choose the loss for comparing one item score with its label. Sum over the judged training items."),
    ),
    "One support update": (
        ("θ", "Start from the current shared model parameters."),
        ("Support loss and its gradient", "Measure the loss on this task's support examples and differentiate it with respect to θ."),
        ("α and θ′", "Choose the inner learning rate α and take one gradient step to obtain the task-adapted parameters θ′."),
    ),
    "Nearest prototype prediction": (
        ("x", "The query feature vector being classified."),
        ("k and cₖ", "For each class k, average its labelled support vectors to get a prototype cₖ."),
        ("ŷ", "Measure Euclidean distance to every prototype and select the class with the nearest one."),
    ),
    "Nearest embedded prototype": (
        ("x and φ", "Run the query x through the fitted encoder using its learned parameters."),
        ("k and cₖ", "For each class k, average that encoder's outputs for labelled support examples."),
        ("ŷ", "Choose the class with the closest prototype in embedding space."),
    ),
    "Multi-output prediction": (
        ("X", "The matrix of input rows."),
        ("f and θ", "Run the model f with parameters θ learned during training."),
        ("Ŷ", "The predicted output matrix with one row per input and one column per output."),
    ),
    "Smoothed inverse document frequency": (
        ("t and N", "Choose the term t and count documents in the fitting corpus."),
        ("df(t)", "Count fitting documents in which the term appears at least once."),
        ("idf(t)", "The resulting corpus weight. The one added to each count smooths the ratio, and the final one shifts the weight."),
    ),
    "Unnormalized term weight": (
        ("t and d", "One term and the document being transformed."),
        ("tf(t, d)", "Count occurrences in d using the fitted tokenization and the chosen term-frequency rule."),
        ("idf(t)", "Take the term's inverse document frequency from the fitted corpus statistics."),
        ("w(t, d)", "The product before any document-vector normalization."),
    ),
    "RAKE word score": (
        ("w", "One word appearing in the candidate phrases."),
        ("Frequency", "Count its occurrences in the candidate phrases extracted from the text."),
        ("Degree", "Add the number of neighbouring words in the phrase for each occurrence. This formula adds the word's own frequency separately."),
    ),
    "Document word probability in a topic mixture": (
        ("w, k and d", "One vocabulary word, one fitted topic and one document."),
        ("p(w | k)", "Read the fitted word probability within topic k."),
        ("p(k | d)", "Infer the topic's weight for document d."),
        ("p(w | d)", "Add the topic word probabilities weighted by their document proportions."),
    ),
    "Symmetric split conformal interval": (
        ("ŷ", "Predict the outcome for the new row using the model fitted before calibration."),
        ("q", "Compute absolute errors on held-out calibration rows. Take the conformal order statistic at the required coverage."),
        ("Interval endpoints", "Subtract and add that same radius to the point prediction."),
    ),
    "User by item factorization": (
        ("R", "Arrange the observed interactions with users on rows and items on columns."),
        ("U and V", "Fit a lower-dimensional vector for each user and item using observed interactions and the chosen training objective."),
        ("Vᵀ", "Transpose the item-factor matrix so a user–item score is the dot product of their vectors."),
    ),
    "Weighted user profile": (
        ("i and rᵢ", "For each item in the user's history, take its observed or assigned interaction weight."),
        ("xᵢ", "The fitted or supplied feature vector for that same item."),
        ("u", "The weighted profile, scaled by the sum of absolute weights. A zero denominator needs a fallback."),
    ),
    "Example loss for a demonstrated action": (
        ("s and a", "Read the observation and the action chosen by the demonstrator on the same record."),
        ("π(s)", "Ask the current policy what it predicts at that observation."),
        ("ℓ", "Apply the selected supervised loss to that prediction and the demonstrated action."),
    ),
    "LinUCB action score": (
        ("a and x", "A candidate action and the features available for this decision."),
        ("Estimated reward", "Predict the reward from the fitted linear model for action a."),
        ("Aₐ", "Accumulate outer products of feature vectors observed for action a, with the chosen regularization. Its inverse measures uncertainty along x."),
        ("α", "The exploration weight you set. It scales how much uncertainty raises the score."),
    ),
    "Direct method": (
        ("n and xᵢ", "Count the evaluation records and take the context from each one."),
        ("π(xᵢ)", "The action the candidate policy would choose in that context."),
        ("r̂", "Predict the reward for this context and candidate action with the fitted reward model."),
    ),
    "Inverse propensity score": (
        ("n, xᵢ, aᵢ and rᵢ", "Count all evaluation rows and read each recorded context, action and reward."),
        ("π(xᵢ)", "Run the candidate policy to determine its action. The indicator is one when this equals the logged action and zero otherwise."),
        ("Logging probability", "Use the recorded probability that the logging policy chose aᵢ at xᵢ. Supported matches require positive probability."),
    ),
    "Centred weight for a sampled action": (
        ("Gₜ", "Sum the discounted rewards recorded from step t onward."),
        ("Ḡ", "Average those returns across the steps of the sampled episode."),
    ),
    "Continuing Q-learning target": Q_TARGET + (
        ("Q and a′", "Read the current value estimates for the available actions in s′ and take the largest."),
    ),
    "SARSA target": Q_TARGET + (
        ("a′ and Q", "Use the next action chosen by the behaviour policy and read its current value estimate in s′."),
    ),
    "Expected SARSA target": Q_TARGET + (
        ("π and a′", "Use the probabilities assigned by the policy to the actions available in s′."),
        ("Q", "Take the current value estimate for each such action and weight it by its policy probability."),
    ),
    "Number of tabular states with equal bins": (
        ("b and d", "Choose the same number of bins b along each of the d state features."),
        ("State count", "Count all combinations of bin assignments across those features."),
    ),
    "Return from step t": (
        ("t and rₜ", "Choose a step and read the reward recorded there."),
        ("γ", "The chosen discount per step."),
        ("Gₜ and next return", "Start at the episode's end and work backward. Add the current reward to the discounted return from the next step."),
    ),
    "General n-step target": (
        ("t, n and i", "Start at step t and choose the number n of transitions to look ahead. i counts reward steps from zero."),
        ("r and γ", "Read the observed rewards for those steps and apply the chosen per-step discount γ."),
        ("V and final state", "Evaluate the state after n transitions using the current value estimate. A terminal state contributes zero future value."),
    ),
    "One-step advantage estimate": Q_TARGET + (
        ("s and V", "Take the current state s and read the value model's estimates for it and the observed next state."),
    ),
    "Persistence of a finite interval": (
        ("Birth and death", "Record the scale where the feature appears and the later scale where it disappears in the filtration."),
        ("Persistence", "Their difference. The calculation uses intervals with a finite death value."),
    ),
    "Weighted average of the tent heights": (
        ("i and t", "One landscape i and the common evaluation point t."),
        ("Λᵢ(t)", "Evaluate landscape i at t using its fitted tent heights."),
        ("wᵢ", "Choose a nonnegative weight for each landscape. Divide by their positive total so the weights sum to one."),
    ),
    "Fitted prediction": (
        ("x and φ", "Pass the input x through the fitted representation function."),
        ("h and ŷ", "Run the fitted prediction head on that representation to get the output ŷ."),
    ),
    "Local coefficient after the proximal pull": (
        ("Local and global coefficients", "Take the same parameter from the client and the current shared model."),
        ("μ", "The effective strength of this illustrative pull step. In gradient descent it also reflects the step size."),
        ("Adjusted coefficient", "The local value after moving in the direction of the shared value."),
    ),
    "One-hot indicator": (
        ("x and v", "The input category and the particular category represented by this output column."),
        ("Indicator value", "Write one when the categories match and zero otherwise."),
    ),
    "Choose the highest validation score": (
        ("m and fₘ", "Index the model candidates and fit each on the allowed training data."),
        ("Validation data and S", "Evaluate the same score S on the same validation data for each candidate."),
        ("m∗", "The candidate index that achieved the highest score."),
    ),
    "Drop in score after permutation": (
        ("f and D", "Use the fitted model and an evaluation dataset with outcomes."),
        ("j and shuffled data", "Choose feature j and permute its values across evaluation rows while keeping the other features and outcomes fixed."),
        ("S and Δⱼ", "Use the same higher-is-better score on both versions of the data. Subtract the shuffled score from the original."),
    ),
    "Assign a value to bin i": (
        ("x", "The value being placed in a bin."),
        ("i and edges", "Look up the lower and next edge for bin i from the chosen or fitted breakpoints. The displayed rule includes the lower edge."),
    ),
    "Net cost at threshold t": (
        ("t and the outcome counts", "Apply threshold t to the held-out scores, then count true positives, false positives, true negatives and false negatives."),
        ("Costs c and benefits b", "State the cost or benefit of one row of each outcome in the same units."),
        ("C(t)", "The combined cost less benefits for the evaluation rows at that threshold."),
    ),
    "Minimum expected-cost action": (
        ("x, a and y", "The input row, one feasible action, and one possible outcome."),
        ("P(Y = y | x)", "Use the fitted model's probability for each outcome. Check calibration for the decision population."),
        ("Cost for y and a", "Read the agreed cost of taking that action if outcome y occurs."),
        ("a∗(x)", "Calculate the probability-weighted cost for each action and choose the smallest."),
    ),
    "Calibration rank": (
        ("n", "Count the held-out calibration scores."),
        ("α", "Choose the allowed miscoverage rate. Its complement is the intended coverage."),
        ("k", "Round up as shown and use the kth smallest calibration score. When k exceeds n, there is no finite score at that rank."),
    ),
    "Classification set membership": (
        ("y and p(y)", "Take a candidate class y and its probability from the fitted classifier for the new row."),
        ("q̂", "Use the conformal cutoff fitted from held-out calibration scores."),
        ("1 − p(y)", "The class's score for being inconsistent with the model prediction. Include the class when the score is at or below the cutoff."),
    ),
    "Weight from neighbour distance": (
        ("i and dᵢ", "Take one reference case and compute its distance from the query using the same feature representation."),
        ("ε", "Set a positive constant in the same units as the distance so an exact match stays finite."),
        ("wᵢ", "The resulting vote weight for that reference case."),
    ),
    "Linear decision function": (
        ("c, d and j", "Choose the class c and document d. j indexes a feature in the document vector."),
        ("b and w", "Read the fitted class bias and the fitted coefficient for each feature."),
        ("xⱼ(d) and s_c(d)", "Transform the document with the fitted vectorizer and take its feature values. Combine them with the weights and bias for the class score."),
    ),
    "Fraction of sentences retained": (
        ("Source sentences", "Count the sentences identified in the original document."),
        ("Retained sentences", "Count the ones selected by the extractive summary."),
    ),
    "Augmented training count": (
        ("Real training count", "Count the original records in the training partition."),
        ("Accepted synthetic count", "Count generated records that passed the checks and were added to training."),
        ("Augmented count", "Add both sets. Validation and test rows are outside this count."),
    ),
    "Mean outer assessment score": (
        ("m and j", "Count the outer assessment folds. j identifies one."),
        ("sⱼ", "After selecting and fitting within the outer training data, score that model on the matching outer assessment fold."),
    ),
    "Symmetric adjacency normalization": (
        ("i and j", "The two nodes indexing an adjacency entry."),
        ("Adjacency with self-loops", "Add the prescribed self-loop to each node before taking the entry or counting degrees."),
        ("dᵢ and dⱼ", "Sum the corresponding rows of that same adjacency matrix to obtain the two degrees."),
        ("Normalized entry", "Divide by the geometric scale of those degrees."),
    ),
    "TransE score": (
        ("h, r and t", "Read the fitted embedding vectors for the head entity, relation and tail entity."),
        ("s and the norm", "Measure the chosen norm of the difference between the translated head and the tail. Negating it gives closer matches larger scores."),
    ),
    "DistMult score": (
        ("h, r and t", "Read the fitted vectors for the head entity, relation and tail entity."),
        ("j", "One embedding coordinate. Multiply the three vectors' values at that coordinate and sum across coordinates."),
    ),
    "Reciprocal rank for one filtered completion": (
        ("Filtered rank", "Rank the target against candidates after excluding other known true completions."),
        ("RR", "One divided by that target's resulting position, counting from one."),
    ),
    "Grade gain at rank j": (
        ("j", "The result position in the ranked list, starting at one."),
        ("Grade", "Read the human or benchmark relevance grade for the result at that position."),
        ("Discount", "The base-two logarithm of the position plus one lowers the contribution of later results."),
    ),
    "Precision at k": (
        ("k", "The number of recommendation slots you are evaluating."),
        ("Relevant recommendations", "Count the items judged relevant in those slots. Use the same cutoff for each compared list."),
    ),
    "Recall at k": (
        ("k", "The cutoff for the recommendation or retrieval list."),
        ("Relevant hits", "Count distinct known relevant items appearing within that cutoff."),
        ("Relevant items", "Count all relevant items in the eligible or labelled reference set for that user or query."),
    ),
    "Reciprocal rank": (
        ("First relevant rank", "Search the ranked results for the first known relevant item and take its position starting from one."),
        ("RR", "Give that query the reciprocal of the position, or zero if no relevant result appeared."),
    ),
    "Least-confidence priority": (
        ("x and c", "An unlabelled example and one candidate class."),
        ("p(c | x)", "Read the current classifier's estimated probability for each class."),
        ("u(x)", "Subtract the largest class probability from one. A higher result means the model's most likely class is less certain."),
    ),
    "Mean squared reconstruction error": RECONSTRUCTION,
    "Additive decomposition": (
        ("t and yₜ", "The time index and its observed series value."),
        ("Tₜ and Sₜ", "Estimate the smooth trend and the recurring seasonal effect with the chosen decomposition method and period."),
        ("Rₜ", "The remainder after subtracting the trend and seasonal estimate from the observation."),
    ),
    "Penalized segmentation objective": (
        ("i and segment cost", "For each proposed segment, compute the chosen measure of how poorly one segment model fits its observations."),
        ("k and β", "Count proposed breaks and multiply by the penalty selected for adding one break."),
    ),
    "Availability at forecast origin": (
        ("Release time", "Record when the value first became available to the forecaster, including reporting delays or revisions."),
        ("Forecast origin", "The time at which the forecast is issued. The input has to be available by then."),
    ),
    "Lagged feature": (
        ("t and k", "Choose a forecast row time t and a lag of k steps in the series' order."),
        ("y and x", "Look up the earlier observation for the same series and use it as the feature value for time t."),
    ),
    "Forecast conditional on future input": (
        ("t and h", "The forecast origin and the number of steps ahead."),
        ("History and x", "Use target measurements available at the origin and the supplied future input for that horizon, such as a known schedule or a scenario value."),
        ("f and forecast", "Pass these inputs to the fitted forecasting model to get its predicted target for that future time."),
    ),
    "Two successive forecast steps": (
        ("t", "The last available time at the forecast origin."),
        ("First and second predictions", "Read the forecast outputs one and two steps after that origin, in the time unit used by the series."),
    ),
    "Mean absolute error": PREDICTION_ERRORS + (("n", "Count all rows that have both an outcome and a prediction in the comparison."),),
    "Root mean squared error": PREDICTION_ERRORS + (("n", "Count all rows that have both an outcome and a prediction in the comparison."),),
    "Absolute percentage error for one row": PREDICTION_ERRORS + (("Denominator", "Use the magnitude of the recorded value. This percentage is undefined when that value is zero."),),
    "Gaussian prediction bounds": (
        ("μ and σ", "Read the predictive mean and predictive standard deviation from the model for this input."),
        ("z", "Choose the standard normal quantile for the desired middle probability. A 95% interval uses about 1.96."),
        ("±", "Subtract for the lower bound and add for the upper bound."),
    ),
    "Unit-amplitude RBF kernel": (
        ("x and x′", "The two input locations whose distance is being compared."),
        ("ℓ", "The positive length scale selected or estimated during fitting. It sets how quickly similarity falls with distance."),
        ("k(x, x′)", "The resulting similarity. The unit-amplitude kernel gives identical inputs a value of one."),
    ),
    "Equally weighted probability for one class": (
        ("m and M", "One fitted model and the number of participating models."),
        ("pₘ", "Each model's probability for the same row and the same class. Align class labels before averaging."),
    ),
    "Inclusive flag rule": (
        ("sᵢ", "The anomaly score for row i. This rule expects larger scores to mean more unusual."),
        ("τ", "The chosen or fitted threshold. A score equal to it is flagged too."),
    ),
    "Isolation score": (
        ("x and h(x)", "Take the observation x and count the steps needed to isolate it in each fitted random tree."),
        ("n and c(n)", "Use the number of training points sampled for a tree to compute its reference mean path length."),
        ("s(x)", "The score from the mean path length relative to that reference. Shorter paths give higher scores."),
    ),
    "Local outlier factor": (
        ("x and neighbours", "Find the nearest neighbours of x using the selected distance and neighbour count."),
        ("Reachability densities", "Estimate local density from the inverse average reachability distance. Compare the neighbours' mean density with that of x."),
        ("LOF(x)", "The ratio. Values above one describe a point with lower local density than its neighbours."),
    ),
    "BuildML score from the estimator": (
        ("x and f(x)", "Take the input row and call the fitted estimator's decision function for that row."),
        ("s(x)", "Reverse the sign so larger values mean more unusual in this BuildML score."),
    ),
    "Threshold for a contamination fraction c": (
        ("c", "Choose the approximate share you expect to flag."),
        ("Training scores", "Score the reference or training rows with the fitted anomaly detector."),
        ("τ and Q", "Take the indicated quantile of those scores. Ties can change the exact number of flags."),
    ),
    "Elastic weight consolidation penalty": (
        ("i and θᵢ", "One parameter and its current value while learning the new task."),
        ("Anchored value and Fᵢ", "Keep the earlier fitted value and its estimated importance for the earlier task."),
        ("λ", "Choose how strongly the summed penalty discourages changes to important parameters."),
    ),
    "Second prediction in a chain": (
        ("X", "The input features for the evaluated rows."),
        ("First prediction", "Obtain the first target's estimate from its fitted model."),
        ("f₂ and second prediction", "Pass the features and first estimate to the fitted second model."),
    ),
    "Relative shift in the feature mean": (
        ("Chunk and initial means", "Average this feature separately over the new chunk and the initial reference rows."),
        ("ε", "A small positive denominator floor for initial means close to zero."),
        ("0.5", "The example threshold. Half or more of that reference scale triggers its flag."),
    ),
    "Signed contribution for one row": (
        ("T and Y", "Take the row's treatment indicator, one for treated or zero for control, and its observed outcome."),
        ("e", "Use the estimated probability of treatment at this row's pre-treatment covariates. Both treatment probabilities must be positive."),
        ("w", "The row's signed contribution to the inverse-probability weighted comparison."),
    ),
    "Expected cell under independence": (
        ("i and j", "Choose a row category and a column category in the contingency table."),
        ("Row, column and overall counts", "Add the observed cells for that row and column separately. Count all observations once for the overall total."),
        ("Expected count", "The estimated cell count if the two category choices were independent."),
    ),
    "Retained squared energy": (
        ("k and σᵢ", "Choose the number of components k and read the singular values from the matrix decomposition in decreasing order."),
        ("R(k)", "The share of total squared singular values carried by those retained components."),
    ),
    "Illustrative log transform": (
        ("x", "Read a nonnegative count from the input."),
        ("z", "Add one so zero is allowed, then express the result on a base-two logarithmic scale."),
    ),
    "Silhouette for one observation": (
        ("a", "Average the distances from the observation to other points in its own cluster."),
        ("b", "Find the lowest average distance from the observation to the points in any other cluster."),
        ("s", "Compare that within-cluster distance with the nearest alternative. The calculation assumes meaningful distances and available clusters."),
    ),
    "Benjamini–Hochberg rank cutoff": (
        ("i and m", "Sort the p-values from smallest to largest. i is the position starting at one, and m is the number of tests in the family."),
        ("q", "Choose the false discovery rate target before reading the results."),
        ("Rank cutoff", "Compare the p-value at each rank with its cutoff to find the highest passing rank."),
    ),
    "Changing units": (
        ("σ²", "The variance of the Celsius readings before converting units."),
        ("1.8", "The positive scaling factor in the Celsius-to-Fahrenheit conversion."),
        ("r", "The correlation of the same readings in the two units, defined when they vary."),
    ),
    "Torque variance multiplier": (
        ("0.90", "The coefficient of determination from regressing torque on the other predictors in the worked example."),
        ("VIF", "The resulting factor by which the coefficient variance is multiplied."),
    ),
    "Lower fence": (("L", "Subtract 1.5 times the spread of 8 from the worked example's first quartile of 10."),),
    "Upper fence": (("U", "Add 1.5 times the spread of 8 to the worked example's third quartile of 18."),),
    "Cost at A": (("Cost at A", "Read four missed events and ten false alarms at threshold A. Use five cost units per miss and one per false alarm."),),
    "Cost at B": (("Cost at B", "Read two missed events and eighteen false alarms at threshold B. Use the same cost rates."),),
    "Wear uncertainty removed by the setting": (
        ("H(Y)", "Calculate entropy from the observed proportions of wear outcomes in the example."),
        ("I", "Subtract the conditional entropy, zero here because the setting determines the outcome in this example."),
    ),
    "Unit prior variance after one noiseless observation": (
        ("ρ", "The prior correlation between this location and the observed point. Read it from the fitted or chosen covariance function with unit prior variances."),
        ("Remaining variance", "With a noiseless observation, subtract the squared correlation from the initial variance of one."),
    ),
    "Middle band": (
        ("t", "The observed duration in minutes."),
        ("15 and 30", "The chosen duration cutoffs in minutes. A duration of 15 enters this band. A duration of 30 enters the next band."),
    ),
    "Mode and hours interaction": (
        ("t", "The number of hours recorded for this example."),
        ("g", "Use zero for standard mode and one for assisted mode."),
        ("6, 1, −2 and 2", "The example model starts at six jobs per hour. One more hour adds one in standard mode. Assisted mode lowers the starting prediction by two and adds two more per hour."),
        ("ŷ", "The predicted jobs per hour for the chosen mode and hours."),
    ),
}
