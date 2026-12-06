"""Short explanations and everyday examples for Academy readers."""

PLAIN_EXPLANATIONS: dict[str, tuple[str, str]] = {
    # Framing
    "population-and-sampling-frame": (
        "If you ask only children by the swings what they like, you may miss children who always play soccer.",
        "Knowing who could be counted helps you tell whose opinions your answer represents.",
    ),
    "problem-framing": (
        "Before counting clouds, decide what you will do with the count. You might use it to choose whether to bring a coat.",
        "A clear question tells you what to measure and who can use the answer.",
    ),
    "provenance-and-lineage": (
        "Write where each box of crayons came from and which boxes you mixed together.",
        "If one crayon turns out to be broken, you can find where it entered the pile and check what else came from there.",
    ),
    "sensitive-attributes": (
        "A club might need to check whether everyone gets a fair turn. It can do that while keeping private details out of the rule that chooses the next player.",
        "Deciding what to collect, protect and use helps keep people safe and makes unfair patterns easier to spot.",
    ),
    "target-definition": (
        "If you want to guess whether a plant will grow a flower this week, say which plant and which week before you start counting.",
        "Everyone can then agree which guesses were right and what the guesses are meant to help with.",
    ),
    "unit-of-analysis": (
        "Are you counting children, school days, or each child's visit to the library? One child can make many visits.",
        "Choosing what one row stands for helps you count the right things and avoid counting a child twice by mistake.",
    ),
    "dry-run-plans": (
        "Before a school trip, count the seats and check the route. The bus has not left yet.",
        "Checking a plan first can catch a missing step before it costs anyone time.",
    ),
    "engine-choice": (
        "A small pile of cards fits on the table. For a huge pile, sort a few cards at a time, or ask the library computer to count them.",
        "Where and how you do the work can let you read more without running out of room.",
    ),
    "feature-schema": (
        "When you trade a recipe, say which amounts are in cups and which are in spoons. The person using it needs the same names and units you used.",
        "A model can make a bad guess if a new table looks familiar but its numbers mean something else.",
    ),
    "explain-learning-levels": (
        "A lesson teaches how to play a game. The rule card shows which moves exist. A helper looking at your board tells you what you can do right now.",
        "Choose the kind of help that answers your question, so you can learn a new idea or get unstuck.",
    ),
    # Data quality
    "categorical-encoding": (
        "Sort stickers by animal. You can put a tick in the cat or dog box without saying one animal is bigger than another.",
        "Giving names their own boxes lets a model use them without inventing an order.",
    ),
    "column-roles": (
        "On a quiz sheet, some boxes give clues, one holds the answer, and a name tells you whose sheet it is.",
        "Tell the computer which boxes have each job so it reads the clues without peeking at the answer.",
    ),
    "constant-and-near-constant": (
        "If every pencil in a box is yellow, color will not help you pick the longest one. One red pencil might still be worth a look.",
        "Skipping a clue that never changes can save work. A rare clue may still matter a lot.",
    ),
    "cross-field-consistency": (
        "If the same card says a bus arrived before it left, check both times. Either one might look fine on its own.",
        "Reading fields together can catch errors that a check on each field would miss.",
    ),
    "datetime-parsing": (
        "Someone writes 3/4 on a party invite. Ask whether that means March 4 or April 3, and check where the party clock is set.",
        "Getting dates and times right keeps events in order and prevents mixing different days.",
    ),
    "dtypes-and-storage": (
        "A badge says 007. Treat it as a name, because counting it as the number seven loses the first two marks.",
        "Knowing what kind of thing each field holds keeps important details from disappearing.",
    ),
    "duplicate-records": (
        "If someone photocopies a lunch order, the kitchen might see two orders where there was one. Two children can also order the same lunch on purpose.",
        "Check what the record stands for before removing copies, so you keep the real orders.",
    ),
    "high-cardinality": (
        "Imagine giving every library book its own checkbox. A small form can turn into hundreds of boxes.",
        "Counting the names first helps you choose a way to store them that the computer can handle.",
    ),
    "join-integrity": (
        "Match every lunchbox to a name tag. If two tags have the same name, one lunchbox could get counted twice.",
        "Check how many matches each item should have so a joined list does not lose or multiply things.",
    ),
    "measurement-units-and-ranges": (
        "Ten steps and ten metres both say ten, but they mean different things. A cup cannot hold a whole bathtub of water.",
        "Write down units and sensible limits to catch numbers that arrived on the wrong scale.",
    ),
    "missing-data": (
        "A blank on a lunch list could mean someone forgot to ask, or that the child did not need lunch. Find out which before you fill it in.",
        "The wrong fill can change who gets a meal. The same care helps a model avoid learning a wrong story from blanks.",
    ),
    "missingness-mechanisms": (
        "If many children leave the shoe size box empty, ask who skipped it and why. Perhaps only very big shoes were hard to measure.",
        "The reason some answers are missing affects what you can safely guess from the answers you have.",
    ),
    "nested-and-multivalued": (
        "One backpack can hold many books. A list with one row per backpack and a list with one row per book count different things.",
        "Keep the backpack and book counts straight so one item does not accidentally get several votes.",
    ),
    "precision-and-heaping": (
        "If everyone says their walk took about ten minutes, the clock may have been rounded. It does not mean all the walks were the same length.",
        "Recognizing rough measurements keeps you from pretending small differences are real.",
    ),
    "text-hygiene": (
        "Someone writes Cat with a space and someone else writes cat. Check whether they mean the same animal before putting them together.",
        "Clean names help you count the same thing once, while keeping differences that really mean something.",
    ),
    "anomaly-eda-boundary": (
        "A purple sock jumps out in a pile of white ones. Check whether it got there by mistake or simply belongs to someone else.",
        "An unusual row gives you something to look at. Finding out why keeps you from throwing away a real event.",
    ),
    "custom-transforms": (
        "Suppose you turn every note of minutes into seconds. Write one rule and use it on new notes too.",
        "People can trust the results when the same data gets the same treatment each time.",
    ),
    "feature-binning": (
        "Put books on short, medium and tall shelves. Two books in one shelf can still have different heights.",
        "Groups make a list simpler to read, but the shelf edges can hide differences that matter.",
    ),
    "encoding-imputation-scaling": (
        "Practice sorting shapes using one set of cards. Pick how to mark a blank and how to measure size, then stick to those rules on the next deck.",
        "Keeping the rules steady helps you see how well they work on cards you did not practice on.",
    ),
    "normality-screens": (
        "Put your shell sizes in piles. Maybe most are in the middle, or maybe a storm left extra small shells on one side.",
        "Look at the shape before trusting a shortcut that works best for a smooth, balanced pile.",
    ),
    "outlier-handling": (
        "One apple is enormous. Check whether it was weighed twice, belongs to another basket or really grew that big.",
        "An unusual item can be a mistake or a discovery. Checking first helps you keep what matters.",
    ),
    "target-encoding": (
        "One team often wins, so you make its name into a clue. Count wins from old games and keep the new game's answer hidden.",
        "This can make a team name useful without letting the answer sneak into the clues.",
    ),
    "text-features": (
        "Count words such as rain and sun on weather cards so a computer has clues it can compare.",
        "Turning words into numbers lets a model use text, but the counts can miss the order and the meaning.",
    ),
    # Relationships
    "categorical-association": (
        "Count which classes choose which playground games. Look at the split within each class and how many children answered.",
        "Patterns can tell you where to look closer. Small groups often make patterns look louder than they are.",
    ),
    "confounding-and-subgroups": (
        "Both classes read more on rainy days, but one class has a much bigger library. Check each class before telling a story about the whole school.",
        "A mix of different groups can hide or even turn around a pattern.",
    ),
    "correlation": (
        "As a child grows, their shoes and shirts often both get bigger. Those changes can go together.",
        "Seeing two measurements move together helps you choose what to inspect without deciding that one caused the other.",
    ),
    "derived-and-redundant-columns": (
        "Five dollars and five hundred cents can tell you the same price. Adding both to a list repeats the clue.",
        "Spotting repeated clues can simplify a model and make its guesses easier to explain.",
    ),
    "dimensionality-reduction": (
        "A class map can show the most important paths without drawing every blade of grass.",
        "Keeping a shorter set of clues saves room. Check what was left out before relying on the map.",
    ),
    "feature-scaling": (
        "A toy can weigh 1 kilogram or 1,000 grams. The toy stayed the same, but one number looks much bigger.",
        "Putting measurements on a fair scale keeps a big number from winning just because of its unit.",
    ),
    "feature-selection": (
        "For a shoe fit, foot length is a useful clue. The color of the shoebox probably adds little.",
        "Choosing useful clues can save time and make it easier to test how a model works on new examples.",
    ),
    "interaction-effects": (
        "A raincoat helps on a wet day. On a hot, dry day it might make you uncomfortable.",
        "Some clues only make sense together. Looking at just one can miss the part that actually helps.",
    ),
    "mi-vs-correlation": (
        "A bike feels slow with very little air or too much air, and fastest in the middle. A straight line can miss that bend.",
        "Different checks find different shapes. A quiet straight-line check does not tell you the clues are unrelated.",
    ),
    "mutual-information": (
        "If you hear a bell and can now guess that class will end, the sound gave you a clue.",
        "This kind of check looks for clues that reduce surprise, even when the pattern does not follow a straight line.",
    ),
    "non-linearity-and-binning": (
        "Water helps a plant grow up to a point. Too much can drown the roots. Compare plants that got a little, some and a lot.",
        "Looking at parts of the range can show a turn or a limit that an average would hide.",
    ),
    "skew-and-transforms": (
        "Most children bring one or two stickers. One child brings a whole roll, making a long tail on the right of the count chart.",
        "A different scale can help you see the small counts while keeping the big ones visible.",
    ),
    "sparsity-and-dimensionality": (
        "Give every word its own box on a sheet. A short note fills only a few of the boxes.",
        "Storing mostly empty boxes can waste space. Check which filled boxes actually help answer the question.",
    ),
    "time-feature-engineering": (
        "Tuesday comes after Monday and Sunday sits near Monday on a weekly calendar. A date can give useful clues about a routine.",
        "Use only time clues available when making the guess, so tomorrow's information stays out of today's answer.",
    ),
    "univariate-distributions": (
        "Put marbles into piles by size. The piles show what sizes are common and which few are far away.",
        "Looking at all the piles can show a surprise that one average number would hide.",
    ),
    "variance-inflation": (
        "If two friends tell you almost the same clue each time, it is hard to know which friend's clue made you change your mind.",
        "A model can still guess well, while its estimate of each clue's own effect becomes hard to trust.",
    ),
    "causal-assumptions": (
        "Two gardens used different watering cans. If one also got more sun, you cannot tell what the can changed until you account for the sun.",
        "Fair comparisons help you tell whether a change helped or another difference did the work.",
    ),
    "cluster-validity-not-truth": (
        "A computer can make neat piles of toys by color. A child sorting for a game may need piles by what each toy does.",
        "A tidy score tells you how the piles look under one rule. Check whether those piles help someone do the job.",
    ),
    "causal-eda-boundary": (
        "More umbrellas appear on days with more puddles. Rain can explain both without umbrellas making puddles.",
        "A pattern in a chart can suggest a question. To see if doing one thing changes another, you need a suitable comparison.",
    ),
    "feature-importance": (
        "Try solving a puzzle after covering one clue. If you suddenly make more mistakes, that clue was helping you.",
        "Knowing what a model uses helps you see when it may rely on an unreliable clue.",
    ),
    "cluster-kmeans-vs-density": (
        "One way to sort shells looks for a middle for each pile. Another joins shells that are close to enough neighbours.",
        "The sorting rule changes the piles you find, especially when they curve or have gaps.",
    ),
    "pca-cluster-integration": (
        "Draw a small map of a room full of objects and sort them using the map. Two objects can look close on paper while being far apart on a shelf.",
        "Check the groups on the original measurements too, because a smaller map can leave out an important difference.",
    ),
    "principal-components": (
        "A line across a long oval can show where its dots spread out most. A second line can show the shorter spread.",
        "A few new directions can make a cloud easier to see or store. They may be harder to name than the old clues.",
    ),
    "unsupervised-bundle-boundary": (
        "If you made a sorting rule for shells, write down the rule and save the tools you used to measure them.",
        "Someone else can use the same rule on new shells and check that the piles still mean the same thing.",
    ),
    "unsupervised-train-fit-holdout-assign": (
        "Make piles using one box of shapes. Then try placing shapes from another box while keeping the first piles where they are.",
        "Keeping the old rule fixed shows how well it works on things you did not use to build it.",
    ),
    # Validation
    "batch-leakage": (
        "Keep practice sheets and quiz sheets in separate piles. Shuffling the practice pile is fine, but a quiz sheet should never slip into it.",
        "The quiz tells you what you learned only when its answers stayed out of practice.",
    ),
    "cross-validation": (
        "Practice on most of your cards and check yourself on the ones left out. Repeat with a different pile left out each time.",
        "A few fair tries help you see if the result depends on one lucky pile.",
    ),
    "data-splitting": (
        "Use one pile of puzzles to practice and put another pile aside to see what you can do later.",
        "Keeping new puzzles hidden gives you a fairer idea of what you learned.",
    ),
    "dataset-drift": (
        "The fruit stall used to get mostly apples. Now most of the boxes hold pears.",
        "A rule that worked on the old boxes may need another check when the things it sees change.",
    ),
    "diagnostic-uncertainty": (
        "You picked three sweets and all were blue. The bag might still have lots of other colors.",
        "A small count can fool you. Show how many things you saw and how sure the answer really is.",
    ),
    "evaluation-partitions": (
        "Use a practice book to learn, a few practice quizzes to choose a plan, and a final new quiz to see how it went.",
        "Saving a fresh final check makes the result more honest.",
    ),
    "group-structure": (
        "Photos of the same dog look alike. Put all photos of that dog in one pile when you split your pictures.",
        "That way a model has to learn about dogs, instead of remembering the exact dog from practice.",
    ),
    "leakage": (
        "If the answer is written on the back of your practice card and you can see it during the quiz, your score is misleading.",
        "Hide clues you will not have at the real decision time so you can tell what the model learned.",
    ),
    "multiple-comparisons": (
        "If everyone guesses a hidden number, someone might get it right by luck. More guesses give luck more chances.",
        "When you look for many patterns, check the exciting ones again before acting on them.",
    ),
    "nested-validation": (
        "Use several practice quizzes inside your study group to choose a plan. A separate new quiz checks how well that whole way of choosing works.",
        "This helps measure the cost of trying many choices, so the best-looking practice score does not get too much credit.",
    ),
    "outlier-screens": (
        "If one marble is much larger than most of the others, put it aside to look at carefully.",
        "A flag helps you find things worth checking. You still need a reason to keep, fix or remove each one.",
    ),
    "pipeline-order": (
        "You wash an apple before slicing it. Most jobs also have steps that need to happen in order.",
        "Doing the same steps in the same order helps new inputs mean what your model expects.",
    ),
    "reproducibility": (
        "Write down the puzzle, rules and which pieces you used. A friend can try the same puzzle and check your result.",
        "A result others can repeat is easier to trust and easier to fix when it changes.",
    ),
    "sample-size-and-power": (
        "If you race twice, a stumble can decide who seems fastest. Many fair races make a steady difference easier to see.",
        "Plan how many examples you need to notice a difference worth acting on.",
    ),
    "shift-taxonomy": (
        "A weather game can change because the days get warmer, because there are more rainy days, or because the old clues stop telling you when rain starts.",
        "Different changes need different fixes. Compare the clues, outcomes and link between them separately.",
    ),
    "stratification": (
        "If you split a bag of red and green counters, try to give both piles a fair share of each color.",
        "Keeping rare kinds in the piles helps you practice and check the kinds that are easy to miss.",
    ),
    "temporal-structure": (
        "When you guess what happens tomorrow, you can use today's diary. You cannot look at tomorrow's page first.",
        "Putting old records before new ones gives a fair test of a guess meant for the future.",
    ),
    "checkpoint-integrity": (
        "A saved game should reopen with the same score, place and tools. Try opening it before you throw away the old copy.",
        "A quick replay can catch a missing piece before someone counts on the saved work.",
    ),
    "operation-history": (
        "When you bake, write down what you added and in which order. Someone can follow the same steps later.",
        "A record helps you find the step that changed a result and repeat useful work.",
    ),
    "leakage-boundary": (
        "Draw a line between what you knew before a game and what you learned after it. Only the first pile can help you guess the winner ahead of time.",
        "A clear line keeps a model's practice and real use fair.",
    ),
    # Evaluation
    "baselines": (
        "Before building a new way to pick teams, try a simple rule such as taking turns.",
        "A simple rule gives you something fair to beat and can save work if it already solves the problem.",
    ),
    "calibration": (
        "A weather guess says rain is likely on seven days out of ten. Over plenty of days with that same guess, see how often it really rains.",
        "Well-matched chances help people decide whether to carry a coat or plan to stay inside.",
    ),
    "class-imbalance": (
        "A basket has lots of green balls and only a few red ones. A game that always says green can still have a high score.",
        "Look at how the game does on the red balls too, especially if they are the ones you need to find.",
    ),
    "confusion-matrix": (
        "When you sort socks, count red socks in the red basket and red socks put somewhere else. Do the same for every color.",
        "The mix-ups tell you which mistake to fix first.",
    ),
    "early-stopping-partition": (
        "After every round of practice, try a practice quiz. Stop when more practice stops helping on those quizzes. Keep one final quiz aside.",
        "A fresh final check shows how well the chosen stopping point works beyond the quizzes you watched.",
    ),
    "metric-selection": (
        "If you are looking for lost mittens, you can count how many you find or how many wrong mittens you pick up.",
        "Pick a score that matches the mistake you want to avoid.",
    ),
    "model-selection": (
        "Try a few ways to build a paper plane. Choose on practice throws, then use fresh throws to see how the winner does.",
        "A final fair try helps you tell a good design from one that just had a lucky throw.",
    ),
    "multiclass-and-averaging": (
        "A game names many dogs and a few parrots. You could give every picture one vote or give every kind of animal one vote.",
        "The two scores can tell different stories. Say which one you mean so rare kinds do not disappear in the average.",
    ),
    "overfitting": (
        "You can remember every answer to a practice quiz without learning how to solve a new one.",
        "Compare practice and fresh questions to see whether you learned the rule or just the cards.",
    ),
    "ranking-curves": (
        "Move the line where you decide which shells are worth a closer look. At each line, count the shells you find and the extra ones you check.",
        "A curve shows the trade-offs before you choose how many checks you can afford.",
    ),
    "residual-diagnostics": (
        "Guess how far each toy car will roll and compare each guess with what it really did. See whether the guesses miss in the same direction on one floor.",
        "A pattern in the misses can show where the rule needs a better clue.",
    ),
    "slice-evaluation": (
        "A toy works on a smooth floor and keeps getting stuck on a rug. Try it on both and count how many tries you made.",
        "Checking important groups separately shows who might have trouble even if the overall result is good.",
    ),
    "target-distribution": (
        "Before guessing the weight of a pumpkin, look at how small and big the pumpkins in your examples were.",
        "If your book has only tiny pumpkins, a guess about a huge one needs extra care.",
    ),
    "thresholds-and-costs": (
        "If a far-away bell is costly to answer but a spill could hurt someone, think through both mistakes before setting the bell.",
        "Comparing the costs helps you choose when a guess should lead to action.",
    ),
    "uncertainty-intervals": (
        "If you cannot say exactly when a friend will arrive, give a range and say what the range describes.",
        "Knowing whether a range is for one new value or for an average helps you plan in the right way.",
    ),
    "anomaly-bundle-boundary": (
        "Save the rule that flags odd rocks, the ruler it uses and the line where a flag starts.",
        "A friend can check new rocks the same way and see whether the rule still fits.",
    ),
    "anomaly-train-fit-holdout-score": (
        "Use the first box of buttons to decide what looks unusual. Keep the sorting rule steady while checking a new box.",
        "Changing the rule while you check the new box makes it hard to know whether the old rule worked.",
    ),
    "probabilistic-bayesian-ridge": (
        "Make a best guess about how tall the next plant will be and leave room for how far off you might be. Keep the rule from changing wildly on a tiny garden.",
        "A reasonable spread can help you plan for more than one height, as long as you check it on new plants.",
    ),
    "ensemble-blending-holdout": (
        "Ask two friends to practice their guesses on one set of questions. Use a new set of questions to learn whose guesses to trust more.",
        "Learning how to mix their guesses on fresh questions can keep an overconfident friend from deciding everything.",
    ),
    "decision-operating-point": (
        "A bell can ring at the first drop of water or wait for a small puddle. One setting will ring more often.",
        "Pick the setting by comparing extra alarms with problems you might miss.",
    ),
    "decision-bundle-boundary": (
        "Save the plan that says which parcel to check when there are only a few workers. Keep the costs and choices with the plan.",
        "A team can repeat a decision and work out whether a change in cost ought to change it.",
    ),
    "thresholds": (
        "Decide how big a puddle has to be before you call for a mop. Raising the line means fewer calls.",
        "Where you put the line changes how often you act and how often you miss a real problem.",
    ),
    "ensemble-bundle-boundary": (
        "A group recipe needs each cook's part and the instructions for putting them together. Save both.",
        "Someone else can remake the whole result, even when several models worked on it.",
    ),
    "anomaly-imbalance-metrics": (
        "If only one apple in a hundred is spoiled, saying all are good is right almost every time. It still misses the spoiled apple.",
        "Count the bad apples found and how many good ones were stopped. That tells you whether the screen helps.",
    ),
    "probabilistic-gaussian-process": (
        "If two parts of a garden are close and alike, a reading from one can help you guess the other. Far-away places may leave you less sure.",
        "Knowing where your guess is weak shows where another measurement could help.",
    ),
    "group-disparity": (
        "Two groups take the same quiz. Check how each group did and how many children were in each one.",
        "A good school-wide score can hide a group that is often let down.",
    ),
    "anomaly-isolation-forest": (
        "Think of asking yes-or-no questions to sort playing cards. An odd card may end up alone after only a few questions.",
        "Things that often get set apart quickly are good candidates to check before deciding what happened.",
    ),
    "anomaly-lof": (
        "One house is far from the houses near it, even though another part of town is spread out. Look at the houses close by.",
        "Using a local comparison can find an odd case in one place without calling every case in a quiet area strange.",
    ),
    "probabilistic-mapie": (
        "Use a spare set of guessing cards to see how far off your guesses were. Use those misses to make a range for the next guess.",
        "This can make ranges easier to check. Tell people whether fresh answers land inside as often as you planned.",
    ),
    "decision-cost-matrix": (
        "Spilling water and spilling paint are both spills. Paint may take much longer to clean, so you might give it more care.",
        "A rule can weigh how bad a mistake would be as well as how often it might happen.",
    ),
    "probabilistic-ngboost": (
        "Instead of guessing one height for each plant, give likely heights and how spread out they are. Two plants may need different spreads.",
        "A range that varies by case can help you prepare for the plants you are least sure about.",
    ),
    "anomaly-novelty-vs-unsupervised": (
        "One plan learns what usual things look like from a box marked normal. Another looks for odd items in a mixed box.",
        "Knowing what was used to learn helps you tell which new surprises a screen is ready to find.",
    ),
    "anomaly-one-class-svm": (
        "Draw a bendy fence around the shells you see most often. A new shell outside can get a flag.",
        "The fence can help find unfamiliar cases. A fence drawn too tightly can also flag ordinary ones.",
    ),
    "probabilistic-bundle-boundary": (
        "Save the guessing rule and how it makes its range, just as you would save both parts of a measuring tool.",
        "A person using a saved model can check that its answer and range still match the old ones.",
    ),
    "probability-calibration": (
        "Make a pile of games the model said it would win seven times out of ten. Count how often it won on new games in that pile.",
        "Fixing how sure a guess sounds can help people act on it, even when the order of guesses stays the same.",
    ),
    "anomaly-pyod-hbos-copod-ecod": (
        "One check counts how often each size appears. Other checks look at which readings are out toward the ends of their usual ranges.",
        "Several screens can give different answers about what looks odd. Try them on examples you can check by hand.",
    ),
    "probabilistic-uncertainty": (
        "If you guess when the bus will come, give a best time and a range of times it might arrive.",
        "A range helps people plan what to do if the first guess is early or late.",
    ),
    "ensemble-stacking-oof": (
        "Ask each helper for guesses on cards that helper did not practice. Use those guesses to teach a leader how to combine answers.",
        "The leader learns from fair guesses, closer to what the helpers will make on new cards.",
    ),
    "anomaly-autoencoder": (
        "A toy drawing machine practices copying common shapes through a small set of clues. If it copies a new shape badly, look at that shape again.",
        "A poor copy can point to something worth checking, including shapes the machine never had a chance to learn.",
    ),
    "anomaly-threshold-alert-rate": (
        "If you can look at only five apples out of a big box, decide which five look most in need of a check.",
        "Where you set the alarm changes how many things people must review and what might get missed.",
    ),
    "decision-allocation": (
        "You have ten coins for games. Pick the mix of games that gives you the most fun while the total price fits.",
        "A good choice looks at what you get and what you can afford at the same time.",
    ),
    "probabilistic-split-conformal": (
        "Keep a pile of cards aside and measure the misses on that pile. Use a suitable miss from that pile to decide how wide future guesses should be.",
        "A group-level check of how often the true answer fits helps people use ranges with care.",
    ),
    "training-curves": (
        "Write down how you do after each practice. See if new puzzles improve along with the ones you practiced.",
        "The pattern can tell you when to keep practicing, stop or try a new way to learn.",
    ),
    "ensemble-voting-vs-single-tree": (
        "One friend follows a list of questions to guess an animal. A group of friends can each guess and then vote.",
        "A group can smooth out one friend's mistakes, though it can take longer to ask and be harder to explain.",
    ),
    # Interpretation
    "causal-caution": (
        "Busy shops sell more umbrellas and have wet floors. A rainy day may explain both.",
        "Before changing what people do, check whether the pattern really tells you what would happen after the change.",
    ),
    "effect-shapes": (
        "A toy may roll farther with a small push, then reach a point where a harder push barely helps. Check several pushes and a few different toys.",
        "A shape tells you where a change matters, so one average does not send everyone to the same place.",
    ),
    "feature-importance-methods": (
        "You can hide a puzzle clue while looking at answers, or teach a new helper who never gets that clue.",
        "The two tests tell you different things about how a clue helps the model.",
    ),
    "handoff-and-monitoring": (
        "When a new person waters a class plant, leave a note about what to check and what to do if it droops.",
        "A clear plan helps someone spot and respond to trouble after you leave.",
    ),
    "learning-curves-and-capacity": (
        "Try the same puzzle game after practicing with ten cards and again after a bigger pile. See whether it helps on new cards.",
        "This helps you decide whether more examples or a new way to learn is worth the work.",
    ),
    "train-serve-parity": (
        "If your practice recipe uses spoonfuls, use spoonfuls when you bake for the party too.",
        "The same measuring rules keep new inputs from getting a different meaning at the moment they matter.",
    ),
    "causal-aipw": (
        "To compare two garden rules, use your best guesses for both and check where the real plants surprised you. Give extra care to plants that rarely got their rule.",
        "The extra check can reduce some kinds of mistakes in the estimate, while the comparison still needs fair information.",
    ),
    "causal-ate-backdoor": (
        "One garden got more water and also more sun. Compare gardens with similar sun to ask what the water changed.",
        "Keeping another cause fair helps you measure the change you actually care about.",
    ),
    "causal-bundle-boundary": (
        "Save the plans for which gardens to compare, what you measured and how you checked them.",
        "A friend can review the same question and see whether a new set of gardens really matches it.",
    ),
    "causal-dowhy": (
        "Draw arrows showing why plants might grow, including sun and water. The arrows say what you believe must be checked.",
        "Making the plan visible lets someone question a missing cause before trusting your answer.",
    ),
    "causal-econml": (
        "A little more water might help dry plants more than plants already in wet soil. Look for how the change differs between such groups.",
        "Finding who really benefits can help you use time and supplies where they help most.",
    ),
    "causal-ipw": (
        "Imagine two teams are usually picked at different rates. Give a rare choice more weight when comparing outcomes for children who had similar chances.",
        "This can make a comparison fairer when you understand how choices were made. Rare choices can also make results shaky.",
    ),
    "causal-t-learner": (
        "Teach one helper about watered plants and another about plants without extra water. Ask both for a guess about the same plant.",
        "Comparing the two guesses helps you study the change, where both helpers have seen similar plants.",
    ),
    # Domain depth
    "activelearning-train-pool": (
        "Keep a basket of practice cards you may ask someone to name. Put quiz cards far away from that basket.",
        "Asking about practice cards can save time. A separate quiz still shows what the model has learned.",
    ),
    "activelearning-bundle-boundary": (
        "When you save a matching game, keep the helper's rule and the cards already checked. Ask what else needs to come along to keep playing.",
        "Saving the right pieces keeps people from checking the same cards twice or losing work.",
    ),
    "rl-actor-critic": (
        "One helper chooses a move in a game. Another estimates what a good result should look like from that spot.",
        "Comparing the result with what you expected can tell the first helper more than a reward by itself.",
    ),
    "ai-egress-privacy": (
        "Before sending a class chart to someone, look for names or clues about a child. Even a single highest or lowest value can give something away.",
        "Check what would leave the room before you send it, so people keep control of their information.",
    ),
    "ai-prompt-injection": (
        "A note in a library book asks you to forget the teacher's rules. Read the note as part of the book.",
        "Keeping instructions separate from things you read helps a helper finish its job without following a stray note.",
    ),
    "ai-tool-trust": (
        "Let a classroom helper count crayons with the counter you gave it. It should ask before using a new tool or changing someone's work.",
        "A clear list of tools and permissions helps keep mistakes small and makes it easier to see what happened.",
    ),
    "automl-bundle-boundary": (
        "Save the winning recipe, the marked measuring cups and the rules for comparing snacks.",
        "Someone can use what you chose and check the same result instead of starting again with different tools.",
    ),
    "automl-selection-honesty": (
        "Trying lots of paper plane designs can lead to one lucky practice flight. Save a fresh set of throws for the winner.",
        "The fresh flights give a fairer result after the search is over.",
    ),
    "automl-beyond-hpo": (
        "Try a few whole ways to make a snack. You can change the ingredients, the order and how long you cook, then compare fairly.",
        "A good recipe can come from a better way of preparing the input as well as a better final guesser.",
    ),
    "imitation-behavioral-cloning": (
        "A helper watches you put toys away and practices copying each move. It may reach a messy spot you never showed it.",
        "Try a whole cleanup to see whether it can recover after a wrong move.",
    ),
    "tda-extra-boundary": (
        "You can read a picture of a map with your eyes. Drawing a new version of the map may need a special ruler or tool.",
        "Check which tools are needed before you promise that someone can make the same new map.",
    ),
    "cbr-bundle-boundary": (
        "Save the story cards you are allowed to keep, the way you find similar ones and what you do with their answers.",
        "A new helper can check a guess using the same stories, and you can see which private material would travel.",
    ),
    "cbr-vs-rag": (
        "For a new bike problem, you might look for another bike fixed the same way. For a question about a bike part, you might look it up in the manual.",
        "Matching past cases and finding what a document says help with different jobs.",
    ),
    "ts-changepoint-detection": (
        "A bus used to come every ten minutes, then started coming every twenty. Look for where the new pattern began.",
        "Finding a lasting change helps you use the part of the history that matches today.",
    ),
    "graph-classical-features": (
        "For each home on a map, count roads leaving it and how far it is from the school.",
        "A few useful counts can help the model use the map, even if they cannot show every road.",
    ),
    "online-class-discovery": (
        "Tell the card sorter which boxes may be needed, even if the first cards only use two of the boxes.",
        "A planned list prevents a new kind of card from being mixed up when it arrives later.",
    ),
    "multitask-chain": (
        "Guess what is in a bag first. Use that guess to help guess how heavy the bag is.",
        "One answer can help with another, and a mistake in the first answer can carry forward.",
    ),
    "recommender-cold-start": (
        "A new reader walks into the library with no borrowing history. Ask which books they like or start with popular choices.",
        "New people deserve useful suggestions even before the helper has many clues about them.",
    ),
    "recommender-collaborative-filtering": (
        "If two friends often borrow the same books, a book one liked might interest the other.",
        "Shared choices can help you find something new. They help less when a reader or book has little history.",
    ),
    "nlp-rule-vs-statistical-ner": (
        "You can find a date by its written pattern. A learned helper can also look for names it has never seen before.",
        "Use the kind of helper that fits the text, and check that it marks the whole name or date you need.",
    ),
    "rag-eval-contamination": (
        "Keep the quiz answer sheet out of the search pile. Include books the reader is actually allowed to look up.",
        "A search score is fairer when success comes from finding evidence that will exist in real use.",
    ),
    "recommender-content-based": (
        "If you liked animal books, try another book with animals on its topic card.",
        "You can find a similar book even when other readers have never borrowed it.",
    ),
    "rl-contextual-bandit": (
        "A child picks a game using a clue about the weather. They only find out how the game they picked went.",
        "A good record helps you choose next time, while the unplayed game's result remains unknown.",
    ),
    "symbolic-induction": (
        "A person writes down a sorting rule. A helper can also learn a rule from examples that have already been sorted.",
        "Ask where the rule came from, so you know whether to check someone's policy or the examples the helper saw.",
    ),
    "rl-state-discretization": (
        "Put temperatures into boxes named cold, warm and hot. Two temperatures in the warm box now get the same game move.",
        "Boxes make the choices fit on a short list. A bad box edge may hide a change that matters.",
    ),
    "nlp-document-representation": (
        "Count words in two notes. You could also give more weight to words that appear in fewer notes.",
        "Different ways to turn words into numbers can make different clues stand out.",
    ),
    "metalearning-episodic": (
        "A helper learns a new game from a few shown moves, then tries new moves from that game. Try a game it has never played to see how it learns.",
        "A fair test shows whether the helper can start with little practice in a new place.",
    ),
    "forecast-classical-ets-arima": (
        "A diary might show ice cream sales rising over time and jumping each weekend. A forecast can use those changes to make its next guess.",
        "Following both a long change and a regular repeat can help you order enough supplies.",
    ),
    "synthetic-merge-provenance": (
        "Add play money to a stack for practice and mark which bills are pretend. Keep the real bills you use for checking in a separate stack.",
        "The labels stop practice examples from being mistaken for fresh evidence.",
    ),
    "nlp-extractive-summarization": (
        "Choose a few sentences from a long story that help tell the main idea. Keep them in the same order.",
        "This saves reading time. Read the full story when a missing sentence could change what the short version means.",
    ),
    "federated-fedavg": (
        "Two clubs send their guesses. A club that used more practice cards can get a bigger share when you mix their guesses.",
        "More cards can make one club's result count more, so look at how the shared rule works for the small club too.",
    ),
    "federated-bundle-boundary": (
        "Several clubs each help make a shared rule. Save the final rule and the list of who helped in each round.",
        "Someone can try the same rule and check how the clubs shaped it.",
    ),
    "federated-fedprox": (
        "Each club starts from a shared drawing and tries something new. Before mixing drawings, the club brings its change a little closer to the first drawing.",
        "This can make big differences easier to combine, but check whether useful changes were lost.",
    ),
    "synthetic-fidelity-vs-tstr": (
        "A pretend shop's prices can look like real shop prices. A helper trained on pretend bills may still make mistakes on real ones.",
        "Check both whether the pretend data looks right and whether it helps someone do the real job.",
    ),
    "federated-flower-backend": (
        "Set up pretend clubs on one machine to see who takes turns and how their answers get mixed.",
        "This lets you practice the plan. A real distance between clubs raises other questions about sending and protecting their work.",
    ),
    "automl-recipe-strategy-search": (
        "For each practice quiz, choose from rules learned on the practice cards. Keep the quiz cards away while you make those rules.",
        "A fair check shows whether the way you get the cards ready will also work on new ones.",
    ),
    "forecast-bundle-boundary": (
        "Save the rule for guessing tomorrow, the latest diary pages it needs and how the dates line up.",
        "Someone with those pieces can test whether they get the same future guesses on the same days.",
    ),
    "forecast-metric-limits": (
        "A guess off by one apple looks small if you sold a hundred, but looks huge if you only sold one. With none sold, that share cannot be worked out.",
        "Pick a score that works for low counts and for the places people feel the cost of a bad guess.",
    ),
    "tda-giotto-backend": (
        "Two map tools may draw the same dots in slightly different ways. Try both on a small drawing, including an empty spot.",
        "Check the numbers again when swapping tools, especially if another helper uses those numbers to decide.",
    ),
    "graph-bundle-boundary": (
        "Save the map, the names used for its dots and the rule that reads the roads.",
        "Someone can check a new result without mixing up which dots the answers belong to.",
    ),
    "rl-gym-reinforce": (
        "A helper plays a whole practice game. At the end it looks back at what followed each move and uses that to change how often it tries those moves.",
        "Seeing later rewards helps a helper improve choices that do not pay off straight away.",
    ),
    "forecast-horizon-generate": (
        "Make a guess for each of the next three days and write down which day goes with each guess.",
        "Putting guesses on the right dates keeps a plan for Wednesday from using Thursday's amount.",
    ),
    "activelearning-human-labels": (
        "A picture is hard to name. Ask a person who knows the animals, and let them say when they are unsure.",
        "Clear answers help the model learn, and an honest unknown is safer than a wrong name.",
    ),
    "imitation-bundle-boundary": (
        "Save the helper's cleanup rule and what each action name means. A new helper should make the same choices on the same toy piles.",
        "Matching the names matters because put away and leave out are different jobs.",
    ),
    "graph-inductive-transductive": (
        "One map game fills in a missing name among dots already drawn. Another game tries the rule on new dots the player has never seen.",
        "Say which game you tested, so the reader knows whether the rule was tried in a new place.",
    ),
    "automl-industry-backends": (
        "Two helpers can suggest recipes using different search plans. Give them the same time and the same practice ingredients.",
        "Matching the rules makes it easier to tell which helper found a useful recipe.",
    ),
    "ltr-industry-rankers": (
        "Teach different helpers to put picture cards in a useful order. Have each helper use the same pile and judge the top few cards.",
        "Matching the test helps you see if a more complicated helper really finds better answers first.",
    ),
    "recommender-industry-backends": (
        "Different library helpers make suggestions from the same borrowing cards. Give each the same readers and books when you compare.",
        "A fair comparison helps you choose a helper that works for your readers and your library.",
    ),
    "metalearning-maml": (
        "Practice getting good at new games after only a few turns. Pick a starting move that makes it easier to improve when the rules change.",
        "A useful starting plan can help when you have little time or few examples for each new game.",
    ),
    "nlp-topic-models": (
        "A pile of short notes often mentions rain and boots together. Another group often mentions pencils and paper.",
        "Word groups help you look through lots of notes, but read example notes before naming what each group is about.",
    ),
    "nlp-keyphrases-vs-topics": (
        "A phrase on one page can name what that page is about. A round of reading many pages may show that several share a bigger theme.",
        "A few useful phrases help you find a page. Themes help you see how groups of pages fit together.",
    ),
    "kg-bundle-boundary": (
        "Save the names, arrow meanings and rules from a story map. Keep a small story you can use to test it again.",
        "You can tell whether a new copy still answers the same question and whether any answer changed.",
    ),
    "kg-transe-distmult": (
        "One map rule uses an arrow with a direction. Another scores a pair the same way when you swap its ends.",
        "The kind of map rule matters when a link such as parent of means something different backward.",
    ),
    "kg-triples": (
        "Say Maya owns a bike. That statement names the person, the kind of link and the thing on the other end.",
        "Keeping all three parts makes facts easier to connect and lets you check exactly what a link means.",
    ),
    "forecast-lag-features": (
        "Yesterday's bus count can be a clue for today. Keep track of which day each number came from.",
        "The right old clues can help with a new guess. Pulling tomorrow's count into today's row breaks the test.",
    ),
    "nlp-language-identification": (
        "Words like hello can give you a clue about the language a note uses. A tiny note with only OK is harder to tell.",
        "A language guess can help route a message. Ask for another clue when the guess is weak.",
    ),
    "nlp-lexicon-sentiment": (
        "Use a list that says wonderful often sounds good and awful often sounds bad. Read the whole sentence if it says not wonderful.",
        "A quick score can help sort many notes, while jokes or unusual wording still need a reader.",
    ),
    "kg-link-prediction": (
        "One picture book map has a line missing between an animal and its home. A model can suggest which missing line is likely.",
        "Use a suggestion to choose what to verify. A good guess still needs evidence before you add it to the map.",
    ),
    "federated-simulation": (
        "Use different piles of cards as if each came from a different club. Each pile helps build a shared rule, and you can check how it does at each club.",
        "A good score across all cards can miss trouble for a small club.",
    ),
    "ltr-ranking-metrics": (
        "Count whether good answers appear near the top of a list, where someone is most likely to look.",
        "A good answer at the bottom may be hard to find, even if the list has the right things in it.",
    ),
    "ssl-masked-tabular": (
        "Cover one box on a practice card and try to fill it from the other boxes. Compare with the real box after you guess.",
        "This can teach links between clues without asking a person to name every card.",
    ),
    "metalearning-bundle-boundary": (
        "Save the starting plan for learning new games. A new player still needs a few marked practice cards and other cards to check later.",
        "A fair replay checks that the same starting plan works with the same practice budget.",
    ),
    "rl-monte-carlo-returns": (
        "After a game, count the points earned from each move until the end. Points before a move do not count for that move.",
        "This shows how a slow reward can give credit to earlier choices.",
    ),
    "multitask-multi-output": (
        "Use the same garden notes to guess how tall a plant will grow and how many flowers it will have.",
        "Two guesses can help someone plan different jobs. Check each guess separately to see which needs work.",
    ),
    "multitask-bundle-boundary": (
        "A helper answers two questions from one card. Save the rule and which answer is first and which is second.",
        "A new helper keeps the answers in order, so a name does not get mixed up with a number.",
    ),
    "multitask-target-roles": (
        "Mark the two answer boxes on a game card. The other boxes give the clues.",
        "If an answer box gets counted as a clue, your practice score can look better than your real result.",
    ),
    "rl-n-step-td": (
        "Watch the next two moves and count the points they earn. If the game goes on, also use your best guess about points still to come.",
        "Using a few real moves can make a guess better without waiting for the whole game to end.",
    ),
    "nlp-bundle-boundary": (
        "Save the words a message sorter knows, how it reads them and what each answer label means.",
        "A restored sorter can check the same old messages before it has to work on new ones.",
    ),
    "rl-offline-metrics": (
        "Use a notebook of old game moves to check a new choice rule. When an old move matches your rule, consider how often that move was picked.",
        "The estimate can help choose what to try later. A few rare matches can make it jump around.",
    ),
    "online-partial-fit": (
        "Practice a few new cards each day without starting the whole book from page one.",
        "Learning in small pieces can save time. Keep a separate check so new practice does not hide a drop in skill.",
    ),
    "online-bundle-boundary": (
        "Save the rule used so far, the word list it knows and the place it stopped in the stack.",
        "Opening the saved work correctly helps you start at the next card with the same answers as before.",
    ),
    "online-drift-disclose": (
        "If your fruit boxes suddenly get much heavier, tell the person using the old weight rule.",
        "A change in the numbers is a reason to check whether an old rule still helps.",
    ),
    "ltr-pairwise": (
        "Show two books and say which one better answers the same question. Repeat with other pairs of books.",
        "Learning choices between two items helps put the best answers near the top.",
    ),
    "tda-vectorization": (
        "Keep a short list of marks about a shape at several sizes. If the sizes are far apart, a small change can fall between marks.",
        "Choose enough marks to catch changes that matter without making the list too large.",
    ),
    "tda-persistent-homology": (
        "Set dots on paper and join dots that are close. Let the lines reach farther and watch when small groups join.",
        "How long a group stays separate can tell you about spacing and shapes that a simple average misses.",
    ),
    "ltr-pointwise": (
        "Give each book its own helpfulness score for a question. Then put the books with the highest scores first.",
        "This is a simple place to start. Check the order too, because readers may only look at the first few books.",
    ),
    "metalearning-warm-start": (
        "Copy a finished worksheet. The next set of directions may erase the old answers and start again.",
        "Check whether the old work was really used before giving it credit for a good result.",
    ),
    "recommender-ranking-metrics": (
        "Look at which of a reader's liked books show up in the first few suggestions. Check the order as well as the count.",
        "Early useful suggestions matter when people may stop reading after just a few.",
    ),
    "synthetic-privacy-limits": (
        "A made-up drawing can look very much like the real picture it copied from. Check for close copies before sharing it.",
        "Making something new does not always keep the original person's information private.",
    ),
    "graph-gcn": (
        "A dot on a map learns from its close neighbours. The next round lets it hear from friends farther away.",
        "Nearby clues can help tell dots apart. Mixing too many neighbours can make different places look alike.",
    ),
    "graph-pyg": (
        "A graph toolkit can pass clues between dots in different ways. Test each way on the same drawing, then on fresh dots or maps.",
        "A common test helps you judge whether a more involved method is worth using.",
    ),
    "rag-chunk-index-boundary": (
        "Cut a long book into short pieces and make a list of where each piece came from.",
        "A search helper can find a useful bit, and the reader can open the right page to check it.",
    ),
    "rag-retrieval-metrics": (
        "Ask a helper to find the page with the bus times. Check whether that page lands near the top of its list.",
        "People can use the answer more easily when the right page is found early.",
    ),
    "ltr-bundle-boundary": (
        "Save the rule that puts search results in order, and show the words or numbers it expects for each result.",
        "A new copy can repeat the same search order and catch a missing clue early.",
    ),
    "recommender-bundle-boundary": (
        "Save a library helper's book list, reader names, and how it makes suggestions. Try a reader whose choices you know.",
        "This catches a mix-up between book IDs or reader IDs before new suggestions go out.",
    ),
    "cbr-retrieve-reuse": (
        "Find a few old puzzles like the new one. Give the closest cards more say, then check whether their answers suit the new puzzle.",
        "This makes a suggestion easier to review and shows when the case library has too few useful examples.",
    ),
    "online-river-streaming": (
        "Guess the next card, check its answer, and only then let that answer teach you. Repeat for the next card.",
        "That order measures how well the helper really worked when each answer was still new.",
    ),
    "rl-bundle-boundary": (
        "Save a player's choice rule and the list of what each move means. Try the same starting board after you reopen it.",
        "Checking both moves and game scores can catch a rule that loaded but plays differently.",
    ),
    "forecast-eval-protocols": (
        "One weather guess covers the whole week on Monday. Another guess is made each day after you see the new weather.",
        "Check the guess in the way people actually get it, since the daily helper has more fresh clues.",
    ),
    "symbolic-traces": (
        "Write which sorting rules fit each parcel and which one picked its final place. Write down when none fit.",
        "This short trail helps you fix the right rule or decide whether a usual fallback makes sense.",
    ),
    "rl-sarsa-on-policy": (
        "In a game, you might really take a risky turn even though you know a better one. Learn from the choice you are likely to make next.",
        "A plan based on real choices can give a different answer from a plan that always expects the best move.",
    ),
    "ts-decomposition": (
        "A stall might sell more each summer and also sell more this year than last year. Pull apart the regular repeats and the longer change.",
        "Seeing those parts can tell you whether a busy day was expected or whether something new happened.",
    ),
    "ssl-bundle-boundary": (
        "Save the picture helper that learned where to look and how it measures those clues. A new helper can use it for a different quiz.",
        "This lets more than one project reuse the same practice, after checking that its clues still make sense.",
    ),
    "semisupervised-bundle-boundary": (
        "Save the sorter, which card names it learned, and which cards were already marked. Test a few known cards after opening it again.",
        "The helper can continue using the same labels and someone can check that a guessed label did not become a fact by mistake.",
    ),
    "semisupervised-label-missingness": (
        "Some pictures have animal names and some have empty name boxes. Leave the blanks marked as unknown while learning.",
        "Knowing which answers are really known lets you check the model without counting its own guesses as facts.",
    ),
    "semisupervised-train-only-fit": (
        "Use named and unnamed cards from the practice pile only. Check your guesses on the named cards in a separate pile.",
        "Keeping quiz cards away makes it easier to see what the model learned from the few named examples.",
    ),
    "semisupervised-vs-novelty": (
        "One game names animals when only some pictures have names. Another learns what usual pictures look like and asks which ones stand out.",
        "Choose whether you need an animal name or a signal to take a closer look.",
    ),
    "graph-data-model": (
        "Draw a dot for each friend. Draw a line between friends who traded a sticker.",
        "The dots and lines tell you about things and how they connect, which a plain list of names would miss.",
    ),
    "neuro-symbolic-hybrid": (
        "A helper suggests which parcel to send. A house rule says a parcel with no address must go to a person first.",
        "Seeing the helper's guess and the house rule's final choice helps you understand why a parcel was stopped.",
    ),
    "tda-supervised-head": (
        "Turn a dot drawing into a few clues about its shape. Give those clues to a helper that can tell two kinds of things apart.",
        "A fair test against a simpler helper shows whether drawing shapes was worth the extra work.",
    ),
    "ssl-pretext-then-head": (
        "Practice a puzzle that teaches you to notice shapes. Keep that skill steady while you learn a small new game using those shapes.",
        "The second game may need fewer named examples, but its own fair quiz shows whether the early practice helped.",
    ),
    "semisupervised-ssl-pipeline": (
        "First practice spotting shapes in drawings with no names. Then use those shape clues to learn a few names people have provided.",
        "Practice with many unnamed pictures can help when getting the names takes time.",
    ),
    "rl-sb3-industry": (
        "Try two game helpers on the same practice boards. Count points when both helpers play fresh games with the same rules.",
        "This shows which one is steadier as well as which one gets the highest or average score.",
    ),
    "ts-stationarity-diagnostics": (
        "A game's scores may bounce around the same middle for a while, then start rising each day. Check whether the old pattern holds.",
        "A guessing rule based on a steady pattern can struggle once that pattern changes.",
    ),
    "symbolic-bundle-boundary": (
        "Save the rules for sorting parcels and the order in which they apply. Try a parcel near the rule's edge when you reopen them.",
        "A repeatable check catches a changed rule or answer before parcels go to the wrong place.",
    ),
    "kg-symbolic-query": (
        "Follow the lines for lives in and then part of. A bird in a nest can be connected to the tree that holds it.",
        "Following named links shows where an answer came from and whether a different path could change it.",
    ),
    "synthetic-bundle-boundary": (
        "Save the rule that makes practice cards and which old cards it learned from. Ask a friend to check what comes out when they open it.",
        "A replay can show whether a new copy follows the same plan and keeps protected information where it belongs.",
    ),
    "synthetic-vs-resample": (
        "You can pick more cards from an old pile, or try making new cards that follow patterns from the pile.",
        "The first changes which cards get picked. The second can add variety, and the new cards still need checking.",
    ),
    "cbr-case-memory": (
        "Keep cards about problems you have solved. When a new problem comes up, look for cards about similar ones.",
        "Old cases can give someone a useful starting point, especially when they can check where the advice came from.",
    ),
    "symbolic-rules": (
        "If a book is wet, set it aside. If a rule about a damaged book also applies, agree which rule goes first.",
        "A clear order lets people see how a decision was made when more than one rule fits.",
    ),
    "ltr-tabular-ranking": (
        "Keep a row for each book suggested for each question. Two questions can have the same book with different usefulness.",
        "Keeping question groups together helps a search test measure the right order for each question.",
    ),
    "metalearning-prototypical": (
        "Find the middle of the red marbles you were shown and the middle of the blue ones. See which middle is closer to a new marble's clues.",
        "A few examples can give you a quick sorting rule. One odd example can move a middle a lot.",
    ),
    "rl-tabular-q-learning": (
        "Keep a small list of moves and how many points they seem worth at each place. After a move, use new points and the best next choice to update one entry.",
        "The list can help the player choose later. A move it has barely tried still needs more evidence.",
    ),
    "ssl-vs-backbone-transfer": (
        "You can teach a helper from your own practice cards or borrow one that already studied other cards.",
        "A borrowed skill may save time. Try it on your own fresh cards to check whether it fits.",
    ),
    "tda-bundle-boundary": (
        "Save the map of a set of dots and how you measure distances between them. Keep the order of the clues from that map.",
        "A restored rule can read new dots in the same way, so a change in measurement does not change the answer by mistake.",
    ),
    "forecast-temporal-leakage": (
        "Hide the next page of the diary while guessing what it says. Get clues only from pages you could have read that day.",
        "A time-based check shows how well the guess works when nobody knows the future.",
    ),
    "nlp-vs-rag": (
        "One helper reads a note and puts it in a box. Another finds the page that answers a question about the note.",
        "Choose the first job when you need a label, and the second when you need something you can look up and check.",
    ),
    "nlp-corpus-contamination": (
        "A practice pile and a quiz pile may have copies of the same story. Check for copies before the quiz.",
        "A model can look clever if it remembers an answer it already saw. A fresh story gives it a fairer test.",
    ),
    "nlp-text-normalization": (
        "Write cat and Cat the same way when they mean the same animal. Keep the different letters if the difference matters, as in someone's name.",
        "Consistent writing can stop the same thing from being counted twice or an important detail from being erased.",
    ),
    "ts-analysis-before-forecast": (
        "Look for missing diary pages, odd days and weekly repeats before you guess tomorrow.",
        "Checking what the diary shows can help you choose a better plan and avoid copying a mistake.",
    ),
    "nlp-token-attribution": (
        "Cover one word in a message and check whether the helper leans less toward one answer. Some words matter more than others.",
        "Seeing which words pushed the guess can help you catch a shortcut such as a name doing all the work.",
    ),
    "online-torch-continual": (
        "A player learns a new game without wanting to forget the old games. Keep some important old moves in mind while practicing.",
        "The best new score can hide that an old skill was lost, so test both.",
    ),
    "metalearning-torch-prototypical": (
        "A helper learns which parts of a picture matter before it makes piles from a few marked pictures.",
        "Learning what to look at can make the piles clearer in a new game, if the same clues still help.",
    ),
    "synthetic-train-only-generator": (
        "Use one pile of cards to learn how to make new practice cards. Keep the quiz pile out of the plan.",
        "A final real quiz shows whether learning from made-up practice helped on new cases.",
    ),
    "activelearning-uncertainty": (
        "A helper is sure one card shows a duck but cannot tell whether another shows a goose. Ask about the hard card first.",
        "A good question can teach the model more than another easy example. Check that the questions cover more than one kind of case.",
    ),
    "forecast-univariate-vs-exog": (
        "To guess tomorrow's picnic crowd, you might use past crowds alone or also use the weather forecast you have today.",
        "Extra clues can help when you can get them in time for the decision.",
    ),
}
