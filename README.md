# IMDB Movie Review Sentiment Classifier

Binary sentiment classification on IMDB movie reviews, comparing Bag-of-Words against TF-IDF across three linear classifiers.

**Best result: 87.5% accuracy, 0.877 F1** (TF-IDF + LinearSVC, 10,000 reviews)

---

## The interesting part

Accuracy on this dataset is a solved problem — the useful findings came from reading the errors.

**A meaningful share of the "mistakes" are label noise.** IMDB's labels come from star ratings, not from the review text, so a reviewer can write warmly and still rate a film 4/10. Among the model's five most confident errors, one review says the film *captures the essence of the city better than anything else I'd ever seen* and another says *overall a very enjoyable viewing experience* — both labelled negative. The model isn't clearly wrong on those. This puts a ceiling on achievable accuracy that no amount of modelling will lift.

**The rest are structural.** Reviews that praise the craft and condemn the substance — camera work, direction and acting called excellent, then an objection to the film's dishonest history. Bag-of-words sums sentiment words and has no notion that a concluding judgement outweighs an opening concession.

**Keeping negation words was worth it.** NLTK's default stopword list contains `not`, `no`, `never`, and `but`. Removing them makes *"not good"* identical to *"good"*. Excluding them from the filter let the model learn 356 distinct `not ...` bigrams, the strongest being `not even` (−1.36), `not worth` (−1.00) and `not recommend` (−0.77).

**Sarcasm is not a hard case here, it's an impossible one.** A test sentence written to be sarcastic was classified positive at 94.2% confidence — the model isn't even uncertain, because every surface word reads positive and the sarcasm lives entirely in tone.

---

## Results

| Vectorizer | Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| TF-IDF | LinearSVC | 0.8750 | 0.8648 | 0.8890 | **0.8767** | 0.9494 |
| TF-IDF | LogisticRegression | 0.8715 | 0.8555 | 0.8940 | 0.8743 | 0.9452 |
| TF-IDF | MultinomialNB | 0.8640 | 0.8555 | 0.8760 | 0.8656 | 0.9402 |
| BoW | LogisticRegression | 0.8535 | 0.8462 | 0.8640 | 0.8550 | 0.9282 |
| BoW | LinearSVC | 0.8530 | 0.8447 | 0.8650 | 0.8547 | 0.9293 |
| BoW | MultinomialNB | 0.8515 | 0.8484 | 0.8560 | 0.8522 | 0.9175 |

All three TF-IDF runs beat all three BoW runs, so that gap is real rather than noise. Notably the **vectorizer mattered more than the classifier** — switching to TF-IDF gained 0.018 F1, while switching between the three models moved things by 0.011 at most.

Cross-validation agreed with the test-set ranking: LinearSVC 0.8837 ±0.0086, LogisticRegression 0.8783 ±0.0100, MultinomialNB 0.8702 ±0.0063.

![Model comparison](comparison.png)

![Confusion matrices](confusion_matrix.png)

250 errors out of 2,000 test reviews. There's a mild lean toward predicting positive (139 false positives against 111 false negatives), which lines up with the mixed-review failure mode — those reviews contain a lot of descriptive praise, and descriptive praise is what the model weights.

![Feature importance](features.png)

---

## Method

**Preprocessing** — strip HTML tags and URLs, lowercase, expand contractions, remove non-alphabetic characters, tokenize, remove stopwords, lemmatize with POS tags.

Two deliberate choices:

- **Negations excluded from stopword removal** (`not`, `no`, `never`, `but`, plus intensifiers), for the reason above.
- **Contractions expanded before punctuation stripping**, so `didn't` becomes `not` rather than the useless token `didnt`.
- **Lemmatization over stemming** — stemming gives `terribl` and `movi`, which makes feature-importance output unreadable.

**Features** — Bag-of-Words and TF-IDF, unigrams + bigrams, `min_df=3`, `max_df=0.9`, capped at 20,000 features. Bigrams are what let the model see `not good` and `waste time` as single units.

**Models** — Logistic Regression, Multinomial Naive Bayes, and Linear SVC (wrapped in `CalibratedClassifierCV` for probability estimates). Naive Bayes came last on both vectorizers, which is expected: its independence assumption breaks once bigrams overlap with their own constituent unigrams.

**Evaluation** — 80/20 stratified split with the vectorizer fitted on training data only, plus 5-fold cross-validation.

---

## Running it

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Download [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) and place `IMDB Dataset.csv` in the project root — it isn't committed here.

```bash
python SentimentClassifier.py
```

Takes 3–5 minutes; POS tagging during preprocessing is the slow part. Set `SAMPLE_SIZE = None` at the top to train on all 50,000 reviews, or lower it to 5000 to go faster.

Outputs `comparison.png`, `confusion_matrix.png`, `roc.png`, `features.png`, `results.csv`, and the saved model.

---

## Limitations

No word order beyond bigrams — *"the good parts were rare and the bad parts endless"* and its reverse look nearly identical to this model, and every structural error follows from that. No semantics either: `superb` and `excellent` are unrelated columns, learned separately with nothing transferred between them.

The dataset has no neutral class by design, since IMDB excluded 5–6 star reviews. Plenty of real reviews are neutral, so in production a lot of input would have no correct answer available.

Vocabulary is frozen after training, and hyperparameters were reasoned about rather than searched.

## What I'd do next

Fine-tuning DistilBERT would fix the structural problem directly, since attention can weight a concluding clause above an opening one — likely 93–95%. Cheaper: train on the full 50k and run a grid search.

For a real review-summary product, though, the more valuable change is aspect-based sentiment. A large share of the errors are films where *"was it good?"* has no single answer, because the reviewer liked the direction and disliked the script.