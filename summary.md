# Movie Review Sentiment Classifier — Summary

**NLP Week 1** · IMDB 50K dataset, sampled to 10,000 reviews

## Approach

I cleaned the reviews by stripping HTML and URLs, lowercasing, expanding contractions, removing punctuation, dropping stopwords, and lemmatizing with POS tags.

Two choices I'd defend. First, I kept `not`, `no`, `never`, and `but` instead of removing them with the rest of the stopwords — otherwise "not good" and "good" become identical input, which defeats the whole task. Second, I expanded contractions before stripping punctuation so `didn't` becomes `not` rather than the junk token `didnt`.

Then Bag-of-Words and TF-IDF (unigrams + bigrams, 20,000 features) crossed with three classifiers, on an 80/20 stratified split. The vectorizer is fitted on training data only to avoid leakage.

## Results

| Vectorizer | Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| TF-IDF | LinearSVC | 0.8750 | 0.8648 | 0.8890 | **0.8767** |
| TF-IDF | LogisticRegression | 0.8715 | 0.8555 | 0.8940 | 0.8743 |
| TF-IDF | MultinomialNB | 0.8640 | 0.8555 | 0.8760 | 0.8656 |
| BoW | LogisticRegression | 0.8535 | 0.8462 | 0.8640 | 0.8550 |
| BoW | LinearSVC | 0.8530 | 0.8447 | 0.8650 | 0.8547 |
| BoW | MultinomialNB | 0.8515 | 0.8484 | 0.8560 | 0.8522 |

Best: TF-IDF + LinearSVC, 87.5% accuracy, 250 errors out of 2,000. Cross-validation agreed (0.8837 ±0.0086).

All three TF-IDF runs beat all three BoW runs, so that gap is real and not noise. Interestingly the vectorizer mattered more than the classifier — switching to TF-IDF gained 0.018 F1, while switching between the three models moved things by 0.011 at most.

Keeping the negations paid off: the model learned 356 bigrams starting with "not", the strongest being `not even` (−1.36), `not worth` (−1.00), and `not recommend` (−0.77). None of those could exist under default stopword removal.

## My test sentences

Four of six correct. The three straightforward ones passed at 98–99% confidence. "This movie was not good at all, despite the impressive special effects" also passed, but only at 52.6% — the negation bigram worked, barely.

The two failures were the ones I wrote to break it. The sarcastic sentence ("Oh, brilliant. Another superhero sequel nobody asked for") came back positive at 94.2% confidence — every word in it reads positive and sarcasm lives in tone, which a word-count vector simply doesn't represent. The mixed sentence, praise followed by "but the ending ruined everything", came back positive at 69.3%. The model adds up sentiment words; it has no way to know the clause after "but" carries the verdict.

## Error analysis

Reading the five most confident mistakes was the most useful part of this. Four of five were negative reviews called positive, and they split into two causes.

Some are structural. One review praises the camera work, direction, and acting, then objects to the film's revisionist history — all the praise is for craft, and the criticism arrives last. Same failure as my mixed test sentence, confirmed on real data.

Others look like label noise. One review says the film captures the city better than anything the reviewer had seen; another says "overall a very enjoyable viewing experience". Both are labelled negative. IMDB's labels come from star ratings, not from the text, so someone can write warmly and still rate a film 4/10. The model isn't clearly wrong on those — the label just doesn't match the prose. That puts a ceiling on accuracy no amount of modelling will lift.

## Limitations

The core problem is no word order beyond bigrams. "The good parts were rare and the bad parts endless" and its reverse look nearly identical to this model, and every structural error above follows from that.

Sarcasm isn't a hard case here, it's an impossible one — the failure came at 94% confidence, so the model isn't even uncertain.

Also: I used 10,000 of 50,000 reviews; the dataset has no neutral class because IMDB excluded 5–6 star reviews, though plenty of real reviews are neutral; the vocabulary is frozen after training; and I reasoned about hyperparameters instead of searching them.

## Next steps

Fine-tuning DistilBERT would fix the structural problem directly, since attention can weight a concluding clause above an opening one — probably 93–95%. Cheaper: train on the full 50k and run a grid search.

But for the streaming platform's actual use case, the better change is aspect-based sentiment. Half my errors are films where "was it good?" has no single answer, because the reviewer liked the direction and disliked the script. A one-dimensional verdict is the wrong output shape for those.

## Would I ship it?

Not unsupervised — one review in eight gets mislabelled. Confidence does separate the good predictions from the bad (0.891 when right, 0.710 when wrong), so I'd auto-tag above ~0.85 and send the rest to a human. False positives are the error this model makes most, and they're also the worse error for a review-summary feature: a glowing summary on a film everyone hated is worse than no summary.

That said, the threshold isn't a complete fix. The sarcasm failure scored 94.2%, above any sensible cutoff, so confidently wrong predictions survive filtering.