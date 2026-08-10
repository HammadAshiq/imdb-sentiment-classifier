"""
Movie review sentiment classifier - IMDB 50k dataset
NLP Week 1

Run: python sentiment_classifier.py
Needs 'IMDB Dataset.csv' in the same folder.
"""

import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag

from sklearn.base import clone
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, confusion_matrix, roc_auc_score, roc_curve)

SEED = 42
SAMPLE_SIZE = 10000
np.random.seed(SEED)
sns.set_theme(style="whitegrid")

for pkg in ["stopwords", "wordnet", "omw-1.4", "punkt", "punkt_tab",
            "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"]:
    nltk.download(pkg, quiet=True)


# ---------- load ----------

paths = ["IMDB Dataset.csv", "data/IMDB Dataset.csv",
         "../input/imdb-dataset-of-50k-movie-reviews/IMDB Dataset.csv"]
csv = next((p for p in paths if Path(p).exists()), None)
if csv is None:
    raise SystemExit("Put 'IMDB Dataset.csv' next to this script first.")

data = pd.read_csv(csv)
print("loaded", data.shape)
print(data.sentiment.value_counts().to_dict())

data = data.drop_duplicates().reset_index(drop=True)

if SAMPLE_SIZE and SAMPLE_SIZE < len(data):
    chunks = [g.sample(min(SAMPLE_SIZE // 2, len(g)), random_state=SEED)
              for _, g in data.groupby("sentiment")]
    data = pd.concat(chunks).sample(frac=1, random_state=SEED).reset_index(drop=True)

data["label"] = (data.sentiment == "positive").astype(int)
print("working with", len(data), "reviews")


# ---------- cleaning ----------

# NLTK's stopword list contains "not", "no", "never", "but". Dropping those makes
# "not good" identical to "good", so keep them.
keep = {"no", "not", "nor", "none", "never", "nothing", "neither", "cannot",
        "without", "hardly", "barely", "scarcely", "against",
        "but", "however", "although", "though", "very", "too", "only", "just"}
stop_words = set(stopwords.words("english")) - keep

lem = WordNetLemmatizer()
html_re = re.compile(r"<[^>]+>")
url_re = re.compile(r"http\S+|www\.\S+")
junk_re = re.compile(r"[^a-z\s]")
space_re = re.compile(r"\s+")

contractions = {r"won't": "will not", r"can't": "can not", r"n't": " not",
                r"'re": " are", r"'s": " is", r"'d": " would",
                r"'ll": " will", r"'ve": " have", r"'m": " am"}

tag_map = {"J": wordnet.ADJ, "V": wordnet.VERB, "N": wordnet.NOUN, "R": wordnet.ADV}


def clean(text):
    text = html_re.sub(" ", text)
    text = url_re.sub(" ", text)
    text = text.lower()

    # expand before stripping punctuation, otherwise "didn't" becomes "didnt"
    for pat, rep in contractions.items():
        text = re.sub(pat, rep, text)

    text = junk_re.sub(" ", text)
    text = space_re.sub(" ", text).strip()

    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    tokens = [lem.lemmatize(t, tag_map.get(tag[0], wordnet.NOUN)) for t, tag in pos_tag(tokens)]
    return " ".join(tokens)


print("\ncleaning...")
t0 = time.time()
data["clean"] = data.review.apply(clean)
print("done in %.0fs" % (time.time() - t0))

data = data[data.clean.str.strip() != ""].reset_index(drop=True)

print("\nbefore:", data.review[0][:180])
print("after :", data.clean[0][:180])


# ---------- split ----------

X_train, X_test, y_train, y_test = train_test_split(
    data.clean, data.label, test_size=0.2, random_state=SEED, stratify=data.label)
print("\ntrain %d / test %d" % (len(X_train), len(X_test)))


# ---------- vectorize + train ----------

params = dict(ngram_range=(1, 2), min_df=3, max_df=0.9, max_features=20000)
vectorizers = {
    "BoW": CountVectorizer(**params),
    "TF-IDF": TfidfVectorizer(**params, sublinear_tf=True),
}

models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, solver="liblinear", random_state=SEED),
    "MultinomialNB": MultinomialNB(),
    "LinearSVC": CalibratedClassifierCV(LinearSVC(C=0.5, random_state=SEED), cv=3),
}

rows, preds, fitted = [], {}, {}

for vname, vec in vectorizers.items():
    # fit on train only, otherwise test vocabulary leaks in
    Xtr = vec.fit_transform(X_train)
    Xte = vec.transform(X_test)
    print("%s -> %s" % (vname, Xtr.shape))

    for mname, base in models.items():
        m = clone(base)
        m.fit(Xtr, y_train)
        yp = m.predict(Xte)
        prob = m.predict_proba(Xte)[:, 1]

        rows.append({"vectorizer": vname, "model": mname,
                     "accuracy": accuracy_score(y_test, yp),
                     "precision": precision_score(y_test, yp),
                     "recall": recall_score(y_test, yp),
                     "f1": f1_score(y_test, yp),
                     "roc_auc": roc_auc_score(y_test, prob)})
        preds[(vname, mname)] = (yp, prob)
        fitted[(vname, mname)] = m


# ---------- results ----------

results = pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)
print("\n" + results.to_string(index=False, float_format="%.4f"))
results.to_csv("results.csv", index=False)

best = results.iloc[0]
BV, BM = best.vectorizer, best.model
best_model = fitted[(BV, BM)]
best_vec = vectorizers[BV]
y_pred, y_prob = preds[(BV, BM)]

print("\nbest: %s + %s (f1 %.4f)" % (BV, BM, best.f1))

avg = results.groupby("vectorizer").f1.mean()
print("mean f1 - BoW %.4f, TF-IDF %.4f (diff %+.4f)"
      % (avg.BoW, avg["TF-IDF"], avg["TF-IDF"] - avg.BoW))

print("\n" + classification_report(y_test, y_pred, target_names=["negative", "positive"], digits=4))

cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
Xtr_best = best_vec.transform(X_train)
print("5-fold CV on training set:")
for mname, base in models.items():
    s = cross_val_score(clone(base), Xtr_best, y_train, cv=cv, scoring="f1", n_jobs=-1)
    print("  %-20s %.4f +/- %.4f" % (mname, s.mean(), s.std()))


# ---------- plots ----------

plot_df = results.assign(combo=results.vectorizer + "\n" + results.model)
plot_df = plot_df.melt(id_vars="combo", value_vars=["accuracy", "precision", "recall", "f1"],
                       var_name="metric", value_name="score")

plt.figure(figsize=(12, 5))
ax = sns.barplot(data=plot_df, x="combo", y="score", hue="metric", palette="Set2")
ax.set_ylim(0.75, 1.0)
ax.set_title("Model comparison")
ax.set_xlabel("")
plt.tight_layout()
plt.savefig("comparison.png", dpi=120)
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, mname in zip(axes, models):
    yp, _ = preds[(BV, mname)]
    sns.heatmap(confusion_matrix(y_test, yp), annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["neg", "pos"], yticklabels=["neg", "pos"])
    ax.set_title("%s (%.3f)" % (mname, accuracy_score(y_test, yp)))
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120)
plt.show()

plt.figure(figsize=(7, 6))
for vname in vectorizers:
    for mname in models:
        _, prob = preds[(vname, mname)]
        fpr, tpr, _ = roc_curve(y_test, prob)
        plt.plot(fpr, tpr, "-" if vname == "TF-IDF" else "--", lw=1.5,
                 label="%s + %s (%.4f)" % (vname, mname, roc_auc_score(y_test, prob)))
plt.plot([0, 1], [0, 1], "k:", lw=1)
plt.xlabel("false positive rate")
plt.ylabel("true positive rate")
plt.title("ROC curves")
plt.legend(loc="lower right", fontsize=8)
plt.tight_layout()
plt.savefig("roc.png", dpi=120)
plt.show()

tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
print("\nTN %d  FP %d  FN %d  TP %d" % (tn, fp, fn, tp))
print("errors: %d/%d (%.2f%%)" % (fp + fn, len(y_test), (fp + fn) / len(y_test) * 100))


# ---------- error analysis ----------

check = pd.DataFrame({
    "text": data.loc[X_test.index, "review"].values,
    "true": y_test.values,
    "pred": y_pred,
    "prob": y_prob,
})
check["conf"] = np.where(check.pred == 1, check.prob, 1 - check.prob)
wrong = check[check.true != check.pred].sort_values("conf", ascending=False)

print("\nmean confidence  correct %.3f | wrong %.3f"
      % (check[check.true == check.pred].conf.mean(), wrong.conf.mean()))

print("\n--- most confident mistakes ---")
names = {0: "negative", 1: "positive"}
for i, (_, r) in enumerate(wrong.head(5).iterrows(), 1):
    print("\n%d) true=%s predicted=%s conf=%.3f" % (i, names[r.true], names[r.pred], r.conf))
    print(r.text[:450].replace("<br />", " "), "...")


# ---------- what the model learned ----------

def coefs_of(model):
    if hasattr(model, "coef_"):
        return model.coef_[0]
    if hasattr(model, "feature_log_prob_"):
        return model.feature_log_prob_[1] - model.feature_log_prob_[0]
    # CalibratedClassifierCV, average the inner estimators across folds
    inner = [getattr(c, "estimator", getattr(c, "base_estimator", None))
             for c in model.calibrated_classifiers_]
    return np.mean([e.coef_[0] for e in inner if hasattr(e, "coef_")], axis=0)


features = np.array(best_vec.get_feature_names_out())
weights = coefs_of(best_model)
order = np.argsort(weights)

fig, axes = plt.subplots(1, 2, figsize=(13, 6))
sns.barplot(x=weights[order[-20:]][::-1], y=features[order[-20:]][::-1], ax=axes[0], color="green")
axes[0].set_title("strongest positive")
sns.barplot(x=weights[order[:20]], y=features[order[:20]], ax=axes[1], color="red")
axes[1].set_title("strongest negative")
plt.tight_layout()
plt.savefig("features.png", dpi=120)
plt.show()

neg_bigrams = sorted([(f, w) for f, w in zip(features, weights) if f.startswith("not ")],
                     key=lambda x: x[1])
print("\n%d 'not ...' bigrams learned. Most negative:" % len(neg_bigrams))
for f, w in neg_bigrams[:10]:
    print("  %-25s %+.4f" % (f, w))


# ---------- my own sentences ----------

final = Pipeline([("vec", clone(best_vec)), ("clf", clone(models[BM]))])
final.fit(data.clean, data.label)


def predict(text):
    c = clean(text)
    if not c:
        return "unknown", 0.0
    p = final.predict_proba([c])[0]
    return ("positive" if p[1] >= 0.5 else "negative"), max(p)


tests = [
    ("An absolute masterpiece. The cinematography was breathtaking and the lead "
     "performance deserves every award it can get.", "positive"),
    ("A complete waste of two hours. The plot made no sense, the dialogue was "
     "painful, and I walked out before the ending.", "negative"),
    ("I laughed, I cried, and I watched it again the same night. Best film I've "
     "seen this year.", "positive"),
    ("This movie was not good at all, despite the impressive special effects.", "negative"),
    ("Oh, brilliant. Another superhero sequel nobody asked for. Truly a gift to cinema.", "negative"),
    ("The acting was superb and the score was gorgeous, but the story dragged badly "
     "and the ending ruined everything.", "negative"),
]

print("\n--- my test sentences ---")
score = 0
for i, (sent, expected) in enumerate(tests, 1):
    got, conf = predict(sent)
    ok = got == expected
    score += ok
    print("\n%d) %s" % (i, sent))
    print("   predicted %s (%.1f%%) | expected %s -> %s"
          % (got, conf * 100, expected, "OK" if ok else "WRONG"))

print("\n%d/%d correct" % (score, len(tests)))

joblib.dump(final, "sentiment_model.joblib")
print("\nsaved model + results.csv + plots")