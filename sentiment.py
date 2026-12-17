"""Compare sentiment classifiers trained on Amazon, IMDb and Yelp reviews."""
from pathlib import Path

import matplotlib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results"
SITES = ["Amazon", "IMDb", "Yelp"]


EXAMPLES = ["Predictable, but not a bad watch.", "I was seated immediately."]


def prepare_data(seed):
    data = pd.read_csv(ROOT / "data" / "reviews.csv", keep_default_na=False)
    if not data["label"].isin([0, 1]).all():
        raise ValueError("Each label must be 0 or 1.")

    # this part removes the repeats across sites before splitting 
    key = data.sentence.str.lower().str.split().str.join(" ")
    clean = data.loc[key.ne("") & ~key.duplicated()]
    splits = {}
    counts = []
    for site in SITES:
        reviews = clean.loc[clean.site == site]
        train, test = train_test_split(
            reviews, test_size=0.2, stratify=reviews.label, random_state=seed
        )
        splits[site] = (train, test)
        counts.append({"site": site, "training": len(train), "test": len(test)})
    if seed == 42:
        pd.DataFrame(counts).to_csv(OUTPUT / "split_counts.csv", index=False)
    return splits


def evaluate(splits, seed):
    scores = pd.DataFrame(index=SITES, columns=SITES, dtype=float)
    baseline_scores = scores.copy()
    predictions = []
    matrices = []
    features = []
    for source, (train, _) in splits.items():
        # Fits the vocabulary and weights only on the training site's training rows.
        model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression())
        model.fit(train.sentence, train.label)
        baseline = DummyClassifier(strategy="most_frequent")
        baseline.fit(train[["sentence"]], train.label)

        # Uses identical test sentences for all three models.
        for target, (_, test) in splits.items():
            predicted = model.predict(test.sentence)
            scores.loc[source, target] = f1_score(test.label, predicted, average="macro")
            if seed != 42:
                continue
            # Records the exact words and also phrases for the two case studies.
            for sentence in test.sentence[test.sentence.isin(EXAMPLES)]:
                vector = model[0].transform([sentence])
                terms = model[0].get_feature_names_out()
                for idx in vector.indices:
                    contribution = vector[0, idx] * model[1].coef_[0, idx]
                    features.append([source, target, sentence, terms[idx], contribution])
            guesses = baseline.predict(test[["sentence"]])
            baseline_scores.loc[source, target] = f1_score(test.label, guesses, average="macro")
            predictions.append(test.assign(training_site=source, predicted=predicted))
            tn, fp, fn, tp = confusion_matrix(test.label, predicted, labels=[0, 1]).ravel()
            matrices.append([source, target, tn, fp, fn, tp])

    if seed != 42:
        return scores
    feature_names = ["training_site", "test_site", "sentence", "term", "contribution"]
    pd.DataFrame(features, columns=feature_names).to_csv(OUTPUT / "case_features.csv", index=False)
    for name, table in [("macro_f1", scores), ("baseline", baseline_scores)]:
        table.to_csv(OUTPUT / f"{name}.csv", index_label="training_site", float_format="%.3f")
    columns = ["training_site", "test_site", "TN", "FP", "FN", "TP"]
    pd.DataFrame(matrices, columns=columns).to_csv(OUTPUT / "confusion_counts.csv", index=False)
    results = pd.concat(predictions, ignore_index=True).rename(columns={"site": "test_site"})
    results = results[["training_site", "test_site", "sentence", "label", "predicted"]]
    results.to_csv(OUTPUT / "predictions.csv", index=False)
    errors = results.loc[results.label != results.predicted]
    sample = errors.groupby(["training_site", "test_site"], sort=False).head(10)
    sample.to_csv(OUTPUT / "example_errors.csv", index=False)
    # The shared mistake would be the one test sentence all three models misclassify.
    shared = errors.groupby(["test_site", "sentence", "label"]).size().reset_index(name="models")
    shared.loc[shared.models == len(SITES)].to_csv(OUTPUT / "shared_errors.csv", index=False)
    return scores


def plot_scores(scores):
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    ax.imshow(scores.to_numpy(), cmap="Blues", vmin=0.55, vmax=0.86, aspect="auto")
    ax.set_xticks(range(len(SITES)), SITES)
    ax.set_yticks(range(len(SITES)), SITES)
    ax.set(xlabel="Test site", ylabel="Training site", title="Macro-F1 across review sites")
    for row, source in enumerate(SITES):
        for col, target in enumerate(SITES):
            value = scores.loc[source, target]
            ax.text(col, row, f"{value:.3f}", ha="center", va="center",
                    fontsize=16, color="white" if value > 0.73 else "black")
    fig.savefig(OUTPUT / "heatmap.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    scores = evaluate(prepare_data(42), 42)
    # repeats the same experiment on nine more splits to check for sensitivity
    records = []
    for seed in range(42, 52):
        current = scores if seed == 42 else evaluate(prepare_data(seed), seed)
        for source in SITES:
            for target in SITES:
                gap = current.loc[target, target] - current.loc[source, target]
                records.append([seed, source, target, current.loc[source, target], gap])
    runs = pd.DataFrame(records, columns=["seed", "training_site", "test_site", "macro_f1", "gap"])
    runs.to_csv(OUTPUT / "repeated_splits.csv", index=False)
    summary = runs.groupby(["training_site", "test_site"]).agg(
        mean_f1=("macro_f1", "mean"), mean_gap=("gap", "mean"),
        min_gap=("gap", "min"), max_gap=("gap", "max"),
        same_site_wins=("gap", lambda values: (values > 0).sum())
    )
    summary.to_csv(OUTPUT / "summary.csv", float_format="%.4f")
    plot_scores(scores)
    print("Macro-F1 by training site (rows) and test site (columns)")
    print(scores.to_string(float_format="{:.3f}".format))
