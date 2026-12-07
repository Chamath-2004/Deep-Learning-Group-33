# run_experiments.py -- put next to factcheck.py / factchecking_main.py and run from the folder containing data/
# Prints the numbers for sections 2.1-2.3 of the report.
import re
import math
import factcheck as fc
from factchecking_main import read_passages, read_fact_examples

PASSAGES = "data/passages_bm25_ChatGPT_humfacts.jsonl"
LABELS = "data/dev_labeled_ChatGPT.jsonl"

examples = read_fact_examples(LABELS, read_passages(PASSAGES))
golds = [(("NS" if ex.label == "IR" else ex.label) == "S") for ex in examples]
n = len(golds)


def best_threshold(scores):
    best_acc, best_thr = 0.0, 0.0
    for t in sorted(set(scores)):
        acc = sum((s >= t) == g for s, g in zip(scores, golds)) / n
        if acc > best_acc:
            best_acc, best_thr = acc, t
    return best_acc, best_thr


def make_tokenize(split, stop, stem):
    def tok(text):
        words = text.lower().split() if split == "whitespace" else re.findall(r"[a-z0-9]+", text.lower())
        return [fc.simple_stem(w) if stem else w for w in words if not (stop and w in fc.STOP_WORDS)]
    return tok


# ---- 2.1 preprocessing ablation (idf_recall, threshold re-tuned each time) ----
print("== 2.1 ablation (idf_recall, best threshold re-tuned) ==")
original_tokenize = fc.tokenize
for split, stop, stem in [("regex", True, True), ("regex", True, False), ("regex", False, True),
                          ("regex", False, False), ("whitespace", True, True)]:
    fc.tokenize = make_tokenize(split, stop, stem)
    checker = fc.WordRecallThresholdFactChecker(metric="idf_recall")
    scores = [checker.score(ex.fact, ex.passages) for ex in examples]
    acc, thr = best_threshold(scores)
    print(f"{split:10s} stop={stop!s:5s} stem={stem!s:5s} acc={round(acc*n)}/{n} = {acc:.3f} at thr {thr:.4f}")
fc.tokenize = original_tokenize

# ---- 2.2 metric comparison ----
print("\n== 2.2 sweep_metrics ==")
results = fc.sweep_metrics(examples)
print("\nRanked:")
for rank, (m, acc, thr) in enumerate(sorted(results, key=lambda r: -r[1]), 1):
    print(f"{rank:2d}. {m:20s} {round(acc*n)}/{n} = {acc:.3f}  thr {thr:.4f}")

# ---- IDF example (edit the words to a real surname from your data) ----
checker = fc.WordRecallThresholdFactChecker(metric="idf_recall")
checker._load_idf()
print("\n== IDF examples ==")
for w in ["born", "known", "american"]:  # add a surname from your facts here
    print(w, round(checker.idf(fc.simple_stem(w)), 3))

# ---- 2.3 threshold table + final confusion matrix ----
print("\n== 2.3 accuracy vs threshold (idf_recall) ==")
scores = [checker.score(ex.fact, ex.passages) for ex in examples]
for t in [0.60, 0.65, 0.68, 0.70, 0.7249, 0.725, 0.75, 0.80, 0.85]:
    c = sum((s >= t) == g for s, g in zip(scores, golds))
    print(f"thr {t:.4f}: {c}/{n} = {c/n:.3f}")

t = 0.725
tp = sum(s >= t and g for s, g in zip(scores, golds))
fn = sum(s < t and g for s, g in zip(scores, golds))
fp = sum(s >= t and not g for s, g in zip(scores, golds))
tn = sum(s < t and not g for s, g in zip(scores, golds))
print(f"\nConfusion (gold S row, gold NS row): {tp} {fn} / {fp} {tn}")
print("Baseline always-S:", sum(golds), "/", n, "=", round(sum(golds) / n, 3))