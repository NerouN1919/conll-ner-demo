"""Train an averaged structured perceptron on the fixed English CoNLL splits."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np
from ner import LABELS, feature_names, spans

N = len(LABELS)
START = N
TAGS = np.arange(N)
FORBIDDEN = -(10**15)
MASK = np.zeros((N + 1, N), dtype=np.int64)
for k, label in enumerate(LABELS):
    if label.startswith("I-"):
        MASK[:, k] = FORBIDDEN
        MASK[k - 1:k + 1, k] = 0


def encode(tokens, vocabulary, grow):
    rows = list(feature_names(tokens))
    matrix = np.zeros((len(rows), max(map(len, rows))), dtype=np.int32)
    for i, row in enumerate(rows):
        for j, name in enumerate(row):
            if grow and name not in vocabulary:
                vocabulary[name] = N + 2 + len(vocabulary)
            matrix[i, j] = vocabulary.get(name, 0)
    return matrix


def decode(ids, weights):
    emissions = weights[ids].sum(axis=1)
    transitions = weights[1:N+2] + MASK
    scores = transitions[START] + emissions[0]
    back = []
    for observation in emissions[1:]:
        paths = scores[:, None] + transitions[:N]
        parents = paths.argmax(axis=0)
        back.append(parents)
        scores = paths[parents, TAGS] + observation
    path = [int(scores.argmax())]
    for parents in reversed(back):
        path.append(int(parents[path[-1]]))
    return path[::-1]


class Perceptron:
    def __init__(self, count):
        self.weights = np.zeros((count, N), dtype=np.int64)
        self.total = np.zeros_like(self.weights)
        self.last = np.ones(count, dtype=np.int64)
        self.step = 0

    def change(self, rows, label, amount):
        elapsed = self.step - self.last[rows]
        self.total[rows] += elapsed[:, None] * self.weights[rows]
        self.last[rows] = self.step
        self.weights[rows, label] += amount

    def update(self, ids, gold, guess):
        self.step += 1
        previous_gold = previous_guess = START
        for features, target, predicted in zip(ids, gold, guess):
            if target != predicted:
                active = features[features != 0]
                self.change(active, target, +1)
                self.change(active, predicted, -1)
            if (previous_gold, target) != (previous_guess, predicted):
                self.change([1 + previous_gold], target, +1)
                self.change([1 + previous_guess], predicted, -1)
            previous_gold, previous_guess = target, predicted

    def average_numerator(self):
        # The denominator is shared by all paths and cannot change the argmax.
        return self.total + (self.step + 1 - self.last)[:, None] * self.weights


def shuffle(indices, state):
    # Fisher-Yates and a fixed 32-bit generator keep sentence order reproducible.
    for i in range(len(indices)-1, 0, -1):
        state = (1664525 * state + 1013904223) % (2**32)
        j = (state * (i + 1)) // (2**32)
        indices[i], indices[j] = indices[j], indices[i]
    return state


def metrics(golds, predictions):
    totals = defaultdict(Counter)
    correct = tokens = 0
    for gold, pred in zip(golds, predictions, strict=True):
        assert len(gold) == len(pred)
        expected, found = (set(map(tuple, spans(seq))) for seq in (gold, pred))
        for group, name in ((expected, "gold"), (found, "predicted"), (expected & found, "tp")):
            for _, _, kind in group:
                totals[kind][name] += 1
        correct += sum(g == p for g, p in zip(gold, pred))
        tokens += len(gold)
    def measure(row):
        tp, pred, gold = (row[k] for k in ("tp", "predicted", "gold"))
        return dict(tp=tp, predicted=pred, gold=gold, fp=pred-tp, fn=gold-tp,
                    precision=tp/pred if pred else 0, recall=tp/gold if gold else 0,
                    f1=2*tp/(pred+gold) if pred+gold else 0)
    return dict(micro=measure(sum(totals.values(), Counter())),
                byType={k:measure(totals[k]) for k in ("PER","ORG","LOC","MISC")},
                tokenAccuracy=correct/tokens)


def dictionary(train):
    counts = defaultdict(Counter)
    for words, tags in train:
        for a, b, kind in spans(tags):
            counts[tuple(words[a:b])][LABELS.index("B-"+kind)] += 1
    entries = {name:min(types, key=lambda t:(-types[t], t)) for name, types in counts.items()}
    limit = max(map(len, entries))
    def tag(words):
        result, start = [0]*len(words), 0
        while start < len(words):
            for stop in range(min(len(words),start+limit),start,-1):
                label = entries.get(tuple(words[start:stop]))
                if label is not None:
                    result[start:stop] = [label] + [label+1]*(stop-start-1)
                    start = stop
                    break
            else:
                start += 1
        return result
    return tag


def train(data, out):
    out.mkdir(parents=True, exist_ok=True)
    def load(split):
        return json.loads((data / (split + ".json")).read_text(encoding="utf-8"))
    training, validation = load("train"), load("validation")
    vocabulary = {}
    encoded = [encode(w, vocabulary, True) for w, _ in training]
    valid = [encode(w, vocabulary, False) for w, _ in validation]
    learner = Perceptron(N + 2 + len(vocabulary))
    order, state = list(range(len(training))), 42
    history, best = [], -1
    started = time.monotonic()
    for epoch in range(1, 11):
        state = shuffle(order, state)
        updates = 0
        for i in order:
            gold = training[i][1]
            guess = decode(encoded[i], learner.weights)
            learner.update(encoded[i], gold, guess)
            updates += (gold != guess)
        avg = learner.average_numerator()
        row = dict(epoch=epoch, updates=updates)
        for name, split, matrices in (("train", training, encoded), ("validation", validation, valid)):
            row[name] = metrics((g for _, g in split), (decode(m, avg) for m in matrices))
        history.append(row)
        score = row["validation"]["micro"]["f1"]
        print(f"Epoch {epoch}: validation F1={score:.5f}, updates={updates}", flush=True)
        if score > best:
            best, selected = score, epoch
            saved = avg.copy()
            denominator = learner.step
    model = dict(labels=LABELS, epoch=selected, denominator=denominator,
                 transitions=saved[1:N+2].tolist(),
                 emissions={k:saved[i].tolist() for k,i in vocabulary.items() if saved[i].any()})
    with gzip.GzipFile(out/"model.json.gz","wb",mtime=0) as f:
        f.write(json.dumps(model,ensure_ascii=False,separators=(",",":")).encode())
    test = load("test")
    predicted = [decode(encode(w,vocabulary,False),saved) for w,_ in test]
    baseline = dictionary(training)
    results = dict(seed=42, epochs=10, selectedEpoch=selected, python=sys.version.split()[0],
                   numpy=np.__version__, seconds=round(time.monotonic()-started,2), history=history,
                   test=metrics((g for _,g in test),predicted),
                   baseline=metrics((g for _,g in test),(baseline(w) for w,_ in test)))
    for filename,value in (("results.json",results),("test_predictions.json",predicted)):
        (out/filename).write_text(json.dumps(value,indent=None,ensure_ascii=False),encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=Path("data"))
    cli.add_argument("--out",type=Path,default=Path("."))
    args = cli.parse_args()
    train(args.data, args.out)
