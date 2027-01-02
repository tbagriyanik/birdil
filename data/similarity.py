"""Character n-gram similarity audit between train and evaluation data.

Templates make exact-match dedup insufficient: "Bu güzel mi?" and
"Bu güzel midir?" are different strings but nearly identical inputs, so a
model can look like it generalizes while really memorizing surface forms.
This module measures how close each evaluation item is to the nearest
same-label training item and reports the worst offenders.

Run ``python -m data.similarity`` for a full report.
"""

from data.dataset import TEST_DATA, TRAIN_DATA
from data.eval_sets import get_eval_sets

_N = 4


def char_ngrams(text: str, n: int = _N) -> frozenset:
    """Character n-gram set of the whitespace-normalized, case-folded text."""
    normalized = " ".join(str(text).casefold().split())
    if len(normalized) <= n:
        return frozenset({normalized})
    return frozenset(normalized[i:i + n] for i in range(len(normalized) - n + 1))


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    intersection = len(a & b)
    return intersection / (len(a) + len(b) - intersection)


def nearest_same_label(text: str, label: int, train_index):
    """Return ``(similarity, train_text)`` for the closest same-label item."""
    grams = char_ngrams(text)
    best_sim, best_text = 0.0, ""
    for train_text, train_label, train_grams in train_index.get(label, ()):
        sim = jaccard(grams, train_grams)
        if sim > best_sim:
            best_sim, best_text = sim, train_text
    return best_sim, best_text


def build_train_index(train_data=None):
    """Precompute n-gram sets grouped by label for fast lookups."""
    index = {0: [], 1: [], 2: []}
    for text, label in (train_data if train_data is not None else TRAIN_DATA):
        index[label].append((text, label, char_ngrams(text)))
    return index


def audit(rows, train_index, same_label_only: bool = True):
    """Score every ``(text, label, note)`` row against the training index.

    Returns a list of ``(similarity, text, nearest_train_text, note)``
    sorted descending by similarity.
    """
    results = []
    for row in rows:
        text, label = row[0], row[1]
        note = row[2] if len(row) > 2 else ""
        grams = char_ngrams(text)
        best_sim, best_text = 0.0, ""
        candidates = train_index.values() if not same_label_only else (
            train_index.get(label, ()),)
        for bucket in candidates:
            for train_text, train_label, train_grams in bucket:
                if same_label_only and train_label != label:
                    continue
                sim = jaccard(grams, train_grams)
                if sim > best_sim:
                    best_sim, best_text = sim, train_text
        results.append((best_sim, text, best_text, note))
    results.sort(key=lambda item: item[0], reverse=True)
    return results


def report(rows, train_index, name: str, top: int = 5):
    scored = audit(rows, train_index)
    print(f"[{name}] n={len(scored)}")
    for sim, text, nearest, note in scored[:top]:
        print(f"  {sim:.3f}  {text!r} ~ {nearest!r}  ({note})")
    return scored


def main():
    index = build_train_index()
    report([(t, label, "") for t, label in TEST_DATA], index, "TEST_DATA", top=5)
    for name, rows in get_eval_sets().items():
        report(rows, index, name, top=5)


if __name__ == "__main__":
    main()
