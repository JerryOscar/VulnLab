"""The validator: scores a model and trains the same model in scikit-learn (SDD 5.1).

Nothing else depends on it. It reads the same arrays the engine trains on and returns numbers
to compare, so the app can show whether the hand-written loop got the same answer (R25-R27).
Moved here from part 5 of notebooks/01_numpy_training_loop.ipynb.
"""

import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression

METRICS = ["accuracy", "precision", "recall", "f1"]
TOLERANCE = 0.01   # the two models agree if every metric is within this much


def score(y_true, y_pred):
    """Accuracy, precision, recall and F1, plus the four cells of the confusion matrix."""
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": (tp + tn) / len(y_true), "precision": precision, "recall": recall,
            "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def sklearn_model(X, y):
    """The same model in scikit-learn. It adds a penalty by default and the NumPy loop doesn't,
    so C=inf turns the penalty off. scikit-learn notes that C=inf means no penalty, which is the
    point, so that notice is hidden."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Setting penalty=None")
        return LogisticRegression(C=np.inf, max_iter=5000).fit(X, y)


def agree(mine, theirs):
    """True when every metric is within TOLERANCE."""
    return all(abs(mine[m] - theirs[m]) <= TOLERANCE for m in METRICS)
