"""Tests for the training engine, the data loader and the validator.

    python3 -m unittest discover tests
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import data      # noqa: E402
import engine    # noqa: E402
import validate  # noqa: E402

NAME = "vulnlab_prioritization"


class ToyData(unittest.TestCase):
    """Two clouds of points. If the loop can't separate these, the bug is in the loop."""

    def setUp(self):
        rng = np.random.default_rng(42)
        self.X = np.vstack([rng.normal([-2, -2], 1.0, size=(100, 2)),
                            rng.normal([2, 2], 1.0, size=(100, 2))])
        self.y = np.array([0] * 100 + [1] * 100)

    def test_loss_falls_and_it_separates_the_clouds(self):
        hist = engine.train(self.X, self.y, lr=0.1, n_iters=300)
        self.assertAlmostEqual(hist[0]["loss"], np.log(2), places=4)   # every guess starts at 50%
        self.assertLess(hist[-1]["loss"], 0.05)
        last = hist[-1]
        acc = (engine.apply_threshold(engine.predict_proba(self.X, last["weights"], last["bias"]))
               == self.y).mean()
        self.assertGreater(acc, 0.95)

    def test_loss_never_goes_up_with_a_small_learning_rate(self):
        losses = [s["loss"] for s in engine.train(self.X, self.y, lr=0.1, n_iters=200)]
        self.assertTrue(all(b <= a + 1e-12 for a, b in zip(losses, losses[1:])))


class Generator(unittest.TestCase):
    """The Step button depends on the generator pausing after every pseudo-code line."""

    def setUp(self):
        self.X = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
        self.y = np.array([1, 0, 1, 0])

    def test_four_lines_per_iteration_in_order(self):
        states = list(engine.gradient_descent(self.X, self.y, lr=0.5, n_iters=3))
        self.assertEqual(len(states), 12)
        self.assertEqual([s["active_line"] for s in states], [1, 2, 3, 4] * 3)
        self.assertEqual([s["step"] for s in states], [1] * 4 + [2] * 4 + [3] * 4)

    def test_only_line_four_changes_the_weights(self):
        s1, s2, s3, s4 = list(engine.gradient_descent(self.X, self.y, lr=0.5, n_iters=1))
        for s in (s2, s3):
            np.testing.assert_array_equal(s["weights"], s1["weights"])
        self.assertIsNone(s1["loss"])                   # the loss isn't known until line 2
        self.assertFalse(np.allclose(s4["weights"], s1["weights"]))

    def test_one_update_by_hand(self):
        """Line 4 is w - lr * X'(p - y) / n. Starting from zero weights, p is 0.5 everywhere."""
        *_, s4 = engine.gradient_descent(self.X, self.y, lr=0.5, n_iters=1)
        d = self.X.T @ (0.5 - self.y) / len(self.y)
        np.testing.assert_allclose(s4["weights"], -0.5 * d)
        self.assertAlmostEqual(s4["bias"], -0.5 * (0.5 - self.y).mean())


class RealData(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        X, y, cls.features = data.load_dataset(NAME)
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = data.split_and_scale(X, y)

    def test_kev_listed_is_hidden_from_the_model(self):
        self.assertNotIn("kev_listed", self.features)
        self.assertNotIn("cve_id", self.features)
        self.assertNotIn("label", self.features)

    def test_split_is_80_20_with_the_same_fix_now_share(self):
        self.assertEqual((len(self.y_train), len(self.y_test)), (8000, 2000))
        self.assertAlmostEqual(self.y_train.mean(), self.y_test.mean(), places=3)

    def test_scaling_uses_the_training_rows(self):
        np.testing.assert_allclose(self.X_train.mean(axis=0), 0, atol=1e-9)
        np.testing.assert_allclose(self.X_train.std(axis=0), 1, atol=1e-9)

    def test_same_answer_as_scikit_learn(self):
        """R25-R27: the hand-written loop and scikit-learn agree on the unseen test rows."""
        last = engine.train(self.X_train, self.y_train, lr=0.5, n_iters=1000)[-1]
        mine = validate.score(self.y_test, engine.apply_threshold(
            engine.predict_proba(self.X_test, last["weights"], last["bias"])))
        sk = validate.sklearn_model(self.X_train, self.y_train)
        theirs = validate.score(self.y_test, engine.apply_threshold(sk.predict_proba(self.X_test)[:, 1]))
        self.assertTrue(validate.agree(mine, theirs), (mine, theirs))
        np.testing.assert_allclose(last["weights"], sk.coef_[0], atol=0.05)


class Score(unittest.TestCase):

    def test_confusion_matrix_and_metrics(self):
        y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0])
        y_pred = np.array([1, 1, 0, 1, 0, 0, 0, 0])
        s = validate.score(y_true, y_pred)
        self.assertEqual((s["tp"], s["fn"], s["fp"], s["tn"]), (2, 1, 1, 4))
        self.assertAlmostEqual(s["accuracy"], 6 / 8)
        self.assertAlmostEqual(s["precision"], 2 / 3)
        self.assertAlmostEqual(s["recall"], 2 / 3)

    def test_nothing_called_fix_now_does_not_divide_by_zero(self):
        s = validate.score(np.array([1, 0]), np.array([0, 0]))
        self.assertEqual((s["precision"], s["recall"], s["f1"]), (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
