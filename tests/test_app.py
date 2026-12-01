"""Runs the Streamlit page headless and presses the buttons, the way a learner would.

    python3 -m unittest discover tests
"""

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def press(at, label):
    next(b for b in at.button if b.label == label).click().run()


def metric(at, label):
    return next(m.value for m in at.metric if m.label == label)


class App(unittest.TestCase):

    def setUp(self):
        self.at = AppTest.from_file(APP, default_timeout=120).run()
        self.assertFalse(self.at.exception)

    def test_page_loads_with_six_tabs(self):
        self.assertEqual(len(self.at.tabs), 6)
        self.assertEqual(metric(self.at, "Rows"), "10,000")
        self.assertEqual(metric(self.at, "Iteration"), "0 of 1,000")

    def test_next_line_runs_one_line_at_a_time(self):
        for line in range(1, 5):
            press(self.at, "Next line")
            self.assertEqual(metric(self.at, "Line"), f"{line} of 4")
        self.assertEqual(metric(self.at, "Iteration"), "1 of 1,000")
        self.assertEqual(metric(self.at, "Loss (mistake score)"), "0.6931")

    def test_step_runs_one_whole_iteration(self):
        press(self.at, "Step")
        press(self.at, "Step")
        self.assertEqual(metric(self.at, "Iteration"), "2 of 1,000")
        self.assertEqual(metric(self.at, "Line"), "4 of 4")

    def test_train_then_reset(self):
        press(self.at, "Train")
        self.assertFalse(self.at.exception)
        self.assertEqual(metric(self.at, "Iteration"), "1,000 of 1,000")
        self.assertEqual(metric(self.at, "Loss (mistake score)"), "0.3192")
        step = next(b for b in self.at.button if b.label == "Step")
        self.assertTrue(step.disabled)                   # R11: Step stops at the limit
        press(self.at, "Reset")
        self.assertEqual(metric(self.at, "Iteration"), "0 of 1,000")

    def test_threshold_changes_the_calls(self):
        press(self.at, "Train")
        self.assertEqual(self.at.slider(key="threshold").value, 0.5)
        at_half = int(metric(self.at, "Called FIX NOW").replace(",", ""))
        self.assertIn("They agree", " ".join(m.value for m in self.at.markdown))
        self.at.slider(key="threshold").set_value(0.2).run()
        self.assertFalse(self.at.exception)
        lower = int(metric(self.at, "Called FIX NOW").replace(",", ""))
        self.assertGreater(lower, at_half)               # a lower bar flags more vulnerabilities
        readout = " ".join(e.value for e in list(self.at.error) + list(self.at.success))
        self.assertIn("KEV catalog", readout)


if __name__ == "__main__":
    unittest.main()
