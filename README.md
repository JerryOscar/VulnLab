# VulnLab

A teaching tool that lets you watch a machine-learning model learn to sort
vulnerabilities into FIX NOW and DEFER, one step at a time.

- **Try it live:** https://vulnlab-jerryoscar.streamlit.app/
- **Project website:** https://jerryoscar.github.io/VulnLab/
- **Presentation video:** https://youtu.be/seew6mUeMug

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The dataset is already in `data/`. To rebuild it from the public sources, run
`python3 build_dataset.py` (step 1: downloads KEV, EPSS, NVD and writes the CSV).

The notebook `notebooks/01_numpy_training_loop.ipynb` walks through steps 2 and 3:
the NumPy training loop and the scikit-learn check.

## Test it

```bash
python3 -m unittest discover tests
```

`tests/test_engine.py` checks the loop on toy data, the order of the pseudo-code lines, one
update worked by hand, and that it gets the same answer as scikit-learn. `tests/test_app.py`
runs the page headless and presses Next line, Step, Train, Reset and the threshold slider.

## Layout

| Path | What it is |
|---|---|
| `app.py` | The Streamlit page: sidebar controls and six tabs (the data, watch it learn, one vulnerability, one weight up close, what it learned, make the call) |
| `engine.py` | Gradient-descent loop as a generator. Arrays in, numbers out |
| `data.py` | Reads a CSV and `schema.md` from `data/`, picks the features, splits and scales |
| `validate.py` | Accuracy, precision, recall, F1 and the confusion matrix, plus the same model trained in scikit-learn for comparison |
| `plots.py` | matplotlib figures (loss curve, weights chart, sigmoid curve, one-weight curve, threshold curve) |
| `build_dataset.py` | Offline dataset build. Writes `data/vulnlab_prioritization.csv` and `data/schema.md` |
| `data/schema.md` | Every column, its source, the label rule, and the source versions |
| `notebooks/01_numpy_training_loop.ipynb` | Gradient-descent loop as a generator, toy test, real data, scikit-learn check |
| `tests/` | Unit tests for the engine, loader and validator, and a headless run of the app |

## Data sources

- CISA Known Exploited Vulnerabilities catalog
- FIRST.org Exploit Prediction Scoring System (EPSS)
- NIST National Vulnerability Database (CVSS v3)

The asset columns (`asset_criticality`, `days_open`, `internet_facing`) are
synthetic. No employer or customer data is used.
