"""VulnLab: watch a model learn to sort vulnerabilities into FIX NOW and DEFER.

Build steps 4-7: pick a dataset, set the learning rate and iteration limit, then press Train to
watch the loss curve fall, or press Step / Next line to run the loop by hand and watch the
highlighted step and the numbers change. Play presses Next line for you, at the speed set by
the Seconds per line slider. Show the math swaps the plain-English explanation for the
formulas and the arithmetic. The threshold slider in tab 6 turns the model's chances back into
FIX NOW and DEFER calls and shows what that costs.

The page is six numbered tabs, in the order a learner should read them: the data, the
training loop, one vulnerability, one weight with the others frozen, what it learned, and
making the call.

    streamlit run app.py

Streamlit re-runs this whole script on every click, so anything that must survive a click
(the running training loop) lives in st.session_state (SDD 2.2). There is one loop, a
generator: Step and Next line advance it, Train drains it.
"""

import html
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import data
import engine
import plots
import validate

LEARNING_RATES = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0]
FRAMES = 60          # how many times the loss curve is redrawn during one Train run
ZOOM = 20            # while stepping, the loss curve shows at least this many iterations
WEIGHT_RANGE = 5.0   # the one-weight view covers -5 to +5 (features are scaled, so this is wide)
HIGHLIGHT = "rgba(255, 196, 0, 0.35)"   # readable on both the light and dark theme

# The four pseudo-code lines in plain English, in the same order as engine.PSEUDO_CODE.
STEP_NAMES = ["Guess", "Measure the mistake", "Work out which way to adjust", "Adjust"]
ANSWER = {1: "FIX NOW", 0: "DEFER"}
ID_COLUMN = "cve_id"
FRIENDLY = {
    "cvss_base": "Severity score (CVSS, 0-10)",
    "cvss_av_network": "Attackable over the network",
    "cvss_ac_low": "Easy to attack",
    "cvss_pr_none": "No login needed",
    "cvss_ui_none": "No user click needed",
    "epss_score": "Chance of exploit soon (EPSS)",
    "kev_listed": "Already exploited (CISA KEV)",
    "asset_criticality": "How critical the asset is (1-5)",
    "days_open": "Days open",
    "internet_facing": "Internet-facing",
}
# Plain-English column definitions for the data dictionary. The technical notes, types,
# ranges and sources come from data/schema.md.
MEANING = {
    "cve_id": "The vulnerability's ID, like a case number.",
    "cvss_base": "How bad it could be if exploited, scored 0 to 10.",
    "cvss_av_network": "Can an attacker reach it over a network?",
    "cvss_ac_low": "Is the attack simple to pull off?",
    "cvss_pr_none": "Can the attacker do it without an account or login?",
    "cvss_ui_none": "Does it work without a user clicking or opening anything?",
    "epss_score": "The chance it gets exploited in the next 30 days.",
    "kev_listed": "Is it on CISA's list of vulnerabilities already being exploited?",
    "asset_criticality": "How important the affected machine is, 1 (low) to 5 (high).",
    "days_open": "How many days the finding has been open.",
    "internet_facing": "Can the affected machine be reached from the internet?",
    "label": "The right answer: 1 is FIX NOW, 0 is DEFER.",
}
TYPES = {"float": "Decimal number", "integer": "Whole number",
         "boolean": "Yes / No (stored as 1 / 0)", "text": "Text"}
SOURCES = {"NVD": "NIST NVD", "EPSS": "FIRST EPSS", "KEV": "CISA KEV",
           "synthetic": "Made up (synthetic)", "derived": "Built from a rule"}

st.set_page_config(page_title="VulnLab", layout="wide")


@st.cache_data
def prepare(name):
    X, y, features = data.load_dataset(name)
    X_train, X_test, y_train, y_test = data.split_and_scale(X, y)
    train_rows, test_rows = data.split_indices(y)
    return X_train, X_test, y_train, y_test, features, train_rows, test_rows


@st.cache_data
def sklearn_chances(name):
    """scikit-learn's chance of FIX NOW for every test row (R25). Trained once per dataset."""
    X_train, X_test, y_train, *_ = prepare(name)
    return validate.sklearn_model(X_train, y_train).predict_proba(X_test)[:, 1]


def draw(target, fig):
    target.pyplot(fig, width=int(fig.get_figwidth() * 100))
    plt.close(fig)


def friendly(column):
    return FRIENDLY.get(column, column)


def show_value(column, value, binary):
    if column in binary:
        return "Yes" if value else "No"
    if column == "epss_score":
        return f"{value:.1%}"
    return f"{value:g}"


def n_correct(X, y, weights, bias):
    """Rows where the guess, at a 50% cutoff, matches the real answer."""
    return int((engine.apply_threshold(engine.predict_proba(X, weights, bias)) == y).sum())


def dictionary(df, features, schema):
    """One row per column: what it means, its type, where it comes from, and whether the model
    sees it."""
    def used(column):
        if column in features:
            return "Yes"
        if column == data.LABEL:
            return "No, it is the answer"
        if column in data.HELD_OUT:
            return "No, hidden (the answer is built from it)"
        return "No, it is just a name"

    rows = []
    for column in df.columns:
        info = schema.get(column, {})
        kind = info.get("type", str(df[column].dtype))
        rows.append({"Column": column, "What it means": MEANING.get(column, info.get("notes", "")),
                     "Type of data": TYPES.get(kind, kind),
                     "Range": {"-": "—"}.get(info.get("range", ""), info.get("range", "")),
                     "Source": SOURCES.get(info.get("source"), info.get("source", "")),
                     "Used by the model?": used(column)})
    return pd.DataFrame(rows)


def update_table(features, before, work, after, lr, active):
    """Old weight, gradient, change and new weight for every weight and the bias. The gradient
    and change exist once step 3 has run; the new weight once step 4 has."""
    names = [friendly(f) for f in features] + ["Baseline (bias)"]
    blank = np.full(len(names), np.nan)
    grad = np.append(work["d"], work["err_mean"]) if work is not None and active >= 3 else blank
    table = pd.DataFrame({"Weight before": np.append(*before), "Gradient": grad,
                          "Change (-lr × gradient)": -lr * grad,
                          "Weight after": np.append(*after) if active == 4 else blank},
                         index=names)
    return table.style.format("{:+.4f}", na_rep="—")


def one_weight_losses(X, y, weights, bias, k, values):
    """The loss for each value of weight k, with every other weight frozen."""
    rest = X @ weights + bias - X[:, k] * weights[k]
    return np.array([engine.log_loss(engine.sigmoid(rest + X[:, k] * v), y) for v in values])


def start_run():
    """Create the training loop for the current settings. Nothing runs until it is advanced."""
    name, lr, n_iters = st.session_state.dataset, st.session_state.lr, st.session_state.n_iters
    X_train, _, y_train, *_ = prepare(name)
    st.session_state.run = {"dataset": name, "lr": lr, "n_iters": n_iters,
                            "loop": engine.gradient_descent(X_train, y_train, lr, n_iters),
                            "state": None, "before": None, "losses": []}
    return st.session_state.run


def advance(run):
    """Run one pseudo-code line. Returns False once the loop has nothing left to run."""
    state = next(run["loop"], None)
    if state is None:
        return False
    run["state"] = state
    if state["active_line"] == 4:   # one loss per iteration, recorded after the weight update
        run["losses"].append(state["loss"])
    else:                           # lines 1-3 still hold the weights this iteration started from
        run["before"] = (state["weights"], state["bias"])
    return True


def next_line():
    advance(st.session_state.run or start_run())


def step():
    """One full iteration (R7): keep running lines until the weight update on line 4."""
    run = st.session_state.run or start_run()
    while advance(run) and run["state"]["active_line"] != 4:
        pass


def toggle_play():
    st.session_state.playing = not st.session_state.playing
    if st.session_state.playing and st.session_state.run is None:
        next_line()   # run line 1 now, so a fresh run is never left with no state to show


def reset():
    st.session_state.run = None
    st.session_state.playing = False


def show_work(X, y, weights, bias, j):
    """Redo this iteration's math from the weights it started from, so each step can show its
    numbers. Row j (the vulnerability being followed) is the worked example."""
    p = engine.sigmoid(X @ weights + bias)
    error = p - y
    return {"w": weights, "b": bias, "n": len(y), "x1": X[j], "z1": X[j] @ weights + bias,
            "p1": p[j], "y1": int(y[j]), "p_mean": p.mean(), "loss": engine.log_loss(p, y),
            "err_mean": error.mean(), "d": X.T @ error / len(y)}


def score_breakdown(x, raw, weights, bias, features, binary):
    """How one vulnerability's score is built: each fact's scaled value times its weight, added
    up, plus the bias. Returns the table and the sentence that adds it up."""
    terms = x * weights
    table = pd.DataFrame({"Raw value": [show_value(f, raw[f], binary) for f in features],
                          "Scaled x": x, "Weight w": weights, "x × w": terms},
                         index=[friendly(f) for f in features])
    score = terms.sum() + bias
    total = (f"Add up the x × w column: **{terms.sum():+.3f}**. Plus the bias b "
             f"**{bias:+.3f}** gives the score **{score:+.3f}**. Then sigmoid({score:+.3f}) = "
             f"1 / (1 + e^({0.0 - score:+.3f})) = **{engine.sigmoid(score):.3f}**, a "
             f"{engine.sigmoid(score):.0%} chance of FIX NOW.")
    styled = table.style.format({"Scaled x": "{:+.3f}", "Weight w": "{:+.3f}", "x × w": "{:+.3f}"})
    return styled, total


def worked_numbers(work, active, after, features, lr, who, math):
    """Two short lines under each step that has run this iteration: plain English, or the
    formula's arithmetic when Show the math is on."""
    if work is None:
        return {}
    p1, y1 = work["p1"], work["y1"]
    row_loss = engine.log_loss(np.array([p1]), np.array([y1]))
    j = int(np.argmax(np.abs(work["d"])))   # the weight that moves the most this iteration
    z1, b, x1j = work["z1"], work["b"], work["x1"][j]
    if math:
        lines = {
            1: [f"{who}: score = x·w + b = ({z1 - b:+.3f}) + ({b:+.3f}) = {z1:+.3f}   "
                "(x·w is added up in the score table below)",
                f"{who}: p = sigmoid({z1:+.3f}) = 1 / (1 + e^({0.0 - z1:+.3f})) = {p1:.3f}   "
                f"(answer y = {y1})",
                f"all {work['n']:,} rows: average p = {work['p_mean']:.3f}"],
            2: [(f"{who}: -log({p1:.3f})" if y1 else f"{who}: -log(1 - {p1:.3f})")
                + f" = {row_loss:.4f}",
                f"average over all rows = {work['loss']:.4f}"],
            3: [f"{who} error: p - y = {p1:.3f} - {y1} = {p1 - y1:+.3f}",
                f"{who} share of d for {features[j]}: x × error = {x1j:+.3f} × {p1 - y1:+.3f} "
                f"= {x1j * (p1 - y1):+.4f}",
                f"d for {features[j]} = average of x × error over all {work['n']:,} rows "
                f"= {work['d'][j]:+.4f}. d for the bias = average error = "
                f"{work['err_mean']:+.4f}. Every d is in the update table."],
        }
        if active == 4:
            lines[4] = [f"{features[j]}: {work['w'][j]:+.4f} - {lr} * ({work['d'][j]:+.4f}) "
                        f"= {after[0][j]:+.4f}",
                        f"bias: {work['b']:+.4f} - {lr} * ({work['err_mean']:+.4f}) "
                        f"= {after[1]:+.4f}"]
    else:
        off, avg_off = p1 - y1, work["err_mean"]
        lines = {
            1: [f"{who} gets a score of {z1:+.2f}: each fact times its weight, added up, plus "
                "the baseline (tab 3 shows every piece).",
                f"The S-curve turns that score into a {p1:.0%} chance of FIX NOW, so it says "
                f"{ANSWER[int(p1 >= 0.5)]}.",
                f"Across all {work['n']:,} training rows, the average guess is "
                f"{work['p_mean']:.0%}."],
            2: [f"The real answer is {ANSWER[y1]}. Mistake score for this one: {row_loss:.2f} "
                "(0 is perfect, bigger is more wrong).",
                f"The average mistake score over all rows is {work['loss']:.3f}. "
                "This is the loss."],
            3: [f"For this one the guess was {abs(off):.2f} too {'high' if off > 0 else 'low'}.",
                f"Over all rows the guesses are {abs(avg_off):.2f} too "
                f"{'high' if avg_off > 0 else 'low'} on average. Each weight gets its own "
                "gradient (see the table below)."],
        }
        if active == 4:
            lines[4] = [f"Every weight takes a small step (learning rate {lr}). Biggest move: "
                        f"{friendly(features[j])}, {work['w'][j]:+.2f} → {after[0][j]:+.2f}.",
                        f"The baseline (bias) moves {work['b']:+.2f} → {after[1]:+.2f}."]
    return {i: rows for i, rows in lines.items() if i <= active}


def pseudo_code(active, numbers, math):
    """The four steps (R12), the one that just ran highlighted (R13), and what each one
    produced indented underneath. The formulas show only when Show the math is on."""
    blocks = []
    for i, (name, formula) in enumerate(zip(STEP_NAMES, engine.PSEUDO_CODE), start=1):
        on = i == active
        head = f"{'▶' if on else '&nbsp;&nbsp;'} {i}&nbsp;&nbsp;<b>{name}</b>"
        if math:
            head += (f'&nbsp;&nbsp;&nbsp;<span style="font-family: monospace; white-space: pre;">'
                     f"{html.escape(formula)}</span>")
        font = "font-family: monospace;" if math else ""
        sub = "".join(f'<div style="padding-left: 2.4em; font-size: 0.88em; {font} '
                      f'white-space: pre-wrap; opacity: {0.85 if i in numbers else 0.45};">'
                      f"↳ {html.escape(s)}</div>" if s else "<div>&nbsp;</div>"
                      for s in numbers.get(i, ["not run yet", ""]))
        style = f"background: {HIGHLIGHT};" if on else ""
        blocks.append(f'<div style="{style} padding: 4px 6px; border-radius: 4px; '
                      f'margin-bottom: 4px;"><div>{head}</div>{sub}</div>')
    return '<div style="line-height: 1.6;">' + "".join(blocks) + "</div>"


if "run" not in st.session_state:
    st.session_state.run = None   # made by Train, Step, Next line or Play, cleared by Reset
    st.session_state.playing = False
run = st.session_state.run
state = run["state"] if run else None
started = run is not None
finished = started and state["step"] == run["n_iters"] and state["active_line"] == 4
if finished:
    st.session_state.playing = False

# ---- Sidebar: the controls. Settings lock once training starts (R9); Reset unlocks them (R8). ----
with st.sidebar:
    st.header("Controls")
    st.selectbox("Dataset", data.list_datasets(), key="dataset", disabled=started)
    st.select_slider("Learning rate", LEARNING_RATES, value=0.5, key="lr", disabled=started,
                     help="How big each adjustment is. Too small and learning is slow. Too big "
                          "and it overshoots.")
    st.slider("Iterations", 50, 2000, 1000, step=50, key="n_iters", disabled=started,
              help="How many times the model goes through the four steps.")
    train_clicked = st.button("Train", type="primary", disabled=finished)
    st.button("Step", on_click=step, disabled=finished)
    st.button("Next line", on_click=next_line, disabled=finished)
    st.button("Pause" if st.session_state.playing else "Play", on_click=toggle_play,
              disabled=finished)
    st.slider("Seconds per line", 0.2, 3.0, 1.0, step=0.1, key="delay",
              help="How long Play waits before running the next line. You can change it while "
                   "it plays.")
    st.button("Reset", on_click=reset, disabled=not started)
    if started:
        st.caption("Press Reset to change the settings and start again.")
    st.divider()
    st.toggle("Show the math", key="math",
              help="Show the formula behind each step and the arithmetic.")

name = run["dataset"] if started else st.session_state.dataset
lr = run["lr"] if started else st.session_state.lr
n_iters = run["n_iters"] if started else st.session_state.n_iters
math = st.session_state.math

df = data.read_csv(name)
X_train, X_test, y_train, y_test, features, train_rows, test_rows = prepare(name)
weights = state["weights"] if started else np.zeros(len(features))
bias = state["bias"] if started else 0.0
labels = [friendly(f) for f in features]
correct = n_correct(X_train, y_train, weights, bias)

# ---- Start here: the problem in plain words, and how to use the page ----
st.title("VulnLab")
with st.container(border=True):
    st.markdown(
        "**Start here.** A security team has more vulnerabilities than time to fix them, so each "
        "one is either **FIX NOW** or **DEFER**. This model learns to tell them apart from facts "
        "like how severe a vulnerability is, how likely it is to be exploited, and whether the "
        "machine faces the internet.\n\n"
        "It starts out knowing nothing and learns by repeating four steps: **guess, measure the "
        "mistake, work out which way to adjust, adjust.** Neural networks learn with the same "
        "loop.\n\n"
        "**Try it:** work through the tabs below in order. Run the model with the buttons in the "
        "sidebar: **Next line** shows one step at a time, **Play** runs on its own. On a phone, "
        "open the sidebar with the arrow at the top left.")

tab_data, tab_learn, tab_one, tab_weight, tab_learned, tab_call = st.tabs(
    ["1 · The data", "2 · Watch it learn", "3 · One vulnerability", "4 · One weight up close",
     "5 · What it learned", "6 · Make the call"])

# ---- Tab 3 is built first: its picker chooses the vulnerability the other tabs talk about ----
with tab_one:
    st.markdown("A prediction is just a guess about one vulnerability. Pick one and watch the "
                "model's guess change as it learns.")
    ids = (df[ID_COLUMN].to_numpy()[train_rows] if ID_COLUMN in df
           else [f"Row {i + 1}" for i in range(len(train_rows))])
    j = st.selectbox("Pick one from the training data", range(len(y_train)), key="follow",
                     format_func=lambda i: f"{ids[i]} ({ANSWER[int(y_train[i])]})")
    who, answer = ids[j], int(y_train[j])
    z_now = X_train[j] @ weights + bias
    p_now = engine.sigmoid(z_now)
    guess = int(p_now >= 0.5)

    facts_col, curve_col = st.columns(2)
    with facts_col:
        row = df.iloc[train_rows[j]]
        binary = {c for c in df.columns if c != data.LABEL and df[c].isin([0, 1]).all()}
        shown = features + [c for c in sorted(data.HELD_OUT) if c in df]
        st.markdown("| Fact | Value |\n|---|---|\n" + "\n".join(
            f"| {friendly(c)}{' *' if c in data.HELD_OUT else ''} | "
            f"{show_value(c, row[c], binary)} |" for c in shown))
        st.caption("\\* Hidden from the model. The real answer is built from it.")
        st.markdown(f"**Real answer:** {ANSWER[answer]}  \n"
                    f"**Model's guess right now:** {p_now:.0%} chance of FIX NOW, so it says "
                    f"**{ANSWER[guess]}** {'✓ right' if guess == answer else '✗ wrong'}")
    with curve_col:
        draw(st, plots.sigmoid_curve(z_now, p_now, answer))
        st.caption("The S-curve (sigmoid) turns any score into a chance between 0% and 100%. As "
                   "the model learns, the score changes and the dot slides along the curve.")

    st.markdown("**How the guess is built**")
    styled, total = score_breakdown(X_train[j], row, weights, bias, features, binary)
    st.table(styled)
    st.markdown(total)
    st.caption("Scaled x = (raw value − the training average) ÷ the spread. That puts every fact "
               "on the same scale before it is multiplied by its weight. Before training, every "
               "weight is 0, so the score is 0 and the guess is 50%.")

# ---- Tab 1: the data dictionary ----
with tab_data:
    st.markdown("Every row is one vulnerability. The model reads the facts in a row and tries "
                "to predict the answer column, `label`.")
    fix_now = int(df[data.LABEL].sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("FIX NOW", f"{fix_now:,} ({fix_now / len(df):.1%})")
    c3.metric("DEFER", f"{len(df) - fix_now:,}")
    c4.metric("Training rows", f"{len(y_train):,}",
              help="The model learns from these. The other 20% are kept aside for testing.")
    schema, label_rule = data.read_schema()
    st.markdown("**What each column means**")
    st.table(dictionary(df, features, schema).set_index("Column"))   # static: wraps, no scrolling
    st.caption("The made-up columns stand in for a company's own asset data. No employer or "
               "customer data is used.")
    if label_rule:
        st.markdown(f"**How the answer was decided:** {label_rule}")
        st.caption("That is why `kev_listed` is hidden from the model. It could copy that column "
                   "instead of learning.")
    st.markdown("**The first 5 rows**")
    st.dataframe(df.head(5), hide_index=True)

# ---- Tab 2: the stepper (R10, R12 to R15), every weight's update, and the loss curve ----
with tab_learn:
    # Loss is only known from line 2 on. Mid-iteration, the newest loss is the one line 2 just
    # computed; it joins the recorded losses once line 4 finishes the iteration.
    seen = list(run["losses"]) if started else []
    if started and state["active_line"] in (2, 3):
        seen.append(state["loss"])

    correct_delta = None
    if started and state["active_line"] == 4:
        correct_delta = correct - n_correct(X_train, y_train, *run["before"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Iteration", f"{state['step'] if started else 0:,} of {n_iters:,}",
              help="One iteration is one trip through the four steps, using all the training "
                   "rows.")
    c2.metric("Line", f"{state['active_line']} of 4" if started else "—",
              help="Which of the four steps just ran.")
    c3.metric("Loss (mistake score)", f"{seen[-1]:.4f}" if seen else "—",
              delta=f"{seen[-1] - seen[-2]:+.4f} vs last iteration" if len(seen) > 1 else None,
              delta_color="inverse", help="The average mistake over all training rows. Lower is "
                                          "better.")
    c4.metric("Correct", f"{correct / len(y_train):.1%}",
              delta=f"{correct_delta:+,} rows" if correct_delta is not None else None,
              help=f"Training rows where the guess matches the real answer: {correct:,} of "
                   f"{len(y_train):,}.")

    active = state["active_line"] if started else None
    before = run["before"] if started else (weights, bias)
    work = show_work(X_train, y_train, *before, j) if started else None
    numbers = worked_numbers(work, active, (weights, bias), features, lr, who, math)

    code_col, weights_col = st.columns([3, 2])
    with code_col:
        st.markdown(pseudo_code(active, numbers, math), unsafe_allow_html=True)
        if math:
            st.caption("p = predicted chance of FIX NOW · loss = how wrong p is · "
                       "d = the gradient, which way to move each weight · lr = learning rate. "
                       f"The indented lines are this iteration's real numbers: {who} as an "
                       "example, and the average over all training rows.")
            if started:
                st.markdown(f"**Example: How the model predicts ONE vulnerability ({who})**  \n"
                            f"The model trains using all {len(y_train):,} vulnerabilities. This "
                            "table shows just one example to explain the math.")
                st.caption("It uses the weights this iteration started with, so the numbers "
                           "match step 1.")
                styled, total = score_breakdown(work["x1"], row, *before, features, binary)
                st.table(styled)
                st.markdown(total)
        else:
            st.caption("Turn on **Show the math** in the sidebar to see the formula behind each "
                       "step and the arithmetic.")
    with weights_col:
        st.markdown("**The weights: how much each fact counts**")
        draw(st, plots.weights_chart(weights, labels, before[0] if active == 4 else None))
        st.caption("Red (positive) pushes toward FIX NOW. Blue (negative) pushes toward DEFER. "
                   "A longer bar means the fact matters more. Right after step 4, the dashed "
                   "outline shows the weight before the update.")

    st.markdown("**The update for every weight**")
    st.dataframe(update_table(features, before, work, (weights, bias), lr, active or 0))
    st.caption("The gradient points the way that would make the mistake *bigger*, so each weight "
               "moves the opposite way: change = −learning rate × gradient. A bigger gradient "
               "means a bigger step. The gradient and change fill in after step 3, and the new "
               "weight after step 4.")

    st.subheader("Loss curve")
    status = st.empty()
    chart = st.empty()

    if train_clicked:
        st.session_state.playing = False
        run = run or start_run()
        every = max(1, run["n_iters"] // FRAMES)
        while advance(run):
            state = run["state"]
            if state["active_line"] == 4 and (state["step"] % every == 0
                                              or state["step"] == run["n_iters"]):
                status.markdown(f"Training... iteration **{state['step']:,}** of "
                                f"{run['n_iters']:,}")
                draw(chart, plots.loss_curve(run["losses"], run["n_iters"]))
        st.rerun()

    # Zoom in while stepping, so single steps are visible; show the whole run once it is done.
    x_max = n_iters if finished else min(n_iters, max(ZOOM, int(len(seen) * 1.5) + 1))
    if not started:
        status.markdown("Iteration **0**. Press **Train** to run it all, or **Step** to go one "
                        "iteration at a time.")
    elif x_max < n_iters:
        status.caption(f"Zoomed in on the first {x_max} iterations while you step. Train shows "
                       "the whole run.")
    draw(chart, plots.loss_curve(seen, x_max))

# ---- Tab 4: one weight, every other weight frozen ----
with tab_weight:
    st.markdown("A model with many weights is hard to picture. So pick **one** weight and freeze "
                "all the others where they are right now. The curve shows the mistake score "
                "for every value this one weight could take. Training is trying to reach the "
                "bottom of the curve.")
    k = st.selectbox("Weight to look at", range(len(features)), key="focus",
                     index=features.index("epss_score") if "epss_score" in features else 0,
                     format_func=lambda i: labels[i])
    values = np.linspace(-WEIGHT_RANGE, WEIGHT_RANGE, 201)
    losses = one_weight_losses(X_train, y_train, weights, bias, k, values)
    p = engine.sigmoid(X_train @ weights + bias)
    slope = float(X_train[:, k] @ (p - y_train) / len(y_train))   # the gradient for weight k
    now = float(np.clip(weights[k], -WEIGHT_RANGE, WEIGHT_RANGE))
    step_to = float(np.clip(weights[k] - lr * slope, -WEIGHT_RANGE, WEIGHT_RANGE))

    curve = st.empty()
    tried = st.slider("Try a value yourself", -WEIGHT_RANGE, WEIGHT_RANGE, 0.0, 0.1, key="tried",
                      help="Moves only the purple diamond, to show what would happen. The model "
                           "is not changed.")
    draw(curve, plots.one_weight_curve(values, losses, now, slope, step_to, tried, labels[k]))

    w_try = weights.copy()
    w_try[k] = tried
    loss_try = engine.log_loss(engine.predict_proba(X_train, w_try, bias), y_train)
    if abs(slope) < 1e-4:
        direction = "The curve is almost flat here, so this weight is near its best spot and " \
                    "barely moves."
    elif slope < 0:
        direction = "The curve goes down to the right, so a bigger weight means a smaller " \
                    "mistake. The model makes this weight bigger."
    else:
        direction = "The curve goes down to the left, so a smaller weight means a smaller " \
                    "mistake. The model makes this weight smaller."
    st.markdown(
        f"- **The model now:** weight {weights[k]:+.2f}, mistake score "
        f"{engine.log_loss(p, y_train):.3f}.\n"
        f"- **Gradient = the slope at the dot = {slope:+.3f}.** {direction}\n"
        f"- **The next Adjust** moves it to {weights[k] - lr * slope:+.2f} "
        f"(old weight − {lr} × gradient), shown by the red dot.\n"
        f"- **Lowest point** with the others frozen: {values[int(np.argmin(losses))]:+.2f}.\n"
        f"- **Your value {tried:+.1f}:** mistake score {loss_try:.3f}, "
        f"{n_correct(X_train, y_train, w_try, bias) / len(y_train):.1%} correct.")
    st.caption("Press Step or Play and watch the dot roll downhill. The curve itself shifts a "
               "little too, because the other weights are learning at the same time.")

# ---- Tab 5: what the weights mean ----
with tab_learned:
    if not started:
        st.info("Nothing learned yet. Run the model with the buttons in the sidebar, or press "
                "**Train**.")
    else:
        done = len(run["losses"])
        st.markdown(f"**After {done:,} of {n_iters:,} iterations**"
                    + ("" if finished else ". Still learning: press **Train** to finish."))
        order = np.argsort(weights)[::-1]
        start = n_correct(X_train, y_train, np.zeros(len(features)), 0.0)
        to_fix = [labels[i] for i in order[:3] if weights[i] > 0]
        to_defer = [labels[i] for i in order[::-1][:3] if weights[i] < 0]
        ranked_col, read_col = st.columns([3, 2])
        with ranked_col:
            draw(st, plots.weights_chart(weights[order], [labels[i] for i in order]))
        with read_col:
            st.markdown(
                f"**Strongest signs of FIX NOW:** {', '.join(to_fix) or 'none yet'}  \n"
                f"**Strongest signs of DEFER:** {', '.join(to_defer) or 'none yet'}  \n"
                f"It gets **{correct / len(y_train):.1%}** of the training rows right, up from "
                f"{start / len(y_train):.1%} when it knew nothing.")
        st.markdown(
            "**How to read a weight**\n"
            "- **Sign is direction.** A positive (red) weight pushes toward FIX NOW. A negative "
            "(blue) weight pushes toward DEFER.\n"
            "- **Size is importance.** The longer the bar, the more that fact changes the guess. "
            "Near zero means the model learned to ignore it. The facts are scaled to the same "
            "range first, so the sizes compare fairly.\n"
            "- **A weight is a link, not a cause.** Like a correlation, it shows which facts go "
            "together with FIX NOW. But each weight is measured with all the other facts already "
            "counted. Facts that overlap share the credit, and one of them can even end up with a "
            "surprising sign. The CVSS yes/no facts overlap with the severity score, which is "
            "calculated from them, so read those weights together.")
        if math:
            learned = pd.DataFrame({"weight": weights}, index=features)
            learned = learned.sort_values("weight", ascending=False)
            learned.loc["bias"] = bias
            st.dataframe(learned.style.format("{:+.3f}"))

# ---- Tab 6: the threshold turns chances into decisions (R19 to R27), on rows it never saw ----
with tab_call:
    st.markdown("The model gives every vulnerability a chance of FIX NOW. The **threshold** is "
                f"where you draw the line. These are the {len(y_test):,} vulnerabilities held "
                "back for testing, so the model has never seen them.")
    if not started:
        st.info("Nothing learned yet, so every chance is 50%. Run the model with the buttons in "
                "the sidebar, or press **Train**.")
    else:
        if not finished:
            st.caption(f"The model is still learning (iteration {state['step']:,} of "
                       f"{n_iters:,}). Press **Train** to finish for the final numbers.")
        t = st.slider("Threshold: say FIX NOW when the chance is at least", 0.0, 1.0, 0.5, 0.01,
                      key="threshold", help="Lower it to catch more of the urgent ones. Raise it "
                                            "to flag fewer and be surer about each one.")
        chances = engine.predict_proba(X_test, weights, bias)
        calls = engine.apply_threshold(chances, t)
        mine = validate.score(y_test, calls)
        kev = df["kev_listed"].to_numpy()[test_rows] if "kev_listed" in df else None

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Called FIX NOW", f"{int(calls.sum()):,}")
        c2.metric("Called DEFER", f"{int((calls == 0).sum()):,}")
        c3.metric("Accuracy", f"{mine['accuracy']:.1%}", help="Calls that match the real answer.")
        c4.metric("Precision", f"{mine['precision']:.1%}",
                  help="Of the ones it called FIX NOW, how many really were.")
        c5.metric("Recall", f"{mine['recall']:.1%}",
                  help="Of the ones that really were FIX NOW, how many it caught.")

        if kev is not None:
            deferred_kev = int(kev[calls == 0].sum())
            readout = (f"You just deferred **{deferred_kev:,}** vulnerabilities that are in the "
                       f"KEV catalog, out of {int(kev.sum()):,} KEV rows in the test data. "
                       "Attackers are already using those.")
            (st.error if deferred_kev else st.success)(readout)

        matrix_col, curve_col = st.columns([2, 3])
        with matrix_col:
            st.markdown("**Confusion matrix**")
            st.table(pd.DataFrame(
                {"Really FIX NOW": [f"{mine['tp']:,} caught", f"{mine['fn']:,} missed"],
                 "Really DEFER": [f"{mine['fp']:,} false alarms", f"{mine['tn']:,} right"]},
                index=["Model says FIX NOW", "Model says DEFER"]))
            st.caption("Missed is the costly corner: urgent vulnerabilities that would wait. "
                       "False alarms cost time but nothing gets left open.")
        with curve_col:
            grid = np.linspace(0.01, 0.99, 99)
            sweep = [validate.score(y_test, engine.apply_threshold(chances, g)) for g in grid]
            draw(st, plots.threshold_curve(grid, [s["precision"] for s in sweep],
                                           [s["recall"] for s in sweep], t))
            st.caption("Lower the threshold and it catches more of the real FIX NOW rows, but "
                       "more of what it flags turns out not to be urgent. There is no setting "
                       "that wins both. Picking one is a security decision, not a math one.")

        st.markdown("**Check: does the hand-written loop match scikit-learn?**")
        theirs = validate.score(y_test, engine.apply_threshold(sklearn_chances(name), t))
        compare = pd.DataFrame({"VulnLab (NumPy)": [mine[m] for m in validate.METRICS],
                                "scikit-learn": [theirs[m] for m in validate.METRICS]},
                               index=[m.capitalize() if m != "f1" else "F1"
                                      for m in validate.METRICS])
        compare["Difference"] = (compare["VulnLab (NumPy)"] - compare["scikit-learn"]).abs()
        table_col, verdict_col = st.columns([3, 2])
        table_col.table(compare.style.format("{:.4f}"))
        if validate.agree(mine, theirs):
            verdict_col.markdown(f"**They agree** within {validate.TOLERANCE} on every metric, "
                                 "at this threshold. scikit-learn trains the same kind of model "
                                 "its own way, so the hand-written loop is doing the math right.")
        else:
            verdict_col.markdown(f"**They don't agree yet** (more than {validate.TOLERANCE} "
                                 "apart on at least one metric). scikit-learn trains all the way "
                                 "to the bottom. If the loop is still learning, or the learning "
                                 "rate is small, it hasn't got there yet.")

# ---- Play: wait, run one line, redraw the page. Any click (like Pause) interrupts the wait. ----
if st.session_state.playing:
    time.sleep(st.session_state.delay)
    advance(run)
    st.rerun()
