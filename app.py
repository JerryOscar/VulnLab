"""VulnLab: watch a model learn to sort vulnerabilities into FIX NOW and DEFER.

Build steps 4-5: pick a dataset, set the learning rate and iteration limit, then press Train to
watch the loss curve fall, or press Step / Next line to run the loop by hand and watch the
highlighted pseudo-code line and the numbers change. Play presses Next line for you, at the
speed set by the Seconds per line slider.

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

LEARNING_RATES = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0]
FRAMES = 60   # how many times the loss curve is redrawn during one Train run
HIGHLIGHT = "rgba(255, 196, 0, 0.35)"   # readable on both the light and dark theme

st.set_page_config(page_title="VulnLab", layout="wide")


@st.cache_data
def prepare(name):
    X, y, features = data.load_dataset(name)
    X_train, X_test, y_train, y_test = data.split_and_scale(X, y)
    return X_train, X_test, y_train, y_test, features


def draw(placeholder, losses, n_iters):
    fig = plots.loss_curve(losses, n_iters)
    placeholder.pyplot(fig)
    plt.close(fig)


def start_run():
    """Create the training loop for the current settings. Nothing runs until it is advanced."""
    name, lr, n_iters = st.session_state.dataset, st.session_state.lr, st.session_state.n_iters
    X_train, _, y_train, _, _ = prepare(name)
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


def show_work(X, y, weights, bias):
    """Redo this iteration's math from the weights it started from, so each pseudo-code line
    can show its numbers. Row 1 of the training data is the worked example."""
    p = engine.sigmoid(X @ weights + bias)
    error = p - y
    return {"w": weights, "b": bias, "n": len(y), "z1": X[0] @ weights + bias,
            "p1": p[0], "y1": int(y[0]), "p_mean": p.mean(), "loss": engine.log_loss(p, y),
            "err_mean": error.mean(), "d": X.T @ error / len(y)}


def worked_numbers(work, active, after, features, lr):
    """Two short lines of real numbers under each pseudo-code line that has run this iteration."""
    if work is None:
        return {}
    p1, y1 = work["p1"], work["y1"]
    row1_loss = engine.log_loss(np.array([p1]), np.array([y1]))
    lines = {
        1: [f"row 1: sigmoid({work['z1']:+.3f}) = {p1:.3f}   (answer y = {y1})",
            f"all {work['n']:,} rows: average p = {work['p_mean']:.3f}"],
        2: [f"row 1: -log({p1:.3f})" if y1 else f"row 1: -log(1 - {p1:.3f})",
            f"average over all rows = {work['loss']:.4f}"],
        3: [f"row 1 error: p - y = {p1:.3f} - {y1} = {p1 - y1:+.3f}",
            f"average error = {work['err_mean']:+.4f}   (each feature's d is in the table)"],
    }
    lines[2][0] += f" = {row1_loss:.4f}"
    if active == 4:
        j = int(np.argmax(np.abs(work["d"])))   # the weight that moves the most this iteration
        lines[4] = [f"{features[j]}: {work['w'][j]:+.4f} - {lr} * ({work['d'][j]:+.4f}) "
                    f"= {after[0][j]:+.4f}",
                    f"bias: {work['b']:+.4f} - {lr} * ({work['err_mean']:+.4f}) = {after[1]:+.4f}"]
    return {i: rows for i, rows in lines.items() if i <= active}


def pseudo_code(active, numbers):
    """The loop as numbered lines (R12), the line that just ran highlighted (R13), and the
    numbers each line produced indented underneath."""
    blocks = []
    for i, line in enumerate(engine.PSEUDO_CODE, start=1):
        marker = "▶" if i == active else "&nbsp;"
        style = f"background: {HIGHLIGHT};" if i == active else ""
        weight = "font-weight: 600;" if i == active else ""
        sub = numbers.get(i, ["not run yet", ""])
        sub_html = "".join(f'<div style="padding-left: 4.2em; opacity: {0.85 if i in numbers else 0.45};'
                           f' font-size: 0.85em; white-space: pre-wrap;">↳ {html.escape(s)}</div>'
                           if s else '<div style="font-size: 0.85em;">&nbsp;</div>' for s in sub)
        blocks.append(f'<div style="{style} padding: 4px 6px; border-radius: 4px; margin-bottom: 4px;">'
                      f'<div style="{weight}">{marker} {i}&nbsp;&nbsp;{html.escape(line)}</div>'
                      f"{sub_html}</div>")
    return ('<div style="font-family: monospace; white-space: pre; font-size: 0.95rem; '
            'line-height: 1.6;">' + "".join(blocks) + "</div>")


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
    st.select_slider("Learning rate", LEARNING_RATES, value=0.5, key="lr", disabled=started)
    st.slider("Iterations", 50, 2000, 1000, step=50, key="n_iters", disabled=started)
    train_clicked = st.button("Train", type="primary", disabled=finished,
                              help="Run every remaining iteration without stopping.")
    st.button("Step", on_click=step, disabled=finished,
              help="Run one full iteration: all four lines of the loop.")
    st.button("Next line", on_click=next_line, disabled=finished,
              help="Run one line of the loop.")
    st.button("Pause" if st.session_state.playing else "Play", on_click=toggle_play,
              disabled=finished, help="Press Next line automatically until you press Pause.")
    st.slider("Seconds per line", 0.2, 3.0, 1.0, step=0.1, key="delay",
              help="How long Play waits before running the next line. You can change it while "
                   "it plays.")
    st.button("Reset", on_click=reset, disabled=not started)
    if started:
        st.caption("Press Reset to change the settings and start again.")

name = run["dataset"] if started else st.session_state.dataset
lr = run["lr"] if started else st.session_state.lr
n_iters = run["n_iters"] if started else st.session_state.n_iters

# ---- The dataset (R3) ----
st.title("VulnLab")
st.markdown("Watch a model learn to sort vulnerabilities into **FIX NOW** and **DEFER**.")

df = data.read_csv(name)
X_train, X_test, y_train, y_test, features = prepare(name)
fix_now = int(df[data.LABEL].sum())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{len(df):,}")
c2.metric("FIX NOW", f"{fix_now:,} ({fix_now / len(df):.1%})")
c3.metric("DEFER", f"{len(df) - fix_now:,}")
c4.metric("Training rows", f"{len(y_train):,}")

with st.expander("Columns"):
    st.markdown("**Features the model sees:** " + ", ".join(f"`{f}`" for f in features))
    unused = [c for c in df.columns if c not in features]
    st.markdown("**Not used for training:** " + ", ".join(f"`{c}`" for c in unused))
    st.caption("`label` is the answer. `kev_listed` is held out because the label is built from "
               "it, so the model could copy it instead of learning. Text columns are ignored.")

# ---- The stepper: pseudo-code and the current numbers (R10, R12 to R15) ----
st.subheader("Training loop")

# Loss is only known from line 2 on. Mid-iteration, the newest loss is the one line 2 just
# computed; it joins the recorded losses once line 4 finishes the iteration.
seen = list(run["losses"]) if started else []
if started and state["active_line"] in (2, 3):
    seen.append(state["loss"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("Iteration", f"{state['step'] if started else 0:,} of {n_iters:,}")
c2.metric("Line", f"{state['active_line']} of 4" if started else "—")
c3.metric("Loss", f"{seen[-1]:.4f}" if seen else "—",
          delta=f"{seen[-1] - seen[-2]:+.4f} vs last iteration" if len(seen) > 1 else None,
          delta_color="inverse")
c4.metric("Bias", f"{state['bias'] if started else 0.0:+.4f}")

active = state["active_line"] if started else None
work = show_work(X_train, y_train, *run["before"]) if started else None
numbers = worked_numbers(work, active, (state["weights"], state["bias"]) if started else None,
                         features, lr)

code_col, weights_col = st.columns([3, 2])
with code_col:
    st.markdown(pseudo_code(active, numbers), unsafe_allow_html=True)
    st.caption("p = predicted chance of FIX NOW · loss = how wrong p is · "
               "d = which way to move each weight · lr = learning rate. "
               "The indented lines are this iteration's real numbers: row 1 of the training "
               "data as an example, and the average over all training rows.")
with weights_col:
    table = pd.DataFrame({"weight": state["weights"] if started else np.zeros(len(features))},
                         index=features)
    if started and active >= 3:   # d exists once line 3 has run this iteration
        table["d"] = work["d"]
    st.dataframe(table.style.format("{:+.4f}"))

# ---- The loss curve (R6, R16) ----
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
            status.markdown(f"Training... iteration **{state['step']:,}** of {run['n_iters']:,}")
            draw(chart, run["losses"], run["n_iters"])
    st.rerun()

if not started:
    status.markdown("Iteration **0**. Press **Train** to run it all, or **Step** to go one "
                    "iteration at a time.")
draw(chart, seen, n_iters)

if finished:
    st.subheader("What it learned")
    weights = pd.DataFrame({"weight": state["weights"]}, index=features)
    weights = weights.sort_values("weight", ascending=False)
    weights.loc["bias"] = state["bias"]
    st.dataframe(weights.style.format("{:+.3f}"))
    st.caption("Positive pushes toward FIX NOW, negative toward DEFER, near 0 means the model "
               "learned to ignore that feature. Features are scaled, so the sizes compare fairly.")

# ---- Play: wait, run one line, redraw the page. Any click (like Pause) interrupts the wait. ----
if st.session_state.playing:
    time.sleep(st.session_state.delay)
    advance(run)
    st.rerun()
