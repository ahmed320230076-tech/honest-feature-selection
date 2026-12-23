"""The notebook's own code on other random splits.

The code cells are read from the notebook and run as they are, without the two drawings. Only the
line `SEED = 42` gets another number. A job is one seed; no random generator of ours is involved.

--quick also shortens the three calls that take time, so its numbers mean nothing.
"""

import contextlib
import io
import json
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parent.parent / "notebooks" / "original_notebook.ipynb"
NAME, TAG = "notebook", 3
FILES = {
    "notebook.csv": (
        "seed baseline searched_gradient searched_evolution baseline_validation "
        "searched_gradient_validation searched_evolution_validation search_validation features"
    ).split()
}
OWN_SEED = 42  # the notebook's
SEEDS = (OWN_SEED, *(seed for seed in range(101) if seed != OWN_SEED))
SHORTER = (  # for --quick only: (as in the notebook, instead)
    ("= ga_search()", "= ga_search(pop_size=4, generations=2)"),
    ('X_val, y_val, verbose=True)\nprint(f"GA', 'X_val, y_val, generations=5)\nprint(f"GA'),
    ("y_val, generations=200)", "y_val, generations=20)"),
)


def jobs(quick):
    return [("cancer", seed) for seed in (SEEDS[:2] if quick else SEEDS)]


def replaced(code, old, new):
    """code with `old` replaced, which must be there exactly once."""
    if code.count(old) != 1:
        raise ValueError(f"the notebook should contain {old!r} exactly once")
    return code.replace(old, new)


def code_to_run(seed, quick):
    """The code cells without drawings, with this seed."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    codes = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
    code = "\n\n".join(c for c in codes if "plt.show()" not in c)
    code = replaced(code, f"SEED = {OWN_SEED}\n", f"SEED = {seed}\n")
    if quick:
        for old, new in SHORTER:
            code = replaced(code, old, new)
    return code


def run(data_name, repeat, quick):
    import matplotlib

    matplotlib.use("Agg")  # the notebook imports pyplot; no window may open
    names = {"__name__": "notebook"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(code_to_run(repeat, quick), str(NOTEBOOK.name), "exec"), names)
        # evaluate() remembers its answers, so this trains nothing: the fitness of the winner.
        fitness = names["evaluate"](names["best"])

    features = len(names["best_cols"])
    base, gradient, evolution = names["base"], names["m1"], names["m2"]
    y_val, y_test = names["y_val"], names["y_test"]
    row = (
        repeat,
        base.accuracy(names["X_test"], y_test),
        gradient.accuracy(names["Xte"], y_test),
        evolution.accuracy(names["Xte"], y_test),
        base.accuracy(names["X_val"], y_val),
        gradient.accuracy(names["Xv"], y_val),
        evolution.accuracy(names["Xv"], y_val),
        fitness + names["FEAT_PENALTY"] * features,  # the accuracy, without the penalty
        features,
    )
    return {"notebook.csv": [row]}
