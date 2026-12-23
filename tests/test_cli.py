"""The command line: output, exit codes, messages, and a saved model that answers the same."""

import contextlib
import io
import json
import re
import sys

import numpy as np
import pytest

from honestsearch import cli, data
from honestsearch.validate import stratified_folds


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    """One `fit` run on a small table, shared by the tests: (folder, output, exit code)."""
    folder = tmp_path_factory.mktemp("cli")
    rng = np.random.default_rng(0)
    X = rng.standard_normal((80, 4)) * [1, 10, 0.1, 5] + [0, 50, 2, -3]
    # The first feature decides.
    label = np.where(X[:, 0] + 0.2 * rng.standard_normal(80) > 0.4, "M", "B")
    lines = ["size,age,dose,noise,kind"]
    lines += [",".join([*(f"{v:.6f}" for v in row), c]) for row, c in zip(X, label)]
    (folder / "data.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = cli.main(
            ["fit", str(folder / "data.csv"), "--target", "kind", "--budget", "200"]
            + ["--save", str(folder / "model.json")]
        )
    return folder, out.getvalue(), code


def test_fit_output(fitted):
    folder, output, code = fitted
    assert code == 0
    _, y, _, _ = data.read_csv(folder / "data.csv", "kind")
    assert f"80 rows, 4 features, target kind = M ({int(y.sum())} rows)" in output
    assert "1000 networks trained by the search" in output
    rows = [line for line in output.splitlines() if re.search(r"^\S.{35}[ \d]{2}\d\.\d%", line)]
    assert [line[:36].strip() for line in rows] == [
        "What the search says about itself",
        "Honest score",
        "Without a search",
        "Always the larger class",
    ]
    assert f"{100 * max(y.mean(), 1 - y.mean()):.1f}%" in rows[3]
    assert "plain network (right alone on" in output
    assert "of 5 teams: size" in output
    assert "points" in output and "Model saved to" in output


def test_table_shows_the_numbers_of_the_result():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((60, 3))
    y = (X[:, 0] > 0).astype(float)
    result = cli.fit(X, y, budget=100)
    text = cli.report(result, y, ["a", "b", "c"], ("no", "yes"), "t")
    found = result.teams
    assert f"{100 * found.reported.mean():5.1f}%   mean of" in text
    assert f"Honest score{'':24s}{100 * found.score:5.1f}%" in text
    assert f"{100 * result.plain_right.mean():5.1f}%   all features" in text


@pytest.mark.parametrize(
    "search_right, plain_right, expected",
    [
        (30, 20, "The search is better than the plain network"),
        (20, 30, "The search is worse than the plain network"),
        (25, 25, "The search is not clearly better than the plain network"),
        # 5 rows to nothing is p = 0.0625, 6 rows to nothing is p = 0.031.
        (25, 20, "The search is not clearly better than the plain network"),
        (26, 20, "The search is better than the plain network"),
    ],
)
def test_verdict(search_right, plain_right, expected):
    rows = np.arange(40)
    found = cli.Teams(0.7, (0.5, 0.8), rows < search_right, None, None, np.full(5, 0.6), 500)
    found.winners = type("Winners", (), {"features": np.zeros((5, 2), dtype=bool)})
    result = cli.Fit(found, rows < plain_right)
    text = cli.report(result, (rows % 2).astype(float), ["a", "b"], ("no", "yes"), "t")
    assert expected in text
    assert "No feature was chosen by 4 or more" in text
    assert "10.0 points below" in text
    assert "may be nothing to find" in text


def test_only_features_of_five_or_four_teams_are_named():
    rows = np.arange(40)
    # Feature a is used by 5 teams, b by 4, c by 3, d by 5.
    features = np.arange(5)[:, None] < [5, 4, 3, 5]
    winners = type("Winners", (), {"features": features})
    found = cli.Teams(0.7, (0.5, 0.8), rows < 28, winners, None, np.full(5, 0.6), 500)
    y = (rows % 2).astype(float)
    text = cli.report(cli.Fit(found, rows < 28), y, ["a", "b", "c", "d"], ("no", "yes"), "t")
    chosen = [line for line in text.splitlines() if "hosen by" in line]
    assert chosen == ["Chosen by 5 of 5 teams: a, d.", "Chosen by 4 of 5 teams: b."]


def test_saved_model_answers_like_the_one_in_memory(fitted, capsys):
    folder, _, _ = fitted
    X, y, _, _ = data.read_csv(folder / "data.csv", "kind")
    memory = cli.fit(X, y, seed=0, budget=200)
    model = cli.load_model(folder / "model.json")
    np.testing.assert_array_equal(cli.predict(model, X), memory.teams.vote(X))
    assert model["honest_score"] == memory.teams.score
    assert model["classes"] == ["B", "M"]
    assert np.mean((cli.predict(model, X) > 0.5) == y) > 0.8

    # Columns are matched by name: another order and an extra column change nothing.
    lines = (folder / "data.csv").read_text(encoding="utf-8").splitlines()
    turned = [",".join(reversed(line.split(","))) + ",extra" for line in lines]
    (folder / "new.csv").write_text("\n".join(turned) + "\n", encoding="utf-8")
    arguments = ["predict", str(folder / "model.json"), str(folder / "new.csv")]
    assert cli.main([*arguments, "--out", str(folder / "out.csv")]) == 0
    written = (folder / "out.csv").read_bytes().decode()
    assert "\r" not in written
    written = written.splitlines()
    assert written[0] == "row,prediction,probability of M"
    for i, (line, p) in enumerate(zip(written[1:], cli.predict(model, X))):
        assert line == f"{i + 1},{'M' if p > 0.5 else 'B'},{p:.4f}"
    capsys.readouterr()
    assert cli.main(arguments) == 0
    assert capsys.readouterr().out.splitlines() == written


@pytest.mark.parametrize(
    "arguments, expected",
    [
        (["fit", "{folder}/none.csv", "--target", "kind"], "cannot open"),
        (["fit", "{folder}/data.csv", "--target", "nothing"], "no column 'nothing'"),
        (["fit", "{folder}/data.csv", "--target", "kind", "--positive", "X"], "not one of"),
        (["fit", "{folder}/data.csv", "--target", "kind", "--budget", "10"], "at least 100"),
        (["fit", "{folder}/data.csv", "--target", "kind", "--seed", "-1"], "--seed"),
        (["predict", "{folder}/none.json", "{folder}/data.csv"], "cannot open"),
        (["fit", "{folder}/data.csv", "--target", "kind", "--ignore", "id"], "no column 'id'"),
        (["predict", "{folder}/data.csv", "{folder}/data.csv"], "not a JSON file"),
        (["predict", "{folder}/deep.json", "{folder}/data.csv"], "not a JSON file"),
        (["predict", "{folder}/other.json", "{folder}/data.csv"], "not a model saved"),
        (["predict", "{folder}/broken.json", "{folder}/data.csv"], "incomplete or damaged"),
        (["predict", "{folder}/model.json", "{folder}/short.csv"], "missing columns"),
        (
            ["predict", "{folder}/model.json", "{folder}/data.csv", "--out", "{folder}/no/x.csv"],
            "cannot write",
        ),
    ],
)
def test_bad_input_gives_exit_code_2_and_a_message(fitted, capsys, arguments, expected):
    folder, _, _ = fitted
    (folder / "other.json").write_text("{}", encoding="utf-8")
    (folder / "broken.json").write_text(json.dumps({"format": cli.FORMAT}), encoding="utf-8")
    (folder / "deep.json").write_text("[" * 100_000, encoding="utf-8")
    (folder / "short.csv").write_text("size,age\n1,2\n", encoding="utf-8")
    assert cli.main([a.format(folder=folder) for a in arguments]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("honestsearch: ") and expected in captured.err
    assert captured.out == ""


def test_a_path_that_cannot_be_written_is_refused_before_the_search(fitted, capsys, monkeypatch):
    folder, _, _ = fitted
    monkeypatch.setattr(cli, "fit", None)  # a search would fail
    arguments = ["fit", str(folder / "data.csv"), "--target", "kind"]
    assert cli.main([*arguments, "--save", str(folder / "no" / "model.json")]) == 2
    assert "no such folder" in capsys.readouterr().err


def test_a_model_that_cannot_be_written_gives_a_message(fitted, capsys):
    folder, _, _ = fitted
    arguments = ["fit", str(folder / "data.csv"), "--target", "kind", "--budget", "100"]
    assert cli.main([*arguments, "--save", str(folder)]) == 2  # a folder, not a file
    assert "cannot write" in capsys.readouterr().err


def test_ignored_columns_are_neither_used_nor_needed(fitted, capsys):
    folder, _, _ = fitted
    arguments = ["fit", str(folder / "data.csv"), "--target", "kind", "--budget", "100"]
    arguments += ["--ignore", "noise", "--ignore", "dose", "--save", str(folder / "two.json")]
    assert cli.main(arguments) == 0
    assert "80 rows, 2 features" in capsys.readouterr().out
    assert cli.load_model(folder / "two.json")["features"] == ["size", "age"]
    (folder / "two.csv").write_text("age,size\n40,1\n", encoding="utf-8")
    assert cli.main(["predict", str(folder / "two.json"), str(folder / "two.csv")]) == 0


def test_predictions_that_cannot_be_printed_give_a_message(fitted, capsys, monkeypatch):
    class Closed(io.StringIO):
        def write(self, text):
            raise OSError(22, "Invalid argument")

    folder, _, _ = fitted
    monkeypatch.setattr(sys, "stdout", Closed())
    assert cli.main(["predict", str(folder / "model.json"), str(folder / "data.csv")]) == 2
    assert "cannot write the predictions: Invalid argument" in capsys.readouterr().err


def test_demo(capsys):
    assert cli.main(["demo", "coins", "--budget", "100"]) == 0
    output = capsys.readouterr().out
    assert "150 rows, 30 features, target class = heads" in output
    assert "On 419 new rows the five winners, voting, are right on" in output


def test_unknown_command_exits_with_2():
    with pytest.raises(SystemExit) as error:
        cli.main(["nothing"])
    assert error.value.code == 2


def small_problem():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((60, 3)) * [1, 100, 0.01] + [5, -40, 1]
    y = (X[:, 0] + 0.5 * rng.standard_normal(60) > 5).astype(float)
    return X, y


@pytest.mark.parametrize("value", [1.01, 1e17])
def test_a_team_of_fit_never_sees_the_values_of_its_fold(value):
    X, y = small_problem()
    X[:, 2] = 0.1  # constant, but for one row in the changed fold
    folds = stratified_folds(y, np.random.default_rng(0))  # what fit draws with seed 0
    changed = X.copy()
    changed[folds == 0] *= value
    changed[np.flatnonzero(folds == 0)[0], 2] = 9
    before = cli.fit(X, y, budget=200).teams
    after = cli.fit(changed, y, budget=200).teams
    first = slice(0, before.winners.units[0])
    assert before.reported[0] == after.reported[0]
    assert before.winners.units[0] == after.winners.units[0]
    for name in ("weights", "bias", "output"):
        np.testing.assert_array_equal(
            getattr(before.networks, name)[..., first], getattr(after.networks, name)[..., first]
        )
    assert before.networks.output_bias[0] == after.networks.output_bias[0]


def test_fit_draws_its_folds_from_the_seed(monkeypatch):
    X, y = small_problem()
    seen = []
    real_teams = cli.teams

    def keep(*arguments, **options):
        seen.append((arguments[2], options["seed"]))
        return real_teams(*arguments, **options)

    monkeypatch.setattr(cli, "teams", keep)
    cli.fit(X, y, seed=3, budget=100)
    np.testing.assert_array_equal(seen[0][0], stratified_folds(y, np.random.default_rng(3)))
    assert seen[0][1] == 3


def test_demo_measures_the_vote_on_the_new_rows(capsys):
    assert cli.main(["demo", "coins", "--budget", "100", "--seed", "3"]) == 0
    example = data.coins(np.random.default_rng(3))
    result = cli.fit(example.X, example.y, seed=3, budget=100)
    truth = np.mean((result.teams.vote(example.X_new) > 0.5) == example.y_new)
    assert f"are right on {100 * truth:.1f}%." in capsys.readouterr().out


@pytest.mark.filterwarnings("error")
def test_extreme_units_change_nothing_and_the_model_stays_valid_json(tmp_path):
    X, y = small_problem()
    extreme = X * [1, 1e160, 1e-200]
    plain = cli.fit(X, y, budget=100)
    result = cli.fit(extreme, y, budget=100)
    assert result.teams.score == plain.teams.score > 0.65
    np.testing.assert_array_equal(result.plain_right, plain.plain_right)
    cli.save_model(tmp_path / "m.json", result, ["a", "b", "c"], ("no", "yes"), "t")
    text = (tmp_path / "m.json").read_text(encoding="utf-8")
    json.loads(text, parse_constant=lambda word: pytest.fail(f"{word} is not JSON"))
    model = cli.load_model(tmp_path / "m.json")
    np.testing.assert_allclose(cli.predict(model, extreme), plain.teams.vote(X), atol=1e-6)


def test_names_the_output_cannot_hold_do_not_stop_fit(tmp_path, monkeypatch):
    X, y = small_problem()
    lines = ["\u0394x,\u6e29\u5ea6,c,t"]
    lines += [",".join(map(str, row)) + (",\u0391" if c else ",\u0392") for row, c in zip(X, y)]
    (tmp_path / "greek.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # What a pipe gets on Windows: a code page without these letters.
    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", out)
    arguments = ["fit", str(tmp_path / "greek.csv"), "--target", "t", "--budget", "100"]
    assert cli.main([*arguments, "--save", str(tmp_path / "m.json")]) == 0
    out.flush()
    assert b"target t = \\u039" in out.buffer.getvalue()
    assert cli.load_model(tmp_path / "m.json")["features"][0] == "\u0394x"


def damage(model, path, value):
    """A copy of the saved model with one entry replaced."""
    model = json.loads(json.dumps(model))
    place = model
    for key in path[:-1]:
        place = place[key]
    place[path[-1]] = value
    return model


@pytest.mark.parametrize(
    "path, value",
    [
        (["features"], []),
        (["features"], "abcd"),
        (["features"], ["size", "age"]),
        (["features"], [1, 2, 3, 4]),
        (["classes"], []),
        (["classes"], "BM"),
        (["classes"], ["B", 1]),
        (["networks"], []),
        (["networks", "units"], 4),
        (["networks", "units"], []),
        (["networks", "units"], [0, 4, 4, 4, 4]),
        (["networks", "units"], [4.5, 4, 4, 4, 4]),
        (["networks", "units"], [10**30] * 5),
        (["networks", "activation"], ["relu"]),
        (["networks", "activation"], ["step"] * 5),
        (["networks", "weights"], "abc"),
        (["networks", "weights"], [[1.0]]),
        (["networks", "weights"], [[1.0], [1.0, 2.0]]),
        (["networks", "bias"], [1.0, 2.0, 3.0]),
        (["networks", "output"], None),
        (["networks", "output_bias"], [float("nan")] * 5),
        (["networks", "output_bias"], {"a": 1}),
    ],
)
def test_a_damaged_model_gives_a_message(fitted, capsys, path, value):
    folder, _, _ = fitted
    model = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    (folder / "damaged.json").write_text(json.dumps(damage(model, path, value)), encoding="utf-8")
    assert cli.main(["predict", str(folder / "damaged.json"), str(folder / "data.csv")]) == 2
    assert "damaged.json is incomplete or damaged" in capsys.readouterr().err


def test_counts_of_one_are_singular(tmp_path, capsys, fitted):
    folder, _, _ = fitted
    (tmp_path / "one.csv").write_text("size,age,dose,noise\n1,2,3,4\n", encoding="utf-8")
    arguments = ["predict", str(folder / "model.json"), str(tmp_path / "one.csv")]
    assert cli.main([*arguments, "--out", str(tmp_path / "out.csv")]) == 0
    assert "1 prediction written" in capsys.readouterr().out
    rows = np.arange(40)
    found = cli.Teams(0.7, (0.5, 0.8), rows < 21, None, None, np.full(5, 0.6), 500)
    found.winners = type("Winners", (), {"features": np.zeros((5, 1), dtype=bool)})
    text = cli.report(cli.Fit(found, rows < 20), (rows % 2).astype(float), ["a"], ("n", "y"), "t")
    assert "40 rows, 1 feature, target" in text and "right alone on 1 row," in text
