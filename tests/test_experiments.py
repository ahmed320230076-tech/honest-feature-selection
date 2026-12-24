"""The experiments: the quick run, the wiring of the jobs, and rows computed a second way.

Most tests run jobs of --quick's kind with even smaller searches (TINY), in this process.
"""

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import choose
import main
import notebook
import patients
import penalty
import run
import speed
import weights
from honestsearch import data, evolve
from honestsearch.networks import Candidates, log_loss, sigmoid, train
from honestsearch.scores import bootstrap_corrected, teams, tibshirani_corrected, wilson_interval
from honestsearch.search import PENALTY, Trace, genetic_search, no_search, random_search
from honestsearch.validate import cross_validate, minibatches, stratified_folds

PROJECT = Path(__file__).resolve().parent.parent
MODULES = (main, penalty, patients, notebook, choose, weights, speed)
# 20 candidates in a search, 1 generation of 5 in a team: 100 networks each. Teams with the
# full budget: 20 candidates each. Only the first repeat gets them.
TINY = main.Size(2, 2, 10, 1, 5, 1)


@pytest.fixture
def tiny(monkeypatch):
    for module in (main, penalty, patients, choose):
        monkeypatch.setattr(module, "QUICK", TINY)
        monkeypatch.setattr(module, "FULL", None)  # a quick job must never use the full size


@pytest.fixture(scope="module")
def results():
    """main for repeat 0 and repeat 1 of digits, computed once."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(main, "QUICK", replace(TINY, full_repeats=2))
        patch.setattr(main, "FULL", None)
        return [main.run("digits", repeat, True) for repeat in (0, 1)]


def by_method(rows):
    return {row[2]: dict(zip(main.FILES["main.csv"], row)) for row in rows["main.csv"]}


# The command and its files.


def test_the_sizes_of_the_full_and_of_the_quick_run():
    assert [len(m.jobs(False)) for m in MODULES] == [400, 200, 60, 101, 90, 20, 5]
    assert [len(m.jobs(True)) for m in MODULES] == [8, 4, 4, 2, 6, 4, 2]
    for size in (main.FULL, main.QUICK):
        search = size.generations * size.population * 5  # networks: candidates x folds
        assert 5 * size.team_generations * size.team_population * 4 == search
    assert main.FULL.generations * main.FULL.population == 1000
    assert main.QUICK.generations * main.QUICK.population == 100
    assert (main.FULL.repeats, main.FULL.full_repeats, patients.REPEATS) == (100, 40, 30)
    assert (weights.FULL.seeds, weights.FULL.large_seeds, choose.REPEATS) == (10, 5, 30)


def read(folder):
    """Every CSV file of a folder; of speed.csv only what does not measure time."""
    files = {path.name: path.read_bytes() for path in sorted(folder.glob("*.csv"))}
    if "speed.csv" in files:
        lines = files["speed.csv"].splitlines()
        files["speed.csv"] = [line.split(b",")[:2] for line in lines]
    return files


def test_quick_gives_the_same_files_with_1_and_2_processes(tmp_path, monkeypatch):
    # One job of each experiment (two of the fast one, whose rows must stay in job order);
    # each is a real --quick job.
    some = {
        main: [("coins", 1)],
        penalty: [("cancer", 1)],
        patients: [("coins", 0)],
        notebook: [("cancer", 42)],
        choose: [("cancer", 0)],
        weights: [("cancer", 0), ("digits", 1)],
        speed: [("cancer", 0)],
    }
    for module, jobs in some.items():
        monkeypatch.setattr(module, "jobs", lambda quick, jobs=jobs: jobs)
    # In this process (the run with 1) a job that loses --quick now fails at once.
    for module in (main, penalty, patients, choose, weights):
        monkeypatch.setattr(module, "FULL", None)
    for processes in (1, 2):
        out = tmp_path / str(processes)
        assert run.main(["--quick", "--out", str(out), "--processes", str(processes)]) == 0

    one = read(tmp_path / "1")
    assert one == read(tmp_path / "2")
    assert set(one) == {file for module in MODULES for file in module.FILES}
    for module in MODULES:
        for file, columns in module.FILES.items():
            text = (tmp_path / "1" / file).read_bytes()
            assert b"\r" not in text
            assert text.decode().splitlines()[0] == ",".join(columns)
    setup = json.loads((tmp_path / "2" / "setup.json").read_text(encoding="utf-8"))
    assert sorted(setup) == sorted(run.EXPERIMENTS)
    assert all(entry["quick"] and entry["seconds"] >= 0 for entry in setup.values())
    assert setup["speed"]["processes"] == 1 and setup["main"]["processes"] == 2


def test_a_failing_job_is_named_and_the_old_files_stay(tmp_path, monkeypatch, capsys):
    def broken(data_name, repeat, quick):
        raise ZeroDivisionError("boom")

    monkeypatch.setattr(main, "run", broken)
    (tmp_path / "main.csv").write_text("old\n", encoding="utf-8")
    code = run.main(["--quick", "--only", "main", "--processes", "1", "--out", str(tmp_path)])
    assert code == 1
    message = capsys.readouterr().err
    assert "main failed for data cancer, repeat 0: ZeroDivisionError: boom" in message
    assert (tmp_path / "main.csv").read_text(encoding="utf-8") == "old\n"
    assert not (tmp_path / "setup.json").exists()


def test_setup_keeps_the_entries_of_other_experiments_and_floats_have_6_decimals(tmp_path):
    run.note_setup(tmp_path, "main", {"seconds": 1.0})
    run.note_setup(tmp_path, "speed", {"seconds": 2.0})
    setup = json.loads((tmp_path / "setup.json").read_text(encoding="utf-8"))
    assert setup["main"]["seconds"] == 1.0 and setup["speed"]["seconds"] == 2.0
    values = (np.float64(1 / 3), 1.0, 7, None, "a b")
    assert [run.cell(v) for v in values] == ["0.333333", "1.000000", "7", "", "a b"]
    assert [run.cell(v) for v in (0.0, -0.25, 2e-4, 5.96e-5, -5.96e-10)] == [
        "0.000000",
        "-0.250000",
        "0.000200",
        "5.960000e-05",
        "-5.960000e-10",
    ]


def test_an_unknown_experiment_is_refused():
    with pytest.raises(SystemExit):
        run.parse(["--only", "main,nothing"])
    assert run.parse(["--quick"]).out == PROJECT / "results_quick"
    assert run.parse([]).out == PROJECT / "results"
    assert run.parse(["--only", "speed,main"]).names == ["main", "speed"]


# The wiring of one repeat.


def test_every_job_has_its_own_numbers(results):
    first, second = results
    assert first["main_features.csv"] != second["main_features.csv"]
    assert by_method(first)["plain"]["truth"] != by_method(second)["plain"]["truth"]
    assert main.network_seed(0) != main.network_seed(1)
    seeds = {
        main.job_rng(tag, name, repeat).spawn(1)[0].integers(2**63)
        for tag in (1, 2)
        for name in ("cancer", "coins")
        for repeat in (0, 1)
    }
    assert len(seeds) == 8


def test_all_methods_share_folds_minibatches_and_start_values(tiny, monkeypatch):
    seen = {}

    def spy(name):
        real = getattr(main, name)

        def spying(*arguments, **options):
            seen.setdefault(name, []).append((arguments, options))
            return real(*arguments, **options)

        monkeypatch.setattr(main, name, spying)

    for name in ("plain_network", "genetic_search", "random_search", "teams", "without_search"):
        spy(name)
    spy("truth_on_new_rows")
    main.run("cancer", 0, True)

    d, folds, batches, seed = seen["plain_network"][0][0]
    assert seed == 1 and batches.shape[0] == 100
    for name in ("genetic_search", "random_search"):
        arguments, options = seen[name][0]
        assert arguments[0] is d.X and arguments[1] is d.y
        assert arguments[2] is folds and arguments[3] is batches
        assert options["seed"] == seed
    for arguments, _ in seen["truth_on_new_rows"]:
        assert arguments[0] is d and arguments[2] is batches and arguments[3] == seed
    small, full = seen["teams"]
    assert small[0][0] is d.X and small[0][2] is folds and full[0][2] is folds
    assert small[1]["seed"] == full[1]["seed"] == seed
    assert small[0][4:] == (1, 5) and full[0][4:] == (2, 10)  # generations, candidates
    assert seen["without_search"][0][0][2] is folds


def test_teams_and_searches_train_the_same_number_of_networks(results):
    rows = by_method(results[0])
    for method in ("genetic", "random", "teams"):
        assert rows[method]["networks"] == 100
    assert rows["teams_full"]["networks"] == 400  # every team: the whole budget
    assert rows["plain"]["networks"] == 0 and rows["plain"]["features"] == 64


def test_truth_comes_from_the_new_rows_only(tiny, monkeypatch):
    before = main.run("cancer", 0, True)
    real = main.draw

    def other_answers(*arguments):
        d = real(*arguments)
        return replace(d, y_new=1 - d.y_new)

    monkeypatch.setattr(main, "draw", other_answers)
    after = main.run("cancer", 0, True)

    assert before["main_features.csv"] == after["main_features.csv"]
    assert before["main_verdict.csv"] == after["main_verdict.csv"]
    for old, new in zip(before["main.csv"], after["main.csv"]):
        assert old[:8] == new[:8]  # own score, interval and everything before them
        assert new[8] == pytest.approx(1 - old[8])
    for old, new in zip(before["main_path.csv"], after["main_path.csv"]):
        assert old[:5] == new[:5]
        assert new[5] == pytest.approx(1 - old[5])


def test_truth_of_the_other_experiments_comes_from_the_new_rows_only(tiny, monkeypatch):
    monkeypatch.setattr(patients, "ROWS", (50,))
    jobs = (
        (penalty, "digits", "penalty.csv"),
        (patients, "coins", "patients.csv"),
        (choose, "cancer", "choose.csv"),
    )
    before = [module.run(name, 0, True)[file] for module, name, file in jobs]
    for module, _, _ in jobs:

        def other_answers(*arguments, real=module.draw, **options):
            d = real(*arguments, **options)
            return replace(d, y_new=1 - d.y_new)

        monkeypatch.setattr(module, "draw", other_answers)
    after = [module.run(name, 0, True)[file] for module, name, file in jobs]
    for old_rows, new_rows in zip(before, after):
        for old, new in zip(old_rows, new_rows):
            assert old[:-1] == new[:-1]  # truth is the last column
            assert new[-1] == pytest.approx(1 - old[-1])


def test_every_interval_belongs_to_its_own_score(results):
    for rows in results:
        for method, row in by_method(rows).items():
            if method.endswith(("bootstrap", "tibshirani")):
                assert row["low"] is None and row["high"] is None
                continue
            expected = wilson_interval(round(row["own"] * 150), 150)
            assert (row["low"], row["high"]) == pytest.approx(expected)


# Rows computed a second way, with cross_validate and train directly.


def share_right(probability, y):
    return float(np.mean((probability > 0.5) == (y > 0.5)))


def test_rows_of_one_repeat_computed_a_second_way(results):
    rows = by_method(results[1])
    rng = np.random.default_rng([1, 2, 1])  # main, digits, repeat 1
    data_rng, fold_rng, genetic_rng, random_rng, _ = rng.spawn(5)
    team_seed, bootstrap_seed = rng.integers(2**63, size=2)
    d = data.digits(data_rng)
    folds = stratified_folds(d.y, fold_rng)
    batches = minibatches(folds, 100, fold_rng)
    seed = 2
    everything = np.ones((150, 1))

    def new_rows(candidate, rows_to_learn):
        network = train(d.X, d.y, candidate, rows_to_learn, batches, seed)
        return network.probability(d.X_new)[:, 0]

    def check(method, own, truth):
        assert rows[method]["own"] == pytest.approx(own), method
        assert rows[method]["truth"] == pytest.approx(truth), method

    def five_without_one_fold(candidate):
        return [new_rows(candidate, (folds != f)[:, None]) for f in range(5)]

    plain = no_search(64)
    own = share_right(cross_validate(d.X, d.y, plain, folds, batches, seed)[:, 0], d.y)
    five = five_without_one_fold(plain)
    check("plain", own, share_right(new_rows(plain, everything), d.y_new))
    check("plain_one", own, np.mean([share_right(p, d.y_new) for p in five]))
    check("plain_x5", own, share_right(np.mean(five, axis=0), d.y_new))

    for search, trace in (
        ("genetic", genetic_search(d.X, d.y, folds, batches, genetic_rng, 2, 10, seed=seed)),
        ("random", random_search(d.X, d.y, folds, batches, random_rng, 20, seed=seed, block=10)),
    ):
        winner = trace.candidates.take([trace.best()])
        own, truth = trace.reported(), share_right(new_rows(winner, everything), d.y_new)
        check(search, own, truth)
        check(f"{search}_x5", own, share_right(np.mean(five_without_one_fold(winner), 0), d.y_new))
        fittest = sorted(range(20), key=lambda i: (-trace.fitness[i], i))[:5]
        top = [new_rows(trace.candidates.take([i]), everything) for i in fittest]
        check(f"{search}_top5", own, share_right(np.mean(top, axis=0), d.y_new))
        bootstrap = bootstrap_corrected(trace, np.random.default_rng(bootstrap_seed))
        check(f"{search}_bootstrap", bootstrap, truth)
        check(f"{search}_tibshirani", tibshirani_corrected(trace, folds), truth)
        assert rows[search]["features"] == winner.features.sum()
        chosen = " ".join(map(str, np.flatnonzero(winner.features[0])))
        assert ("digits", 1, search, chosen) in results[1]["main_features.csv"]
        path = [row[2:] for row in results[1]["main_path.csv"] if row[2] == search]
        assert [row[1] for row in path] == [10, 20]
        for _, count, reported, truth_so_far in path:
            best = trace.candidates.take([trace.best(count)])
            assert reported == pytest.approx(trace.reported(count))
            assert truth_so_far == pytest.approx(share_right(new_rows(best, everything), d.y_new))

    for name, generations, population in (("teams", 1, 5), ("teams_full", 2, 10)):
        team_rng = np.random.default_rng(team_seed)
        found = teams(d.X, d.y, folds, team_rng, generations, population, seed=seed)
        winners = found.networks.probability(d.X_new)
        check(name, found.score, share_right(winners.mean(axis=1), d.y_new))
        alone = [share_right(winners[:, f], d.y_new) for f in range(5)]
        check(f"{name}_one", found.score, np.mean(alone))


def test_the_verdict_is_the_one_of_the_command_line_tool(results):
    for rows in results:
        ((_, _, only_search, only_plain, p, word),) = rows["main_verdict.csv"]
        if p >= 0.05:
            assert word == "unclear"
        else:
            assert word == ("better" if only_search > only_plain else "worse")
    stub = type("Stub", (), {"right": np.arange(100) < 90})
    for plain_right, word in ((60, "better"), (100, "worse"), (89, "unclear")):
        with pytest.MonkeyPatch.context() as patch:
            plain = np.arange(100) < plain_right
            patch.setattr(main, "without_search", lambda *a, plain=plain: plain)
            assert main.verdict(data.Data(*[None] * 6), stub, None, None, 0)[3] == word


def test_top_five_are_five_different_candidates():
    features = np.array([[1, 0], [1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1], [1, 0]], bool)
    units = np.array([4, 4, 4, 4, 8, 4, 8, 16])
    candidates = Candidates(features, units, np.full(8, 0.1), np.full(8, "relu"), np.full(8, 10))
    fitness = np.array([0.9, 0.9, 0.8, 0.7, 0.6, 0.8, 0.5, 0.4])
    trace = Trace(candidates, np.zeros((1, 8), bool), fitness, 0)
    assert [int(i) for i in main.best_different(trace)] == [0, 2, 3, 4, 6]


# The other experiments.


def test_only_the_penalty_differs_from_the_main_experiment(tiny, results, monkeypatch):
    row = by_method(results[1])["genetic"]
    same = penalty.run("digits", 1, True, penalty=PENALTY)["penalty.csv"]
    assert same == [("digits", 1, row["features"], row["own"], row["truth"])]

    asked, real_search = [], penalty.genetic_search

    def noted_search(*arguments, **options):
        asked.append(options["penalty"])
        return real_search(*arguments, **options)

    monkeypatch.setattr(penalty, "genetic_search", noted_search)
    penalty.run("digits", 1, True)
    assert asked == [0]


def test_patients_rows(tiny):
    rows = patients.run("cancer", 0, True)["patients.csv"]
    assert [row[1] for row in rows] == [50] * 4 + [100] * 4 + [200] * 4 + [400] * 4
    assert [row[3] for row in rows[:4]] == ["plain", "genetic", "teams", "teams_one"]
    for _, count, _, method, own, truth in rows:
        assert own * count == pytest.approx(round(own * count)), method  # a share of its rows
        assert 0 <= truth <= 1
    # The smaller data sets are part of the larger ones: the same generator for every size.
    seed = np.random.default_rng([2, 0, 0]).integers(2**63, size=4)[0]
    small = data.cancer(np.random.default_rng(seed), rows=50)
    large = data.cancer(np.random.default_rng(seed), rows=100)
    assert set(small.X[:, 0].argsort()) == set(range(50)) and len(large.X) == 100
    np.testing.assert_array_equal(small.y, large.y[:50])


def test_choose_compares_the_same_number_of_features(tiny, monkeypatch):
    # A stand-in for forward selection, which is slow and has its own test below.
    def first_columns(X, y, count, *arguments):
        return list(range(count)), 1000 + count

    monkeypatch.setattr(choose, "QUICK_FORWARD", 99)
    monkeypatch.setattr(choose, "forward_selection", first_columns)
    traces, real_search = [], choose.genetic_search

    def noted_search(*arguments, **options):
        traces.append(real_search(*arguments, **options))
        return traces[0]

    monkeypatch.setattr(choose, "genetic_search", noted_search)
    rows = choose.run("pair", 0, True)["choose.csv"]
    assert [row[2] for row in rows] == "genetic genetic_plain ranking forward random all".split()
    count = rows[0][3]
    assert [row[3] for row in rows] == [count] * 5 + [30]
    assert rows[3][4] == 1000 + count  # forward selection was asked for as many
    assert rows[0][4] == rows[1][4] == 20 and rows[2][4] == 0

    # The winner with its own settings, and with the plain network, computed a second way.
    data_rng, fold_rng, _, _ = np.random.default_rng([4, 3, 0]).spawn(4)
    d = data.pair(data_rng)
    batches = minibatches(stratified_folds(d.y, fold_rng), 100, fold_rng)
    winner = traces[0].candidates.take([traces[0].best()])
    plain = replace(no_search(30), features=winner.features)
    for row, candidate in zip(rows, (winner, plain)):
        network = train(d.X, d.y, candidate, np.ones((300, 1)), batches, 1)
        assert row[5] == pytest.approx(share_right(network.probability(d.X_new)[:, 0], d.y_new))


def test_ranking_and_forward_selection_find_what_matters(table):
    X, y, folds, _ = table  # features 0 and 3 decide
    assert set(np.argsort(-choose.t_values(X, y))[:2]) == {0, 3}
    assert choose.t_values(np.ones((60, 1)), y)[0] == 0
    welch = stats.ttest_ind(X[y > 0.5], X[y < 0.5], equal_var=False).statistic
    np.testing.assert_allclose(choose.t_values(X, y), np.abs(welch))
    batches = minibatches(folds, 100, np.random.default_rng(0))  # the plain network's epochs
    chosen, tried = choose.forward_selection(X, y, 2, folds, batches, 0)
    assert set(chosen) == {0, 3} and tried == 6 + 5


def test_forward_selection_wants_most_right_answers_then_the_least_loss(monkeypatch):
    y = np.array([0.0, 1, 1, 0])
    # Right answers: 2, 3 and 3. The first is the surest, the third is surer than the second.
    probability = np.array([[0.51, 0.4, 0.2], [0.49, 0.6, 0.8], [0.99, 0.6, 0.8], [0.01, 0.6, 0.6]])
    monkeypatch.setattr(choose, "cross_validate", lambda *arguments: probability)
    chosen, tried = choose.forward_selection(np.zeros((4, 3)), y, 1, None, None, 0)
    assert chosen == [2] and tried == 3


def test_weights_are_noted_at_the_work_and_with_the_network_of_the_curve(monkeypatch):
    # In place of the truth, note the loss on the working rows of the weights that were seen: it
    # must be the loss of the curve at that work.
    def training_loss(d, W, b, v, c):
        return log_loss(d.X, d.y, W, b, v, c, "relu")

    monkeypatch.setattr(weights, "truth_of", training_loss)
    monkeypatch.setattr(weights, "QUICK", weights.Size((4,), 1, 1, (60, 200), 600))
    monkeypatch.setattr(weights, "FULL", None)
    out = weights.run("cancer", 0, True)
    rows = out["weights.csv"]
    assert [(row[4], row[5]) for row in rows] == [
        ("gradient", 60),
        ("gradient", 200),
        ("evolution", 60),
        ("evolution", 240),
    ]
    for row in rows:
        assert row[6] == pytest.approx(row[7]), row
    d = data.cancer(np.random.default_rng([5, 0, 0]).spawn(1)[0])
    descent = evolve.gradient_descent(d.X, d.y, 4, 100, seed=1)
    evolution = evolve.evolution(d.X, d.y, 4, 10, seed=1)
    assert rows[0][6] == descent.loss[30] and rows[3][6] == evolution.loss[3]
    ((_, units, count, _, target, work),) = out["weights_needed.csv"]
    assert (units, count, target) == (4, 30 * 4 + 9, descent.loss[100])
    reached = evolution.work[evolution.loss <= target]
    assert work == (int(reached[0]) if len(reached) else None)


def test_truth_of_weights_is_on_the_new_rows():
    d = data.cancer(np.random.default_rng(0))
    W, b, v = np.zeros((30, 1)), np.zeros(1), np.zeros(1)
    assert sigmoid(0) == 0.5
    assert weights.truth_of(d, W, b, v, 1.0) == d.y_new.mean()


def test_only_the_seed_of_the_notebook_changes():
    own = notebook.code_to_run(42, False)
    other = notebook.code_to_run(7, False)
    cells = json.loads(notebook.NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    for cell in cells:
        code = "".join(cell["source"])
        if cell["cell_type"] == "code" and "plt.show()" not in code:
            assert code in own  # as it is in the file
    assert "plt.show" not in own
    assert other == own.replace("SEED = 42\n", "SEED = 7\n") and other != own
    assert [seed for _, seed in notebook.jobs(False)][:3] == [42, 0, 1]
    assert sorted(seed for _, seed in notebook.jobs(False)) == list(range(101))


def test_the_saved_row_of_seed_42_gives_the_numbers_printed_in_the_notebook():
    saved = PROJECT / "results" / "notebook.csv"
    if not saved.exists():
        pytest.skip("results/notebook.csv is not there yet")
    with open(saved, newline="", encoding="utf-8") as file:
        row = next(r for r in csv.DictReader(file) if r["seed"] == "42")
    cells = json.loads(notebook.NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    printed = "".join("".join(o.get("text", "")) for c in cells for o in c.get("outputs", []))
    table = [line.split() for line in printed.splitlines()]
    for start, column in (
        ("Baseline", "baseline"),
        ("GA-optimized (selected feats, GD)", "searched_gradient"),
        ("GA-optimized (selected feats, GA weights)", "searched_evolution"),
    ):
        ((validation, test),) = [line[-2:] for line in table if " ".join(line).startswith(start)]
        assert f"{float(row[column]):.4f}" == test
        assert f"{float(row[column + '_validation']):.4f}" == validation


def test_workers_start_fresh_on_every_system(monkeypatch):
    """A copy of a process that has used threads can hang (it did, on Linux with Python 3.13)."""
    asked = []

    class Context:
        def Pool(self, processes, initializer):
            asked.append((processes, initializer))
            return "the workers"

    monkeypatch.setattr(
        run.multiprocessing, "get_context", lambda way: asked.append(way) or Context()
    )
    assert run.start_workers(3) == "the workers"
    assert asked == ["spawn", (3, run.ignore_ctrl_c)]
