"""The tables and figures, from small hand-made CSV files whose results are worked out by hand.

The data sets differ by one point for each step (cancer +0, coins +1, digits +2, pair +3), so a
row that shows another data set's numbers is seen.
"""

import csv
import re

import pytest
from matplotlib import style
from matplotlib.colors import to_hex
from matplotlib.text import Text
from PIL import Image

import figures
import report
import run

DATA = ("cancer", "coins", "digits", "pair")


def main_rows():
    """{method: (own of the three repeats, truth of the three repeats)}, in percent, for cancer."""
    flat = {m: ([50 + i / 10] * 3, [40] * 3) for i, m in enumerate(report.METHODS)}
    flat |= {
        # own - truth is 11, 9, 10: paired ±2.5, although both move by 20 from repeat to repeat.
        "genetic": ([90, 70, 80], [79, 61, 70]),
        "genetic_bootstrap": ([74] * 3, [70] * 3),
        "genetic_tibshirani": ([76] * 3, [70] * 3),
        "random": ([66] * 3, [51] * 3),
        "random_bootstrap": ([55] * 3, [51] * 3),
        "random_tibshirani": ([56] * 3, [51] * 3),
        "plain": ([69] * 3, [70, 71, 72]),
        "teams_one": ([60, 62, 64], [61, 62, 66]),
        "teams": ([60, 62, 64], [75, 76, 77]),
    }
    rows = []
    for i, data in enumerate(DATA):
        for method, (owns, truths) in flat.items():
            for repeat, (own, truth) in enumerate(zip(owns, truths)):
                if method.startswith("teams_full") and repeat == 2:
                    continue  # the full budget is not run in every repeat
                own, truth = (own + i) / 100, (truth + i) / 100
                # How often the interval contains the truth: genetic i of 3, honest score 3 - i,
                # without a search once, and one of those five always, except on coin flips.
                inside = {"genetic": repeat < i, "teams_one": repeat < 3 - i}
                inside |= {"plain": repeat < 1, "plain_one": i != 1}
                inside = inside.get(method, False)
                # The truth is the upper end itself: that counts, too.
                low, high = (truth - 0.001, truth) if inside else (0.0, 0.0)
                features = 30 if method.startswith("plain") else 10
                rows.append((data, repeat, method, 0, features, own, low, high, truth))
    return rows


def path_rows():
    return [
        (data, repeat, search, count, (60 + i + count / 40 + 2 * repeat) / 100,
         (50 + i + shift + 2 * repeat) / 100)
        for i, data in enumerate(DATA)
        for search, shift in (("genetic", 0), ("random", 7))
        for count in (40, 80, 120)
        for repeat in (0, 1)
    ]  # fmt: skip


def feature_rows():
    chosen = [("genetic", "3 17"), ("random", "0 3")] + [(f"team {f}", "17") for f in range(1, 6)]
    return [("pair", 0, method, features) for method, features in chosen]


def choose_rows():
    return [
        (data, repeat, way, {"genetic": 10 + d + 2 * repeat, "all": 30}.get(way, 9), 0,
         (50 + 5 * w + d + 2 * repeat) / 100)
        for d, data in enumerate(report.CHOOSE_DATA)
        for w, way in enumerate(report.WAYS)
        for repeat in (0, 1)
    ]  # fmt: skip


def patient_rows():
    return [
        (data, count, repeat, method, value / 100, (value - 30) / 100)
        for c, data in enumerate(("coins", "cancer"))
        for s, count in enumerate((50, 100))
        for m, method in enumerate(("plain", "genetic", "teams", "teams_one"))
        for repeat in (0, 1)
        for value in [50 + 20 * c + 10 * s + m + 2 * repeat]
    ]


def notebook_rows():
    accuracies = [  # seed, without a search, gradient descent, evolution
        (42, 0.95, 0.94, 0.96),
        (0, 0.90, 0.91, 0.88),
        (1, 0.90, 0.90, 0.88),
        (2, 0.90, 0.89, 0.90),
        (3, 0.90, 0.92, 0.88),
    ]
    return [(*row, 0.9, 0.9, 0.9, 0.9, 12) for row in accuracies]


def needed_rows():
    cases = {  # (data, units): weights, then (loss, work of the evolution) for each seed
        ("digits", 4): (265, [(0.1, 1000), (0.3, None), (0.2, 2000)]),
        ("digits", 16): (1057, [(0.05, None), (0.04, None), (0.06, 400)]),
        ("cancer", 4): (129, [(0.9, 200), (0.9, 200), (0.9, 200)]),
    }
    return [
        (data, units, weights, seed, loss, work)
        for (data, units), (weights, seeds) in cases.items()
        for seed, (loss, work) in enumerate(seeds)
    ]


def curve_rows():
    """The truth on the digits, in percent: 80 for gradient descent and 60 for the evolution, 10
    more in the large network, 1 more at every mark; +5, -1 and 0 for the three seeds."""
    works = {"gradient": (60, 200, 600), "evolution": (60, 240, 600)}
    return [
        ("digits", units, weights, seed, way, work, 0.1, (start + more + step + luck) / 100)
        for units, weights, more in ((4, 265, 0), (256, 16897, 10))
        for way, start in (("gradient", 80), ("evolution", 60))
        for step, work in enumerate(works[way])
        for seed, luck in enumerate((5, -1, 0))
    ] + [("cancer", 4, 129, 0, "gradient", 60, 0.1, 0.99)]


def speed_rows():
    times = [(2, 8), (4, 10), (9, 30)]  # together, one at a time
    return [(count, m, *pair) for count in (1, 5) for m, pair in enumerate(times)]


@pytest.fixture
def results(tmp_path):
    folder = tmp_path / "results"
    folder.mkdir()
    files = {
        "main": {
            "main.csv": main_rows(),
            "main_path.csv": path_rows(),
            "main_features.csv": feature_rows(),
            "main_verdict.csv": [
                (data, r, 0, 0, 0.5, word)
                for data in DATA
                for r, word in enumerate(["better", "unclear", "unclear"])
            ],
        },
        "penalty": {
            "penalty.csv": [
                (data, repeat, 20 + repeat, 0.95, truth)
                for data, truths in (("cancer", (0.71, 0.70, 0.75)), ("digits", (0.6, 0.6, 0.6)))
                for repeat, truth in enumerate(truths)
            ]
        },
        "choose": {"choose.csv": choose_rows()},
        "patients": {"patients.csv": patient_rows()},
        "notebook": {"notebook.csv": notebook_rows()},
        "weights": {"weights.csv": curve_rows(), "weights_needed.csv": needed_rows()},
        "speed": {"speed.csv": speed_rows()},
    }
    for experiment, tables in files.items():
        run.write_files(folder, experiment, tables)
    return folder


def cells(text):
    """The rows of the Markdown tables in a text, without their headers."""
    lines = text.splitlines()
    rows = []
    for before, line in zip(["", *lines], lines):
        if line.startswith("| ") and before.startswith("|") and set(line) - set("|-: "):
            rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


def block(results, name):
    return cells(report.BLOCKS[name][1](results))


# The blocks, against numbers worked out by hand.


def test_search(results):
    # The differences 11, 9 and 10 have mean 10 and deviation 1: 4.303 / sqrt(3) = 2.5.
    assert block(results, "search")[:2] == [
        ["Real diagnoses", "80.0%", "70.0%", "+10.0 ±2.5", "71.0%"],
        ["Coin flips", "81.0%", "71.0%", "+10.0 ±2.5", "72.0%"],
    ]
    assert block(results, "search")[3][:3] == ["Hidden pair", "83.0%", "73.0%"]


def test_teams(results):
    # Honest score minus truth of one team: -1, 0, -2. The vote has its own truth.
    assert block(results, "teams")[0] == ["Real diagnoses", "62.0%", "63.0%", "-1.0 ±2.5", "76.0%"]
    assert block(results, "teams")[2][1:3] == ["64.0%", "65.0%"]


def test_coverage(results):
    assert [row[1:] for row in block(results, "coverage")] == [
        ["0 of 3", "3 of 3", "3 of 3"],
        ["1 of 3", "0 of 3", "2 of 3"],
        ["2 of 3", "3 of 3", "1 of 3"],
        ["3 of 3", "3 of 3", "0 of 3"],
    ]


def test_corrections(results):
    assert block(results, "corrections") == [
        ["Random search, coin flips", "67.0%", "56.0%", "57.0%", "52.0%"],
        ["Random search, real diagnoses", "66.0%", "55.0%", "56.0%", "51.0%"],
        ["Genetic search, coin flips", "81.0%", "75.0%", "77.0%", "71.0%"],
        ["Genetic search, real diagnoses", "80.0%", "74.0%", "76.0%", "70.0%"],
    ]


def test_choose(results):
    rows = block(results, "choose")
    assert rows[0] == ["Genetic search, with its own settings", "51.0%", "52.0%", "53.0%"]
    assert rows[2] == ["Forward selection", "61.0%", "62.0%", "63.0%"]
    assert rows[5] == ["All features", "76.0%", "77.0%", "78.0%"]
    line = "real diagnoses 11.0 of 30; digits, odd or even 12.0 of 30; hidden pair 13.0 of 30."
    assert line in report.choose_block(results)


def test_patients(results):
    assert block(results, "patients") == [
        ["50", "52.0%", "53.0%", "22.0%", "72.0%", "73.0%", "42.0%"],
        ["100", "62.0%", "63.0%", "32.0%", "82.0%", "83.0%", "52.0%"],
    ]


def test_notebook(results):
    assert block(results, "notebook") == [
        ["Without a search", "95.0%", "90.0%", "-"],
        ["Searched, gradient descent", "94.0%", "90.5%", "2, 1, 1"],
        ["Searched, evolution", "96.0%", "88.5%", "0, 1, 3"],
    ]
    assert "| 4 other splits |" in report.notebook_block(results)


def test_weights(results):
    # Multiples of 200: 5, never, 10 has the median 10. Never, never, 2: never.
    assert block(results, "weights") == [
        ["4", "265", "0.2000", "10.0 times (1 of 3 never)"],
        ["16", "1057", "0.0500", "never"],
    ]
    assert "Never: the evolution stopped" in report.weights_block(results)

    def all_reached(rows):
        for row in rows[1:]:
            row[-1] = "400"

    change(results, "weights_needed.csv", all_reached)
    assert block(results, "weights")[1][-1] == "2.0 times"
    assert "Never" not in report.weights_block(results)


def test_speed(results):
    # Medians 10 and 4 milliseconds; the means would be 16 and 5.
    assert block(results, "speed") == [
        ["1", "10.00", "4.00", "2.5"],
        ["5", "10.00", "4.00", "2.5"],
    ]


def test_summary_has_the_comparisons_and_the_rest(results):
    assert report.main(["--results", str(results), "--readme", str(results / "none")]) == 0
    rows = cells((results / "summary.md").read_text(encoding="utf-8"))
    voting = "Five teams voting minus: "
    for expected in (
        ["Real diagnoses", voting + "genetic search", "+6.0 ±23.7", "3"],
        ["Real diagnoses", voting + "five teams with the full budget, voting", "+35.5 ±6.4", "2"],
        ["Real diagnoses", "Genetic search minus: without a search", "-1.0 ±23.7", "3"],
        ["Real diagnoses", "Genetic search minus: random search", "+19.0 ±22.4", "3"],
        ["Real diagnoses", "Honest score minus the truth of one team", "-1.0 ±2.5", "3"],
        # How often the interval contains the truth, for five ways.
        ["Real diagnoses", "0 of 3", "0 of 3", "1 of 3", "3 of 3", "3 of 3"],
        # The typical error is a distance: no sign.
        ["Honest score", "1.0 ±2.5", "1.0 ±2.5", "1.0 ±2.5", "1.0 ±2.5"],
        ["Genetic search, bootstrap", "4.0 ±0.0", "4.0 ±0.0", "4.0 ±0.0", "4.0 ±0.0"],
        ["Coin flips", "1", "0", "2", "3"],
        ["Genetic search", "100%", "100%", "0%", "2.0"],
        ["Random search", "100%", "0%", "4%", "2.0"],
        ["17", "100%", "0%", "100%"],
        ["Real diagnoses", "Genetic search", "120", "64.0% ±12.7", "51.0% ±12.7"],
    ):
        assert expected in rows


# The README, --check and the messages.


def command(results, readme, *more):
    return report.main(["--results", str(results), "--readme", str(readme), *more])


@pytest.fixture
def readme(tmp_path):
    path = tmp_path / "README.md"
    marks = [f"## {name}\n\n<!-- results:{name} -->\n<!-- /results -->\n" for name in report.BLOCKS]
    path.write_text("Before.\n\n" + "\n".join(marks) + "\nAfter.\n", encoding="utf-8")
    return path


def test_the_blocks_are_filled_and_checked(results, readme, capsys):
    assert command(results, readme, "--check") == 1
    assert "results:search -->\n<!-- /results" in readme.read_text(encoding="utf-8")
    assert not (results / "summary.md").exists()  # --check writes nothing
    assert command(results, readme) == 0
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("Before.\n") and text.endswith("\nAfter.\n")
    for name, (_, make) in report.BLOCKS.items():
        assert f"<!-- results:{name} -->\n{make(results)}<!-- /results -->" in text
    assert command(results, readme) == 0 and readme.read_text(encoding="utf-8") == text
    capsys.readouterr()
    assert command(results, readme, "--check") == 0
    assert capsys.readouterr().err == ""
    (results / "summary.md").write_text("old\n", encoding="utf-8")
    assert command(results, readme, "--check") == 1
    assert "summary.md" in capsys.readouterr().err


def change(results, file, edit):
    with open(results / file, newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    edit(rows)
    with open(results / file, "w", newline="", encoding="utf-8") as stream:
        csv.writer(stream, lineterminator="\n").writerows(rows)


def test_a_changed_value_changes_the_table_and_is_noticed(results, readme, capsys):
    command(results, readme)

    def faster(rows):
        rows[2][2] = "1.000000"  # together, 1 network, measurement 1

    change(results, "speed.csv", faster)
    capsys.readouterr()
    assert command(results, readme, "--check") == 1
    message = capsys.readouterr().err
    assert "README block speed" in message and "summary.md" in message
    assert "README block search" not in message
    assert block(results, "speed")[0] == ["1", "10.00", "2.00", "5.0"]


def test_the_search_without_the_penalty(results):
    # Truth minus no search on cancer: with the penalty 9, -10 and -2, without it 1, -1 and 3.
    assert cells(report.without_penalty(results)) == [
        ["Real diagnoses", "Yes", "10.0", "80.0%", "70.0%", "-1.0 ±23.7"],
        ["Real diagnoses", "No", "21.0", "95.0%", "72.0%", "+1.0 ±5.0"],
        ["Digits, odd or even", "Yes", "10.0", "82.0%", "72.0%", "-1.0 ±23.7"],
        ["Digits, odd or even", "No", "21.0", "95.0%", "60.0%", "-13.0 ±2.5"],
    ]


def test_swapped_columns_are_noticed(results, readme, capsys):
    command(results, readme)

    def swap_values(rows):
        own, truth = rows[0].index("own"), rows[0].index("truth")
        for row in rows[1:]:
            row[own], row[truth] = row[truth], row[own]

    change(results, "main.csv", swap_values)
    capsys.readouterr()
    assert command(results, readme, "--check") == 1
    assert "README block search" in capsys.readouterr().err

    def swap_names(rows):
        rows[0][-1], rows[0][-2] = rows[0][-2], rows[0][-1]

    change(results, "main.csv", swap_names)
    assert command(results, readme, "--check") == 1
    assert "main.csv: the columns must be" in capsys.readouterr().err


def test_a_missing_file_names_the_command(results, readme, capsys):
    before = readme.read_text(encoding="utf-8")
    (results / "weights_needed.csv").unlink()
    assert command(results, readme) == 1
    message = capsys.readouterr().err
    assert "weights_needed.csv is missing" in message
    assert "python experiments/run.py --only weights" in message
    assert readme.read_text(encoding="utf-8") == before
    assert not (results / "summary.md").exists()


@pytest.mark.parametrize(
    "text, message",
    [
        ("<!-- results:nothing -->\n<!-- /results -->\n", "unknown block in the README: nothing"),
        ("<!-- results:search -->\n", "not closed"),
        ("<!-- results:search -->\n<!-- results:teams -->\n<!-- /results -->\n", "no end mark"),
    ],
)
def test_a_wrong_block_is_an_error(results, tmp_path, capsys, text, message):
    path = tmp_path / "README.md"
    path.write_text(text, encoding="utf-8")
    assert command(results, path) == 1
    assert message in capsys.readouterr().err
    assert path.read_text(encoding="utf-8") == text
    assert not (results / "summary.md").exists()


def test_without_blocks_or_without_a_readme_only_the_summary_is_written(results, tmp_path):
    path = tmp_path / "README.md"
    path.write_text("No marks here.\n", encoding="utf-8")
    assert command(results, path) == 0 and command(results, path, "--check") == 0
    assert path.read_text(encoding="utf-8") == "No marks here.\n"
    assert command(results, tmp_path / "none.md") == 0
    assert (results / "summary.md").exists() and not (tmp_path / "none.md").exists()


# The figures.


def test_every_figure_is_written_and_the_same_twice(results, capsys):
    assert figures.main(["--results", str(results)]) == 0
    paths = sorted((results / "figures").iterdir())
    assert [path.name for path in paths] == ["path.png", "scores.png", "teams.png", "weights.png"]
    first = [path.read_bytes() for path in paths]
    for path in paths:
        with Image.open(path) as picture:
            assert picture.width == 1600 and set(picture.info) <= {"dpi"}
            assert len(picture.getcolors()) > 20
        assert path.stat().st_size <= 120_000
    assert figures.main(["--results", str(results)]) == 0
    assert [path.read_bytes() for path in paths] == first

    (results / "weights.csv").unlink()
    assert figures.main(["--results", str(results)]) == 1
    assert "python experiments/run.py --only weights" in capsys.readouterr().err


def drawn(figure):
    """{name: (x values, y values)} of everything that was given a name."""
    return {
        line.get_gid(): (list(line.get_xdata()), list(line.get_ydata()))
        for axes in figure.axes
        for line in axes.lines
        if line.get_gid()
    }


def test_the_scores_figure_shows_the_right_method(results):
    with style.context(["default", figures.STYLE]):
        marks = drawn(figures.scores_figure(results))
    expected = {
        "cancer Without a search": (69, 71),
        "cancer Random search": (66, 51),
        "cancer Genetic search": (80, 70),
        "cancer Five teams": (62, 63),
        "coins Genetic search": (81, 71),
        "pair Five teams": (65, 66),
    }
    for name, (score, truth) in expected.items():
        assert marks[f"{name} score"][0] == pytest.approx([score]), name
        assert marks[f"{name} truth"][0] == pytest.approx([truth]), name
    assert marks["cancer Five teams vote"][0] == pytest.approx([76])


def test_the_path_and_the_weights_figures_show_the_right_lines(results):
    with style.context(["default", figures.STYLE]):
        path = drawn(figures.path_figure(results))
        weights = drawn(figures.weights_figure(results))
    # The genetic search on coin flips at 40, 80 and 120 candidates, and no search.
    assert path["coins reported"] == ([40, 80, 120], pytest.approx([63, 64, 65]))
    assert path["coins truth"] == ([40, 80, 120], pytest.approx([52, 52, 52]))
    assert path["cancer plain"][1] == pytest.approx([71, 71])
    # The medians of the seeds, at the work that was really done.
    assert weights["4 gradient"] == ([60, 200, 600], pytest.approx([80, 81, 82]))
    assert weights["256 evolution"] == ([60, 240, 600], pytest.approx([70, 71, 72]))


def test_text_is_large_enough_and_never_in_a_data_colour(results):
    with style.context(["default", figures.STYLE]):
        made = [draw(results) for draw in figures.FIGURES.values()]
        for figure in made:
            figure.canvas.draw()
            for text in figure.findobj(Text):
                if text.get_text() and text.get_visible():
                    assert text.get_fontsize() >= 11 * figures.POINT, text.get_text()
                    assert to_hex(text.get_color()) in (figures.TEXT, figures.MUTED)


def test_every_tick_label_is_the_number_at_that_place():
    """With the published results, because the range of the numbers decides where the ticks are."""
    checked = 0
    with style.context(["default", figures.STYLE]):
        for draw in figures.FIGURES.values():
            figure = draw(report.PROJECT / "results")
            figure.canvas.draw()
            for axis in (a for axes in figure.axes for a in (axes.xaxis, axes.yaxis)):
                for place, text in zip(axis.get_majorticklocs(), axis.get_majorticklabels()):
                    number = text.get_text().rstrip("%").replace(",", "")
                    if re.fullmatch(r"[\d.]+", number):
                        assert float(number) == pytest.approx(place), text.get_text()
                        checked += 1
    assert checked > 30


def test_titles_say_what_the_numbers_say(results):
    # Luck is 10, 9 and 11 points on every data set: clearly above zero on all four.
    title = figures.scores_title(report.read(results, "main.csv"))
    assert re.search("clearly reports more than the truth on all four", title)
    # At 600, ten times the first work, the evolution is at 62%, still below the 80% at 60.
    lines = figures.truth_lines(report.read(results, "weights.csv"), units=4)
    assert figures.much_slower(lines)
    work, middle, *rest = lines["evolution"]
    lines["evolution"] = (work, middle + 18.5, *rest)
    assert not figures.much_slower(lines)
