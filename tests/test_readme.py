"""The README against results/ and the code: a changed result, setting or typing mistake fails.

A claim is a sentence of the README with {} where its numbers belong, followed by those numbers,
worked out here. What the words say is asserted beside it.
"""

import inspect
import json
import platform
import re
import shlex
from functools import cache
from pathlib import Path
from statistics import median

import numpy as np
import pytest

import main
import report
import run
import weights
from honestsearch import cli, data, scores, search, validate

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
FOLDED = " ".join(README.split())
SETUP = json.loads((ROOT / "results" / "setup.json").read_text(encoding="utf-8"))
WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()
DATA = tuple(report.DATA_NAMES)
REAL = ("cancer", "digits")


def source(file):
    return (ROOT / file).read_text(encoding="utf-8")


@cache
def table(file):
    return report.read(ROOT / "results", file)


def column(method, field="truth", on="cancer", file="main.csv", **where):
    return report.pick(table(file), field, data=on, method=method, **where)


def mean(method, field="truth", on="cancer", **more):
    """A mean over the repeats, in percentage points."""
    return 100 * report.interval(column(method, field, on, **more))[0]


def luck(method, on):
    return mean(method, "own", on) - mean(method, "truth", on)


def covered(method, on):
    low, high, truth = (column(method, field, on) for field in ("low", "high", "truth"))
    return sum(low[k] <= truth[k] <= high[k] for k in truth)


def pair_choices(who):
    """The features chosen on the hidden pair data, one set for each search."""
    rows = table("main_features.csv")
    return [
        set(str(r["features"]).split())
        for r in rows
        if r["data"] == "pair" and r["method"].startswith(who)
    ]


def verdicts(on):
    words = list(report.pick(table("main_verdict.csv"), "verdict", data=on).values())
    return {word: words.count(word) for word in ("better", "worse", "unclear")}


def choice(way, on):
    return 100 * np.mean(list(report.pick(table("choose.csv"), "truth", data=on, way=way).values()))


def multiples(on):
    """{weights: median work of the evolution, as a multiple of that of gradient descent}."""
    here = [r for r in table("weights_needed.csv") if r["data"] == on]
    one = 2 * weights.COMPARE_EPOCHS
    return {
        size: median(r["evolution_work"] / one for r in here if r["weights"] == size)
        for size in {r["weights"] for r in here}
    }


@cache
def notebook():
    """Right answers on the test patients, {network: {seed: count}}, and how many patients."""
    shares = {n: report.pick(table("notebook.csv"), n, key="seed") for n in report.NETWORKS}
    every = [value for one in shares.values() for value in one.values()]
    size = next(n for n in range(50, 200) if all(abs(v * n - round(v * n)) < 1e-3 for v in every))
    return {
        name: {s: round(v * size) for s, v in one.items()} for name, one in shares.items()
    }, size


def rows_of(name):
    return inspect.signature(getattr(data, name)).parameters["rows"].default


def candidates():
    return main.FULL.generations * main.FULL.population


def team_candidates():
    defaults = inspect.signature(scores.teams).parameters
    count = main.FULL.team_generations * main.FULL.team_population
    assert count == defaults["generations"].default * defaults["size"].default
    assert cli.TEAM_SIZE == defaults["size"].default
    return count


def networks():
    """What one search trains, which the five teams must train too."""
    count = candidates() * validate.FOLDS
    assert count == validate.FOLDS * team_candidates() * scores.INNER_FOLDS
    for method in ("genetic", "teams"):
        assert set(column(method, "networks").values()) == {count}
    return count


def tool_level():
    return float(re.search(r"if p >= ([\d.]+):", inspect.getsource(cli.report))[1])


# fmt: off
# The claims, in the order of the README.


def opening():
    repeats = len(column("genetic"))
    yield ("Let a program try {} small neural networks, each with its own features and "
           "settings, and keep the one with the best score.", f"{candidates():,}")
    yield "the best of {} tries was also a lucky one.", f"{candidates():,}"
    assert rows_of("coins") == rows_of("cancer")
    yield "I gave the search the measurements of {} patients, but coin flips", rows_of("coins")
    found, truth = (round(mean("genetic", f, "coins")) for f in ("own", "truth"))
    yield ("I did this {} times. On average, the search still reported a network that is right "
           "{}% of the time.", len(column("genetic", on="coins")), found)
    yield "On patients it had not seen, that network was right {}% of the time.", truth

    low, high = scores.wilson_interval(75, 150)
    assert abs((high - low) / 2 - 1.96 * (0.25 / (150 + 1.96**2)) ** 0.5) < 1e-4  # a 95% one
    assert luck("genetic", "coins") > 5
    yield ("**The search finds patterns in coin flips and sounds sure of them.** The usual {}% "
           "interval around its score should contain the truth about {} times in {}. It did so {} "
           "times.", 95, round(0.95 * repeats), repeats, covered("genetic", "coins"))
    assert validate.FOLDS == 5  # the README says "fifth"
    yield ("**{} blind teams get the score right.** Each team searches without one fifth of the "
           "patients and is then judged on them.", WORDS[validate.FOLDS].capitalize())
    networks()
    yield "All {} together train as many networks as the one search.", WORDS[validate.FOLDS]
    assert all(abs(luck("teams_one", on)) < 1 for on in DATA)
    yield ("Averaged over {} repeats, their score was less than {} point away from the truth on "
           "each of {} data sets.", len(column("teams_one")), 1, WORDS[len(DATA)])
    most = round(max(luck("genetic", on) for on in DATA))
    yield "The search's own score was up to {} points too high.", most


def course_and_pair():
    right, size = notebook()
    gain = right["searched_evolution"][42] - right["baseline"][42]
    others = [
        right["searched_evolution"][s] - right["baseline"][s] for s in right["baseline"] if s != 42
    ]
    yield ("Its final network got {} more of {} patients right than the one without a search.",
           gain, size)
    yield ("On {} other random splits of the same patients, the same code got {} fewer right on",
           len(others), round(-np.mean(others)))
    assert sum(d >= gain for d in others) == 1
    yield "It got {} or more extra only once.", gain
    yield ("Where the answer hangs on a pair of numbers, the search was right {}% of the time and "
           "a network without a search {}%.",
           round(mean("genetic", on="pair")), round(mean("plain", on="pair")))
    found, plain = mean("genetic"), mean("plain")
    assert plain > found and mean("genetic", on="pair") > mean("plain", on="pair")
    yield ("On the real diagnoses it was the other way round: {}% and {}%.",
           f"{found:.1f}", f"{plain:.1f}")
    end = int(re.search(r"const END = (\d+);", source("web/luck.js"))[1])
    yield "flips while you watch, up to {} candidates, or through real", f"{end:,}"

    yield "## How {} blind teams work", WORDS[validate.FOLDS]
    # Fair: one network's cross-validated score is within 1.5 points of its truth.
    assert all(abs(luck("plain_one", on)) < 1.5 for on in DATA)
    yield ("learn from {} fifths of the patients, judge on the other fifth, and do that {} times. "
           "For one network this is a fair score.",
           WORDS[validate.FOLDS - 1], WORDS[validate.FOLDS])
    yield ("the best of {} such scores, and nothing tells it how much of the best one is luck.",
           f"{candidates():,}")
    assert "def test_a_whole_team_never_sees_its_fold" in source("tests/test_leaks.py")
    yield ("Each team runs a search of its own and never sees its fifth of the patients, not even "
           "to scale the numbers. Only its winner is judged there. So no patient helps to choose "
           "the network that is judged on them. The {} fifths together give one score over all "
           "patients, the honest score.", WORDS[validate.FOLDS])
    five = WORDS[validate.FOLDS]
    yield ("A team tries {} candidates instead of {}. That way the searches of the {} teams "
           "train {} networks in all, exactly as many as the single search. For predictions, the "
           "{} winners vote.",
           team_candidates(), f"{candidates():,}", five, f"{networks():,}", five)


def data_sets():
    patients, measurements = data.load_breast_cancer().data.shape
    pictures, pixels = data.load_digits().data.shape
    yield "Breast tumours of {} patients, {} measurements each:", patients, measurements
    yield "benign or malignant? | {} |", rows_of("cancer")
    yield "with a fair coin in place of the diagnosis | {} |", rows_of("coins")
    yield ("| {} tiny pictures of handwritten digits, {} pixels each: even or odd? | {} |",
           f"{pictures:,}", pixels, rows_of("digits"))
    # Which two columns decide: draw the numbers again, unscaled, and try every pair.
    drawn = data.pair(np.random.default_rng(0))
    rng = np.random.default_rng(0)
    X = rng.standard_normal((len(drawn.y) + len(drawn.y_new), drawn.X.shape[1]))
    order = rng.permutation(len(X))
    y = np.r_[drawn.y, drawn.y_new]
    deciding = [
        (i, j)
        for i in range(X.shape[1])
        for j in range(i + 1, X.shape[1])
        if np.array_equal((X[:, i] * X[:, j] > 0)[order], y)
    ]
    yield ("| Hidden pair | {} random numbers per row. The answer is yes when numbers {} and {} "
           "have the same sign. Either one alone says nothing | {} |",
           drawn.X.shape[1], *deciding[0], len(drawn.y))
    yield "Everything below is repeated {} times with other rows", len(column("genetic"))
    new = inspect.signature(data.pair).parameters["new_rows"].default
    yield "all the rest of the real data, or {} new rows for the hidden pair.", f"{new:,}"
    plain = search.no_search(30)
    assert plain.features.all()
    yield ("network my notebook started with: all features, {} hidden units, {} epochs.",
           plain.units[0], plain.epochs[0])


def results():
    assert abs(mean("genetic", on="coins") - 50) < 1  # nothing to find: the truth is a coin's
    yield ("On coin flips, all of the difference is luck.",)
    assert 0 <= luck("genetic", "pair") < 2
    yield ("On the hidden pair there is hardly any:",)
    for on in (*REAL, "pair"):
        vote_and_one = (column(method, on=on) for method in ("teams", "teams_one"))
        gain, half = report.interval(report.paired(*vote_and_one))
        assert gain > half
    yield ("\"The truth\" in this table is that of one team's network, because that is what the "
           "honest score judges. The {} voting are better than one of them wherever there is "
           "something to find.", WORDS[validate.FOLDS])
    gain = [mean("teams", on=on) - mean("genetic", on=on) for on in (*REAL, "pair")]
    assert gain[0] > 0 and gain[1] > 0 > gain[2]
    teams = pair_choices("team ")
    assert 0 < sum(not {"3", "17"} <= chosen for chosen in teams) < len(teams) / 2  # "sometimes"
    yield ("They also beat the winner of the one search on the real diagnoses and the digits, by "
           "{} and {} points.", *(f"{g:.1f}" for g in gain[:2]))
    lead = [mean("teams", on=on) - mean("genetic_top5", on=on) for on in REAL]
    yield ("Part of that is the voting itself: against the {} best of the one search, voting too, "
           "the lead is {} and {} points.", WORDS[validate.FOLDS], *(f"{g:.1f}" for g in lead))
    more, half = report.interval(report.paired(column("teams"), column("plain")))
    assert abs(more) < half
    yield ("And on the real diagnoses, no search at all is just as good.",)
    yield ("On the hidden pair the {} lose {} points: {} candidates are sometimes too few to find "
           "both numbers.", WORDS[validate.FOLDS], f"{-gain[2]:.1f}", team_candidates())
    yield "How often does the usual {}% interval around a score contain the truth?", 95
    honest, without = ([covered(m, on) for on in DATA] for m in ("teams_one", "plain_one"))
    yield ("Around the honest score the interval holds {} to {} times in {}. Without a search it "
           "does nearly as well, {} to {} times.", min(honest), max(honest),
           len(column("teams_one")), min(without), max(without))
    assert max(covered("genetic", on) for on in DATA) < min(without)
    yield ("It is the choice of the best that breaks it.",)

    for on in ("coins", "cancer"):
        lucks = []
        for count in (40, 200, candidates()):
            here = {"data": on, "search": "genetic", "candidates": count}
            pair = (report.pick(table("main_path.csv"), f, **here) for f in ("reported", "truth"))
            lucks.append(report.interval(report.paired(*pair))[0])
        assert lucks == sorted(lucks)
        gaps = [
            mean("genetic", "own", on, file="patients.csv", rows=n)
            - mean("genetic", "truth", on, file="patients.csv", rows=n)
            for n in sorted({r["rows"] for r in table("patients.csv")})
        ]
        assert gaps == sorted(gaps, reverse=True)
    yield ("The more candidates you try, the luckier the best one is:",)
    yield ("And the fewer patients you have, the easier it is to be lucky:",)

    corrections = sum(name.endswith("_corrected") for name in vars(scores))
    yield "There are {} published corrections that train nothing new.", WORDS[corrections]
    yield ("The other one, by Tibshirani and Tibshirani, compares the winner with the best "
           "candidate in each fifth.",)
    for on in ("coins", "cancer"):
        assert abs(mean("random_bootstrap", "own", on) - mean("random", on=on)) < 1.5
    said = [mean(f"genetic_{kind}", "own", "coins") for kind in ("bootstrap", "tibshirani")]
    assert all(each - mean("genetic", on="coins") > 4 for each in said)
    yield ("Here the bootstrap works well after a random search. After a genetic one neither "
           "correction is enough: on coin flips they still say {}% and {}%.", *map(round, said))


def without_the_price():
    def free(field, on):
        return report.pick(table("penalty.csv"), field, data=on)

    def behind(truth, on):
        return report.interval(report.paired(truth, column("plain", on=on)))

    yield ("On the first {}, my own rule is part of the problem: every feature costs the search {} "
           "points, as in my notebook.", WORDS[len(REAL)], f"{100 * search.PENALTY:.1f}")
    kept = [np.mean(list(n.values())) for n in (free("features", "cancer"),
                                                column("genetic", "features", "cancer"))]
    gaps = {on: [behind(t, on) for t in (free("truth", on), column("genetic", on=on))]
            for on in REAL}
    points = {on: [f"{-100 * mean:.1f}" for mean, _ in both] for on, both in gaps.items()}
    yield ("On the real diagnoses it then keeps {} of the {} measurements instead of {}, and it is "
           "{} points behind the network without a search instead of {}.", round(kept[0]),
           data.cancer(np.random.default_rng(0)).X.shape[1], round(kept[1]), *points["cancer"])
    mean, half = gaps["digits"][0]
    assert abs(mean) < half  # "within chance"
    yield ("On the digits the gap goes from {} points to {}, which is within chance.",
           *reversed(points["digits"]))
    luck = [report.interval(report.paired(free("own", on), free("truth", on)))[0] for on in REAL]
    yield ("So it loses less, but it still does not win, and its own score is still {} and {} "
           "points too high.", *(f"{100 * each:.1f}" for each in luck))


def choosing():
    chosen = [report.pick(table("choose.csv"), "features", way=w, data="pair") for w in report.WAYS]
    assert all(counts == chosen[0] for counts in chosen[:-1]) and list(report.WAYS)[-1] == "all"
    yield ("Here every way of choosing gets as many features as the genetic search chose. Only the "
           "last row keeps all of them:",)
    assert report.CHOOSE_DATA[:2] == REAL
    assert all(choice(way, on) <= choice("all", on) for on in REAL for way in report.WAYS)
    yield "On the first {} data sets, no way of choosing beats keeping", WORDS[len(REAL)]
    assert abs(choice("ranking", "pair") - 50) < 2
    forward = report.pick(table("choose.csv"), "truth", data="pair", way="forward")
    assert sum(value < 0.8 for value in forward.values()) > len(forward) / 2  # "mostly fails"
    yield ("Ranking features one by one cannot see it, because each half alone says nothing, and "
           "adding them one at a time mostly fails for the same reason.",)
    genetic = pair_choices("genetic")
    assert all({"3", "17"} <= chosen for chosen in genetic)
    yield "and it found both numbers in all {} repeats.", len(genetic)
    yield from without_the_price()
    assert verdicts("pair")["worse"] == verdicts("pair")["unclear"] == 0
    yield 'On the hidden pair it said "better" in all {} repeats.', verdicts("pair")["better"]
    assert all(verdicts(on)["better"] == 0 for on in REAL)
    yield ('On the real diagnoses and the digits it never did: it said "worse" {} and {} times and '
           '"not clearly better" in the others.', *(verdicts(on)["worse"] for on in REAL))
    assert '"The search is not clearly better than' in source("src/honestsearch/cli.py")
    level, wrong = tool_level(), verdicts("coins")
    allowed, seen = level * sum(wrong.values()), wrong["better"] + wrong["worse"]
    assert abs(seen - allowed) < 1.96 * (allowed * (1 - level)) ** 0.5  # "within chance"
    yield ('On coin flips it said "better" {} times and "worse" {} times by mistake. Its test, '
           "at the {}% level, allows about {} such mistakes, so {} are within chance.",
           wrong["better"], wrong["worse"], f"{100 * level:.0f}", round(allowed), seen)


def use_and_notebook():
    python = re.search(r'requires-python = ">=([\d.]+)"', source("pyproject.toml"))[1]
    yield "Python {} or newer.", python
    classes = len(data.coins(np.random.default_rng(0)).class_names)
    yield ("a target column with {} classes, numbers everywhere else, and at least {} rows, {} of "
           "each class.", WORDS[classes], data.MIN_ROWS, data.MIN_PER_CLASS)
    shown = re.search(r"right alone on (\d+) rows, wrong alone on (\d+); p = ([\d.]+)", README)
    first, second = int(shown[1]), int(shown[2])
    rows = np.arange(first + second)
    chance = scores.sign_test(rows < first, rows >= first)[2]
    assert f"{chance:.2g}" == shown[3]
    yield ("The line with p compares the {} row by row: on {} rows only the search's networks were "
           "right, on {} only the plain one. Chance alone gives a difference this large in {}% of "
           "all cases. The tool wants less than {}% before it calls one of them better.",
           WORDS[2], first, second, f"{100 * chance:.1f}", f"{100 * tool_level():.0f}")
    right, size = notebook()
    before, after = right["baseline"][42], right["searched_evolution"][42]
    others = [
        right["searched_evolution"][s] - right["baseline"][s] for s in right["baseline"] if s != 42
    ]
    yield "with {} of {} test patients right, against {} before.", after, size, before
    yield "I ran the same code on {} other random splits:", len(others)
    yield ("**The gain was a lucky split.** The search with evolution was better on {} of the "
           "other splits and worse on {}.", sum(d > 0 for d in others), sum(d < 0 for d in others))
    quoted = "many more loss evaluations and scales poorly with the number of weights"
    assert quoted in source("notebooks/original_notebook.ipynb")
    digits, cancer = multiples("digits"), multiples("cancer")
    about = round(float(np.mean(list(digits.values()))), -1)
    assert all(abs(m - about) < 0.15 * about for m in digits.values())
    yield ("for the same loss it needs about {} times the work of gradient descent on the digits, "
           "and {} to {} times on the real diagnoses.",
           f"{about:.0f}", round(min(cancer.values())), round(max(cancer.values())))
    assert max(digits.values()) < 1.3 * min(digits.values())  # "nearly the same"
    assert cancer[max(cancer)] < 0.8 * cancer[min(cancer)]  # "even smaller"
    ratio = round(max(digits) / min(digits))
    yield ("With {} times more weights the factor is nearly the same on the digits, and on the "
           "real diagnoses it is even smaller:", ratio)

    leaks = source("tests/test_leaks.py")
    assert "def test_judges_scale_with_their_own_rows" in leaks
    yield ("so a little of every hidden fifth leaked to its team.",)
    yield ("and a test changes the hidden fifth and checks that its team does not notice.",)
    together = main.FULL.population * validate.FOLDS
    yield "## {} networks as one", together
    yield "One search trains {} networks. One after the other,", f"{networks():,}"
    yield ("So the {} networks of a generation stand side by side in one wide weight matrix (one "
           "for each activation function) and are trained in one go,", together)
    assert "def test_together_equals_alone" in source("tests/test_networks.py")
    yield ("A test trains the same networks one at a time and compares the results.",)


def how_it_works():
    five = WORDS[validate.FOLDS]
    yield "### The {} teams", five
    yield ("Many small networks trained as one wide network,",)  # test_together_equals_alone
    corrections = sum(name.endswith("_corrected") for name in vars(scores))
    yield "| The {} teams, the two corrections, the interval and the test |", five
    yield "teams, the {} corrections, the interval", WORDS[corrections]
    yield ("| Training one network by gradient descent or by evolution |",)
    yield "| The {} data sets, and reading a CSV file |", WORDS[len(DATA)]


def ending():
    seconds = sum(entry["seconds"] for entry in SETUP.values())
    # setup.json counts threads; this processor has two for each core.
    yield ("To run the experiments again (about {} hours on my {}-core laptop):",
           WORDS[round(seconds / 3600)], SETUP["main"]["cores"] // 2)
    right, size = notebook()
    gain = right["searched_evolution"][42] - right["baseline"][42]
    yield ("**One split proves nothing.** {} patients of {} looked like progress until I tried {} "
           "splits.", gain, size, len(right["baseline"]) - 1)
    yield ("My notebook had that baseline, but on one split only.",)
    behind = mean("genetic", on="pair") - mean("teams_one", on="pair")
    assert candidates() == 4 * team_candidates()  # "a quarter"
    yield ("The honest score is that of one team's network.",)
    yield ("A team has fewer rows and a quarter of the candidates, so its network can be worse "
           "than the winner of one big search: by {} points on the hidden pair.", round(behind))
    off = []
    for on in DATA:
        gaps = report.paired(column("teams_one", "own", on), column("teams_one", on=on))
        off.append(100 * np.mean(np.abs(list(gaps.values()))))
    yield ("In a single run the honest score is typically still {} to {} points off, because {} "
           "patients are few.", f"{min(off):.1f}", f"{max(off):.1f}", rows_of("cancer"))
    yield ("The {} repeats on real data draw from the same {} patients or {} digits, so they "
           "overlap.", len(column("genetic")), len(data.load_breast_cancer().data),
           f"{len(data.load_digits().data):,}")
    assert f"FEAT_PENALTY = {search.PENALTY}" in source("notebooks/original_notebook.ipynb")
    points = f"{100 * search.PENALTY:.1f}"
    yield ("The search takes {} points off for each feature, as in my notebook, so it prefers few "
           "features.", points)
    classes = len(data.coins(np.random.default_rng(0)).class_names)
    yield ("Only questions with {} answers, and only small networks with one hidden layer.",
           WORDS[classes])
# fmt: on


CLAIMS = (
    opening,
    course_and_pair,
    data_sets,
    results,
    choosing,
    use_and_notebook,
    how_it_works,
    ending,
)

# Sentences with a number in them that no result could prove wrong: {sentence: reason}.
UNCHECKED = {}


@cache
def claimed(part):
    """(sentence as written in the code, sentence with its numbers) for every claim of a part."""
    return [(sentence, sentence.format(*values)) for sentence, *values in part()]


@pytest.mark.parametrize("part", CLAIMS, ids=lambda part: part.__name__)
def test_claims(part):
    for template, sentence in claimed(part):
        assert not re.search(r"\d", template.replace("{}", "")), (
            f"a number not computed: {template}"
        )
        assert sentence in FOLDED


def prose():
    """The README's own words: no result or code blocks, links, citations or references."""
    text = re.sub(r"<!-- results:.*?<!-- /results -->", " ", README, flags=re.DOTALL)
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"^## References$.*?(?=^This began)", " ", text, flags=re.DOTALL | re.MULTILINE)
    text = re.sub(r"!?\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\([A-Z]\w+ and [A-Z]\w+ \d{4}\)", " ", text)
    text = re.sub(r"^\d\. ", "", text, flags=re.MULTILINE)  # the numbers of a list
    return " ".join(text.split())


def test_every_number_in_the_text_is_claimed():
    text = prose()
    sentences = [sentence for part in CLAIMS for _, sentence in claimed(part)] + list(UNCHECKED)
    spans = [m.span() for s in sentences for m in re.finditer(re.escape(s), text)]
    numbers = rf"\d(?:[\d,.]*\d)?|\b(?:{'|'.join(WORDS[1:])}|fifths?)\b"
    loose = [
        text[max(m.start() - 60, 0) : m.end() + 30]
        for m in re.finditer(numbers, text, re.IGNORECASE)
        if not any(a <= m.start() and m.end() <= b for a, b in spans)
    ]
    assert not loose


def test_tables_and_summary_are_what_the_csv_files_give():
    assert report.main(["--check"]) == 0


def masked(text):
    """The sample output without what another machine may round differently."""
    names = data.coins(np.random.default_rng(0)).feature_names
    text = re.sub("|".join(sorted(map(re.escape, names), key=len, reverse=True)), "F", text)
    text = re.sub(r"is (not clearly better|better|worse) than", "is V than", text)
    text = re.sub(r"points (above|below)", "points S", text)
    text = re.sub(r"\d+(\.\d+)?(e-\d+)?", "N", text)
    varying = ("Chosen by", "No feature was", "The interval reaches")
    return [line for line in text.splitlines() if not line.startswith(varying)]


def test_the_sample_output(capsys):
    shown = re.search(r"demo coins` prints:\n\n```\n(.*?)```", README, re.DOTALL)[1]
    assert cli.main(["demo", "coins"]) == 0
    printed = capsys.readouterr().out
    here = (platform.system(), np.__version__, platform.processor())
    if here == tuple(SETUP["main"][key] for key in ("system", "numpy", "processor")):
        assert printed == shown
    else:
        assert masked(printed) == masked(shown)


def test_the_commands_exist():
    blocks = re.findall(r"```bash\n(.*?)```", README, re.DOTALL)
    lines = [line for block in blocks for line in block.splitlines() if line.strip()]
    tools = set()
    for line in lines:
        command, _, comment = line.partition("#")
        words = shlex.split(command)
        if words[0] == "honestsearch":
            tools.add(words[1])
            cli._parser().parse_args(words[1:])
            if words[1] == "demo":
                for name in re.findall(r"\w+", comment.replace("or ", "")):
                    cli._parser().parse_args(["demo", name])
        elif words[0] == "python":
            code = source(words[1])
            for option in re.findall(r"--[\w-]+", command + comment):
                assert f'"{option}"' in code, option
        elif words[0] == "node":
            assert words[1] == "--test" and all((ROOT / file).is_file() for file in words[2:])
        else:
            installs = (["pip", "install", "-e", name] for name in (".", ".[dev]"))
            assert words == ["pytest"] or words in installs, line
    assert tools == {"fit", "predict", "demo"}
    assert run.parse(["--quick"]).out.name == "results_quick"


def test_how_it_works_names_every_module():
    part = README.split("## How it works")[1].split("```")[0]
    named = re.findall(r"^\| `(\w+)\.py` \|", part, re.MULTILINE)
    modules = {path.stem for path in (ROOT / "src" / "honestsearch").glob("*.py")}
    assert sorted(named) == sorted(modules - {"__init__", "__main__"})


def linked_file(target):
    """What a link of the README leads to. The badge leads to a page on GitHub, made from a file."""
    name = target.removeprefix("../../actions/workflows/").removesuffix("/badge.svg")
    return ROOT / (target if name == target else f".github/workflows/{name}")


def test_links_and_images():
    links = re.findall(r"(!?)\[([^\]]*)\]\(([^)]*)\)", README)
    assert len(links) > 8
    for image, alt, target in links:
        if not target.startswith("https://"):
            assert linked_file(target).exists(), target
        assert alt.strip() or not image, target


def test_the_page_loads_nothing_from_the_internet():
    for name in ("index.html", "page.js", "luck.js", "style.css"):
        code = re.sub(r"<a\s[^>]*>", "", source(f"web/{name}"))
        code = code.replace('"http://www.w3.org/2000/svg"', "")  # a name, not an address to load
        assert not re.search(r"""https?:|["'(]//\w|@import|\bfetch\(|XMLHttpRequest""", code), name
