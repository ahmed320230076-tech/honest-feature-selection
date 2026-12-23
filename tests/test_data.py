"""The data sets, the folds, the minibatches and the CSV reader."""

import numpy as np
import pytest

from honestsearch import data
from honestsearch.validate import minibatches, stratified_folds


@pytest.mark.parametrize(
    "example, rows, new_rows, features",
    [
        (data.cancer, 150, 419, 30),
        (data.coins, 150, 419, 30),
        (data.digits, 150, 1647, 64),
        (data.pair, 300, 5000, 30),
    ],
)
def test_data_sets(example, rows, new_rows, features):
    d = example(np.random.default_rng(0))
    assert d.X.shape == (rows, features) and d.X_new.shape == (new_rows, features)
    assert len(d.y) == rows and len(d.y_new) == new_rows
    assert set(d.y) == {0.0, 1.0}
    assert len(d.feature_names) == features and len(d.class_names) == 2
    np.testing.assert_allclose(d.X.mean(axis=0), 0, atol=1e-9)
    assert np.isfinite(d.X_new).all()


def test_what_the_classes_are():
    # 212 of the 569 patients have a malignant tumour, and malignant is class 1.
    d = data.cancer(np.random.default_rng(0), rows=200)
    assert d.y.sum() + d.y_new.sum() == 212
    assert d.class_names == ("benign", "malignant")
    p = data.pair(np.random.default_rng(0))
    # Scaling keeps the signs except very close to zero.
    agree = (p.X_new[:, 3] * p.X_new[:, 17] > 0) == (p.y_new == 1)
    assert agree.mean() > 0.9
    heads = data.coins(np.random.default_rng(0))
    assert 0.4 < heads.y_new.mean() < 0.6
    assert data.cancer(np.random.default_rng(0), rows=50).X.shape == (50, 30)


def test_folds_are_stratified_and_random():
    y = np.array([0] * 63 + [1] * 37)
    folds = stratified_folds(y, np.random.default_rng(0))
    for f in range(5):
        assert (folds == f).sum() == 20
        assert y[folds == f].sum() in (7, 8)
    assert not np.array_equal(folds, stratified_folds(y, np.random.default_rng(1)))


def test_minibatches_have_equally_many_rows_of_every_fold():
    folds = np.arange(153) % 5
    batches = minibatches(folds, 4, np.random.default_rng(0))
    assert batches.shape == (4, 5, 30)
    for epoch in batches:
        assert len(np.unique(epoch)) == epoch.size  # no row twice in an epoch
        for batch in epoch:
            assert list(np.bincount(folds[batch], minlength=5)) == [6] * 5
    assert not np.array_equal(batches[0], batches[1])
    with pytest.raises(ValueError, match="too few rows"):
        minibatches(np.arange(20) % 5, 1, np.random.default_rng(0))


def write(tmp_path, text):
    path = tmp_path / "table.csv"
    path.write_text(text, encoding="utf-8")
    return path


def table_text(rows=40, header="a,label,b"):
    lines = [f"{i},{'yes' if i % 4 == 0 else 'no'},{i * i}" for i in range(rows)]
    return "\n".join([header, *lines]) + "\n"


def test_read_csv(tmp_path):
    path = write(tmp_path, "\ufeff" + table_text() + "\n")  # with a byte order mark
    X, y, names, classes = data.read_csv(path, "label")
    assert X.shape == (40, 2) and names == ["a", "b"]
    assert classes == ("no", "yes") and y.sum() == 10  # the smaller class is positive
    np.testing.assert_array_equal(X[3], [3, 9])
    _, y, _, classes = data.read_csv(path, "label", positive="no")
    assert classes == ("yes", "no") and y.sum() == 30


def test_columns_can_be_left_out(tmp_path):
    lines = table_text(header="a,label,b,patient").splitlines()
    text = "\n".join([lines[0]] + [f"{line},P-{i}" for i, line in enumerate(lines[1:])])
    path = write(tmp_path, text)
    X, _, names, _ = data.read_csv(path, "label", ignore=["patient"])
    assert names == ["a", "b"] and X.shape == (40, 2)
    assert data.read_csv(path, "label", ignore=["patient", "a"])[2] == ["b"]
    with pytest.raises(data.DataError, match="'patient': 40 values are not finite numbers"):
        data.read_csv(path, "label")
    with pytest.raises(data.DataError, match=r"no column 'id' \(columns: a, label, b, patient\)"):
        data.read_csv(path, "label", ignore=["id"])


def test_a_column_without_a_name_is_refused_for_fit_and_ignored_for_predict(tmp_path):
    # What pandas writes by default: row numbers in a first column without a name.
    lines = table_text().splitlines()
    numbered = "\n".join(["," + lines[0]] + [f"{i},{line}" for i, line in enumerate(lines[1:])])
    path = write(tmp_path, numbered)
    with pytest.raises(data.DataError, match="column 1 has no name; delete it if it only counts"):
        data.read_csv(path, "label")
    assert data.read_features(path, ["b"]).shape == (40, 1)
    # A comma at the end of every line makes one message, not one for each empty value.
    path = write(tmp_path, "\n".join(line + "," for line in lines))
    with pytest.raises(data.DataError) as error:
        data.read_csv(path, "label")
    assert "column 4 has no name" in str(error.value) and "missing" not in str(error.value)


def test_line_numbers_count_empty_lines(tmp_path):
    lines = table_text().splitlines()
    lines[7] = lines[7].replace("6,", ",", 1)  # line 8 of the file
    text = "\n".join([lines[0], "", "", *lines[1:]]) + "\n"  # now line 10
    with pytest.raises(data.DataError, match=r"1 missing value \(first in line 10\)"):
        data.read_csv(write(tmp_path, text), "label")
    with pytest.raises(data.DataError, match=r"wrong number of values \(first: 10\)"):
        data.read_csv(write(tmp_path, text.replace("\n,no,36", "\nno,36")), "label")


def test_all_problems_are_reported_together(tmp_path):
    lines = table_text(20).splitlines()
    lines[2] = ",no,1"
    lines[3] = "2,no,red"
    lines[4] = "3,maybe,inf"
    lines[5] = "4,,NA"
    with pytest.raises(data.DataError) as error:
        data.read_csv(write(tmp_path, "\n".join(lines)), "label", positive="nobody")
    message = str(error.value)
    assert "column 'a': 1 missing value (first in line 3)" in message
    assert "column 'b': 1 missing value (first in line 6)" in message
    assert "column 'b': 2 values are not finite numbers (first: 'red')" in message
    assert "target 'label': 1 missing value\n" in message
    assert "needs exactly two classes, found 3: maybe, no, yes" in message
    assert "20 rows; at least 30 are needed" in message


@pytest.mark.parametrize(
    "text, expected",
    [
        ("a,label\n", "at least one row"),
        ("a,label,a\n1,no,2\n", "used twice: a"),
        ("a,label\n1,no\n2\n", "wrong number of values (first: 3)"),
        ("label\n" + "no\nyes\n" * 20, "no feature columns"),
        ("a,b\n1,2\n", "no column 'label' (columns: a, b)"),
        ("a,label\n" + "1,no\n" * 40, "exactly two classes, found 1: no"),
        ("a,label\n" + "1,no\n" * 40 + "1,yes\n" * 3, "class 'yes' has 3 rows; at least 10"),
    ],
)
def test_csv_errors(tmp_path, text, expected):
    with pytest.raises(data.DataError) as error:
        data.read_csv(write(tmp_path, text), "label")
    assert expected in str(error.value)


def test_wrong_positive_and_unreadable_files(tmp_path):
    path = write(tmp_path, table_text())
    with pytest.raises(data.DataError, match="'maybe' is not one of the classes"):
        data.read_csv(path, "label", positive="maybe")
    with pytest.raises(data.DataError, match="cannot open"):
        data.read_csv(tmp_path / "nothing.csv", "label")
    binary = tmp_path / "image.csv"
    binary.write_bytes(b"\xff\xfe\x00\x81" * 20)
    with pytest.raises(data.DataError, match="not a CSV file"):
        data.read_csv(binary, "label")


def test_read_features_by_name(tmp_path):
    path = write(tmp_path, "b,extra,a\n1,x,2\n3,y,4\n")
    np.testing.assert_array_equal(data.read_features(path, ["a", "b"]), [[2, 1], [4, 3]])
    with pytest.raises(data.DataError, match="missing columns: c, d"):
        data.read_features(path, ["a", "c", "d"])
    with pytest.raises(data.DataError, match="'extra': 2 values are not finite numbers"):
        data.read_features(path, ["extra"])


@pytest.mark.parametrize("mark, word", [(";", "semicolons"), ("\t", "tabs")])
def test_wrong_separator_is_named(tmp_path, mark, word):
    path = write(tmp_path, table_text().replace(",", mark))
    for read in (lambda: data.read_csv(path, "label"), lambda: data.read_features(path, ["a"])):
        with pytest.raises(data.DataError, match=f"separated by commas, .* has {word}"):
            read()


def test_long_lists_of_columns_are_cut(tmp_path):
    names = [f"c{j}" for j in range(200)]
    path = write(tmp_path, ",".join(names) + "\n" + ",".join(["1"] * 200) + "\n")
    with pytest.raises(data.DataError) as error:
        data.read_csv(path, "label")
    assert "c7, ... (200 in all)" in str(error.value) and "c8" not in str(error.value)
    with pytest.raises(data.DataError) as error:
        data.read_features(write(tmp_path, "a\n1\n"), names)
    assert "c7, ... (200 in all)" in str(error.value) and "c8" not in str(error.value)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("a,label\n1,no\n2\n", "1 line has the wrong number of values"),
        ("a,label\nred,no\n", "column 'a': 1 value is not a finite number"),
        ("a,label\n1,no\n", "  - 1 row; at least 30"),
        ("a,label\n" + "1,no\n" * 40 + "1,yes\n", "class 'yes' has 1 row;"),
        ("a,label\n1e308,no\n", "column 'a': 1 value is too large or too small to compute with"),
        ("a,label\n1e-300,no\n-1e251,no\n", "2 values are too large or too small"),
    ],
)
def test_messages_count_correctly(tmp_path, text, expected):
    with pytest.raises(data.DataError) as error:
        data.read_csv(write(tmp_path, text), "label")
    assert expected in str(error.value)
