# Honest feature selection

[![tests](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

Let a program try 1,000 small neural networks, each with its own features and settings, and keep the
one with the best score. That score is too good: the best of 1,000 tries was also a lucky one.

How lucky? I gave the search the measurements of 150 patients, but coin flips in place of their
diagnoses, so there was nothing to find. I did this 100 times. On average, the search still reported
a network that is right 66% of the time. On patients it had not seen, that network was right 50% of
the time.

This project measures the luck, and its command line tool reports a score without it:

1. **The search finds patterns in coin flips and sounds sure of them.** The usual 95% interval around
   its score should contain the truth about 95 times in 100. It did so 2 times.
2. **Five blind teams get the score right.** Each team searches without one fifth of the patients
   and is then judged on them. All five together train as many networks as the one search. Averaged
   over 100 repeats, their score was less than 1 point away from the truth on each of four data
   sets. The search's own score was up to 15 points too high.
3. **My course notebook had been lucky.** Its final network got 3 more of 114 patients right than
   the one without a search. On 100 other random splits of the same patients, the same code got 1
   fewer right on average. It got 3 or more extra only once.
4. **A search pays off when features only matter together.** Where the answer hangs on a pair of
   numbers, the search was right 95% of the time and a network without a search 54%. On the real
   diagnoses it was the other way round: 95.6% and 96.5%.

![Animation of the web page: a search through coin flips reports 68% while the truth stays at 49%](web/demo.gif)

**Try it.** Download the project and open `web/index.html` in a browser. It searches through coin
flips while you watch, up to 100,000 candidates, or through real patients. There is nothing to
install, and it loads nothing from the internet. The page uses a simpler model than the tool, so
that a thousand candidates take only a moment.

## How five blind teams work

The search scores a candidate by cross-validation: learn from four fifths of the patients, judge on
the other fifth, and do that five times. For one network this is a fair score. But the search keeps
the best of 1,000 such scores, and nothing tells it how much of the best one is luck.

![Five teams and five parts of the patients: each team searches in four parts and is judged on the fifth](results/figures/teams.png)

Each team runs a search of its own and never sees its fifth of the patients, not even to scale the
numbers. Only its winner is judged there. So no patient helps to choose the network that is judged
on them. The five fifths together give one score over all patients, the honest score.

A team tries 250 candidates instead of 1,000. That way the searches of the five teams train 5,000
networks in all, exactly as many as the single search. For predictions, the five winners vote.

The idea is not mine. It is called nested cross-validation (Varma and Simon 2006). What I wanted to
know is what it costs when the budget is split, too.

## Results

| Data | What it is | Rows to learn from |
|---|---|---|
| Real diagnoses | Breast tumours of 569 patients, 30 measurements each: benign or malignant? | 150 |
| Coin flips | The same measurements, with a fair coin in place of the diagnosis | 150 |
| Digits | 1,797 tiny pictures of handwritten digits, 64 pixels each: even or odd? | 150 |
| Hidden pair | 30 random numbers per row. The answer is yes when numbers 3 and 17 have the same sign. Either one alone says nothing | 300 |

Everything below is repeated 100 times with other rows, unless the table says otherwise. **The
truth** is the accuracy on rows that no search ever saw: all the rest of the real data, or 5,000 new
rows for the hidden pair.

### What the search reports, and what is true

<!-- results:search -->
| Data | The search reports | The truth | Luck | Without a search |
| --- | --: | --: | --: | --: |
| Real diagnoses | 99.0% | 95.6% | +3.4 ±0.3 | 96.5% |
| Coin flips | 65.7% | 50.3% | +15.4 ±0.8 | 50.2% |
| Digits, odd or even | 96.8% | 90.3% | +6.5 ±0.5 | 91.0% |
| Hidden pair | 96.5% | 95.1% | +1.4 ±0.3 | 53.6% |

Means over 100 repeats. Differences are in percentage points; ± is half the width of the 95% interval.
<!-- /results -->

"Without a search" is the network my notebook started with: all features, 16 hidden units, 100
epochs.

![Reported scores and the truth for four methods on four data sets](results/figures/scores.png)

On coin flips, all of the difference is luck. On the hidden pair there is hardly any: when there is
something strong to find, the best candidate is the best for a reason.

### The five teams

<!-- results:teams -->
| Data | Honest score | The truth | Difference | The five voting |
| --- | --: | --: | --: | --: |
| Real diagnoses | 95.1% | 95.4% | -0.3 ±0.4 | 96.6% |
| Coin flips | 50.9% | 50.1% | +0.9 ±1.0 | 50.4% |
| Digits, odd or even | 88.5% | 88.3% | +0.2 ±0.5 | 91.7% |
| Hidden pair | 85.7% | 85.4% | +0.3 ±0.4 | 93.1% |

Means over 100 repeats. Differences are in percentage points; ± is half the width of the 95% interval.
<!-- /results -->

"The truth" in this table is that of one team's network, because that is what the honest score
judges. The five voting are better than one of them wherever there is something to find. They also
beat the winner of the one search on the real diagnoses and the digits, by 1.0 and 1.4 points. Part
of that is the voting itself: against the five best of the one search, voting too, the lead is 0.7
and 0.3 points. And on the real diagnoses, no search at all is just as good. On the hidden pair the
five lose 2.0 points: 250 candidates are sometimes too few to find both numbers.

How often does the usual 95% interval around a score contain the truth?

<!-- results:coverage -->
| Data | The search's own score | The score without a search | The honest score |
| --- | --: | --: | --: |
| Real diagnoses | 42 of 100 | 88 of 100 | 95 of 100 |
| Coin flips | 2 of 100 | 91 of 100 | 90 of 100 |
| Digits, odd or even | 19 of 100 | 92 of 100 | 97 of 100 |
| Hidden pair | 76 of 100 | 89 of 100 | 94 of 100 |

The truth is that of the search's winner. For the other two scores it is that of a network which learned from four fifths of the rows, as the scored ones did.
<!-- /results -->

Around the honest score the interval holds 90 to 97 times in 100. Without a search it does nearly as
well, 88 to 92 times. It is the choice of the best that breaks it.

### Where the luck comes from

The more candidates you try, the luckier the best one is:

![Reported score and truth against the number of candidates tried, for coin flips and real diagnoses](results/figures/path.png)

And the fewer patients you have, the easier it is to be lucky:

<!-- results:patients -->
| Patients | Coin flips: reported | Coin flips: honest score | Coin flips: truth | Real diagnoses: reported | Real diagnoses: honest score | Real diagnoses: truth |
| --: | --: | --: | --: | --: | --: | --: |
| 50 | 75.5% | 51.1% | 50.0% | 99.2% | 92.1% | 92.7% |
| 100 | 68.7% | 52.0% | 50.1% | 99.2% | 94.8% | 94.6% |
| 200 | 63.5% | 52.3% | 50.8% | 98.9% | 96.3% | 95.9% |
| 400 | 59.4% | 51.2% | 50.1% | 98.3% | 96.5% | 96.8% |

Means over 30 repeats. The truth is that of the genetic search's network. The honest score judges the network of one team.
<!-- /results -->

### Can the score be corrected afterwards?

There are two published corrections that train nothing new. The bootstrap draws the patients again
and again with replacement and repeats only the choice of the winner. The other one, by Tibshirani
and Tibshirani, compares the winner with the best candidate in each fifth.

<!-- results:corrections -->
| Search and data | Reported | Bootstrap | Tibshirani | The truth |
| --- | --: | --: | --: | --: |
| Random search, coin flips | 61.8% | 51.5% | 49.0% | 50.1% |
| Random search, real diagnoses | 97.8% | 94.7% | 96.2% | 95.0% |
| Genetic search, coin flips | 65.7% | 56.0% | 54.9% | 50.3% |
| Genetic search, real diagnoses | 99.0% | 96.7% | 98.4% | 95.6% |

Means over 100 repeats.
<!-- /results -->

Here the bootstrap works well after a random search. After a genetic one neither correction is
enough: on coin flips they still say 56% and 55%. My explanation is that a genetic search breeds its
candidates from the lucky ones before them. The luck is then built into the whole list of
candidates, and drawing the patients again does not take it out.

### When is a search worth it?

Here every way of choosing gets as many features as the genetic search chose. Only the last row keeps
all of them:

<!-- results:choose -->
| Way to choose | Real diagnoses | Digits, odd or even | Hidden pair |
| --- | --: | --: | --: |
| Genetic search, with its own settings | 95.2% | 89.9% | 94.9% |
| Genetic search's features, plain network | 95.3% | 89.1% | 86.0% |
| Forward selection | 95.0% | 88.4% | 62.6% |
| Ranking one by one | 94.0% | 89.6% | 50.6% |
| Random features | 93.2% | 86.0% | 50.1% |
| All features | 96.4% | 91.1% | 53.5% |

The truth, mean over 30 repeats. Features chosen, on average: real diagnoses 6.6 of 30; digits, odd or even 25.2 of 64; hidden pair 5.4 of 30.
<!-- /results -->

On the first two data sets, no way of choosing beats keeping all features. The hidden pair is
different. Ranking features one by one cannot see it, because each half alone says nothing, and
adding them one at a time mostly fails for the same reason. The genetic search tries whole sets of
features, and it found both numbers in all 100 repeats.

On the first two, my own rule is part of the problem: every feature costs the search 0.2 points, as
in my notebook. I ran it again without this price. On the real diagnoses it then keeps 17 of the 30
measurements instead of 7, and it is 0.3 points behind the network without a search instead of 0.9.
On the digits the gap goes from 0.8 points to 0.2, which is within chance. So it loses less, but it
still does not win, and its own score is still 2.8 and 6.2 points too high.

The tool also compares the search with the plain network. On the hidden pair it said "better" in all
100 repeats. On the real diagnoses and the digits it never did: it said "worse" 2 and 5 times and
"not clearly better" in the others. On coin flips it said "better" 3 times and "worse" 4 times by
mistake. Its test, at the 5% level, allows about 5 such mistakes, so 7 are within chance.

## Use it on your own data

Python 3.11 or newer.

```bash
pip install -e .
honestsearch fit patients.csv --target diagnosis --save model.json
honestsearch predict model.json new_patients.csv
honestsearch demo coins       # or cancer, digits, pair
```

The file needs a line of column names, a target column with two classes, numbers everywhere else,
and at least 30 rows, 10 of each class. Leave out a patient number with `--ignore COLUMN`: in a file
sorted by diagnosis it gives the answer away, and no score can notice that. This is what
`honestsearch demo coins` prints:

```
150 rows, 30 features, target class = heads (88 rows)
5000 networks trained by the search

What the search says about itself    65.5%   mean of the five winners' own scores
Honest score                         54.0%   95% interval 46.0 to 61.8
Without a search                     44.7%   all features, same judges
Always the larger class              58.7%

The search is not clearly better than the plain network (right alone on 30 rows, wrong alone on 16; p = 0.054).
Chosen by 4 of 5 teams: mean concavity, mean fractal dimension.
The search's own score is 11.5 points above the honest score. Quote the honest score:
each row in it was judged by a team that never saw that row.
The interval reaches down to the share of the larger class: there may be nothing to find.

On 419 new rows the five winners, voting, are right on 52.0%.
```

The line with p compares the two row by row: on 30 rows only the search's networks were right, on 16
only the plain one. Chance alone gives a difference this large in 5.4% of all cases. The tool wants
less than 5% before it calls one of them better.

## What changed from my notebook

The notebook built a neural network in NumPy, trained it by gradient descent and by a genetic
algorithm, and used a second genetic algorithm to choose features and settings. Its search ended
with 112 of 114 test patients right, against 109 before. I ran the same code on 100 other random
splits:

<!-- results:notebook -->
| Network | The notebook's split | 100 other splits | Better, equal, worse than the first row |
| --- | --: | --: | --: |
| Without a search | 95.6% | 97.2% | - |
| Searched, gradient descent | 95.6% | 96.3% | 23, 20, 57 |
| Searched, evolution | 98.2% | 96.2% | 20, 18, 62 |

The other splits: mean, and the number of splits for each outcome.
<!-- /results -->

- **The gain was a lucky split.** The search with evolution was better on 20 of the other splits and
  worse on 62.
- **Evolution trains the weights slowly, but not because there are many of them.** The notebook says
  that it needs many more loss evaluations and "scales poorly with the number of weights". The first
  half is right: for the same loss it needs about 20 times the work of gradient descent on the digits,
  and 7 to 10 times on the real diagnoses. The second half is not. With 64 times more weights the
  factor is nearly the same on the digits, and on the real diagnoses it is even smaller:

<!-- results:weights -->
| Units | Weights | Loss after 100 epochs of gradient descent | Work the evolution needs for it, as a multiple |
| --: | --: | --: | --: |
| 4 | 265 | 0.0804 | 18.3 times |
| 16 | 1057 | 0.0290 | 20.0 times |
| 64 | 4225 | 0.0209 | 22.4 times |
| 256 | 16897 | 0.0127 | 22.2 times |

Digits, odd or even. Medians over 5 to 10 seeds.
<!-- /results -->

![Accuracy on new rows against work, for a small and a large network, each trained by gradient descent and by evolution](results/figures/weights.png)

- **My tool made the same kind of mistake at first.** It scaled the measurements with all patients
  before the teams started, so a little of every hidden fifth leaked to its team. An independent
  check found it. Now every team scales with its own patients, and a test changes the hidden fifth
  and checks that its team does not notice.

## 200 networks as one

One search trains 5,000 networks. One after the other, Python would spend much of the time between
the calculations. So the 200 networks of a generation stand side by side in one wide weight matrix
(one for each activation function) and are trained in one go, each on its own features and its own
patients:

<!-- results:speed -->
| Networks at once | One at a time | Together | Times faster |
| --: | --: | --: | --: |
| 1 | 15.20 | 15.73 | 1.0 |
| 5 | 9.78 | 6.81 | 1.4 |
| 50 | 10.29 | 1.50 | 6.8 |
| 200 | 9.97 | 0.66 | 15.1 |
| 1000 | 11.55 | 0.53 | 21.7 |

Milliseconds for each network, medians of 5 measurements.
<!-- /results -->

A test trains the same networks one at a time and compares the results.

## How it works

| File in `src/honestsearch` | What it does |
|---|---|
| `networks.py` | Many small networks trained as one wide network, and the same thing in textbook form |
| `search.py` | Random search and genetic search over features and settings |
| `scores.py` | The five teams, the two corrections, the interval and the test |
| `validate.py` | Folds, minibatches and scaling |
| `evolve.py` | Training one network by gradient descent or by evolution |
| `data.py` | The four data sets, and reading a CSV file |
| `cli.py` | The commands `fit`, `predict` and `demo` |

To run the experiments again (about two hours on my 4-core laptop):

```bash
pip install -e .[dev]
python experiments/run.py        # writes results/*.csv; --quick for a trial of a minute
python experiments/report.py     # writes results/summary.md and fills the tables above
python experiments/figures.py    # draws results/figures

pytest
node --test web/luck.test.mjs web/page.test.mjs   # the second one needs Chrome or Edge
```

The seeds are fixed. The same command gives the same files on the same computer, except for the
training times. All methods and comparisons are in [results/summary.md](results/summary.md).

## What I learned

- **A score that chose the winner cannot judge it.**
- **Try the method where there is nothing to find.** Coin flips showed in a minute what the real data
  hid.
- **One split proves nothing.** 3 patients of 114 looked like progress until I tried 100 splits.
- **Compare with not searching at all.** My notebook had that baseline, but on one split only.

## Limitations

- The honest score is that of one team's network. A team has fewer rows and a quarter of the
  candidates, so its network can be worse than the winner of one big search: by 10 points on the
  hidden pair.
- "The same number of networks" is not the same computing time: a team trains on fewer rows.
- In a single run the honest score is typically still 1.6 to 3.8 points off, because 150 patients are
  few. The interval says so.
- The 100 repeats on real data draw from the same 569 patients or 1,797 digits, so they overlap.
- The search takes 0.2 points off for each feature, as in my notebook, so it prefers few features.
- Only questions with two answers, and only small networks with one hidden layer.

## References

- Cawley and Talbot (2010), [On over-fitting in model selection and subsequent selection bias in
  performance evaluation](https://www.jmlr.org/papers/v11/cawley10a.html), JMLR 11.
- Tibshirani and Tibshirani (2009), [A bias correction for the minimum error rate in
  cross-validation](https://doi.org/10.1214/08-AOAS224), Annals of Applied Statistics 3(2).
- Tsamardinos, Greasidou and Borboudakis (2018), [Bootstrapping the out-of-sample predictions for
  efficient and accurate cross-validation](https://pmc.ncbi.nlm.nih.gov/articles/PMC6191021),
  Machine Learning 107.
- Varma and Simon (2006), [Bias in error estimation when using cross-validation for model
  selection](https://pmc.ncbi.nlm.nih.gov/articles/PMC1397873), BMC Bioinformatics 7:91.

The data are [Breast Cancer Wisconsin
(Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) by Wolberg,
Mangasarian, Street and Street, and [Optical Recognition of Handwritten
Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) by Alpaydin
and Kaynak, both from the UCI Machine Learning Repository (CC BY 4.0), as they come with scikit-learn.
`web/patients.js` holds a copy of the breast cancer data.

This began as a course project. The original notebook is in
[notebooks/](notebooks/original_notebook.ipynb).

## License

[MIT](LICENSE).
