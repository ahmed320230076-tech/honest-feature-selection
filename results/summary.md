# Results

Written by `python experiments/report.py` from the CSV files in this folder. ± is half the width of the 95% interval (Student t).

## What the search reports

| Data | The search reports | The truth | Luck | Without a search |
| --- | --: | --: | --: | --: |
| Real diagnoses | 99.0% | 95.6% | +3.4 ±0.3 | 96.5% |
| Coin flips | 65.7% | 50.3% | +15.4 ±0.8 | 50.2% |
| Digits, odd or even | 96.8% | 90.3% | +6.5 ±0.5 | 91.0% |
| Hidden pair | 96.5% | 95.1% | +1.4 ±0.3 | 53.6% |

Means over 100 repeats. Differences are in percentage points; ± is half the width of the 95% interval.

## Five teams

| Data | Honest score | The truth | Difference | The five voting |
| --- | --: | --: | --: | --: |
| Real diagnoses | 95.1% | 95.4% | -0.3 ±0.4 | 96.6% |
| Coin flips | 50.9% | 50.1% | +0.9 ±1.0 | 50.4% |
| Digits, odd or even | 88.5% | 88.3% | +0.2 ±0.5 | 91.7% |
| Hidden pair | 85.7% | 85.4% | +0.3 ±0.4 | 93.1% |

Means over 100 repeats. Differences are in percentage points; ± is half the width of the 95% interval.

## The usual interval

| Data | The search's own score | The score without a search | The honest score |
| --- | --: | --: | --: |
| Real diagnoses | 42 of 100 | 88 of 100 | 95 of 100 |
| Coin flips | 2 of 100 | 91 of 100 | 90 of 100 |
| Digits, odd or even | 19 of 100 | 92 of 100 | 97 of 100 |
| Hidden pair | 76 of 100 | 89 of 100 | 94 of 100 |

The truth is that of the search's winner. For the other two scores it is that of a network which learned from four fifths of the rows, as the scored ones did.

## Corrections

| Search and data | Reported | Bootstrap | Tibshirani | The truth |
| --- | --: | --: | --: | --: |
| Random search, coin flips | 61.8% | 51.5% | 49.0% | 50.1% |
| Random search, real diagnoses | 97.8% | 94.7% | 96.2% | 95.0% |
| Genetic search, coin flips | 65.7% | 56.0% | 54.9% | 50.3% |
| Genetic search, real diagnoses | 99.0% | 96.7% | 98.4% | 95.6% |

Means over 100 repeats.

## Ways to choose features

| Way to choose | Real diagnoses | Digits, odd or even | Hidden pair |
| --- | --: | --: | --: |
| Genetic search, with its own settings | 95.2% | 89.9% | 94.9% |
| Genetic search's features, plain network | 95.3% | 89.1% | 86.0% |
| Forward selection | 95.0% | 88.4% | 62.6% |
| Ranking one by one | 94.0% | 89.6% | 50.6% |
| Random features | 93.2% | 86.0% | 50.1% |
| All features | 96.4% | 91.1% | 53.5% |

The truth, mean over 30 repeats. Features chosen, on average: real diagnoses 6.6 of 30; digits, odd or even 25.2 of 64; hidden pair 5.4 of 30.

## More patients

| Patients | Coin flips: reported | Coin flips: honest score | Coin flips: truth | Real diagnoses: reported | Real diagnoses: honest score | Real diagnoses: truth |
| --: | --: | --: | --: | --: | --: | --: |
| 50 | 75.5% | 51.1% | 50.0% | 99.2% | 92.1% | 92.7% |
| 100 | 68.7% | 52.0% | 50.1% | 99.2% | 94.8% | 94.6% |
| 200 | 63.5% | 52.3% | 50.8% | 98.9% | 96.3% | 95.9% |
| 400 | 59.4% | 51.2% | 50.1% | 98.3% | 96.5% | 96.8% |

Means over 30 repeats. The truth is that of the genetic search's network. The honest score judges the network of one team.

## The notebook on other splits

| Network | The notebook's split | 100 other splits | Better, equal, worse than the first row |
| --- | --: | --: | --: |
| Without a search | 95.6% | 97.2% | - |
| Searched, gradient descent | 95.6% | 96.3% | 23, 20, 57 |
| Searched, evolution | 98.2% | 96.2% | 20, 18, 62 |

The other splits: mean, and the number of splits for each outcome.

## Training the weights

| Units | Weights | Loss after 100 epochs of gradient descent | Work the evolution needs for it, as a multiple |
| --: | --: | --: | --: |
| 4 | 265 | 0.0804 | 18.3 times |
| 16 | 1057 | 0.0290 | 20.0 times |
| 64 | 4225 | 0.0209 | 22.4 times |
| 256 | 16897 | 0.0127 | 22.2 times |

Digits, odd or even. Medians over 5 to 10 seeds.

## Speed

| Networks at once | One at a time | Together | Times faster |
| --: | --: | --: | --: |
| 1 | 15.20 | 15.73 | 1.0 |
| 5 | 9.78 | 6.81 | 1.4 |
| 50 | 10.29 | 1.50 | 6.8 |
| 200 | 9.97 | 0.66 | 15.1 |
| 1000 | 11.55 | 0.53 | 21.7 |

Milliseconds for each network, medians of 5 measurements.

## Every method

### Real diagnoses

| Method | Own score | The truth | Own minus truth | Features | Repeats |
| --- | --: | --: | --: | --: | --: |
| Without a search | 96.0% ±0.3 | 96.5% ±0.2 | -0.5 ±0.4 | 30.0 | 100 |
| Without a search, one of five | 96.0% ±0.3 | 96.3% ±0.2 | -0.3 ±0.4 | 30.0 | 100 |
| Without a search, five voting | 96.0% ±0.3 | 96.5% ±0.2 | -0.5 ±0.4 | 30.0 | 100 |
| Genetic search | 99.0% ±0.1 | 95.6% ±0.2 | +3.4 ±0.3 | 7.4 | 100 |
| Genetic search, winner trained five times | 99.0% ±0.1 | 95.6% ±0.2 | +3.3 ±0.3 | 7.4 | 100 |
| Genetic search, best five voting | 99.0% ±0.1 | 95.9% ±0.2 | +3.0 ±0.3 | 7.4 | 100 |
| Genetic search, bootstrap | 96.7% ±0.3 | 95.6% ±0.2 | +1.1 ±0.4 | 7.4 | 100 |
| Genetic search, Tibshirani | 98.4% ±0.2 | 95.6% ±0.2 | +2.8 ±0.3 | 7.4 | 100 |
| Random search | 97.8% ±0.2 | 95.0% ±0.3 | +2.8 ±0.4 | 7.1 | 100 |
| Random search, winner trained five times | 97.8% ±0.2 | 95.0% ±0.3 | +2.8 ±0.4 | 7.1 | 100 |
| Random search, best five voting | 97.8% ±0.2 | 96.3% ±0.2 | +1.6 ±0.3 | 7.1 | 100 |
| Random search, bootstrap | 94.7% ±0.3 | 95.0% ±0.3 | -0.3 ±0.5 | 7.1 | 100 |
| Random search, Tibshirani | 96.2% ±0.4 | 95.0% ±0.3 | +1.2 ±0.5 | 7.1 | 100 |
| Five teams voting | 95.1% ±0.3 | 96.6% ±0.2 | -1.4 ±0.4 | 9.8 | 100 |
| Five teams, one team | 95.1% ±0.3 | 95.4% ±0.2 | -0.3 ±0.4 | 9.8 | 100 |
| Five teams with the full budget, voting | 95.6% ±0.5 | 96.1% ±0.4 | -0.5 ±0.8 | 7.3 | 40 |
| Five teams with the full budget, one team | 95.6% ±0.5 | 95.1% ±0.3 | +0.5 ±0.6 | 7.3 | 40 |

### Coin flips

| Method | Own score | The truth | Own minus truth | Features | Repeats |
| --- | --: | --: | --: | --: | --: |
| Without a search | 51.5% ±0.9 | 50.2% ±0.5 | +1.3 ±1.1 | 30.0 | 100 |
| Without a search, one of five | 51.5% ±0.9 | 50.2% ±0.4 | +1.2 ±1.0 | 30.0 | 100 |
| Without a search, five voting | 51.5% ±0.9 | 50.2% ±0.5 | +1.2 ±1.0 | 30.0 | 100 |
| Genetic search | 65.7% ±0.5 | 50.3% ±0.5 | +15.4 ±0.8 | 10.1 | 100 |
| Genetic search, winner trained five times | 65.7% ±0.5 | 50.2% ±0.5 | +15.5 ±0.8 | 10.1 | 100 |
| Genetic search, best five voting | 65.7% ±0.5 | 50.5% ±0.5 | +15.2 ±0.8 | 10.1 | 100 |
| Genetic search, bootstrap | 56.0% ±0.7 | 50.3% ±0.5 | +5.7 ±0.9 | 10.1 | 100 |
| Genetic search, Tibshirani | 54.9% ±0.8 | 50.3% ±0.5 | +4.6 ±1.0 | 10.1 | 100 |
| Random search | 61.8% ±0.5 | 50.1% ±0.5 | +11.7 ±0.8 | 6.5 | 100 |
| Random search, winner trained five times | 61.8% ±0.5 | 50.2% ±0.5 | +11.6 ±0.8 | 6.5 | 100 |
| Random search, best five voting | 61.8% ±0.5 | 49.9% ±0.6 | +11.8 ±0.8 | 6.5 | 100 |
| Random search, bootstrap | 51.5% ±0.6 | 50.1% ±0.5 | +1.4 ±0.9 | 6.5 | 100 |
| Random search, Tibshirani | 49.0% ±0.9 | 50.1% ±0.5 | -1.1 ±1.1 | 6.5 | 100 |
| Five teams voting | 50.9% ±0.9 | 50.4% ±0.5 | +0.5 ±1.0 | 10.5 | 100 |
| Five teams, one team | 50.9% ±0.9 | 50.1% ±0.3 | +0.9 ±1.0 | 10.5 | 100 |
| Five teams with the full budget, voting | 50.3% ±1.3 | 49.8% ±0.8 | +0.5 ±1.6 | 10.3 | 40 |
| Five teams with the full budget, one team | 50.3% ±1.3 | 50.2% ±0.4 | +0.1 ±1.4 | 10.3 | 40 |

### Digits, odd or even

| Method | Own score | The truth | Own minus truth | Features | Repeats |
| --- | --: | --: | --: | --: | --: |
| Without a search | 90.3% ±0.5 | 91.0% ±0.3 | -0.7 ±0.6 | 64.0 | 100 |
| Without a search, one of five | 90.3% ±0.5 | 90.1% ±0.2 | +0.2 ±0.6 | 64.0 | 100 |
| Without a search, five voting | 90.3% ±0.5 | 90.9% ±0.3 | -0.6 ±0.6 | 64.0 | 100 |
| Genetic search | 96.8% ±0.3 | 90.3% ±0.4 | +6.5 ±0.5 | 25.6 | 100 |
| Genetic search, winner trained five times | 96.8% ±0.3 | 90.4% ±0.4 | +6.4 ±0.5 | 25.6 | 100 |
| Genetic search, best five voting | 96.8% ±0.3 | 91.4% ±0.4 | +5.3 ±0.5 | 25.6 | 100 |
| Genetic search, bootstrap | 92.6% ±0.4 | 90.3% ±0.4 | +2.4 ±0.5 | 25.6 | 100 |
| Genetic search, Tibshirani | 94.1% ±0.5 | 90.3% ±0.4 | +3.8 ±0.6 | 25.6 | 100 |
| Random search | 91.7% ±0.4 | 87.3% ±0.5 | +4.4 ±0.5 | 20.2 | 100 |
| Random search, winner trained five times | 91.7% ±0.4 | 87.5% ±0.5 | +4.2 ±0.5 | 20.2 | 100 |
| Random search, best five voting | 91.7% ±0.4 | 91.1% ±0.4 | +0.6 ±0.6 | 20.2 | 100 |
| Random search, bootstrap | 86.8% ±0.5 | 87.3% ±0.5 | -0.5 ±0.7 | 20.2 | 100 |
| Random search, Tibshirani | 86.3% ±0.7 | 87.3% ±0.5 | -1.0 ±0.7 | 20.2 | 100 |
| Five teams voting | 88.5% ±0.4 | 91.7% ±0.3 | -3.2 ±0.6 | 27.8 | 100 |
| Five teams, one team | 88.5% ±0.4 | 88.3% ±0.3 | +0.2 ±0.5 | 27.8 | 100 |
| Five teams with the full budget, voting | 89.5% ±0.8 | 92.2% ±0.5 | -2.6 ±1.0 | 25.7 | 40 |
| Five teams with the full budget, one team | 89.5% ±0.8 | 88.9% ±0.4 | +0.7 ±0.9 | 25.7 | 40 |

### Hidden pair

| Method | Own score | The truth | Own minus truth | Features | Repeats |
| --- | --: | --: | --: | --: | --: |
| Without a search | 53.9% ±0.7 | 53.6% ±0.4 | +0.2 ±0.7 | 30.0 | 100 |
| Without a search, one of five | 53.9% ±0.7 | 53.4% ±0.3 | +0.5 ±0.7 | 30.0 | 100 |
| Without a search, five voting | 53.9% ±0.7 | 53.7% ±0.4 | +0.2 ±0.7 | 30.0 | 100 |
| Genetic search | 96.5% ±0.2 | 95.1% ±0.3 | +1.4 ±0.3 | 5.3 | 100 |
| Genetic search, winner trained five times | 96.5% ±0.2 | 95.0% ±0.3 | +1.4 ±0.3 | 5.3 | 100 |
| Genetic search, best five voting | 96.5% ±0.2 | 95.7% ±0.2 | +0.7 ±0.3 | 5.3 | 100 |
| Genetic search, bootstrap | 94.7% ±0.3 | 95.1% ±0.3 | -0.4 ±0.4 | 5.3 | 100 |
| Genetic search, Tibshirani | 94.1% ±0.4 | 95.1% ±0.3 | -1.0 ±0.4 | 5.3 | 100 |
| Random search | 88.8% ±0.9 | 89.9% ±0.8 | -1.1 ±0.5 | 9.7 | 100 |
| Random search, winner trained five times | 88.8% ±0.9 | 89.8% ±0.8 | -1.0 ±0.5 | 9.7 | 100 |
| Random search, best five voting | 88.8% ±0.9 | 89.9% ±0.7 | -1.1 ±0.7 | 9.7 | 100 |
| Random search, bootstrap | 88.0% ±1.0 | 89.9% ±0.8 | -1.9 ±0.6 | 9.7 | 100 |
| Random search, Tibshirani | 87.4% ±1.0 | 89.9% ±0.8 | -2.5 ±0.6 | 9.7 | 100 |
| Five teams voting | 85.7% ±1.2 | 93.1% ±0.4 | -7.4 ±1.1 | 9.7 | 100 |
| Five teams, one team | 85.7% ±1.2 | 85.4% ±1.3 | +0.3 ±0.4 | 9.7 | 100 |
| Five teams with the full budget, voting | 93.9% ±0.8 | 96.3% ±0.2 | -2.5 ±0.7 | 5.2 | 40 |
| Five teams with the full budget, one team | 93.9% ±0.8 | 93.7% ±0.7 | +0.2 ±0.5 | 5.2 | 40 |

## Paired comparisons

Differences in truth, in percentage points, paired repeat by repeat.

| Data | Comparison | Difference | Repeats |
| --- | --- | --: | --: |
| Real diagnoses | Five teams voting minus: genetic search | +1.0 ±0.2 | 100 |
| Real diagnoses | Five teams voting minus: genetic search, best five voting | +0.7 ±0.2 | 100 |
| Real diagnoses | Five teams voting minus: genetic search, winner trained five times | +1.0 ±0.2 | 100 |
| Real diagnoses | Five teams voting minus: without a search | 0.0 ±0.2 | 100 |
| Real diagnoses | Five teams voting minus: without a search, five voting | +0.1 ±0.2 | 100 |
| Real diagnoses | Five teams voting minus: five teams with the full budget, voting | +0.3 ±0.3 | 40 |
| Real diagnoses | Genetic search minus: without a search | -0.9 ±0.2 | 100 |
| Real diagnoses | Genetic search minus: random search | +0.6 ±0.3 | 100 |
| Real diagnoses | Honest score minus the truth of one team | -0.3 ±0.4 | 100 |
| Coin flips | Five teams voting minus: genetic search | +0.2 ±0.5 | 100 |
| Coin flips | Five teams voting minus: genetic search, best five voting | 0.0 ±0.4 | 100 |
| Coin flips | Five teams voting minus: genetic search, winner trained five times | +0.3 ±0.5 | 100 |
| Coin flips | Five teams voting minus: without a search | +0.2 ±0.5 | 100 |
| Coin flips | Five teams voting minus: without a search, five voting | +0.2 ±0.5 | 100 |
| Coin flips | Five teams voting minus: five teams with the full budget, voting | +0.2 ±0.6 | 40 |
| Coin flips | Genetic search minus: without a search | +0.1 ±0.5 | 100 |
| Coin flips | Genetic search minus: random search | +0.2 ±0.5 | 100 |
| Coin flips | Honest score minus the truth of one team | +0.9 ±1.0 | 100 |
| Digits, odd or even | Five teams voting minus: genetic search | +1.4 ±0.4 | 100 |
| Digits, odd or even | Five teams voting minus: genetic search, best five voting | +0.3 ±0.3 | 100 |
| Digits, odd or even | Five teams voting minus: genetic search, winner trained five times | +1.4 ±0.4 | 100 |
| Digits, odd or even | Five teams voting minus: without a search | +0.7 ±0.2 | 100 |
| Digits, odd or even | Five teams voting minus: without a search, five voting | +0.8 ±0.2 | 100 |
| Digits, odd or even | Five teams voting minus: five teams with the full budget, voting | -0.3 ±0.4 | 40 |
| Digits, odd or even | Genetic search minus: without a search | -0.8 ±0.4 | 100 |
| Digits, odd or even | Genetic search minus: random search | +2.9 ±0.6 | 100 |
| Digits, odd or even | Honest score minus the truth of one team | +0.2 ±0.5 | 100 |
| Hidden pair | Five teams voting minus: genetic search | -2.0 ±0.4 | 100 |
| Hidden pair | Five teams voting minus: genetic search, best five voting | -2.6 ±0.4 | 100 |
| Hidden pair | Five teams voting minus: genetic search, winner trained five times | -1.9 ±0.4 | 100 |
| Hidden pair | Five teams voting minus: without a search | +39.5 ±0.5 | 100 |
| Hidden pair | Five teams voting minus: without a search, five voting | +39.5 ±0.5 | 100 |
| Hidden pair | Five teams voting minus: five teams with the full budget, voting | -3.2 ±0.5 | 40 |
| Hidden pair | Genetic search minus: without a search | +41.5 ±0.5 | 100 |
| Hidden pair | Genetic search minus: random search | +5.2 ±0.8 | 100 |
| Hidden pair | Honest score minus the truth of one team | +0.3 ±0.4 | 100 |

## How often the 95% interval contains the truth

| Data | Genetic search | Random search | Without a search | Without a search, one of five | Honest score |
| --- | --: | --: | --: | --: | --: |
| Real diagnoses | 42 of 100 | 64 of 100 | 80 of 100 | 88 of 100 | 95 of 100 |
| Coin flips | 2 of 100 | 22 of 100 | 89 of 100 | 91 of 100 | 90 of 100 |
| Digits, odd or even | 19 of 100 | 62 of 100 | 85 of 100 | 92 of 100 | 97 of 100 |
| Hidden pair | 76 of 100 | 74 of 100 | 88 of 100 | 89 of 100 | 94 of 100 |

## The typical error of a score

The mean distance between score and truth, in percentage points.

| Score | Real diagnoses | Coin flips | Digits, odd or even | Hidden pair |
| --- | --: | --: | --: | --: |
| Genetic search, reported | 3.4 ±0.3 | 15.4 ±0.8 | 6.5 ±0.5 | 1.8 ±0.2 |
| Genetic search, bootstrap | 1.8 ±0.3 | 6.1 ±0.8 | 2.9 ±0.4 | 1.5 ±0.2 |
| Genetic search, Tibshirani | 2.9 ±0.3 | 5.5 ±0.8 | 4.2 ±0.5 | 1.8 ±0.3 |
| Random search, reported | 2.9 ±0.3 | 11.7 ±0.8 | 4.4 ±0.5 | 2.2 ±0.3 |
| Random search, bootstrap | 1.9 ±0.3 | 3.6 ±0.6 | 2.9 ±0.4 | 2.7 ±0.4 |
| Random search, Tibshirani | 2.2 ±0.3 | 4.5 ±0.7 | 3.0 ±0.4 | 3.0 ±0.5 |
| Honest score | 1.6 ±0.2 | 3.8 ±0.6 | 1.9 ±0.3 | 1.8 ±0.3 |

## What the command line tool would say

How often the command line tool would call the search better, worse or unclear.

| Data | Better | Worse | Unclear | Repeats |
| --- | --: | --: | --: | --: |
| Real diagnoses | 0 | 2 | 98 | 100 |
| Coin flips | 3 | 4 | 93 | 100 |
| Digits, odd or even | 0 | 5 | 95 | 100 |
| Hidden pair | 100 | 0 | 0 | 100 |

## The search without the penalty for features

Does the genetic search lose only because every feature costs it 0.2 points?

| Data | Penalty | Features | Reported | The truth | Truth minus no search |
| --- | --- | --: | --: | --: | --: |
| Real diagnoses | Yes | 7.4 | 99.0% | 95.6% | -0.9 ±0.2 |
| Real diagnoses | No | 17.1 | 99.1% | 96.2% | -0.3 ±0.2 |
| Digits, odd or even | Yes | 25.6 | 96.8% | 90.3% | -0.8 ±0.4 |
| Digits, odd or even | No | 36.3 | 97.0% | 90.8% | -0.2 ±0.4 |

Means over 100 repeats. Differences are in percentage points; ± is half the width of the 95% interval.

## Which features are chosen on the hidden pair

| Chosen by | Feature 3 | Feature 17 | Another feature, on average | Features |
| --- | --: | --: | --: | --: |
| Genetic search | 100% | 100% | 12% | 5.3 |
| Random search | 100% | 100% | 28% | 9.7 |
| One team | 92% | 92% | 28% | 9.7 |

| Feature | Genetic search | Random search | One team |
| --: | --: | --: | --: |
| 0 | 10% | 33% | 27% |
| 1 | 19% | 30% | 25% |
| 2 | 11% | 27% | 23% |
| 3 | 100% | 100% | 92% |
| 4 | 11% | 26% | 28% |
| 5 | 9% | 30% | 29% |
| 6 | 11% | 27% | 24% |
| 7 | 12% | 28% | 30% |
| 8 | 9% | 23% | 27% |
| 9 | 11% | 36% | 31% |
| 10 | 10% | 19% | 27% |
| 11 | 11% | 32% | 28% |
| 12 | 7% | 31% | 28% |
| 13 | 11% | 29% | 33% |
| 14 | 12% | 29% | 29% |
| 15 | 8% | 36% | 31% |
| 16 | 11% | 27% | 26% |
| 17 | 100% | 100% | 92% |
| 18 | 9% | 33% | 28% |
| 19 | 10% | 18% | 26% |
| 20 | 16% | 31% | 30% |
| 21 | 17% | 23% | 26% |
| 22 | 15% | 25% | 27% |
| 23 | 18% | 27% | 31% |
| 24 | 15% | 27% | 28% |
| 25 | 8% | 26% | 28% |
| 26 | 12% | 23% | 30% |
| 27 | 13% | 30% | 27% |
| 28 | 19% | 30% | 26% |
| 29 | 7% | 17% | 32% |

## Along the search

| Data | Search | Candidates | Reported | The truth |
| --- | --- | --: | --: | --: |
| Real diagnoses | Genetic search | 40 | 96.8% ±0.2 | 95.4% ±0.3 |
| Real diagnoses | Genetic search | 120 | 97.8% ±0.2 | 95.8% ±0.3 |
| Real diagnoses | Genetic search | 400 | 98.6% ±0.2 | 95.7% ±0.2 |
| Real diagnoses | Genetic search | 1000 | 99.0% ±0.1 | 95.6% ±0.2 |
| Real diagnoses | Random search | 40 | 96.8% ±0.3 | 95.3% ±0.3 |
| Real diagnoses | Random search | 120 | 97.2% ±0.3 | 95.3% ±0.3 |
| Real diagnoses | Random search | 400 | 97.7% ±0.2 | 95.2% ±0.3 |
| Real diagnoses | Random search | 1000 | 97.8% ±0.2 | 95.0% ±0.3 |
| Coin flips | Genetic search | 40 | 58.3% ±0.6 | 50.4% ±0.5 |
| Coin flips | Genetic search | 120 | 60.5% ±0.5 | 50.1% ±0.5 |
| Coin flips | Genetic search | 400 | 63.3% ±0.5 | 50.0% ±0.5 |
| Coin flips | Genetic search | 1000 | 65.7% ±0.5 | 50.3% ±0.5 |
| Coin flips | Random search | 40 | 58.2% ±0.6 | 49.7% ±0.6 |
| Coin flips | Random search | 120 | 59.3% ±0.5 | 49.8% ±0.5 |
| Coin flips | Random search | 400 | 60.8% ±0.5 | 49.9% ±0.5 |
| Coin flips | Random search | 1000 | 61.8% ±0.5 | 50.1% ±0.5 |
| Digits, odd or even | Genetic search | 40 | 89.2% ±0.6 | 87.2% ±0.7 |
| Digits, odd or even | Genetic search | 120 | 91.9% ±0.4 | 88.8% ±0.4 |
| Digits, odd or even | Genetic search | 400 | 95.2% ±0.3 | 89.9% ±0.4 |
| Digits, odd or even | Genetic search | 1000 | 96.8% ±0.3 | 90.3% ±0.4 |
| Digits, odd or even | Random search | 40 | 89.7% ±0.5 | 87.6% ±0.7 |
| Digits, odd or even | Random search | 120 | 90.5% ±0.5 | 87.6% ±0.7 |
| Digits, odd or even | Random search | 400 | 91.0% ±0.4 | 87.1% ±0.6 |
| Digits, odd or even | Random search | 1000 | 91.7% ±0.4 | 87.3% ±0.5 |
| Hidden pair | Genetic search | 40 | 68.7% ±2.0 | 68.9% ±2.7 |
| Hidden pair | Genetic search | 120 | 80.4% ±1.9 | 82.2% ±2.1 |
| Hidden pair | Genetic search | 400 | 92.0% ±1.1 | 91.2% ±1.3 |
| Hidden pair | Genetic search | 1000 | 96.5% ±0.2 | 95.1% ±0.3 |
| Hidden pair | Random search | 40 | 66.8% ±2.1 | 67.1% ±2.7 |
| Hidden pair | Random search | 120 | 76.2% ±2.0 | 78.0% ±2.2 |
| Hidden pair | Random search | 400 | 83.8% ±1.4 | 85.5% ±1.3 |
| Hidden pair | Random search | 1000 | 88.8% ±0.9 | 89.9% ±0.8 |
