// The logic of the page: against the numpy answers in fixtures.json, and its promises.
// Run with: node --test web/luck.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { describe, test } from "node:test";

const require = createRequire(import.meta.url);
const L = require("./luck.js");
require("./patients.js");
const PATIENTS = globalThis.PATIENTS;
const fixtures = JSON.parse(readFileSync(new URL("./fixtures.json", import.meta.url), "utf8"));

const range = (n) => Array.from({ length: n }, (_, i) => i);
const average = (values) => values.reduce((sum, v) => sum + v, 0) / values.length;
const coins = (seed, patients = 150, search = "genetic") => ({ data: "coins", seed, patients, search });
const runOf = (settings, problem = L.makeProblem(settings, PATIENTS)) =>
  L.createRun(problem, { seed: settings.seed, method: settings.search });

function close(got, want, what) {
  assert.equal(got.length, want.length, what);
  want.forEach((value, i) => assert.ok(Math.abs(got[i] - value) < 1e-6, `${what}[${i}]: ${got[i]} != ${value}`));
}

describe("equal to the numpy version", () => {
  for (const fixture of fixtures.cases) {
    const data = { n: fixture.y.length, x: Float64Array.from(fixture.x), y: Uint8Array.from(fixture.y) };
    const working = L.pick(data, range(fixture.working));
    const newRows = range(data.n).slice(fixture.working);
    const stats = L.classStats(working, range(working.n));
    const table = L.crossTable(working, Uint8Array.from(fixture.fold), L.TEAMS);
    const fresh = L.voteTable(data, newRows, stats);

    test(`${fixture.name}: sums, right answers and fitness`, () => {
      fixture.masks.forEach((mask, k) => {
        close(L.sumVotes(table, mask), fixture.sums[k], "sums");
        close(L.sumVotes(fresh, mask), fixture.newSums[k], "new sums");
        const [right, fitness] = fixture.judged[k];
        assert.equal(L.countRight(table, mask), right);
        const size = mask.reduce((a, b) => a + b, 0);
        assert.equal(L.fitnessOf(right, working.n, size), fitness);
        assert.equal(L.countRight(fresh, mask), fixture.newRight[k]);
      });
    });

    test(`${fixture.name}: the vote of the five teams`, () => {
      const members = range(L.TEAMS).map((f) => {
        const own = L.pick(working, range(working.n).filter((i) => fixture.fold[i] !== f));
        const ownStats = L.classStats(own, range(own.n));
        const learn = L.voteTable(own, range(own.n), ownStats);
        return { learn, fresh: L.voteTable(data, newRows, ownStats), mask: fixture.masks[f] };
      });
      assert.equal(L.voteRight(members), fixture.voteRight);
    });
  }
});

describe("the search", () => {
  test("equal fitness gives equal numbers", () => {
    for (const rows of [50, 150, 400]) {
      const seen = new Map();
      for (let right = 0; right <= rows; right++) {
        for (let size = 1; size <= L.FEATURES; size++) {
          const exact = 500 * right - rows * size;
          const fitness = L.fitnessOf(right, rows, size);
          assert.equal(seen.get(exact) ?? fitness, fitness, `${right} of ${rows}, ${size} measurements`);
          seen.set(exact, fitness);
        }
      }
    }
  });

  test("the promised number of candidates, the same for one search and five teams", () => {
    const run = runOf(coins(1));
    run.advance(2000);
    assert.equal(run.count, 2000);
    assert.equal(run.single.count, 2000);
    assert.deepEqual(run.teams.map((team) => team.search.count), [400, 400, 400, 400, 400]);
    assert.equal(run.history.at(-1).n, 2000);
    assert.equal(L.END, 100000);
  });

  test("the same seed gives the same run, another seed another", () => {
    const [first, again, other] = [3, 3, 4].map((seed) => {
      const run = runOf(coins(seed));
      run.advance(1000);
      return { history: run.history, choices: run.choices() };
    });
    assert.deepEqual(again, first);
    assert.notDeepEqual(other, first);
  });

  /* A table where no measurement says anything: only the size of a candidate counts. */
  test("of equal candidates the first one stays", () => {
    const y = Uint8Array.from([0, 0, 1]);
    const table = { n: 3, y, votes: new Float64Array(L.FEATURES * 3) };
    const search = L.createSearch(table, "random", L.makeRandom(1));
    const all = range(2000).map(() => search.next());
    const top = Math.max(...all.map((candidate) => candidate.fitness));
    const equals = all.filter((candidate) => candidate.fitness === top);
    assert.ok(equals.length > 1, "there is no tie to break");
    assert.equal(search.best, equals[0]);
  });

  test("a tournament between equals takes the one found first", () => {
    const pool = [{ order: 5, fitness: 1 }, { order: 2, fitness: 1 }, { order: 9, fitness: 1 }];
    const draws = [0, 0.4, 0.9]; // picks the three in turn
    assert.equal(L.tournament(pool, () => draws.shift()), pool[1]);
  });

  test("a tournament has three players, and the fittest wins", () => {
    const pool = [1, 2, 3].map((fitness) => ({ order: fitness, fitness }));
    for (const draws of [[0, 0.4, 0.9], [0.4, 0.9, 0], [0.9, 0, 0.4]]) {
      assert.equal(L.tournament(pool, () => draws.shift()), pool[2]);
      assert.equal(draws.length, 0);
    }
  });

  test("four of five children mix both parents, and one measurement in twenty is flipped", () => {
    const mother = new Uint8Array(L.FEATURES).fill(1);
    const father = new Uint8Array(L.FEATURES);
    const random = L.makeRandom(1);
    const kept = range(4000).map(() => L.breed(mother, father, random).reduce((sum, bit) => sum + bit, 0));
    const pure = kept.filter((ones) => ones >= 23); // a mixed child keeps about 15 of the 30
    assert.ok(Math.abs(pure.length / kept.length - 0.2) < 0.03, `${pure.length} of ${kept.length}`);
    const flipped = 1 - average(pure) / L.FEATURES;
    assert.ok(Math.abs(flipped - 0.05) < 0.007, `${flipped} flipped`);
  });

  test("the two best candidates so far stay possible parents", () => {
    const problem = L.makeProblem(coins(1), PATIENTS);
    const table = L.crossTable(problem.working, problem.fold, L.TEAMS);
    // A first generation in which the second best came after the best, and without a tie.
    const started = range(50).map((seed) => {
      const run = { random: L.makeRandom(seed) };
      run.search = L.createSearch(table, "genetic", () => run.random());
      run.first = range(L.BATCH).map(() => run.search.next()).sort((a, b) => b.fitness - a.fitness);
      return run;
    });
    const run = started.find(({ first: [a, b, c] }) => a.fitness > b.fitness && b.fitness > c.fitness && b.order > a.order);
    // From here on every child is a copy of the last possible parent, the second best.
    run.random = () => 0.999;
    for (let i = 0; i < 2 * L.BATCH; i++) assert.deepEqual(run.search.next().mask, run.first[1].mask);
  });

  test("the interval of a score is Wilson's", () => {
    // Numbers from SciPy: binomtest(81, 150).proportion_ci(method="wilson"), and so on.
    close(L.wilson(81, 150), [0.460238, 0.617764], "81 of 150");
    close(L.wilson(7, 40), [0.087454, 0.3195], "7 of 40");
    close(L.wilson(150, 150), [0.97503, 1], "all right");
    close([L.spread([1, 2, 3, 4])], [Math.sqrt(1.25)], "spread");
  });

  test("every candidate uses at least one measurement", () => {
    const table = L.crossTable(L.coinPatients(20, L.makeRandom(1)), L.stratifiedFolds(new Uint8Array(20), 5, L.makeRandom(2)), 5);
    const search = L.createSearch(table, "random", L.makeRandom(3));
    for (let i = 0; i < 3000; i++) assert.ok(search.next().mask.includes(1));
    // Two empty parents, no crossover and no flip.
    const none = new Uint8Array(L.FEATURES);
    assert.ok(L.breed(none, none, () => 0.99).includes(1));
  });

  test("folds have the same share of both classes", () => {
    const y = Uint8Array.from(range(150), (i) => (i % 3 === 0 ? 1 : 0));
    const fold = L.stratifiedFolds(y, 5, L.makeRandom(7));
    for (const label of [0, 1]) {
      const counts = range(5).map((f) => y.filter((value, i) => value === label && fold[i] === f).length);
      assert.ok(Math.max(...counts) - Math.min(...counts) <= 1, `class ${label}: ${counts}`);
    }
    const sizes = range(5).map((f) => fold.filter((value) => value === f).length);
    assert.deepEqual(sizes, [30, 30, 30, 30, 30]);
  });
});

/* Other measurements and the other diagnosis for some rows. */
function spoil(data, rows) {
  const copy = { n: data.n, x: data.x.slice(), y: data.y.slice() };
  for (const i of rows) {
    for (let j = 0; j < L.FEATURES; j++) copy.x[i * L.FEATURES + j] = 3 * copy.x[i * L.FEATURES + j] + j;
    copy.y[i] = 1 - copy.y[i];
  }
  return copy;
}

/* Everything a team does: all its candidates, its winner and its votes. */
function teamStory(problem, f) {
  const team = runOf(coins(5), problem).teams[f];
  const candidates = range(600).map(() => {
    const { mask, right, fitness } = team.search.next();
    return { mask: mask.join(""), right, fitness };
  });
  return { candidates, winner: team.search.best.mask.join(""), learn: team.learn.votes, fresh: team.fresh.votes };
}

describe("nothing leaks", () => {
  const problem = L.makeProblem(coins(5), PATIENTS);
  const foldRows = (f) => range(problem.working.n).filter((i) => problem.fold[i] === f);

  for (let f = 0; f < L.TEAMS; f++) {
    test(`team ${f + 1} never looks at its fold`, () => {
      const spoiled = { ...problem, working: spoil(problem.working, foldRows(f)) };
      assert.deepEqual(teamStory(spoiled, f), teamStory(problem, f));
      // The check can fail: the same change in another fold is noticed.
      const elsewhere = { ...problem, working: spoil(problem.working, foldRows((f + 1) % L.TEAMS)) };
      assert.notDeepEqual(teamStory(elsewhere, f), teamStory(problem, f));
    });
  }

  test("a fold is judged with means that never saw its diagnoses", () => {
    for (let f = 0; f < L.TEAMS; f++) {
      const y = problem.working.y.slice();
      for (const i of foldRows(f)) y[i] = 1 - y[i];
      const relabelled = { ...problem, working: { ...problem.working, y } };
      const votes = (each) => runOf(coins(5), each).teams[f].judge.votes;
      assert.deepEqual(votes(relabelled), votes(problem), `team ${f + 1}`);
    }
  });
  test("the new patients only measure: no search sees them", () => {
    const spoiled = { ...problem, fresh: spoil(problem.fresh, range(problem.fresh.n)) };
    const [seen, changed] = [problem, spoiled].map((each) => {
      const run = runOf(coins(5), each);
      run.advance(1000);
      const winners = [run.single, ...run.teams.map((team) => team.search)].map((search) => search.best);
      return { winners, scores: run.history.map((p) => [p.reported, p.honest]), truth: run.history.at(-1).truth };
    });
    assert.deepEqual(changed.winners, seen.winners);
    assert.deepEqual(changed.scores, seen.scores);
    assert.notEqual(changed.truth, seen.truth);
  });
});

describe("what the page shows", () => {
  const over30 = (search) =>
    range(30).map((k) => {
      const run = runOf(coins(k + 1, 150, search));
      run.advance(2000);
      return run.mainScores();
    });

  test("over 30 seeds: the report is high, the teams and the truth are 50%", () => {
    const genetic = over30("genetic");
    const mean = L.means(genetic);
    assert.ok(mean.reported > 0.6, `reported ${mean.reported}`);
    assert.ok(Math.abs(mean.honest - 0.5) < 0.025, `teams ${mean.honest}`);
    assert.ok(Math.abs(mean.truth - 0.5) < 0.025, `truth ${mean.truth}`);
    const random = L.means(over30("random"));
    assert.ok(mean.reported > random.reported, `genetic ${mean.reported}, random ${random.reported}`);
  });

  test("Try 20 more: the next 20 seeds, one run each", () => {
    const settings = coins(10);
    const many = L.manyRuns(settings, PATIENTS, { candidates: 500 });
    while (!many.done) many.step();
    assert.equal(many.count, 20);
    assert.deepEqual(many.results.map((result) => result.seed), range(20).map((k) => 11 + k));
    for (const result of [many.results[0], many.results[19]]) {
      const run = runOf({ ...settings, seed: result.seed });
      run.advance(500);
      const { reported, honest, truth } = run.scores();
      assert.deepEqual(result, { seed: result.seed, reported, honest, truth });
    }
    assert.equal(L.MANY_CANDIDATES, 10000);
    assert.equal(L.manyRuns(settings, PATIENTS).candidates, 10000);
  });

  test("the animation in the README shows the first run of the page", () => {
    const text = (file) => readFileSync(new URL(file, import.meta.url), "utf8");
    const caption = /coin flips reports (\d+)% while the truth stays at (\d+)%\]\(web\/demo\.gif\)/;
    const shown = text("../README.md").match(caption).slice(1).map(Number);
    const seed = Number(text("./page.js").match(/DEFAULTS = \{ seed: (\d+)/)[1]);
    const run = runOf(coins(seed));
    run.advance(L.END);
    const { reported, truth } = run.mainScores();
    assert.deepEqual([reported, truth].map((share) => Math.round(100 * share)), shown);
  });

  test("seeds go on after the largest one, and means are means", () => {
    assert.equal(L.nextSeed(10), 11);
    assert.equal(L.nextSeed(2 ** 32 - 1), 1);
    const results = [1, 2, 6].map((v) => ({ reported: v, honest: 2 * v, truth: 3 * v }));
    assert.deepEqual(L.means(results), { reported: 3, honest: 6, truth: 9 });
  });

  test("new patients made in pieces are the same patients", () => {
    const made = L.makeProblem(coins(2), PATIENTS).fresh;
    assert.equal(made.n, 10000);
    const whole = L.coinPatients(10000, L.makeRandom(2, 2)); // stream 2: the new patients
    assert.deepEqual(made, whole);
  });

  test("what to compare with: guessing, or always the larger class", () => {
    assert.deepEqual(L.reference(L.makeProblem(coins(1), PATIENTS)), { share: 0.5, name: "guessing" });
    const real = L.makeProblem({ ...coins(10), data: "real" }, PATIENTS);
    const benign = real.fresh.y.filter((label) => label === 0).length / real.fresh.n;
    const { share, name } = L.reference(real);
    assert.equal(name, "always 'benign'");
    assert.ok(Math.abs(share - benign) < 1e-9, `${share} != ${benign}`);
  });
});
