/* The logic of the luck machine, without any page access.
   A classic script in the browser (global LuckMachine), a CommonJS module in Node.

   The model is diagonal linear discriminant analysis: every chosen measurement votes.
   From the learning rows, for measurement j: m1 and m0 are the means of the two classes and
   v is the pooled variance. A patient's vote is  c = (x - (m1 + m0) / 2) * (m1 - m0) / v,
   the votes of the chosen measurements are added, and a positive sum means class 1.
   A vote does not change when a measurement is shifted or rescaled, so nothing is scaled first. */
(function () {
  "use strict";

  const FEATURES = 30;
  const BATCH = 40; // candidates in one generation
  const TEAMS = 5; // also the number of folds of the one search
  const INNER = 4; // folds inside a team
  // One measurement costs 1/500 = 0.002 of fitness: one more right answer in 500 pays for one.
  const ROWS_PER_FEATURE = 500;
  const CROSSOVER = 0.8;
  const FLIP = 0.05;
  const FRESH = 10000; // new coin-flip patients that only measure the truth
  const END = 100000; // candidates at which a run stops
  const MANY = 20; // runs of "Try 20 more"
  const MANY_CANDIDATES = 10000; // candidates in each of them
  const CHUNK = 1000; // new patients made in one piece, so that the page stays responsive
  const TABLE_AT = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, END];
  // Every part of a run has its own random stream, so that one part cannot disturb another.
  const STREAM = { working: 1, fresh: 2, folds: 3, split: 4, search: 5, team: 10, teamFolds: 20 };

  /* ---------- random numbers ---------- */

  /* mulberry32: small, fast and the same everywhere. The seed and the stream are first mixed well,
     because neighbouring start states would give related sequences. */
  function makeRandom(seed, stream = 0) {
    let state = Math.imul((seed >>> 0) ^ 0x9e3779b9, 0x85ebca6b) ^ Math.imul(stream + 1, 0xc2b2ae35);
    state = Math.imul(state ^ (state >>> 16), 0x2545f491);
    return function random() {
      state = (state + 0x6d2b79f5) | 0;
      let t = Math.imul(state ^ (state >>> 15), state | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* Box-Muller: two even numbers give one number with a normal distribution. */
  function normal(random) {
    return Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
  }

  function shuffle(list, random) {
    for (let i = list.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [list[i], list[j]] = [list[j], list[i]];
    }
    return list;
  }

  const range = (n) => Array.from({ length: n }, (_, i) => i);

  /* ---------- data ---------- */

  /* A data set: n patients, x[i * 30 + j] is measurement j of patient i, y[i] is 0 or 1. */
  function coinPatients(n, random) {
    const x = new Float64Array(n * FEATURES);
    const y = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < FEATURES; j++) x[i * FEATURES + j] = normal(random);
      y[i] = random() < 0.5 ? 1 : 0;
    }
    return { n, x, y };
  }

  function pick(data, rows) {
    const x = new Float64Array(rows.length * FEATURES);
    const y = new Uint8Array(rows.length);
    rows.forEach((row, i) => {
      x.set(data.x.subarray(row * FEATURES, (row + 1) * FEATURES), i * FEATURES);
      y[i] = data.y[row];
    });
    return { n: rows.length, x, y };
  }

  /* Folds with the same share of both classes: shuffle, sort by class, deal out in turn. */
  function stratifiedFolds(y, folds, random) {
    const order = shuffle(range(y.length), random).sort((a, b) => y[a] - y[b]);
    const fold = new Uint8Array(y.length);
    order.forEach((row, position) => (fold[row] = position % folds));
    return fold;
  }

  /* The same patients as coinPatients(n, random), made in pieces with a pause between them. */
  function* coinPieces(n, random) {
    const all = { n, x: new Float64Array(n * FEATURES), y: new Uint8Array(n) };
    for (let from = 0; from < n; from += CHUNK) {
      const piece = coinPatients(Math.min(CHUNK, n - from), random);
      all.x.set(piece.x, from * FEATURES);
      all.y.set(piece.y, from);
      yield;
    }
    return all;
  }

  /* The working patients (the search may use them), the new patients (they only measure the truth)
     and the folds. `patients` is the table from patients.js, needed for the real data.
     A generator: it pauses now and then and returns the problem at the end. */
  function* problemSteps({ data, seed, patients: size }, patients) {
    let working, fresh;
    if (data === "coins") {
      working = coinPatients(size, makeRandom(seed, STREAM.working));
      fresh = yield* coinPieces(FRESH, makeRandom(seed, STREAM.fresh));
    } else {
      const all = { n: patients.y.length, x: Float64Array.from(patients.x.flat()), y: Uint8Array.from(patients.y) };
      const order = shuffle(range(all.n), makeRandom(seed, STREAM.split));
      working = pick(all, order.slice(0, size));
      fresh = pick(all, order.slice(size));
    }
    const fold = stratifiedFolds(working.y, TEAMS, makeRandom(seed, STREAM.folds));
    return { data, working, fresh, fold };
  }

  /* The whole problem at once. */
  function makeProblem(settings, patients) {
    const steps = problemSteps(settings, patients);
    let step = steps.next();
    while (!step.done) step = steps.next();
    return step.value;
  }

  /* The share of the larger class: what "always say the larger class" gets right. */
  function largerClass(problem) {
    if (problem.data === "coins") return 0.5; // a fair coin
    const ones = problem.fresh.y.reduce((sum, label) => sum + label, 0) / problem.fresh.n;
    return Math.max(ones, 1 - ones);
  }

  /* What a visitor should compare the scores with: a share and what gets it. */
  function reference(problem) {
    const share = largerClass(problem);
    if (problem.data === "coins") return { share, name: "guessing" };
    const malignant = problem.fresh.y.reduce((sum, label) => sum + label, 0) / problem.fresh.n;
    return { share, name: `always '${malignant > 0.5 ? "malignant" : "benign"}'` };
  }

  /* ---------- the model ---------- */

  /* For every measurement: the middle between the two class means, and (m1 - m0) / v. */
  function classStats(data, rows) {
    const middle = new Float64Array(FEATURES);
    const weight = new Float64Array(FEATURES);
    for (let j = 0; j < FEATURES; j++) {
      const sum = [0, 0];
      const count = [0, 0];
      for (const i of rows) {
        sum[data.y[i]] += data.x[i * FEATURES + j];
        count[data.y[i]]++;
      }
      const mean = [sum[0] / count[0], sum[1] / count[1]];
      let squares = 0;
      for (const i of rows) squares += (data.x[i * FEATURES + j] - mean[data.y[i]]) ** 2;
      const variance = squares / (rows.length - 2);
      middle[j] = (mean[1] + mean[0]) / 2;
      // A constant measurement, or a class without rows, gets no say.
      weight[j] = variance > 0 && count[0] && count[1] ? (mean[1] - mean[0]) / variance : 0;
    }
    return { middle, weight };
  }

  /* A vote table: votes[j * n + i] is what measurement j says about row i. Stored one measurement
     after the other, because a candidate is judged by adding whole measurements. */
  function emptyTable(y) {
    return { n: y.length, y, votes: new Float64Array(FEATURES * y.length) };
  }

  function fillVotes(table, at, data, row, stats) {
    for (let j = 0; j < FEATURES; j++) {
      table.votes[j * table.n + at] = (data.x[row * FEATURES + j] - stats.middle[j]) * stats.weight[j];
    }
  }

  function voteTable(data, rows, stats) {
    const table = emptyTable(Uint8Array.from(rows, (row) => data.y[row]));
    rows.forEach((row, i) => fillVotes(table, i, data, row, stats));
    return table;
  }

  /* Cross-validation, done once for all candidates: the votes for the rows of fold f come from
     means of the other folds. After this, judging a candidate is only adding numbers. */
  function crossTable(data, fold, folds) {
    const table = emptyTable(data.y);
    for (let f = 0; f < folds; f++) {
      const stats = classStats(data, range(data.n).filter((i) => fold[i] !== f));
      for (let i = 0; i < data.n; i++) if (fold[i] === f) fillVotes(table, i, data, i, stats);
    }
    return table;
  }

  /* The sum of the chosen votes for every row. `sums` is reused to avoid new memory. */
  function sumVotes(table, mask, sums = new Float64Array(table.n)) {
    const { n, votes } = table;
    sums.fill(0);
    for (let j = 0; j < FEATURES; j++) {
      if (!mask[j]) continue;
      const start = j * n;
      for (let i = 0; i < n; i++) sums[i] += votes[start + i];
    }
    return sums;
  }

  function countRight(table, mask, sums) {
    const totals = sumVotes(table, mask, sums);
    let right = 0;
    for (let i = 0; i < table.n; i++) if ((totals[i] > 0) === (table.y[i] === 1)) right++;
    return right;
  }

  const sizeOf = (mask) => mask.reduce((sum, bit) => sum + bit, 0);
  /* accuracy - size / 500, as one division of whole numbers, so that equal fitness gives equal numbers. */
  const fitnessOf = (right, rows, size) => (ROWS_PER_FEATURE * right - rows * size) / (ROWS_PER_FEATURE * rows);

  /* ---------- the search ---------- */

  /* A candidate has at least one measurement. */
  function atLeastOne(mask, random) {
    if (sizeOf(mask) === 0) mask[Math.floor(random() * FEATURES)] = 1;
    return mask;
  }

  /* Each candidate first draws its own share of measurements, between 10% and 90%. */
  function drawMask(random) {
    const share = 0.1 + 0.8 * random();
    const mask = new Uint8Array(FEATURES);
    for (let j = 0; j < FEATURES; j++) mask[j] = random() < share ? 1 : 0;
    return atLeastOne(mask, random);
  }

  /* The best of three picked at random; of equals, the one found first. */
  function tournament(pool, random) {
    let winner = pool[Math.floor(random() * pool.length)];
    for (let k = 1; k < 3; k++) {
      const other = pool[Math.floor(random() * pool.length)];
      const better = other.fitness > winner.fitness;
      if (better || (other.fitness === winner.fitness && other.order < winner.order)) winner = other;
    }
    return winner;
  }

  /* Uniform crossover, then every measurement may be flipped. */
  function breed(mother, father, random) {
    const child = Uint8Array.from(mother);
    if (random() < CROSSOVER) {
      for (let j = 0; j < FEATURES; j++) if (random() < 0.5) child[j] = father[j];
    }
    for (let j = 0; j < FEATURES; j++) if (random() < FLIP) child[j] ^= 1;
    return atLeastOne(child, random);
  }

  /* One search on one vote table. next() judges exactly one candidate and returns it. */
  function createSearch(table, method, random) {
    const sums = new Float64Array(table.n);
    let waiting = []; // masks of this generation that are not judged yet
    let judged = []; // this generation, as far as judged
    let best = []; // the two best ever, the better one first

    function newGeneration() {
      const parents = judged.concat(best);
      judged = [];
      for (let i = 0; i < BATCH; i++) {
        if (method === "random" || parents.length === 0) waiting.push(drawMask(random));
        else waiting.push(breed(tournament(parents, random).mask, tournament(parents, random).mask, random));
      }
      waiting.reverse(); // so that pop() takes them in the order they were made
    }

    const search = {
      count: 0,
      best: null,
      next() {
        if (waiting.length === 0) newGeneration();
        const mask = waiting.pop();
        const right = countRight(table, mask, sums);
        const fitness = fitnessOf(right, table.n, sizeOf(mask));
        const candidate = { mask, right, fitness, order: search.count++ };
        judged.push(candidate);
        // Only strictly better replaces: of equals, the first one found stays.
        if (!best[0] || fitness > best[0].fitness) best = [candidate, ...best.slice(0, 1)];
        else if (!best[1] || fitness > best[1].fitness) best[1] = candidate;
        search.best = best[0];
        return candidate;
      },
    };
    return search;
  }

  /* ---------- the teams ---------- */

  /* Team f never looks at fold f: its means, its folds and its search use the other rows only.
     Fold f is used for one thing, to judge the team's winner. */
  function createTeam(problem, f, method, seed) {
    const { working, fold, fresh } = problem;
    const own = pick(working, range(working.n).filter((i) => fold[i] !== f));
    const inner = stratifiedFolds(own.y, INNER, makeRandom(seed, STREAM.teamFolds + f));
    const rows = range(own.n);
    const stats = classStats(own, rows);
    const unseen = range(working.n).filter((i) => fold[i] === f);
    let freshTable; // large, and only the vote needs it: made at the first use
    return {
      search: createSearch(crossTable(own, inner, INNER), method, makeRandom(seed, STREAM.team + f)),
      learn: voteTable(own, rows, stats), // for the standard deviation in the vote
      judge: voteTable(working, unseen, stats),
      get fresh() {
        return (freshTable ??= voteTable(fresh, range(fresh.n), stats));
      },
    };
  }

  function spread(values) {
    const mean = values.reduce((sum, v) => sum + v, 0) / values.length;
    return Math.sqrt(values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / values.length);
  }

  /* The five winners vote: each sum is divided by its standard deviation on the team's own rows,
     so that no team is louder than another. The sign of the total decides. */
  function voteRight(members) {
    const n = members[0].fresh.n;
    const total = new Float64Array(n);
    for (const { learn, fresh, mask } of members) {
      const scale = spread(sumVotes(learn, mask)) || 1;
      const sums = sumVotes(fresh, mask);
      for (let i = 0; i < n; i++) total[i] += sums[i] / scale;
    }
    let right = 0;
    for (let i = 0; i < n; i++) if ((total[i] > 0) === (members[0].fresh.y[i] === 1)) right++;
    return right;
  }

  /* ---------- one run ---------- */

  /* The numbers of candidates at which the run notes its scores: about 3% apart. All are
     multiples of five, because one step judges five candidates. */
  function checkpoints() {
    const points = new Set(TABLE_AT);
    for (let n = 10; n < END; n = Math.max(n + 5, 5 * Math.round((n * 1.03) / 5))) points.add(n);
    return [...points].sort((a, b) => a - b);
  }

  /* `keepHistory`: note the scores on the way, for the chart. */
  function createRun(problem, { seed, method, keepHistory = true }) {
    const { working, fresh, fold } = problem;
    const single = createSearch(crossTable(working, fold, TEAMS), method, makeRandom(seed, STREAM.search));
    const teams = range(TEAMS).map((f) => createTeam(problem, f, method, seed));
    let freshTable; // large, so made at the first use: it keeps the start of a run short
    const newPatients = () =>
      (freshTable ??= voteTable(fresh, range(fresh.n), classStats(working, range(working.n))));
    const marks = checkpoints();
    const known = new Map(); // answers that only change when a winner changes
    let nextMark = 0;

    function remember(key, winner, work) {
      const old = known.get(key);
      if (old && old.winner === winner) return old.value;
      const value = work();
      known.set(key, { winner, value });
      return value;
    }

    /* Right answers of the teams, each on the fold it never saw. */
    function honestRight() {
      return teams.reduce((sum, { search, judge }, f) => {
        return sum + remember(`judge${f}`, search.best, () => countRight(judge, search.best.mask));
      }, 0);
    }

    /* The three scores of the page. */
    function mainScores() {
      return {
        n: run.count,
        reported: single.best.right / working.n,
        honest: honestRight() / working.n,
        truth: remember("truth", single.best, () => countRight(newPatients(), single.best.mask)) / fresh.n,
      };
    }

    /* The three scores and the vote of the five winners. */
    function scores() {
      const winners = teams.map((team) => team.search.best);
      const votes = winners.map((winner) => winner.order).join();
      const together = () => voteRight(teams.map((t, f) => ({ ...t, mask: winners[f].mask })));
      return { ...mainScores(), vote: remember("vote", votes, together) / fresh.n };
    }

    const run = {
      count: 0, // candidates of the one search; the five teams together have judged as many
      history: [],
      single,
      teams,
      /* Five candidates for the one search and one for each team: just as many for both. */
      step() {
        for (let i = 0; i < TEAMS; i++) single.next();
        for (const team of teams) team.search.next();
        run.count += TEAMS;
        if (keepHistory && run.count >= marks[nextMark]) {
          run.history.push(scores());
          nextMark++;
        }
      },
      advance(to) {
        while (run.count < to) run.step();
      },
      scores,
      mainScores,
      /* For each measurement: does the winner use it, and how many of the five winners do? */
      choices() {
        return range(FEATURES).map((j) => ({
          winner: single.best.mask[j] === 1,
          teams: teams.reduce((sum, team) => sum + team.search.best.mask[j], 0),
        }));
      },
    };
    return run;
  }

  /* ---------- many runs ---------- */

  const nextSeed = (seed) => (seed % (2 ** 32 - 1)) + 1;

  /* The runs of "Try 20 more", cut into small pieces of work: one run for each of the next seeds. */
  function* manySteps(settings, patients, count, candidates, results) {
    let seed = settings.seed;
    for (let k = 0; k < count; k++) {
      seed = nextSeed(seed);
      const problem = yield* problemSteps({ ...settings, seed }, patients);
      const run = createRun(problem, { seed, method: settings.search, keepHistory: false });
      yield;
      while (run.count < candidates) {
        run.step();
        yield;
      }
      const { reported, honest, truth } = run.mainScores();
      results.push({ seed, reported, honest, truth });
      yield; // the next run starts in a new step
    }
  }

  /* step() does one small piece of work; `results` gets one entry for each finished run. */
  function manyRuns(settings, patients, { count = MANY, candidates = MANY_CANDIDATES } = {}) {
    const results = [];
    const steps = manySteps(settings, patients, count, candidates, results);
    const many = {
      count,
      candidates,
      results,
      done: false,
      step() {
        // Done with the last result, without one more empty step.
        many.done = steps.next().done || results.length === count;
      },
    };
    return many;
  }

  /* The mean of each of the three scores. */
  function means(results) {
    const mean = (key) => results.reduce((sum, result) => sum + result[key], 0) / results.length;
    return { reported: mean("reported"), honest: mean("honest"), truth: mean("truth") };
  }

  /* The usual 95% interval (Wilson) for `right` answers out of n. */
  function wilson(right, n) {
    const z = 1.959964;
    const p = right / n;
    const centre = p + (z * z) / (2 * n);
    const half = z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n));
    const scale = 1 + (z * z) / n;
    return [Math.max(0, (centre - half) / scale), Math.min(1, (centre + half) / scale)];
  }

  const api = {
    FEATURES, BATCH, TEAMS, END, TABLE_AT, MANY, MANY_CANDIDATES,
    makeRandom, normal, coinPatients, pick, stratifiedFolds, makeProblem, largerClass, reference,
    classStats, voteTable, crossTable, sumVotes, countRight, fitnessOf,
    tournament, breed, createSearch, createRun, nextSeed, manyRuns, means, voteRight, spread, wilson,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else globalThis.LuckMachine = api;
})();
