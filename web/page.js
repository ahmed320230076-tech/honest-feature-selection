/* The page: controls, the three numbers, the chart, "Try 20 more", the tiles and the table.
   The logic is in luck.js. */
(function () {
  "use strict";

  const L = globalThis.LuckMachine;
  const PATIENTS = globalThis.PATIENTS;
  const DECADE = 2400; // milliseconds for each tenfold of candidates
  const SLICE = 10; // milliseconds of search in one animation frame
  // "Try 20 more" stops a little earlier, so that its last piece of work still ends within SLICE.
  const MANY_SLICE = 5;
  const DOT_GAP = 8; // pixels between the middles of two dots in the strip chart
  const DOT_UP = [0, -1, 1, -2, 2, -3, 3, -4, 4].map((k) => k * DOT_GAP); // places above and below
  const DOT_ASIDE = [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6].map((k) => (k * DOT_GAP) / 2);
  const ROW = 104; // height of one row of the strip chart
  const NAME_INDENT = 23; // from the end of a line to its name, with a short stroke between them
  const REFERENCE_INDENT = 11;
  const SVG = "http://www.w3.org/2000/svg";
  const SERIES = [
    { key: "reported", name: "reported", short: "reported" },
    { key: "honest", name: "five teams", short: "teams", style: "teams" },
    { key: "truth", name: "truth", short: "truth" },
  ];
  /* Of the seeds 1 to 30 (coin flips, 150 patients, genetic) the final scores of seed 10 are closest
     to the averages (reported 68%, teams 51%, truth 50%): the first run a visitor sees is typical. */
  const DEFAULTS = { seed: 10, data: "coins", patients: 150, search: "genetic" };
  const CHOICES = { data: ["coins", "real"], patients: [50, 150, 400], search: ["genetic", "random"] };

  const $ = (id) => document.getElementById(id);
  const still = matchMedia("(prefers-reduced-motion: reduce)");

  let settings, problem, run;
  let status = "ready"; // ready, running, paused, done
  let clock = 0; // milliseconds of animation so far
  let last = 0;
  let frame = 0;
  let scale = null; // how the chart maps numbers to pixels, for the crosshair
  let pointed = null; // index of the history point under the crosshair
  let many = null; // the runs of "Try 20 more"
  let manyStatus = "idle"; // idle, running, paused, done
  let manyFrame = 0;

  const percent = (share) => `${Math.round(100 * share)}%`;
  const oneDecimal = (share) => `${(100 * share).toFixed(1)}%`;
  const thousands = (n) => n.toLocaleString("en-US");

  /* ---------- the address ---------- */

  function readAddress() {
    const given = new URLSearchParams(location.hash.slice(1));
    const read = { ...DEFAULTS };
    for (const [name, allowed] of Object.entries(CHOICES)) {
      const value = allowed.find((choice) => String(choice) === given.get(name));
      if (value !== undefined) read[name] = value;
    }
    const seed = Number(given.get("seed"));
    if (Number.isInteger(seed) && seed > 0 && seed < 2 ** 32) read.seed = seed;
    return read;
  }

  function writeAddress() {
    const { seed, data, patients, search } = settings;
    history.replaceState(null, "", `#${new URLSearchParams({ seed, data, patients, search })}`);
  }

  /* ---------- running ---------- */

  /* A new run with the settings as they are. `go`: start it at once. */
  function reset(go) {
    cancelAnimationFrame(frame);
    for (const name of Object.keys(CHOICES)) $(name).value = settings[name];
    problem = L.makeProblem(settings, PATIENTS);
    run = L.createRun(problem, { seed: settings.seed, method: settings.search });
    status = "ready";
    clock = 0;
    pointed = null;
    describeData();
    show();
    // Without motion there is nothing to watch, so the result is worked out at once.
    if (go || still.matches) start();
  }

  function start() {
    // The search and "Try 20 more" never work at the same time.
    if (manyStatus === "running") pauseMany();
    status = "running";
    last = performance.now();
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(tick);
    show();
  }

  function pause() {
    status = "paused";
    cancelAnimationFrame(frame);
    show();
  }

  /* One animation frame: search for at most SLICE milliseconds, then draw. */
  function tick(now) {
    clock += Math.min(100, Math.max(0, now - last));
    last = now;
    const wanted = still.matches ? L.END : Math.min(L.END, 10 * 10 ** (clock / DECADE));
    const stop = performance.now() + SLICE;
    while (run.count < wanted && performance.now() < stop) run.step();
    if (run.count >= L.END) status = "done";
    else frame = requestAnimationFrame(tick);
    show();
  }

  /* A hidden tab does no work; the run goes on when the page is seen again. */
  function visibility() {
    if (manyStatus === "running") {
      cancelAnimationFrame(manyFrame);
      if (!document.hidden) manyFrame = requestAnimationFrame(manyTick);
    }
    if (status !== "running") return;
    cancelAnimationFrame(frame);
    if (!document.hidden) start();
  }

  /* ---------- words and numbers ---------- */

  function describeData() {
    const coins = settings.data === "coins";
    $("about-data").textContent = coins
      ? "30 random numbers for every patient, and a fair coin for the diagnosis."
      : "Real breast tumours, 30 measurements each. The question: malignant or not?";
    $("lead").textContent = coins
      ? "This program looks for patterns in coin flips. There are none. Watch what it reports."
      : "This program looks for patterns in real patients. Watch what it reports, and what is true.";
    $("seed").textContent = `Seed ${settings.seed}.`;
    $("reference-name").textContent = referenceWords();
    $("again").textContent = coins ? "New coins" : "New sample";
  }

  /* "guessing 50%" or "always 'benign' 63%": what the scores have to beat. */
  function referenceWords() {
    const { name, share } = L.reference(problem);
    return `${name} ${percent(share)}`;
  }

  const newPatients = () =>
    settings.data === "coins" ? `${thousands(problem.fresh.n)} new patients` : `the ${problem.fresh.n} patients it never used`;

  function showNumber(name, share, count, from) {
    $(name).textContent = share === null ? "–" : percent(share);
    if (share === null) {
      $(`${name}-range`).textContent = "";
      return;
    }
    const [low, high] = L.wilson(Math.round(share * count), count);
    $(`${name}-range`).textContent = `95% interval ${Math.round(100 * low)} to ${percent(high)}, from ${from}`;
  }

  function showNumbers(now) {
    const n = problem.working.n;
    showNumber("reported", now && now.reported, n, `${n} patients`);
    showNumber("honest", now && now.honest, n, `${n} patients, each unseen by its team`);
    showNumber("truth", now && now.truth, problem.fresh.n, newPatients());
  }

  function finalWords(now) {
    if (status === "ready") return "Press Start and watch what the search reports.";
    if (still.matches && status === "running") return "Working…";
    if (status !== "done") return "";
    return (
      `After ${thousands(L.END)} candidates the search reports ${percent(now.reported)}. ` +
      `On ${newPatients()} it is right ${percent(now.truth)} of the time. ` +
      `Five blind teams, with just as many candidates in all, say ${percent(now.honest)}.`
    );
  }

  function finalRange(now) {
    if (status !== "done") return "";
    const n = problem.working.n;
    const [low, high] = L.wilson(Math.round(now.reported * n), n);
    const inside = now.truth >= low && now.truth <= high;
    return (
      `The usual 95% interval around the reported score, ${Math.round(100 * low)} to ${percent(high)}, ` +
      `${inside ? "contains" : "does not contain"} the truth.`
    );
  }

  function setText(id, value) {
    // Writing the same text again would make a screen reader repeat it.
    if ($(id).textContent !== value) $(id).textContent = value;
  }

  /* ---------- the tiles and the table ---------- */

  function makeTiles() {
    for (let j = 0; j < L.FEATURES; j++) {
      const tile = document.createElement("li");
      const name = document.createElement("span");
      const used = document.createElement("span");
      const dots = document.createElement("span");
      name.className = "tile-name";
      used.className = "tile-used";
      dots.className = "dots";
      for (let f = 0; f < L.TEAMS; f++) dots.append(document.createElement("i"));
      dots.append(document.createElement("b"));
      tile.append(name, used, dots);
      $("tiles").append(tile);
    }
  }

  function showTiles() {
    const choices = run.count ? run.choices() : null;
    [...$("tiles").children].forEach((tile, j) => {
      const [name, used, dots] = tile.children;
      const choice = choices ? choices[j] : { winner: false, teams: 0 };
      name.textContent = settings.data === "coins" ? `number ${j + 1}` : PATIENTS.names[j];
      used.textContent = choice.winner ? "in winner" : "";
      tile.classList.toggle("used", choice.winner);
      for (let f = 0; f < L.TEAMS; f++) dots.children[f].className = f < choice.teams ? "on" : "";
      const count = dots.children[L.TEAMS];
      count.textContent = `${choice.teams}/5`;
      count.setAttribute("aria-label", `chosen by ${choice.teams} of 5 teams`);
    });
  }

  function showTable() {
    const rows = run.history.filter((point) => L.TABLE_AT.includes(point.n));
    $("table-caption").textContent = `For comparison: ${referenceWords()}.`;
    if ($("rows").children.length === rows.length && $("rows").dataset.run === runName()) return;
    $("rows").dataset.run = runName();
    $("rows").replaceChildren(
      ...rows.map((point) => {
        const row = document.createElement("tr");
        const values = [thousands(point.n), ...["reported", "honest", "truth", "vote"].map((key) => oneDecimal(point[key]))];
        for (const value of values) row.insertCell().textContent = value;
        return row;
      }),
    );
  }

  const runName = () => Object.values(settings).join();

  /* ---------- the chart ---------- */

  function add(parent, tag, attributes, text) {
    const node = document.createElementNS(SVG, tag);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    if (text !== undefined) node.textContent = text;
    parent.append(node);
    return node;
  }

  /* Fonts differ from computer to computer, so the charts measure their texts. */
  const pen = document.createElement("canvas").getContext("2d");
  function widthOf(text) {
    pen.font = `12px ${getComputedStyle(document.body).fontFamily}`; // the size of both charts in style.css
    return pen.measureText(text).width;
  }

  /* In a narrow chart a long name goes on two lines: "always" above "'benign' 63%". */
  const referenceLines = (narrow) => (narrow ? referenceWords().split(/ (?=')/) : [referenceWords()]);

  /* Room at the right for the names at the line ends. */
  function roomForNames(narrow) {
    const names = SERIES.map(({ name, short }) => (narrow ? short : `${name} 100%`));
    return 3 + Math.max(
      ...names.map((name) => NAME_INDENT + widthOf(name)),
      ...referenceLines(narrow).map((line) => REFERENCE_INDENT + widthOf(line)),
    );
  }

  /* The range of the y axis: fixed for each kind of data, wider only if a value needs it. */
  function yRange() {
    let [low, high] = [0.5, 1];
    // Few patients make the scores of coin flips swing more.
    if (settings.data === "coins") [low, high] = settings.patients === 50 ? [0.3, 0.9] : [0.4, 0.8];
    for (const point of [...run.history, ...(many ? many.results : [])]) {
      for (const { key } of SERIES) {
        low = Math.min(low, Math.floor(point[key] * 10) / 10);
        high = Math.max(high, Math.ceil(point[key] * 10) / 10);
      }
    }
    return [low, high];
  }

  function makeScale() {
    const width = $("chart").clientWidth;
    const narrow = width < 560;
    const height = narrow ? 280 : 340;
    const left = Math.max(40, 8 + widthOf("100%"));
    const right = width - roomForNames(narrow);
    const top = 10;
    const bottom = height - 40;
    const [low, high] = yRange();
    const decades = Math.log10(L.END) - 1; // the axis starts at 10
    return {
      width, height, narrow, left, right, top, bottom, low, high,
      x: (n) => left + ((Math.log10(n) - 1) / decades) * (right - left),
      y: (share) => bottom - ((share - low) / (high - low)) * (bottom - top),
    };
  }

  function drawAxes(svg) {
    const { x, y, width, left, right, bottom, low, high, narrow } = scale;
    for (let i = Math.round(low * 10); i <= Math.round(high * 10); i++) {
      add(svg, "line", { class: "grid", x1: left, x2: right, y1: y(i / 10), y2: y(i / 10) });
      add(svg, "text", { class: "tick", x: left - 6, y: y(i / 10) + 4, "text-anchor": "end" }, `${i * 10}%`);
    }
    add(svg, "line", { class: "axis", x1: left, x2: right, y1: bottom, y2: bottom });
    for (let n = 10; n <= L.END; n *= 10) {
      const label = narrow && n >= 1000 ? `${n / 1000}K` : thousands(n);
      add(svg, "line", { class: "axis", x1: x(n), x2: x(n), y1: bottom, y2: bottom + 4 });
      add(svg, "text", { class: "tick", x: x(n), y: bottom + 17, "text-anchor": "middle" }, label);
    }
    const middle = (left + right) / 2;
    const title = "candidates tried (each step is ten times more)";
    const fits = widthOf(title) / 2 < Math.min(middle, width - middle);
    add(svg, "text", { class: "tick", x: middle, y: bottom + 34, "text-anchor": "middle" }, fits ? title : "candidates tried");
  }

  /* Names at the line ends must not overlap: push neighbours apart until there is room. */
  function spreadOut(labels, gap, lowest, highest) {
    labels.sort((a, b) => a.at - b.at);
    for (const label of labels) label.to = label.at;
    for (let round = 0; round < 50; round++) {
      for (let i = 1; i < labels.length; i++) {
        const missing = gap - (labels[i].to - labels[i - 1].to);
        if (missing <= 0) continue;
        labels[i - 1].to -= missing / 2;
        labels[i].to += missing / 2;
      }
      for (const label of labels) label.to = Math.min(highest, Math.max(lowest, label.to));
    }
  }

  function drawEnds(svg) {
    const { x, y, right, top, bottom, narrow } = scale;
    const end = run.history.at(-1);
    const { share } = L.reference(problem);
    const lines = referenceLines(narrow);
    const labels = [{ at: y(share), x: right, style: "reference", text: lines[0], second: lines[1] }];
    for (const { key, name, short, style } of end ? SERIES : []) {
      const text = narrow ? short : `${name} ${percent(end[key])}`;
      labels.push({ at: y(end[key]), x: x(end.n), style: style ?? key, text });
    }
    spreadOut(labels, lines.length > 1 ? 25 : 17, top + 6, bottom - 12);
    for (const label of labels) {
      const from = label.x;
      add(svg, "path", { class: "leader", d: `M${from + 4} ${label.at}L${from + 10} ${label.to}` });
      if (label.style !== "reference") {
        add(svg, "rect", { class: `stroke ${label.style}`, x: from + 11, y: label.to - 1.5, width: 9, height: 3 });
        add(svg, "circle", { class: `dot ${label.style}`, cx: from, cy: label.at, r: 4 });
      }
      const indent = label.style === "reference" ? REFERENCE_INDENT : NAME_INDENT;
      const text = add(svg, "text", { class: "name", x: from + indent, y: label.to + (label.second ? -3 : 4) }, label.text);
      if (label.second) add(text, "tspan", { x: from + indent, dy: 14 }, label.second);
    }
  }

  function drawChart() {
    scale = makeScale();
    const { x, y, left, right, width, height } = scale;
    const svg = document.createElementNS(SVG, "svg");
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("height", height);
    svg.setAttribute("aria-hidden", "true"); // the numbers and the table say the same
    drawAxes(svg);
    const larger = y(L.largerClass(problem));
    add(svg, "line", { class: "dashed", x1: left, x2: right, y1: larger, y2: larger });
    // Truth is drawn last: with coin flips it lies on the reference line.
    for (const { key, style } of SERIES) {
      const d = run.history.map((point, i) => `${i ? "L" : "M"}${x(point.n).toFixed(1)} ${y(point[key]).toFixed(1)}`).join("");
      add(svg, "path", { class: `line ${style ?? key}`, "data-series": key, d });
    }
    drawEnds(svg);
    $("chart").replaceChildren(svg);
    drawCrosshair();
  }

  function drawCrosshair() {
    const tooltip = $("tooltip");
    const svg = $("chart").firstChild;
    svg.querySelector(".crosshair")?.remove();
    const point = pointed === null ? undefined : run.history[pointed];
    tooltip.hidden = !point;
    if (!point) return;
    const { x, y, top, bottom, width } = scale;
    const group = add(svg, "g", { class: "crosshair" });
    add(group, "line", { class: "hair", x1: x(point.n), x2: x(point.n), y1: top, y2: bottom });
    const head = document.createElement("p");
    head.textContent = `${thousands(point.n)} candidates`;
    const rows = SERIES.map(({ key, name, style }) => {
      add(group, "circle", { class: `dot ${style ?? key}`, cx: x(point.n), cy: y(point[key]), r: 4 });
      return tooltipRow(style ?? key, oneDecimal(point[key]), name);
    });
    const { name, share } = L.reference(problem);
    rows.push(tooltipRow("reference", percent(share), name));
    tooltip.replaceChildren(head, ...rows);
    // Right of the hairline, or left of it where there is no room.
    const room = x(point.n) + 12 + tooltip.offsetWidth < width;
    tooltip.style.left = `${$("chart").offsetLeft + x(point.n) + (room ? 12 : -12 - tooltip.offsetWidth)}px`;
    tooltip.style.top = `${$("chart").offsetTop + top}px`;
  }

  function tooltipRow(style, value, name) {
    const row = document.createElement("p");
    row.className = style;
    const key = document.createElement("span");
    key.className = "key";
    const strong = document.createElement("strong");
    strong.textContent = value;
    const words = document.createElement("span");
    words.textContent = name;
    row.append(key, strong, words);
    return row;
  }

  /* The history point closest to a horizontal position, measured on the logarithmic axis. */
  function nearest(position) {
    let best = null;
    run.history.forEach((point, i) => {
      if (best === null || Math.abs(scale.x(point.n) - position) < Math.abs(scale.x(run.history[best].n) - position)) best = i;
    });
    return best;
  }

  function point(index) {
    pointed = index;
    drawCrosshair();
  }

  function chartKeys(event) {
    const end = run.history.length - 1;
    const now = pointed === null ? end : pointed;
    const to = { ArrowLeft: now - 1, ArrowRight: pointed === null ? end : now + 1, Home: 0, End: end }[event.key];
    if (event.key === "Escape") point(null);
    if (to === undefined || end < 0) return;
    event.preventDefault();
    point(Math.min(end, Math.max(0, to)));
  }

  /* ---------- "Try 20 more" ---------- */

  function manyButton() {
    if (manyStatus === "running") return pauseMany();
    if (manyStatus === "done") return;
    many ??= L.manyRuns({ ...settings }, PATIENTS);
    if (status === "running") pause();
    manyStatus = "running";
    manyFrame = requestAnimationFrame(manyTick);
    showMany();
  }

  function pauseMany() {
    manyStatus = "paused";
    cancelAnimationFrame(manyFrame);
    showMany();
  }

  /* A change of the settings makes the 20 runs meaningless. */
  function clearMany() {
    cancelAnimationFrame(manyFrame);
    many = null;
    manyStatus = "idle";
    showMany();
  }

  function manyTick() {
    const before = many.results.length;
    const stop = performance.now() + MANY_SLICE;
    while (!many.done && performance.now() < stop) many.step();
    if (many.done) manyStatus = "done";
    else manyFrame = requestAnimationFrame(manyTick);
    if (many.results.length === before) return;
    showMany();
    drawChart(); // a new dot can widen the percent axis of both charts
  }

  const manyWhat = () => (settings.data === "coins" ? "sets of coins" : "samples of patients");

  function manyWords() {
    const count = many ? many.count : L.MANY;
    if (manyStatus === "idle") return "";
    if (manyStatus === "running") return `Searching ${count} new ${manyWhat()}…`;
    if (manyStatus === "paused") return `Stopped after ${many.results.length} of ${count}.`;
    const mean = L.means(many.results);
    return (
      `In ${count} new ${manyWhat()} the search reported ${percent(mean.reported)} on average, ` +
      `the five teams said ${percent(mean.honest)}, the truth was ${percent(mean.truth)}.`
    );
  }

  /* The results that may be seen: without motion they appear when the work is over or stopped. */
  const manyShown = () => (!many || (still.matches && manyStatus === "running") ? [] : many.results);

  function showMany() {
    const results = manyShown();
    const button = $("many-start");
    $("many-title").textContent = settings.data === "coins" ? "Was that only this set of coins?" : "Was that only this sample?";
    $("many-about").textContent =
      `One run can mislead. This searches ${thousands(L.MANY_CANDIDATES)} candidates in each of ` +
      `${L.MANY} new ${manyWhat()}, with the seeds after ${settings.seed}.`;
    setText("many-start", { idle: "Try 20 more", running: "Stop", paused: "Continue", done: "20 more done" }[manyStatus]);
    button.setAttribute("aria-disabled", String(manyStatus === "done"));
    setText("many-count", results.length && manyStatus !== "done" ? `${results.length} of ${many.count} done` : "");
    setText("many-sentence", manyWords());
    $("strip").hidden = $("many-details").hidden = results.length === 0;
    showManyRows(results);
    drawStrip();
  }

  function showManyRows(results) {
    if ($("many-rows").children.length === results.length) return;
    $("many-rows").replaceChildren(
      ...results.map((result) => {
        const row = document.createElement("tr");
        const values = [result.seed, ...SERIES.map(({ key }) => oneDecimal(result[key]))];
        for (const value of values) row.insertCell().textContent = value;
        return row;
      }),
    );
  }

  /* ---------- the strip chart ---------- */

  /* A place for every dot that hides no other dot: up or down first, then a little aside.
     A dot never moves when later ones arrive. */
  function placeDots(positions) {
    const placed = [];
    for (const x of positions) {
      let spot;
      for (const aside of DOT_ASIDE) {
        const up = DOT_UP.find((y) => placed.every((dot) => Math.hypot(dot.x - x - aside, dot.y - y) >= DOT_GAP));
        if (up === undefined) continue;
        spot = { x: x + aside, y: up };
        break;
      }
      placed.push(spot ?? { x, y: 0 });
    }
    return placed;
  }

  function drawStrip() {
    if ($("strip").hidden) return;
    const results = manyShown();
    const width = $("strip").clientWidth - 24; // without the padding of the box
    const height = SERIES.length * ROW + 36;
    const bottom = SERIES.length * ROW;
    const [low, high] = yRange();
    const edge = Math.max(18, 2 + widthOf("100%") / 2); // half of a label at both ends
    const x = (share) => edge + ((share - low) / (high - low)) * (width - 2 * edge);
    const svg = document.createElementNS(SVG, "svg");
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("height", height);
    svg.setAttribute("aria-hidden", "true"); // the sentence and the table say the same
    for (let i = Math.round(low * 10); i <= Math.round(high * 10); i++) {
      add(svg, "line", { class: "grid", x1: x(i / 10), x2: x(i / 10), y1: 0, y2: bottom });
      add(svg, "text", { class: "tick", x: x(i / 10), y: bottom + 16, "text-anchor": "middle" }, `${i * 10}%`);
    }
    add(svg, "line", { class: "axis", x1: x(low), x2: x(high), y1: bottom, y2: bottom });
    const share = x(L.reference(problem).share);
    add(svg, "line", { class: "dashed", x1: share, x2: share, y1: 0, y2: bottom });
    add(svg, "text", { class: "tick", x: width / 2, y: bottom + 33, "text-anchor": "middle" },
      `dashed line: ${referenceWords()}`);
    SERIES.forEach((series, row) => drawRow(svg, series, row * ROW, x, results));
    $("strip").replaceChildren(svg);
  }

  function drawRow(svg, { key, name, style }, top, x, results) {
    const middle = top + 66;
    const done = manyStatus === "done";
    const mean = done ? L.means(results)[key] : 0;
    add(svg, "rect", { class: `stroke ${style ?? key}`, x: 2, y: top + 9, width: 12, height: 3 });
    add(svg, "text", { class: "name", x: 20, y: top + 15 }, done ? `${name}, mean ${percent(mean)}` : name);
    if (done) {
      // The line goes behind the dots; the small triangle above them stays visible.
      add(svg, "line", { class: "mean", x1: x(mean), x2: x(mean), y1: middle - 36, y2: middle + 36 });
      add(svg, "path", { class: "mean-head", d: `M${x(mean) - 5} ${middle - 42}h10l-5 7z` });
    }
    placeDots(results.map((result) => x(result[key]))).forEach((dot, i) => {
      const mark = add(svg, "circle", { class: `dot ${style ?? key}`, "data-row": key, cx: dot.x, cy: middle + dot.y, r: 4 });
      add(mark, "title", {}, `seed ${results[i].seed}: ${name} ${oneDecimal(results[i][key])}`);
    });
  }

  /* ---------- everything on screen ---------- */

  function show() {
    // Without motion the numbers and lines appear once, when the run is over.
    const hidden = still.matches && status === "running";
    const now = run.count && !hidden ? run.scores() : null;
    showNumbers(now);
    setText("counter", run.count ? `${thousands(run.count)} of ${thousands(L.END)} candidates` : "Not started");
    setText("start", { ready: "Start", running: "Pause", paused: "Continue", done: "Start again" }[status]);
    setText("final", finalWords(now));
    setText("final-range", finalRange(now));
    setText("vote", status === "done"
      ? `If the five team winners vote together, they are right in ${percent(now.vote)} of ${newPatients()}.`
      : "");
    if (hidden) return;
    showTiles();
    showTable();
    drawChart();
  }

  function begin() {
    makeTiles();
    $("start").addEventListener("click", () => {
      if (status === "running") pause();
      else if (status === "done") reset(true);
      else start();
    });
    $("many-start").addEventListener("click", manyButton);
    $("again").addEventListener("click", () => {
      settings.seed = L.nextSeed(settings.seed);
      clearMany();
      writeAddress();
      reset(true);
    });
    for (const name of Object.keys(CHOICES)) {
      $(name).addEventListener("change", (event) => {
        settings[name] = name === "patients" ? Number(event.target.value) : event.target.value;
        writeAddress();
        clearMany();
        reset(status !== "ready");
      });
    }
    $("chart").addEventListener("pointermove", (event) => {
      point(nearest(event.clientX - $("chart").getBoundingClientRect().left));
    });
    $("chart").addEventListener("pointerleave", () => point(null));
    $("chart").addEventListener("keydown", chartKeys);
    $("chart").addEventListener("blur", () => point(null));
    addEventListener("hashchange", () => {
      settings = readAddress();
      clearMany();
      reset(false);
    });
    addEventListener("resize", () => {
      drawChart();
      drawStrip();
    });
    document.addEventListener("visibilitychange", visibility);
    settings = readAddress();
    reset(false);
    showMany();
  }

  begin();
})();
