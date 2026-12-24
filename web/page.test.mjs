// The real page in a headless Chrome, Chromium or Edge, driven over the DevTools protocol.
// Run with: node --test web/page.test.mjs (BROWSER_PATH picks the browser).
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, beforeEach, describe, test } from "node:test";

const require = createRequire(import.meta.url);
const L = require("./luck.js");
require("./patients.js");
const PATIENTS = globalThis.PATIENTS;

const PAGE = new URL("./index.html", import.meta.url).href;
const FOLDER = new URL("./", import.meta.url).href;
const { env, platform } = process;
const windows = ["Google/Chrome/Application/chrome", "Chromium/Application/chrome", "Microsoft/Edge/Application/msedge"]
  .flatMap((app) => [env.ProgramFiles, env["ProgramFiles(x86)"], env.LOCALAPPDATA].map((root) => root && join(root, `${app}.exe`)));
const mac = ["Google Chrome", "Chromium", "Microsoft Edge"].map((name) => `/Applications/${name}.app/Contents/MacOS/${name}`);
const linux = ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge"]
  .flatMap((name) => [`/usr/bin/${name}`, `/snap/bin/${name}`]);
const usual = platform === "win32" ? windows : platform === "darwin" ? mac : linux;
const browser = [env.BROWSER_PATH, ...usual].find((path) => path && existsSync(path));
const missing = "no Chrome, Chromium or Edge found; set BROWSER_PATH";
if (!browser && env.CI) test("a browser is installed", () => assert.fail(missing));

/* ---------- the browser ---------- */

let child, socket, profile, session;
let lastId = 0;
const pending = new Map();
const errors = [];
const requests = [];
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

function send(method, params = {}) {
  socket.send(JSON.stringify({ id: ++lastId, method, params, sessionId: session }));
  return new Promise((resolve, reject) => pending.set(lastId, { resolve, reject }));
}

function receive({ data }) {
  const { id, result, error, method, params } = JSON.parse(data);
  if (id) {
    const call = pending.get(id);
    pending.delete(id);
    error ? call.reject(new Error(error.message)) : call.resolve(result);
  } else if (method === "Runtime.exceptionThrown") errors.push(params.exceptionDetails.exception?.description);
  else if (method === "Runtime.consoleAPICalled" && ["error", "warning", "assert"].includes(params.type)) errors.push(JSON.stringify(params.args));
  else if (method === "Log.entryAdded" && params.entry.level === "error") errors.push(params.entry.text);
  else if (method === "Network.requestWillBeSent") requests.push(params.request.url);
}

async function open() {
  profile = mkdtempSync(join(tmpdir(), "luck-page-"));
  const flags = ["--headless=new", "--disable-gpu", "--no-first-run", "--remote-debugging-port=0", `--user-data-dir=${profile}`];
  if (env.CI) flags.push("--no-sandbox");
  child = spawn(browser, [...flags, "about:blank"], { stdio: "ignore" });
  const portFile = join(profile, "DevToolsActivePort");
  let lines = [];
  // Up to a minute: on a fresh computer the first start of a browser can be very slow.
  for (let i = 0; i < 1200 && lines.length < 2; i++) {
    await sleep(50);
    if (existsSync(portFile)) lines = readFileSync(portFile, "utf8").trim().split("\n");
  }
  assert.equal(lines.length, 2, `the browser did not start (exit code ${child.exitCode})`);
  socket = new WebSocket(`ws://127.0.0.1:${lines[0]}${lines[1]}`);
  await new Promise((resolve, reject) => Object.assign(socket, { onopen: resolve, onerror: reject, onmessage: receive }));
  const { targetId } = await send("Target.createTarget", { url: "about:blank" });
  session = (await send("Target.attachToTarget", { targetId, flatten: true })).sessionId;
  for (const domain of ["Runtime", "Log", "Network", "Page"]) await send(`${domain}.enable`);
}

async function close() {
  const exited = child && child.exitCode === null ? new Promise((done) => child.once("exit", done)) : null;
  if (socket?.readyState === WebSocket.OPEN) {
    session = undefined;
    send("Browser.close").catch(() => {});
  } else child?.kill();
  const timer = setTimeout(() => child?.kill(), 5000);
  await exited;
  clearTimeout(timer);
  socket?.close();
  if (profile) rmSync(profile, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
}

/* ---------- what a visitor does and sees ---------- */

async function run(expression) {
  const { result, exceptionDetails } = await send("Runtime.evaluate", { expression, returnByValue: true });
  if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
  return result.value;
}
async function until(expression, what = expression) {
  for (const end = Date.now() + 30000; Date.now() < end; await sleep(20)) if (await run(expression)) return;
  assert.fail(`timed out waiting for ${what}`);
}
async function view(width, motion = "no-preference", scheme = "light") {
  await send("Emulation.setDeviceMetricsOverride", { width, height: 900, deviceScaleFactor: 1, mobile: width < 700 });
  const features = [{ name: "prefers-reduced-motion", value: motion }, { name: "prefers-color-scheme", value: scheme }];
  await send("Emulation.setEmulatedMedia", { features });
}
async function go(hash = "") {
  await send("Page.navigate", { url: "about:blank" });
  await send("Page.navigate", { url: PAGE + hash });
  await until(`location.href.startsWith("file:") && document.readyState === "complete"`);
}
const centre = (selector) => run(`{ const node = document.querySelector('${selector}'); node.scrollIntoView({ block: "center" });
  const box = node.getBoundingClientRect(); ({ x: box.x + box.width / 2, y: box.y + box.height / 2, left: box.x, width: box.width }) }`);
async function click(selector) {
  const { x, y } = await centre(selector);
  for (const type of ["mousePressed", "mouseReleased"]) await send("Input.dispatchMouseEvent", { type, x, y, button: "left", clickCount: 1 });
}
async function press(key, code) {
  const event = { key, windowsVirtualKeyCode: code };
  await send("Input.dispatchKeyEvent", { ...event, type: "keyDown", text: key === "Enter" ? "\r" : undefined });
  await send("Input.dispatchKeyEvent", { ...event, type: "keyUp" });
}
const text = (id) => run(`document.getElementById("${id}").checkVisibility() ? document.getElementById("${id}").textContent : ""`);
const choose = (id, value) => run(`{ const s = document.getElementById("${id}"); s.value = "${value}"; s.dispatchEvent(new Event("change")); }`);
const numbers = async () => [await text("reported"), await text("honest"), await text("truth")];
const dots = () => run(`["reported", "honest", "truth"].map((row) => document.querySelectorAll('#strip circle[data-row="' + row + '"]').length)`);
const finished = () => run(`document.getElementById("many-rows").children.length`);
const hideTab = (hidden) => run(`Object.defineProperty(document, "hidden", { value: ${hidden}, configurable: true });
  document.dispatchEvent(new Event("visibilitychange"))`);

/* ---------- what luck.js says it should be ---------- */

const percent = (share) => `${Math.round(100 * share)}%`;
const DEFAULT = { seed: 10, data: "coins", patients: 150, search: "genetic" };

function expected(settings, candidates) {
  const problem = L.makeProblem(settings, PATIENTS);
  const search = L.createRun(problem, { seed: settings.seed, method: settings.search });
  search.advance(candidates);
  return { problem, scores: search.scores() };
}

function expectedMany(settings) {
  const many = L.manyRuns(settings, PATIENTS);
  while (!many.done) many.step();
  return many.results;
}

function sentence(results, what) {
  const mean = L.means(results);
  return `In 20 new ${what} the search reported ${percent(mean.reported)} on average, ` +
    `the five teams said ${percent(mean.honest)}, the truth was ${percent(mean.truth)}.`;
}

describe("the page in a browser", { skip: browser ? false : missing, timeout: 180000 }, () => {
  before(open);
  // A test that failed must not leave its screen to the next one.
  beforeEach(() => view(1200));
  after(close);

  test("first view: seed 10, nothing started, only its own files", async () => {
    await go();
    assert.equal(await text("seed"), "Seed 10.");
    assert.equal(await text("start"), "Start");
    assert.deepEqual(await numbers(), ["–", "–", "–"]);
    assert.equal(await text("reference-name"), "guessing 50%");
    assert.equal(await text("many-title"), "Was that only this set of coins?");
    assert.equal(await text("many-start"), "Try 20 more");
    assert.equal(await text("strip"), "");
    assert.ok(requests.length >= 4, "no requests were seen");
    assert.deepEqual(requests.filter((url) => !url.startsWith(FOLDER) && !url.startsWith("data:") && url !== "about:blank"), []);
    assert.deepEqual(errors, []);
  });

  test("Start and Pause, and the numbers agree with luck.js", async () => {
    await go();
    await click("#start");
    await until(`parseInt(document.getElementById("counter").textContent.replace(",", "")) >= 500`);
    assert.equal(await text("start"), "Pause");
    await click("#start");
    assert.equal(await text("start"), "Continue");
    const counter = await text("counter");
    await sleep(300);
    assert.equal(await text("counter"), counter, "it did not pause");
    const { scores } = expected(DEFAULT, Number(counter.split(" ")[0].replaceAll(",", "")));
    assert.deepEqual(await numbers(), [percent(scores.reported), percent(scores.honest), percent(scores.truth)]);
    assert.match(await text("reported-range"), /^95% interval \d+ to \d+%, from 150 patients$/);
  });

  test("with reduced motion the whole run is there, with its words", async () => {
    await view(1200, "reduce");
    await go();
    await until(`document.getElementById("start").textContent === "Start again"`, "the end of the run");
    const { scores } = expected(DEFAULT, L.END);
    assert.deepEqual(await numbers(), [percent(scores.reported), percent(scores.honest), percent(scores.truth)]);
    assert.equal(await text("final"),
      `After 100,000 candidates the search reports ${percent(scores.reported)}. ` +
      `On 10,000 new patients it is right ${percent(scores.truth)} of the time. ` +
      `Five blind teams, with just as many candidates in all, say ${percent(scores.honest)}.`);
    assert.match(await text("final-range"), /^The usual 95% interval around the reported score, \d+ to \d+%, does not contain/);
    assert.equal(await run(`document.getElementById("rows").children.length`), L.TABLE_AT.length);
    assert.equal(await run(`document.getElementById("table-caption").textContent`), "For comparison: guessing 50%.");
    assert.doesNotMatch(await run("document.body.textContent"), /\d %/);
  });

  test("crosshair and arrow keys read the chart", async () => {
    await go();
    await click("#start");
    await until(`document.querySelector('#chart path[data-series="reported"]').getAttribute("d").split("L").length > 30`);
    await click("#start");
    const box = await centre("#chart");
    await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: box.left + 45, y: box.y });
    await until(`!document.getElementById("tooltip").hidden`);
    assert.match(await text("tooltip"), /^10 candidates\d+\.\d%reported.*five teams.*truth50%guessing$/);
    await run(`document.getElementById("chart").focus()`);
    await press("End", 35);
    const end = await text("tooltip");
    await press("ArrowLeft", 37);
    assert.notEqual(await text("tooltip"), end);
    await press("Home", 36);
    assert.match(await text("tooltip"), /^10 candidates/);
    await press("Escape", 27);
    assert.equal(await text("tooltip"), "");
  });

  test("New coins takes the next seed, a setting is kept in the address", async () => {
    await go();
    await click("#again");
    assert.equal(await text("seed"), "Seed 11.");
    assert.match(await run("location.hash"), /seed=11/);
    assert.equal(await text("start"), "Pause");
    await choose("patients", "50");
    assert.equal(await run("location.hash"), "#seed=11&data=coins&patients=50&search=genetic");
    await go("#seed=4&data=real&patients=400&search=random");
    assert.equal(await text("seed"), "Seed 4.");
    assert.equal(await run(`["data", "patients", "search"].map((id) => document.getElementById(id).value).join()`), "real,400,random");
    await go("#seed=-3&patients=7&data=dice");
    assert.equal(await text("seed"), "Seed 10.");
  });

  test("real patients: their own words", async () => {
    await go();
    await choose("data", "real");
    const { share, name } = L.reference(L.makeProblem({ ...DEFAULT, data: "real" }, PATIENTS));
    assert.equal(await text("reference-name"), `${name} ${percent(share)}`);
    assert.equal(await text("reference-name"), "always 'benign' 63%");
    assert.equal(await run(`document.getElementById("table-caption").textContent`), "For comparison: always 'benign' 63%.");
    assert.equal(await text("again"), "New sample");
    assert.equal(await text("many-title"), "Was that only this sample?");
    assert.match(await run(`document.querySelector("#chart svg").textContent`), /always 'benign' 63%/);
  });

  test("Try 20 more: 20 dots in each row, apart from each other, and the sentence", async () => {
    await go();
    await click("#many-start");
    assert.equal(await text("many-start"), "Stop");
    assert.match(await text("many-sentence"), /^Searching 20 new sets of coins/);
    await until(`document.getElementById("many-rows").children.length >= 1`);
    assert.ok((await finished()) < 20, "all runs came in one piece");
    await until(`document.getElementById("many-start").textContent === "20 more done"`, "the 20 runs");
    assert.deepEqual(await dots(), [20, 20, 20]);
    const results = expectedMany(DEFAULT);
    assert.equal(await text("many-sentence"), sentence(results, "sets of coins"));
    const table = await run(`[...document.getElementById("many-rows").rows].map((row) => row.cells[0].textContent + " " + row.cells[1].textContent)`);
    assert.deepEqual(table, results.map((r) => `${r.seed} ${(100 * r.reported).toFixed(1)}%`));
    const closest = await run(`Math.min(...["reported", "honest", "truth"].map((row) => {
      const at = [...document.querySelectorAll('#strip circle[data-row="' + row + '"]')].map((c) => [c.cx.baseVal.value, c.cy.baseVal.value]);
      return Math.min(...at.flatMap((a, i) => at.slice(i + 1).map((b) => Math.hypot(a[0] - b[0], a[1] - b[1]))));
    }))`);
    assert.ok(closest > 7.99, `two dots are ${closest} pixels apart`);
    assert.equal(await run(`document.querySelectorAll("#strip .mean").length`), 3);
    assert.match(await run(`document.querySelector("#strip circle title").textContent`), /^seed 11: reported \d+\.\d%$/);
    await choose("search", "random");
    assert.equal(await text("strip"), "", "a new setting did not clear the runs");
    assert.equal(await text("many-start"), "Try 20 more");
    assert.equal(await text("many-sentence"), "");
  });

  test("Stop, a hidden tab, and never two searches at once", async () => {
    await go();
    await click("#many-start");
    await until(`document.getElementById("many-rows").children.length >= 1`);
    await click("#many-start");
    assert.equal(await text("many-start"), "Continue");
    const stopped = await finished();
    await sleep(700);
    assert.equal(await finished(), stopped, "Stop did not stop");
    assert.equal(await text("many-sentence"), `Stopped after ${stopped} of 20.`);
    await click("#many-start");
    await hideTab(true);
    const hidden = await finished();
    await sleep(700);
    assert.equal(await finished(), hidden, "it worked in a hidden tab");
    await hideTab(false);
    await until(`document.getElementById("many-rows").children.length > ${hidden}`, "work after the tab is seen again");
    await click("#start");
    assert.equal(await text("many-start"), "Continue", "Start did not stop the 20 runs");
    assert.equal(await text("start"), "Pause");
    await click("#many-start");
    assert.equal(await text("start"), "Continue", "Try 20 more did not pause the search");
  });

  test("with reduced motion the 20 runs appear finished", async () => {
    await view(1200, "reduce");
    await go("#data=real");
    await click("#many-start");
    assert.equal(await text("start"), "Continue", "the search was not paused");
    // Read both at once: the runs may end between two questions.
    const seen = () => run(`[document.getElementById("many-start").textContent, document.querySelectorAll("#strip circle").length]`);
    for (let [button, shown] = await seen(); button === "Stop"; [button, shown] = await seen()) {
      assert.equal(shown, 0, "the dots were shown one by one");
      await sleep(50);
    }
    assert.deepEqual(await dots(), [20, 20, 20]);
    assert.equal(await text("many-sentence"), sentence(expectedMany({ ...DEFAULT, data: "real" }), "samples of patients"));
  });

  test("the keyboard alone works", async () => {
    await go();
    await run(`document.getElementById("start").focus()`);
    await press("Enter", 13);
    assert.equal(await text("start"), "Pause");
    await press("Enter", 13);
    assert.equal(await text("start"), "Continue");
    await run(`document.getElementById("many-start").focus()`);
    await press("Enter", 13);
    assert.equal(await text("many-start"), "Stop");
    await press("Enter", 13);
    assert.equal(await text("many-start"), "Continue");
  });

  test("nothing scrolls sideways or leaves the charts, on a phone and in a wider font", async () => {
    for (const data of ["coins", "real"]) {
      await view(360);
      await go(`#data=${data}`);
      await click("#start");
      await click("#many-start");
      await until(`document.getElementById("many-rows").children.length >= 3`);
      await click("#many-start");
      await run(`document.querySelectorAll("details").forEach((d) => (d.open = true))`);
      // The usual font of a Linux computer is wider than that of Windows. Verdana is as wide.
      for (const font of ["", "Verdana, 'DejaVu Sans', sans-serif"]) {
        for (const width of [360, 1200]) {
          await view(width);
          await run(`document.body.style.fontFamily = "${font}"; dispatchEvent(new Event("resize"))`);
          const what = `${data}, ${width} pixels, ${font || "own font"}`;
          assert.equal(await run("innerWidth"), width);
          assert.ok((await run("document.documentElement.scrollWidth")) <= width, `${what}: too wide`);
          const outside = await run(`[...document.querySelectorAll("#chart text, #chart tspan, #strip text")]
            .filter((t) => { const a = t.getBoundingClientRect(), b = t.closest("svg").getBoundingClientRect();
              return a.right > b.right + 1 || a.left < b.left - 1; }).map((t) => t.textContent)`);
          assert.deepEqual(outside, [], what);
        }
      }
    }
  });

  test("dark mode has its own colours", async () => {
    const colours = () => run(`[getComputedStyle(document.body).backgroundColor,
      getComputedStyle(document.querySelector("#chart path.reported")).stroke,
      getComputedStyle(document.querySelector("#chart path.truth")).stroke]`);
    await go();
    assert.deepEqual(await colours(), ["rgb(249, 249, 249)", "rgb(244, 114, 48)", "rgb(37, 125, 224)"]);
    await view(1200, "no-preference", "dark");
    assert.deepEqual(await colours(), ["rgb(11, 11, 11)", "rgb(231, 102, 36)", "rgb(51, 140, 237)"]);
    await view(1200);
  });

  test("nothing went wrong on the way", () => assert.deepEqual(errors, []));
});
