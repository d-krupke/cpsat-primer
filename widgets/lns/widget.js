// A large neighborhood search that readers do by hand, created in December 2026.
//
// `move.js` is the code that CP-SAT runs for every click. `search.js` knows the
// tour, `map.js` draws it, `tour.js` calculates; this file connects them.
import { CodeRunner } from "../cpsat/client.js";
import { createEditor } from "../cpsat/editor.js";
import { duration, element } from "../cpsat/html.js";
import { loadStyle } from "../cpsat/style.js";
import { createSwitch } from "../cpsat/switch.js";
import { createFieldIn } from "../instances/field.js";
import { CAPITALS } from "./capitals.js";
import { formatCities, randomProblem, readCities } from "./cities.js";
import { createMap } from "./map.js";
import { Search } from "./search.js";
import {
  cityTowards,
  greedyTour,
  nearestCities,
  randomNumbers,
  randomTour,
} from "./tour.js";
import { format, SIZES, VIEW } from "./view.js";

const CITIES = 80;
const SEED = 7; // everybody starts with the same map
const MESSY = 150; // more cities in a random order are only a mess
const PAUSE = 160; // milliseconds to see what the next automatic move changes

const pause = (time) => new Promise((resolve) => setTimeout(resolve, time));

export async function mount(root) {
  const [response, editor] = await Promise.all([
    fetch(new URL("move.js", import.meta.url)),
    createEditor("Code of a move", () => search.retry()),
    loadStyle(new URL("widget.css", import.meta.url)),
  ]);
  if (!response.ok) throw new Error("move.js is missing");
  const original = (await response.text()).trimEnd();
  const view = element("div", "lns", VIEW);
  const find = (selector) => view.querySelector(selector);
  const button = (name) => find(`button[name=${name}]`);
  const [svg, slider] = [find("svg"), find("input")];
  const [status, output] = [find(".lns-status"), find(".lns-output")];
  find(".lns-code > p").after(editor.element);
  editor.code = original;
  root.append(view);

  const map = createMap(svg);
  const runner = new CodeRunner();
  const automatic = createSwitch(button("auto"));
  let problem; // of `cities.js`
  let firstTour;
  let search;
  let isBusy = false;
  let warm; // whether the solver is ready, as a promise
  let isLoaded = false;
  let pointed; // the city whose neighborhood is marked
  let waiting; // the city of a click during a move

  /** Cities that are not from the reader. */
  function showRandomCities(seed) {
    const numbers = randomNumbers(seed);
    problem = randomProblem(CITIES, numbers);
    firstTour = randomTour(CITIES, numbers);
    field.show(formatCities(problem));
    restart();
  }

  function useCities({ notes, ...ownProblem }, source) {
    problem = ownProblem;
    const count = problem.cities.length;
    const isMessy = count > MESSY;
    firstTour = isMessy
      ? greedyTour(problem.cities)
      : randomTour(count, randomNumbers(SEED));
    restart();
    const sentences = [...notes];
    if (source)
      sentences.unshift(`Opened ${source} with ${format(count)} cities.`);
    if (isMessy)
      sentences.push(
        "As there are many, the tour always went to the nearest city.",
      );
    status.textContent = sentences.join(" ");
  }

  function restart() {
    stop();
    const { cities, at, names } = problem;
    search = new Search(runner, cities, firstTour, slider.valueAsNumber);
    map.reset(at, firstTour, names);
    point(undefined);
    status.textContent = "";
    showNumbers();
  }

  /** Nothing of a stopped move may arrive later. */
  function stop() {
    setAutomatic(false);
    waiting = undefined;
    if (isBusy) {
      runner.stop();
      [warm, isLoaded] = [undefined, false];
    }
    isBusy = false;
    svg.classList.remove("solving");
  }

  function warmUp() {
    // If this fails, the move itself will tell why.
    warm ??= search.rehearse(original).catch(() => {});
    return warm;
  }

  /** `isInterrupted` if it ends because of something else the reader does. */
  function setAutomatic(value, isInterrupted = false) {
    // Nobody wants to hear about several moves a second.
    status.setAttribute("aria-live", value ? "off" : "polite");
    return automatic.turn(value, { isInterrupted });
  }

  function showNumbers() {
    const { start, length, moves } = search;
    const share = Math.round(100 * (1 - length / start));
    const numbers = { length: format(length), saved: `${share} %`, moves };
    for (const [name, value] of Object.entries(numbers))
      find(`[data-number=${name}]`).textContent = value;
    find("output").textContent = search.size;
  }

  function point(city) {
    pointed = city;
    map.mark(city === undefined ? [] : search.neighborhood(city), city);
  }

  function describe({ saved, isBest, isImpossible, seconds }) {
    if (saved > 0) {
      const time = `CP-SAT needed ${duration(seconds)}.`;
      return `${format(saved)} shorter. ${time}`;
    }
    if (saved < 0) return `${format(-saved)} longer, because of your changes.`;
    if (isImpossible)
      return "The model has no solution, because of your changes.";
    if (!search.isStuck)
      return isBest
        ? "These cities are already connected in the best way. Try others."
        : "CP-SAT found nothing shorter in time. Try fewer cities per move.";
    if (!search.isProven)
      return `With ${search.size} cities per move, CP-SAT found nothing shorter
        around any city, but it did not always finish in time. Try fewer cities
        per move.`;
    const stuck = `With ${search.size} cities per move, there is nothing shorter around
      any city. The tour is a local optimum.`;
    return search.size < Math.min(SIZES.max, search.cities.length)
      ? `${stuck} More cities per move may help.`
      : stuck;
  }

  /** One move around a city; returns whether it worked. */
  async function improve(city) {
    const current = search;
    const free = search.neighborhood(city);
    isBusy = true;
    point(city);
    if (!isLoaded) status.textContent = "Loading the solver…";
    // Without a click, only show moves that change something.
    const isShown = !automatic.isOn;
    if (isShown) map.destroy(free);
    svg.classList.add("solving");
    try {
      await warmUp();
      if (current !== search) return false;
      const result = await current.improve(city, editor.code);
      if (current !== search) return false;
      isLoaded = true;
      output.textContent = result.printed.join("\n");
      output.hidden = !output.textContent;
      status.textContent = describe(result);
      showNumbers();
      isBusy = false; // the next click need not wait for the animation
      svg.classList.remove("solving");
      if (!isShown && result.saved) map.destroy(free);
      const change = map.build(
        search.tour,
        isShown || result.saved ? free : [],
      );
      point(pointed);
      await change;
      return true;
    } catch (error) {
      if (current === search) {
        isBusy = false;
        svg.classList.remove("solving");
        map.build(search.tour, free);
        const isStopped = error.name === "AbortError";
        status.textContent = isStopped
          ? ""
          : `The move did not work: ${error.message}`;
      }
      return false;
    } finally {
      if (current === search && !isBusy) next();
    }
  }

  function next() {
    const city = waiting;
    waiting = undefined;
    if (city !== undefined) improve(city);
  }

  /** What a reader asks for. While a move is calculated, the last one waits. */
  function choose(city) {
    setAutomatic(false, true);
    if (isBusy) waiting = city;
    else improve(city);
  }

  async function runAutomatically() {
    const goesOn = setAutomatic(true);
    const current = search;
    while (goesOn() && current === search && !search.isStuck) {
      const city = search.suggest();
      if (isBusy) await pause(PAUSE);
      else {
        point(city);
        await pause(PAUSE);
        if (!goesOn() || current !== search) return;
        if (!(await improve(city))) break;
      }
    }
    if (current === search && goesOn()) {
      setAutomatic(false);
      point(undefined);
    }
  }

  const cityAt = (event) => nearestCities(problem.at, map.locate(event), 1)[0];
  for (const type of ["pointermove", "pointerdown", "focus"])
    svg.addEventListener(type, warmUp, { once: true });
  svg.addEventListener("pointermove", (event) => {
    if (!automatic.isOn && event.pointerType !== "touch") point(cityAt(event));
  });
  svg.addEventListener("pointerleave", () => {
    if (!automatic.isOn) point(undefined);
  });
  svg.addEventListener("click", (event) => choose(cityAt(event)));
  svg.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.altKey || event.metaKey) return;
    if (event.key.startsWith("Arrow")) {
      setAutomatic(false, true);
      const from = pointed ?? 0;
      point(cityTowards(problem.at, from, event.key));
    } else if (event.key === " " || event.key === "Enter") {
      choose(pointed ?? 0);
    } else return;
    event.preventDefault(); // scrolling
  });
  svg.addEventListener("blur", () => {
    if (!automatic.isOn) point(undefined);
  });

  button("auto").addEventListener("click", () => {
    if (automatic.isOn) setAutomatic(false);
    else if (search.isStuck) status.textContent = describe({ saved: 0 });
    else runAutomatically();
  });
  button("restart").addEventListener("click", restart);
  button("random").addEventListener("click", () =>
    showRandomCities(Math.floor(Math.random() * 1e9)),
  );
  button("capitals").addEventListener("click", () => field.load(CAPITALS));
  button("reset").addEventListener("click", () => {
    editor.code = original;
    search.retry();
  });
  slider.addEventListener("input", () => {
    search.resize(slider.valueAsNumber);
    point(pointed);
    showNumbers();
  });
  const field = createFieldIn(view, {
    read: readCities,
    use: useCities,
    otherwise: "Until this is fixed, the map keeps the previous cities.",
  });
  showRandomCities(SEED);
}
