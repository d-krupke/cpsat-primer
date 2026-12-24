// The neighborhood search behind the map, created in December 2026: what the
// tour is, which moves are left to try, and how to make one with CP-SAT.
import { isTour, nearestCities, tourLength } from "./tour.js";

export class Search {
  #runner;
  #failed = new Set(); // cities without an improvement around them

  /**
   * `size` is the number of cities that a move may connect anew, and `runner` a
   * `CodeRunner`, which several searches may use one after the other.
   */
  constructor(runner, cities, tour, size) {
    this.#runner = runner;
    this.cities = cities;
    this.tour = tour;
    this.start = this.length;
    this.moves = 0;
    this.resize(size);
  }

  get length() {
    return tourLength(this.cities, this.tour);
  }

  /** Whether nothing has helped around any city since the last improvement. */
  get isStuck() {
    return this.#failed.size === this.cities.length;
  }

  resize(size) {
    this.size = size;
    this.#failed.clear();
  }

  neighborhood(center) {
    return nearestCities(this.cities, this.cities[center], this.size);
  }

  /** A random city that is still worth a try. */
  suggest(random = Math.random) {
    const left = this.cities.map((_, i) => i);
    const open = left.filter((city) => !this.#failed.has(city));
    return open[Math.floor(random() * open.length)];
  }

  /**
   * Run the code of a move around a city. Returns how much shorter the tour is
   * now, whether that is proven to be the best way, the seconds that took, and
   * what else the code has printed.
   */
  async improve(center, code) {
    const printed = [];
    const solved = await this.#run(center, code, (line) => printed.push(line));
    const before = this.length;
    this.tour = readTour(printed.pop(), this.cities.length);
    this.moves++;
    const saved = before - this.length;
    if (saved === 0) this.#failed.add(center);
    else this.#failed.clear();
    const isBest = solved?.status === "OPTIMAL";
    return { saved, isBest, seconds: solved?.wallTime ?? 0, printed };
  }

  /** Load the solver and warm it up with a move that changes nothing. */
  async rehearse(code) {
    await this.#run(0, code, () => {});
  }

  #run(center, code, onLine) {
    const { cities, tour } = this;
    const data = { cities, tour, free: this.neighborhood(center) };
    const values = Object.entries(data).map(
      ([name, value]) => `const ${name} = ${JSON.stringify(value)};`,
    );
    return this.#runner.run(`${values.join(" ")}\n${code}`, onLine);
  }
}

/** Readers may change the code, so it may print anything. */
function readTour(line, count) {
  let tour;
  try {
    tour = JSON.parse(line);
  } catch {
    // is no tour
  }
  if (isTour(tour, count)) return tour;
  throw new Error("The last line that the code prints has to be a tour.");
}
