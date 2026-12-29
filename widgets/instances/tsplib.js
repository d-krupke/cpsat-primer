// Reads the files of TSPLIB (.tsp), CVRPLIB (.vrp), and OPLib (.oplib), the usual
// benchmarks for tours. Created in December 2026 for `places.js`.
import { decimal, integer } from "./table.js";

// What a line in these sections has after the number of its place.
const SECTIONS = {
  NODE_COORD_SECTION: { key: "places", count: 2, read: decimal(1e7) },
  DEMAND_SECTION: { key: "demand", count: 1, read: integer(1e6) },
  NODE_SCORE_SECTION: { key: "prize", count: 1, read: integer(1e6) },
};
const NUMBERS = { CAPACITY: "capacity", COST_LIMIT: "length" };

export const isTsplib = (text) =>
  /^\s*(NODE_COORD_SECTION|EDGE_WEIGHT_TYPE|DIMENSION)\b/m.test(text);

/** `{ places, demand?, prize?, settings }`; the depot is the first place. */
export function readTsplib(text) {
  const found = {}; // key -> number of the place -> values
  const settings = {};
  let section;
  let depot;
  text.split(/\r\n|\r|\n/).forEach((raw, i) => {
    const content = raw.trim();
    const where = `Line ${i + 1}: the`;
    const [, keyword, value = ""] =
      content.match(/^([A-Z_]+)\s*(?::\s*(.*))?$/) ?? [];
    if (keyword) {
      section = keyword;
      if (keyword === "EDGE_WEIGHT_TYPE" && value !== "EUC_2D")
        throw new Error(
          `${where} distances are of the type ${value}, but this example only knows EUC_2D.`,
        );
      if (NUMBERS[keyword])
        settings[NUMBERS[keyword]] = integer(1e9)(value, `${where} ${keyword}`);
      return;
    }
    const cells = content.split(/\s+/);
    if (section === "DEPOT_SECTION" && depot === undefined) depot = cells[0];
    const reading = SECTIONS[section];
    if (!reading || !content) return;
    found[reading.key] ??= new Map();
    found[reading.key].set(
      cells[0],
      Array.from({ length: reading.count }, (_, k) =>
        reading.read(
          cells[k + 1] ?? "",
          `${where} ${k ? "third" : "second"} number`,
        ),
      ),
    );
  });
  if (!found.places)
    throw new Error("This file has no coordinates (NODE_COORD_SECTION).");
  const ids = [...found.places.keys()];
  if (found.places.has(depot))
    ids.unshift(...ids.splice(ids.indexOf(depot), 1));
  const read = (key) =>
    found[key] && ids.map((id) => found[key].get(id)?.[0] ?? 0);
  return {
    places: ids.map((id) => found.places.get(id)),
    demand: read("demand"),
    prize: read("prize"),
    settings,
  };
}
