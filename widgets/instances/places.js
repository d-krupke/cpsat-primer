// Reads places from the text or file of a reader: tables with x and y or with
// latitude and longitude, and TSPLIB files. Created in December 2026.
//
// The coordinates stay what they are, as the distances depend on them; `fit` tells
// where the places are in a picture.
import { decimal, readTable, words } from "./table.js";
import { isTsplib, readTsplib } from "./tsplib.js";

const EARTH = 6371; // kilometers
const LATITUDE = ["latitude", "lat"];
const LONGITUDE = ["longitude", "lon", "lng", "long"];
const FLAT = {
  x: { a: "x", names: ["x", "xcoord", "xcoordinate"], read: decimal(1e7) },
  y: { a: "y", names: ["y", "ycoord", "ycoordinate"], read: decimal(1e7) },
};
const GLOBE = {
  latitude: { a: "a latitude", names: LATITUDE, read: decimal(90) },
  longitude: { a: "a longitude", names: LONGITUDE, read: decimal(180) },
};
const NAME = {
  isOptional: true,
  isText: true,
  names: ["name", "city", "place", "label", "town"],
  read: words,
};

/**
 * Takes a description like `readTable`, without the columns for the coordinates.
 * Returns `places` as [x, y] with y upwards, their `names` (or undefined), the other
 * columns as `values`, the `settings`, and `notes`: sentences for the reader about
 * what the distances are. As they are whole numbers, maps that are smaller than
 * `coarse` are enlarged; `factor` tells how much.
 */
export function readPlaces(text, { columns = {}, least = 1, ...description }) {
  const read = isTsplib(text) ? fromTsplib : fromTable;
  const result = read(text, columns, description);
  if (result.places.length < least)
    throw new Error(`At least ${least} ${description.what} are necessary.`);
  if (least > 1 && size(result.places) === 0)
    throw new Error(`All ${description.what} are at the same place.`);
  return result;
}

function fromTsplib(text, columns, { what, most }) {
  const { places, settings, ...lists } = readTsplib(text);
  if (places.length > most)
    throw new Error(
      `These are ${places.length.toLocaleString(
        "en-US",
      )} ${what}, but at most ${most} are possible here.`,
    );
  const values = places.map((_, i) =>
    Object.fromEntries(
      Object.keys(columns).map((name) => [name, lists[name]?.[i]]),
    ),
  );
  return { places, values, settings, notes: [], factor: 1 };
}

function fromTable(text, columns, { coarse = 100, ...description }) {
  let isGlobe = false;
  const { items, settings } = readTable(text, {
    ...description,
    columns(header) {
      const has = (names) => names.some((name) => header?.includes(name));
      isGlobe = has(LATITUDE) && has(LONGITUDE);
      return { ...(isGlobe ? GLOBE : FLAT), name: NAME, ...columns };
    },
  });
  const { places, notes, factor } = isGlobe
    ? inMeters(project(items), coarse)
    : enlarge(
        items.map(({ x, y }) => [x, y]),
        coarse,
      );
  const names =
    items[0].name === undefined ? undefined : items.map((item) => item.name);
  return { places, names, values: items, settings, notes, factor };
}

const multiply = (places, factor) =>
  places.map((p) => p.map((v) => Math.round(v * factor * 1000) / 1000));

function inMeters(kilometers, coarse) {
  const isSmall = size(kilometers) < coarse;
  const factor = isSmall ? 1000 : 1;
  return {
    factor,
    places: multiply(kilometers, factor),
    notes: [`Distances are in ${isSmall ? "meters" : "kilometers"}.`],
  };
}

function enlarge(places, coarse) {
  const extent = size(places);
  if (extent === 0 || extent >= coarse) return { places, notes: [], factor: 1 };
  const factor = 10 ** Math.ceil(Math.log10(coarse / extent));
  const note = `Distances are whole numbers, so all coordinates are multiplied by ${factor.toLocaleString(
    "en-US",
  )}.`;
  return { places: multiply(places, factor), notes: [note], factor };
}

/**
 * Kilometers on a flat map around the middle of all places: right from there, and
 * about 3 % too long at the borders of a continent (azimuthal equidistant).
 */
function project(items) {
  const radians = (degrees) => (degrees * Math.PI) / 180;
  const middle = (name) =>
    radians(items.reduce((sum, item) => sum + item[name], 0) / items.length);
  const { sin, cos } = Math;
  const [north, east] = [middle("latitude"), middle("longitude")];
  return items.map(({ latitude, longitude }) => {
    const [up, right] = [radians(latitude), radians(longitude) - east];
    const x = cos(up) * sin(right);
    const y = cos(north) * sin(up) - sin(north) * cos(up) * cos(right);
    const z = sin(north) * sin(up) + cos(north) * cos(up) * cos(right);
    const flat = Math.hypot(x, y);
    const scale = (EARTH * Math.atan2(flat, z)) / (flat || 1);
    return [x * scale, y * scale];
  });
}

const range = (places, k) => {
  const all = places.map((p) => p[k]);
  return [Math.min(...all), Math.max(...all)];
};

/** The longer side of a map. */
export const size = (places) =>
  Math.max(...[0, 1].map((k) => range(places, k)).map(([a, b]) => b - a));

const round = (v) => Math.round(v * 10) / 10;

/**
 * Where the places are in a picture of this height. If they are from there and only
 * a few have changed, they stay where they are; others go to the box `inner`.
 */
export function putOnMap(places, box, height, inner = box) {
  const [left, top, right, bottom] = box;
  const at = places.map(([x, y]) => [round(x), round(height - y)]);
  const isInside = ([x, y]) =>
    x >= left && x <= right && y >= top && y <= bottom;
  const isLarge = 2 * size(at) >= Math.max(right - left, bottom - top);
  return isLarge && at.every(isInside) ? at : fit(places, inner);
}

/** Where the places are in a box [left, top, right, bottom], with y downwards. */
export function fit(places, [left, top, right, bottom]) {
  const [[x1, x2], [y1, y2]] = [range(places, 0), range(places, 1)];
  const scale = Math.min(
    (right - left) / (x2 - x1 || 1e-9),
    (bottom - top) / (y2 - y1 || 1e-9),
  );
  return places.map(([x, y]) => [
    round((left + right) / 2 + (x - (x1 + x2) / 2) * scale),
    round((top + bottom) / 2 - (y - (y1 + y2) / 2) * scale),
  ]);
}

/** The opposite of `readPlaces` for a picture, where y goes downwards. */
export const formatPlaces = (places, height, columns = {}) =>
  [
    ["x", "y", ...Object.keys(columns)],
    ...places.map(([x, y], i) => [
      round(x),
      round(height - y),
      ...Object.values(columns).map((values) => values[i]),
    ]),
  ]
    .map((cells) => `${cells.join()}\n`)
    .join("");

/** How much smaller dots have to be if there are more than `usual`. */
export const shrink = (count, usual) =>
  Math.max(0.3, Math.min(1, Math.sqrt(usual / count)));
