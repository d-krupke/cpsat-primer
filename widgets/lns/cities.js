// The cities of the map, created in December 2026: `cities` are the coordinates to
// calculate with, `at` are the places on the map, and `names` may be missing.
import { fit, formatPlaces, readPlaces } from "../instances/places.js";
import { BORDER, HEIGHT, randomCities, WIDTH } from "./tour.js";

export const FORMAT = `One city per line, like <code>120,45</code>. With the first line
  <code>city,lat,lon</code>, you can also use real places like
  <code>Berlin,52.52,13.41</code>. Files of the TSPLIB with <code>EUC_2D</code>
  distances work, too. You can also drop a file anywhere on this example. Nothing
  leaves your browser.`;

export function randomProblem(count, random) {
  const cities = randomCities(count, random);
  return { cities, at: cities };
}

export const formatCities = ({ at }) => formatPlaces(at, HEIGHT);

/** The problem and `notes` about its distances; throws what is wrong with it. */
export function readCities(text) {
  const description = {
    what: "cities",
    example: "120,45",
    most: 1000,
    least: 5,
  };
  const { places, names, notes } = readPlaces(text, description);
  const box = [BORDER, BORDER, WIDTH - BORDER, HEIGHT - BORDER];
  return { cities: places, at: fit(places, box), names, notes };
}
