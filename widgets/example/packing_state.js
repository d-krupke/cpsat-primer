// Packing rectangles by hand without any user interface, created in December 2026.
//
// An instance is what `packing_code.js` reads. `places` has one entry for each
// rectangle: { isRotated, x, y }, without x and y while it is not packed. As in the
// code, (0, 0) is the bottom left corner of the container.
export const MAX_RECTANGLES = 60;
export const MAX_SIDE = 100;

export const isPacked = ({ x }) => x !== undefined;
export const emptyPlaces = ({ rectangles }) =>
  rectangles.map(() => ({ isRotated: false }));

export const sizeOf = ({ width, height }, { isRotated }) =>
  isRotated ? { width: height, height: width } : { width, height };

/** The packing that CP-SAT has found, or `undefined` if it has other rectangles. */
export function placesOf({ rectangles }, boxes) {
  if (boxes.length !== rectangles.length) return;
  const places = boxes.map(({ x, y, width, height, isPacked }, i) => {
    if (!isPacked) return { isRotated: false };
    return [false, true]
      .map((isRotated) => ({ isRotated, x, y }))
      .find((place) => {
        const size = sizeOf(rectangles[i], place);
        return size.width === width && size.height === height;
      });
  });
  return places.includes(undefined) ? undefined : places;
}

function isInside({ container }, size, { x, y }) {
  const { width, height } = container;
  return (
    x >= 0 && y >= 0 && x + size.width <= width && y + size.height <= height
  );
}

/** The next place to (x, y) in the container; `undefined` if it is too large. */
export function placeAt({ rectangles, container }, i, place, { x, y }) {
  const { width, height } = sizeOf(rectangles[i], place);
  if (width > container.width || height > container.height) return;
  const within = (at, most) => Math.min(Math.max(0, Math.round(at)), most);
  return {
    ...place,
    x: within(x, container.width - width),
    y: within(y, container.height - height),
  };
}

/** Turned by 90 degrees at its corner; `undefined` if it does not fit then. */
export function turn(instance, i, place) {
  const turned = { ...place, isRotated: !place.isRotated };
  return isPacked(place) ? placeAt(instance, i, turned, place) : turned;
}

/** After a change of the instance: what is not allowed any more gets unpacked. */
export const keepAllowed = (instance, places) =>
  places.map((place, i) => {
    if (place.isRotated && !instance.mayRotate) return { isRotated: false };
    const size = sizeOf(instance.rectangles[i], place);
    const isFine = !isPacked(place) || isInside(instance, size, place);
    return isFine ? place : { isRotated: false };
  });

function doOverlap([a, sizeA], [b, sizeB]) {
  return (
    a.x < b.x + sizeB.width &&
    b.x < a.x + sizeA.width &&
    a.y < b.y + sizeB.height &&
    b.y < a.y + sizeA.height
  );
}

/** The numbers of all packed rectangles that overlap another one. */
export function findOverlaps({ rectangles }, places) {
  const all = places.map((place, i) => [place, sizeOf(rectangles[i], place)]);
  const clash = (i, j) =>
    i !== j &&
    isPacked(places[i]) &&
    isPacked(places[j]) &&
    doOverlap(all[i], all[j]);
  return new Set(
    [...places.keys()].filter((i) => all.some((_, j) => clash(i, j))),
  );
}

/** The lowest free place, further left first; `undefined` if there is none. */
export function findFree(instance, places, i) {
  const { container, mayRotate } = instance;
  const others = places
    .map((place, j) => [place, sizeOf(instance.rectangles[j], place)])
    .filter(([place], j) => j !== i && isPacked(place));
  const { isRotated } = places[i];
  const ways = mayRotate ? [isRotated, !isRotated] : [isRotated];
  for (const isRotated of ways) {
    const size = sizeOf(instance.rectangles[i], { isRotated });
    for (let y = 0; y + size.height <= container.height; y++)
      for (let x = 0; x + size.width <= container.width; x++) {
        const place = { isRotated, x, y };
        if (!others.some((other) => doOverlap(other, [place, size])))
          return place;
      }
  }
}

export const packedCount = (places) => places.filter(isPacked).length;
export const packedValue = ({ rectangles }, places) =>
  rectangles.reduce(
    (sum, { value }, i) => sum + (isPacked(places[i]) ? value : 0),
    0,
  );
