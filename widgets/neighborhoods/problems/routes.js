// Lines of a tour for both routing problems, created in December 2026.
/** The connections of a closed tour. */
export const edgesOf = (tour) =>
  tour.length < 2 ? [] : tour.map((a, i) => [a, tour[(i + 1) % tour.length]]);

export function edge(places, a, b, shade, home) {
  const [[x1, y1], [x2, y2]] = [places[a], places[b]];
  return {
    // Both directions are the same line; a round trip to one place has two.
    key: `edge-${Math.min(a, b)}-${Math.max(a, b)}`,
    tag: "line",
    attrs: { x1, y1, x2, y2, class: "edge", style: `stroke: ${shade}` },
    items: [a, b].filter((place) => place !== home),
    at: [(x1 + x2) / 2, (y1 + y2) / 2],
  };
}
