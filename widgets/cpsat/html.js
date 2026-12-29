// Small helpers for the page around CP-SAT, created in December 2026.
export function element(name, className, html = "") {
  const created = document.createElement(name);
  created.className = className;
  created.innerHTML = html;
  return created;
}

export const duration = (seconds) =>
  seconds < 1
    ? `${Math.max(1, Math.round(seconds * 1000))} ms`
    : `${seconds.toFixed(1)} s`;

/** Append to a scrollable text and follow it, unless the reader has scrolled back. */
export function appendLog(output, text) {
  const end = output.scrollHeight - output.clientHeight;
  const isFollowed = end - output.scrollTop < 4;
  output.append(text);
  if (isFollowed) output.scrollTop = output.scrollHeight;
}
