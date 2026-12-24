// Behaviour of the primer's website, created in December 2026: theme, menu,
// copy buttons, current section, search, and starting widgets.
// Everything on a page is readable without this file.

const root = document.documentElement;

const themeButtons = document.querySelectorAll("[data-toggle-theme]");
const labelTheme = () => {
  const label = root.dataset.theme === "dark" ? "Light mode" : "Dark mode";
  themeButtons.forEach((button) => (button.textContent = label));
};
themeButtons.forEach((button) =>
  button.addEventListener("click", () => {
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    localStorage.setItem("theme", root.dataset.theme);
    labelTheme();
  }),
);
labelTheme();

const menu = document.querySelector(".menu-toggle");
menu?.addEventListener("click", () => {
  const open = document.querySelector(".spine").classList.toggle("open");
  menu.setAttribute("aria-expanded", String(open));
});

for (const listing of document.querySelectorAll(".listing:not(.output)")) {
  const button = document.createElement("button");
  button.className = "copy";
  button.textContent = "Copy";
  button.addEventListener("click", async () => {
    // Both parts if the full code is unfolded, see `full-code.js`.
    const parts = [...listing.querySelectorAll("pre")].map((e) => e.innerText);
    await navigator.clipboard.writeText(parts.join("\n"));
    button.textContent = "Copied";
    setTimeout(() => (button.textContent = "Copy"), 1500);
  });
  listing.append(button);
}

// A formula in the text that is wider than a small screen scrolls on its own.
for (const formula of document.querySelectorAll("p .katex, li .katex")) {
  const room = formula.closest("p, li").getBoundingClientRect().right;
  if (formula.getBoundingClientRect().right > room + 1)
    formula.classList.add("wide");
}

// Mark the section being read: the last one whose heading has passed the top.
const entries = [...document.querySelectorAll(".on-page a")].map((link) => ({
  link,
  heading: document.getElementById(decodeURIComponent(link.hash.slice(1))),
}));
const markCurrent = () => {
  const passed = entries.filter(
    (e) => e.heading?.getBoundingClientRect().top < 120,
  );
  const current = passed.at(-1);
  for (const entry of entries)
    entry.link.classList.toggle("current", entry === current);
};
if (entries.length) {
  addEventListener("scroll", () => requestAnimationFrame(markCurrent), {
    passive: true,
  });
  markCurrent();
}

// Search: Pagefind is only loaded when somebody opens the dialog.
const dialog = document.getElementById("search");
let searchReady;
const loadSearch = () =>
  new Promise((resolve, reject) => {
    const style = document.createElement("link");
    style.rel = "stylesheet";
    style.href = "pagefind/pagefind-ui.css";
    const script = document.createElement("script");
    script.src = "pagefind/pagefind-ui.js";
    script.onload = () => {
      new PagefindUI({
        element: "#search-ui",
        showSubResults: true,
        showImages: false,
      });
      resolve();
    };
    script.onerror = reject;
    document.head.append(style, script);
  });
const openSearch = async () => {
  dialog.showModal();
  searchReady ??= loadSearch();
  try {
    await searchReady;
    dialog.querySelector("input")?.focus();
  } catch {
    document.getElementById("search-ui").textContent =
      "The search index is missing. Rebuild the site to create it.";
  }
};
document
  .querySelectorAll("[data-open-search]")
  .forEach((button) => button.addEventListener("click", openSearch));
addEventListener("keydown", (event) => {
  const typing = event.target.closest?.("input, textarea, [contenteditable]");
  if (event.key === "/" && !typing && !dialog.open) {
    event.preventDefault();
    openSearch();
  }
});

// Widgets load when they come into view; the static version stays if one fails.
const observer = new IntersectionObserver(
  (items) => {
    for (const { isIntersecting, target } of items) {
      if (!isIntersecting) continue;
      observer.unobserve(target);
      import(`../widgets/${target.dataset.widget}/widget.js`)
        .then((module) => module.mount(target))
        .catch((error) =>
          console.error(`widget ${target.dataset.widget}:`, error),
        );
    }
  },
  { rootMargin: "300px" },
);
document
  .querySelectorAll("[data-widget]")
  .forEach((element) => observer.observe(element));

// The PDF links to single widgets. They and the widgets above them grow while
// loading, so stay at the linked one until the reader does something.
const linked = document.getElementById(location.hash.slice(1));
if (linked?.matches("[data-widget]")) {
  const stay = new ResizeObserver(() =>
    linked.scrollIntoView({ behavior: "instant" }),
  );
  stay.observe(document.body);
  for (const action of ["wheel", "touchstart", "pointerdown", "keydown"])
    addEventListener(action, () => stay.disconnect(), {
      once: true,
      passive: true,
    });
}
