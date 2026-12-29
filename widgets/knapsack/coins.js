// Coins that fall into the platypus' backpack or fly out of it.
//
// Animation and artwork (`platypus.webp`) are by Axel Wickman, from
// https://github.com/d-krupke/cpsat-primer/pull/89, adapted in December 2026.
// The numbers follow the drawing: the opening of the backpack spans 59-76 % of
// its width, and `.knapsack-coins` in `widget.css` hides coins below its seam.
const between = (min, max) => min + Math.random() * (max - min);

/** Animate up to seven coins, falling "in" or flying "out". */
export function animateCoins(sky, amount, direction) {
  sky.replaceChildren();
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const out = direction === "out";
  for (let i = 0; i < Math.min(amount, 7); i++) {
    const coin = document.createElement("span");
    coin.style.width = `${between(6.5, 8.5)}%`;
    sky.append(coin);
    const landing = between(63, 69);
    const start = landing + (out ? between(3, 14) : between(-10, 5));
    const tilt = between(-35, 35);
    const turn = between(-80, 80);
    const height = between(-2, 5);
    // The coin shows its edge while it turns, and only the fall accelerates.
    const frames = Array.from({ length: 13 }, (_, step) => {
      const t = step / 12;
      const face = 0.2 + 0.8 * Math.abs(Math.cos(t * Math.PI));
      return {
        left: `${start + (landing - start) * t}%`,
        top: `${height + (29 - height) * t * t}%`,
        opacity: Math.min(1, t * 5),
        transform: `rotate(${tilt + turn * t}deg) scaleX(${face})`,
      };
    });
    const flight = coin.animate(frames, {
      duration: between(280, 360),
      delay: i * 75 + between(0, 20),
      fill: "backwards",
      direction: out ? "reverse" : "normal",
    });
    flight.onfinish = () => coin.remove();
  }
}
