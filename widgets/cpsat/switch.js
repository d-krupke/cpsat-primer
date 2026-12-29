// A switch for something that keeps running, created in December 2026:
//
//   const automatic = createSwitch(button);
//   const goesOn = automatic.turn(true);
//   while (goesOn()) await doSomething();   // false forever once it was off
//   automatic.turn(false, { isInterrupted: true });   // the reader did something else
//
// It only shows the state; the widget listens to clicks on the button itself.
import { loadStyle } from "./style.js";

export function createSwitch(button) {
  loadStyle(new URL("switch.css", import.meta.url));
  button.setAttribute("role", "switch");
  button.classList.add("cpsat-switch");
  let isOn = false;
  let turns = 0;

  function turn(value, { isInterrupted = false } = {}) {
    // Nobody looks at the switch while clicking somewhere else.
    if (value || isOn)
      button.classList.toggle("interrupted", !value && isInterrupted);
    isOn = value;
    button.setAttribute("aria-checked", String(value));
    const own = ++turns;
    return () => isOn && own === turns;
  }
  turn(false);
  return {
    turn,
    get isOn() {
      return isOn;
    },
  };
}
