// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel } from "cpsat";

const model = new CpModel();

const transitionVariables = [0, 1, 2, 3].map((i) =>
  model.newIntVar(0, 2, `transition_${i}`),
);
const transitionTriples = [
  [0, 0, 1], // If in state 0 and the transition value is 0, go to state 1
  [1, 0, 1], // If in state 1 and the transition value is 0, stay in state 1
  [1, 1, 2], // If in state 1 and the transition value is 1, go to state 2
  [2, 0, 0], // If in state 2 and the transition value is 0, go to state 0
  [2, 1, 1], // If in state 2 and the transition value is 1, go to state 1
  [2, 2, 3], // If in state 2 and the transition value is 2, go to state 3
  [3, 0, 3], // If in state 3 and the transition value is 0, stay in state 3
];

const startingState = 0;
const finalStates = [3];
model.addAutomaton(
  transitionVariables,
  startingState,
  finalStates,
  transitionTriples,
);
