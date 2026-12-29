// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel } from "cpsat";

const model = new CpModel();
const range = [0, 1, 2, 3, 4, 5];
const v = range.map((i) => model.newIntVar(0, 5, `v_${i}`));
const w = range.map((i) => model.newIntVar(0, 5, `w_${i}`));

model.addInverse(v, w);
