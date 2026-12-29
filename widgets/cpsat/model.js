// The model of or-tools-wasm with two additions, created in December 2026.
//
// As in Python, the constraints on literals take a list or single arguments; the
// package would ignore the latter. The checks use the solver that is loaded anyway.
import { CpModel as Base, describeModel, validate } from "./ortools.js";

const list = (first, rest) =>
  typeof first?.[Symbol.iterator] === "function" ? first : [first, ...rest];

export class CpModel extends Base {
  addBoolAnd(first, ...rest) {
    return super.addBoolAnd(list(first, rest));
  }
  addBoolXor(first, ...rest) {
    return super.addBoolXor(list(first, rest));
  }
  addAtMostOne(first, ...rest) {
    return super.addAtMostOne(list(first, rest));
  }
  addExactlyOne(first, ...rest) {
    return super.addExactlyOne(list(first, rest));
  }
  clone() {
    return new CpModel(this.modelProto);
  }
  /** What is wrong with the model, or an empty text. */
  async validate() {
    return validate(this.modelProto);
  }
  /** The number of variables and constraints of each kind as text. */
  async modelStats() {
    return describeModel(this.modelProto);
  }
}
