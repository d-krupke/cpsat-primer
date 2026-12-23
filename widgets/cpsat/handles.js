// What `CpModel` returns for constraints and intervals, created in December
// 2026: they name the constraint or make it depend on Boolean variables.
import { LinearExpr, isIterable } from "./expressions.js";
import { fromJson } from "./integers.js";

class Handle {
  constructor(model, index) {
    this.model = model;
    this.index = index;
  }
  get proto() {
    return this.model.proto.constraints[this.index];
  }
  get name() {
    return this.proto.name ?? "";
  }
  set name(name) {
    this.proto.name = name;
  }
  withName(name) {
    this.name = name;
    return this;
  }
}

export class Constraint extends Handle {
  /** The constraint only has to hold if all these literals are true. */
  onlyEnforceIf(...literals) {
    const [first] = literals;
    const list = isIterable(first) ? [...first] : literals;
    const indices = list.map((literal) => this.model.literalIndex(literal));
    (this.proto.enforcement_literal ??= []).push(...indices);
    return this;
  }
}

export class IntervalVar extends Handle {
  startExpr() {
    return this.#read("start");
  }
  sizeExpr() {
    return this.#read("size");
  }
  endExpr() {
    return this.#read("end");
  }
  presenceLiterals() {
    const variable = (index) => this.model.getBoolVarFromProtoIndex(index);
    return (this.proto.enforcement_literal ?? []).map((index) =>
      index < 0 ? variable(-index - 1).not() : variable(index),
    );
  }
  #read(part) {
    const { vars = [], coeffs = [], offset = 0 } = this.proto.interval[part];
    const terms = vars.map((index, i) => [
      this.model.getIntVarFromProtoIndex(index),
      fromJson(coeffs[i]),
    ]);
    return new LinearExpr(new Map(terms), fromJson(offset));
  }
  toString() {
    return this.name || `interval${this.index}`;
  }
}
