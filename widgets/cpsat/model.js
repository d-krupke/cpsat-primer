// The model of the JavaScript interface to CP-SAT, created in December 2026.
//
// Every method adds a piece to `proto`, the JSON form of OR-Tools' CpModelProto.
// `tests/test_cpsat_javascript.py` compares the result with Python's `cp_model`.
// To add a constraint, look up its fields in `cp_model.proto` of OR-Tools.
import { Domain } from "./domain.js";
import {
  BoundedLinearExpr,
  IntVar,
  LinearExpr,
  NotBoolVar,
  isIterable,
  splitTerms,
} from "./expressions.js";
import { Constraint, IntervalVar } from "./handles.js";
import { fromJson, integer, toJson } from "./integers.js";

/** Accepts `f([a, b])` as well as `f(a, b)`. */
const flatten = (items) => (isIterable(items[0]) ? [...items[0]] : items);

function nonEmpty(items, what) {
  const list = [...items];
  if (!list.length) throw new Error(`${what} must not be empty.`);
  return list;
}

function sameLength(first, second, what) {
  if (first.length !== second.length)
    throw new Error(`${what} must have the same length.`);
}

export class CpModel {
  #variables = []; // one object per variable, because expressions compare them
  #constants = new Map();

  /** An existing model may be passed as the JSON form of its CpModelProto. */
  constructor(proto = {}) {
    this.proto = { variables: [], constraints: [], ...structuredClone(proto) };
  }
  get name() {
    return this.proto.name ?? "";
  }
  set name(name) {
    this.proto.name = name;
  }
  clone() {
    return new CpModel(this.proto);
  }
  removeAllNames() {
    const { variables, constraints } = this.proto;
    for (const item of [this.proto, ...variables, ...constraints])
      delete item.name;
  }

  // --- Variables -------------------------------------------------------------

  newIntVar(lower, upper, name = "") {
    return this.newIntVarFromDomain(new Domain(lower, upper), name);
  }
  newIntVarFromDomain(domain, name = "") {
    const bounds = domain.flattenedIntervals().map(toJson);
    this.proto.variables.push({ name, domain: bounds });
    return this.getIntVarFromProtoIndex(this.proto.variables.length - 1);
  }
  newBoolVar(name = "") {
    return this.newIntVar(0, 1, name);
  }
  newConstant(value) {
    const exact = integer(value);
    if (!this.#constants.has(exact))
      this.#constants.set(exact, this.newIntVar(exact, exact));
    return this.#constants.get(exact);
  }
  getIntVarFromProtoIndex(index) {
    if (!this.proto.variables[index])
      throw new RangeError(`There is no variable ${index}.`);
    return (this.#variables[index] ??= new IntVar(this, index));
  }
  getBoolVarFromProtoIndex(index) {
    const variable = this.getIntVarFromProtoIndex(index);
    if (!variable.isBoolean())
      throw new TypeError(`Variable ${index} is not Boolean.`);
    return variable;
  }

  // --- Linear constraints ----------------------------------------------------

  /** Add a comparison, for example `model.add(x.plus(y).le(5))`. */
  add(comparison) {
    if (typeof comparison === "boolean")
      return this.addBoolOr(comparison ? [true] : []);
    if (!(comparison instanceof BoundedLinearExpr))
      throw new TypeError("add needs a comparison, such as x.le(5).");
    const { expression, domain } = comparison;
    const { offset, ...linear } = this.#expression(expression);
    const bounds = domain.shiftedBy(-fromJson(offset)).flattenedIntervals();
    return this.#add("linear", { ...linear, domain: bounds.map(toJson) });
  }
  addLinearConstraint(expression, lower, upper) {
    const domain = new Domain(lower, upper);
    return this.addLinearExpressionInDomain(expression, domain);
  }
  addLinearExpressionInDomain(expression, domain) {
    return this.add(new BoundedLinearExpr(LinearExpr.from(expression), domain));
  }
  addEquality(left, right) {
    return this.add(LinearExpr.from(left).eq(right));
  }

  // --- Boolean constraints ---------------------------------------------------

  addBoolOr(...literals) {
    return this.#addLiterals("bool_or", literals);
  }
  addAtLeastOne(...literals) {
    return this.#addLiterals("bool_or", literals);
  }
  addBoolAnd(...literals) {
    return this.#addLiterals("bool_and", literals);
  }
  addBoolXor(...literals) {
    return this.#addLiterals("bool_xor", literals);
  }
  addAtMostOne(...literals) {
    return this.#addLiterals("at_most_one", literals);
  }
  addExactlyOne(...literals) {
    return this.#addLiterals("exactly_one", literals);
  }
  addImplication(condition, consequence) {
    return this.addBoolAnd(consequence).onlyEnforceIf(condition);
  }
  /** `booleans[i]` is true exactly if `variable` has the value `offset + i`. */
  addMapDomain(variable, booleans, offset = 0) {
    [...booleans].forEach((boolean, i) => {
      const value = LinearExpr.from(offset).plus(i);
      this.add(variable.eq(value)).onlyEnforceIf(boolean);
      this.add(variable.ne(value)).onlyEnforceIf(boolean.not());
    });
  }

  // --- Integer constraints ---------------------------------------------------

  addAllDifferent(...expressions) {
    const exprs = this.#expressions(flatten(expressions));
    return this.#add("all_diff", { exprs });
  }
  addMaxEquality(target, ...expressions) {
    return this.#addFunction("lin_max", target, flatten(expressions));
  }
  addMinEquality(target, ...expressions) {
    // The minimum is the negated maximum of the negated expressions.
    const [opposite, ...others] = [target, ...flatten(expressions)].map((e) =>
      LinearExpr.from(e).neg(),
    );
    return this.#addFunction("lin_max", opposite, others);
  }
  addAbsEquality(target, expression) {
    const inner = LinearExpr.from(expression);
    return this.#addFunction("lin_max", target, [inner, inner.neg()]);
  }
  addDivisionEquality(target, numerator, denominator) {
    return this.#addFunction("int_div", target, [numerator, denominator]);
  }
  addModuloEquality(target, expression, modulo) {
    return this.#addFunction("int_mod", target, [expression, modulo]);
  }
  addMultiplicationEquality(target, ...expressions) {
    return this.#addFunction("int_prod", target, flatten(expressions));
  }
  /** `expressions[index] == target`, where the index may be a variable. */
  addElement(index, expressions, target) {
    const list = nonEmpty(expressions, "The expressions");
    if (typeof index === "number") {
      if (!(index in list)) throw new RangeError(`There is no item ${index}.`);
      return this.addEquality(list[index], target);
    }
    return this.#add("element", {
      linear_index: this.#expression(index),
      exprs: this.#expressions(list),
      linear_target: this.#expression(target),
    });
  }
  addInverse(variables, inverseVariables) {
    const direct = nonEmpty(variables, "The variables");
    const inverse = nonEmpty(inverseVariables, "The inverse variables");
    sameLength(direct, inverse, "The variables and their inverse");
    const index = (item) => this.#variableIndex(item);
    return this.#add("inverse", {
      f_direct: direct.map(index),
      f_inverse: inverse.map(index),
    });
  }
  addAllowedAssignments(expressions, tuples) {
    return this.#addTable(expressions, tuples, false);
  }
  addForbiddenAssignments(expressions, tuples) {
    return this.#addTable(expressions, tuples, true);
  }
  #addTable(expressions, tuples, negated) {
    const list = nonEmpty(expressions, "The expressions");
    const rows = [...tuples].map((tuple) => [...tuple]);
    for (const row of rows)
      sameLength(row, list, "Every tuple and the expressions");
    const exprs = this.#expressions(list);
    return this.#add("table", {
      exprs,
      values: rows.flat().map(toJson),
      negated,
    });
  }
  /** `transitions` are `[state, value, next state]`. */
  addAutomaton(expressions, startingState, finalStates, transitions) {
    const steps = nonEmpty(transitions, "The transitions");
    const column = (i) => steps.map((step) => toJson(step[i]));
    return this.#add("automaton", {
      exprs: this.#expressions(nonEmpty(expressions, "The expressions")),
      starting_state: toJson(startingState),
      final_states: nonEmpty(finalStates, "The final states").map(toJson),
      transition_tail: column(0),
      transition_label: column(1),
      transition_head: column(2),
    });
  }

  // --- Graphs ----------------------------------------------------------------

  /** `arcs` are `[from, to, literal]`; nodes start at 0. */
  addCircuit(arcs) {
    return this.#addArcs("circuit", arcs);
  }
  addMultipleCircuit(arcs) {
    return this.#addArcs("routes", arcs);
  }
  #addArcs(kind, arcs) {
    const list = nonEmpty(arcs, "The arcs");
    return this.#add(kind, {
      tails: list.map(([tail]) => toJson(tail)),
      heads: list.map(([, head]) => toJson(head)),
      literals: list.map(([, , literal]) => this.literalIndex(literal)),
    });
  }

  // --- Scheduling ------------------------------------------------------------

  newIntervalVar(start, size, end, name = "") {
    return this.#newInterval(start, size, end, [], name);
  }
  newFixedSizeIntervalVar(start, size, name = "") {
    const end = LinearExpr.from(start).plus(size);
    return this.#newInterval(start, size, end, [], name);
  }
  newOptionalIntervalVar(start, size, end, isPresent, name = "") {
    return this.#newInterval(start, size, end, [isPresent], name);
  }
  newOptionalFixedSizeIntervalVar(start, size, isPresent, name = "") {
    const end = LinearExpr.from(start).plus(size);
    return this.#newInterval(start, size, end, [isPresent], name);
  }
  #newInterval(start, size, end, literals, name) {
    const fields = {
      start: this.#expression(start),
      size: this.#expression(size),
      end: this.#expression(end),
    };
    for (const [part, { vars }] of Object.entries(fields))
      if (vars.length > 1)
        throw new TypeError(
          `The ${part} must not have more than one variable.`,
        );
    const constraint = this.#add("interval", fields).withName(name);
    if (literals.length) constraint.onlyEnforceIf(literals);
    return new IntervalVar(this, constraint.index);
  }
  getIntervalVarFromProtoIndex(index) {
    if (!this.proto.constraints[index]?.interval)
      throw new RangeError(`Constraint ${index} is not an interval.`);
    return new IntervalVar(this, index);
  }
  addNoOverlap(intervals) {
    return this.#add("no_overlap", { intervals: this.#intervals(intervals) });
  }
  addNoOverlap2D(xIntervals, yIntervals) {
    const x_intervals = this.#intervals(xIntervals);
    const y_intervals = this.#intervals(yIntervals);
    sameLength(x_intervals, y_intervals, "The intervals of both directions");
    return this.#add("no_overlap_2d", { x_intervals, y_intervals });
  }
  addCumulative(intervals, demands, capacity) {
    const fields = {
      intervals: this.#intervals(intervals),
      demands: this.#expressions(demands),
      capacity: this.#expression(capacity),
    };
    sameLength(fields.intervals, fields.demands, "The intervals and demands");
    return this.#add("cumulative", fields);
  }
  /** `actives` tells for each change whether it happens; by default, all do. */
  addReservoirConstraint(times, levelChanges, minLevel, maxLevel, actives) {
    if (minLevel > 0 || maxLevel < 0)
      throw new RangeError("The initial level 0 must be allowed.");
    const time_exprs = this.#expressions(nonEmpty(times, "The times"));
    const level_changes = this.#expressions(levelChanges);
    sameLength(time_exprs, level_changes, "The times and level changes");
    const active_literals = [...(actives ?? [])].map((literal) =>
      this.literalIndex(literal),
    );
    if (actives) sameLength(time_exprs, active_literals, "Times and actives");
    return this.#add("reservoir", {
      time_exprs,
      level_changes,
      active_literals,
      min_level: toJson(minLevel),
      max_level: toJson(maxLevel),
    });
  }

  // --- Objective, hints, and search ------------------------------------------

  minimize(expression) {
    this.#setObjective(LinearExpr.from(expression), false);
  }
  maximize(expression) {
    this.#setObjective(LinearExpr.from(expression), true);
  }
  hasObjective() {
    const { objective, floating_point_objective } = this.proto;
    return Boolean(objective ?? floating_point_objective);
  }
  clearObjective() {
    delete this.proto.objective;
    delete this.proto.floating_point_objective;
  }
  #setObjective(expression, maximize) {
    this.#checkModel(expression);
    this.clearObjective();
    if (expression.isInteger()) {
      // CP-SAT always minimizes; the factor turns it back into a maximum.
      const scaling_factor = maximize ? -1 : 1;
      const fields = splitTerms(expression.times(scaling_factor));
      this.proto.objective = { ...fields, scaling_factor };
    } else
      this.proto.floating_point_objective = {
        vars: [...expression.terms.keys()].map(({ index }) => index),
        coeffs: [...expression.terms.values()].map(Number),
        offset: Number(expression.offset),
        maximize,
      };
  }
  /** Strategies are names such as "CHOOSE_FIRST" and "SELECT_MIN_VALUE". */
  addDecisionStrategy(expressions, variableStrategy, domainStrategy) {
    (this.proto.search_strategy ??= []).push({
      exprs: this.#expressions(expressions),
      variable_selection_strategy: variableStrategy,
      domain_reduction_strategy: domainStrategy,
    });
  }
  addHint(variable, value) {
    const isNegated = variable instanceof NotBoolVar;
    const index = this.#variableIndex(isNegated ? variable.not() : variable);
    const exact = integer(typeof value === "boolean" ? Number(value) : value);
    this.proto.solution_hint ??= { vars: [], values: [] };
    this.proto.solution_hint.vars.push(index);
    this.proto.solution_hint.values.push(
      toJson(isNegated ? Number(!exact) : exact),
    );
  }
  clearHints() {
    delete this.proto.solution_hint;
  }
  addAssumption(literal) {
    (this.proto.assumptions ??= []).push(this.literalIndex(literal));
  }
  addAssumptions(literals) {
    for (const literal of literals) this.addAssumption(literal);
  }
  clearAssumptions() {
    delete this.proto.assumptions;
  }

  // --- Translation -----------------------------------------------------------

  /** CP-SAT's number for a Boolean variable, its opposite, or a constant. */
  literalIndex(literal) {
    if ([true, false, 0, 1].includes(literal))
      return this.newConstant(Number(literal)).index;
    if (!(literal instanceof NotBoolVar)) {
      if (!(literal instanceof IntVar && literal.isBoolean()))
        throw new TypeError(`Expected a Boolean variable, got ${literal}.`);
    }
    this.#checkModel(literal);
    return literal.index;
  }
  #variableIndex(item) {
    if (isIntegerLike(item)) return this.newConstant(item).index;
    if (!(item instanceof IntVar))
      throw new TypeError(`Expected a variable, got ${item}.`);
    this.#checkModel(item);
    return item.index;
  }
  #expression(value) {
    const expression = LinearExpr.from(value);
    this.#checkModel(expression);
    return splitTerms(expression);
  }
  #expressions(values) {
    return [...values].map((value) => this.#expression(value));
  }
  #intervals(intervals) {
    return [...intervals].map((interval) => {
      if (!(interval instanceof IntervalVar) || interval.model !== this)
        throw new TypeError("Expected intervals of this model.");
      return interval.index;
    });
  }
  /** Variables are only numbers for CP-SAT, so a mix-up would go unnoticed. */
  #checkModel({ terms }) {
    for (const { model, name, index } of terms.keys())
      if (model !== this)
        throw new Error(
          `${name || `Variable ${index}`} is from another model.`,
        );
  }
  #addLiterals(kind, items) {
    const literals = flatten(items).map((item) => this.literalIndex(item));
    return this.#add(kind, { literals });
  }
  #addFunction(kind, target, expressions) {
    return this.#add(kind, {
      target: this.#expression(target),
      exprs: this.#expressions(expressions),
    });
  }
  #add(kind, fields) {
    this.proto.constraints.push({ [kind]: fields });
    return new Constraint(this, this.proto.constraints.length - 1);
  }
}

const isIntegerLike = (item) => ["number", "bigint"].includes(typeof item);
