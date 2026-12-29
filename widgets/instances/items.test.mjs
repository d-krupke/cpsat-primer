// Tests of reading items from text, created in December 2026.
import assert from "node:assert/strict";
import { test } from "node:test";
import { formatItems, parseItems } from "./items.js";

const items = { weights: [12, 5], values: [34, 6] };
const without = { ...items, capacity: undefined };

test("written items are read as the same ones", () => {
  const instance = { ...items, capacity: 9 };
  assert.deepEqual(parseItems(formatItems(instance)), instance);
});

test("usual formats all give the same items", () => {
  // Nobody should have to convert a file that is clear enough.
  const texts = [
    "12,34\n5,6",
    "12;34\r\n5;6\r\n",
    "12\t34\n5\t6",
    "12 34\n  5   6  ",
    "\uFEFFWeight,Value\n12,34\n5,6",
    "value;weight\n34;12\n6;5",
    'name,Profit,Weight (kg)\n"Tent, large",34,12\nStove,6,5',
    "id\tw\tp\n0\t12\t34\n1\t5\t6",
    "item_weight,item_value\n12.0,34.0\n5.00,6.",
    '"weight","value"\n"12","34"\n"5","6"',
    "# my items\n\n12,34\n,,\n5,6\n\n",
  ];
  for (const text of texts) assert.deepEqual(parseItems(text), without, text);
});

test("the capacity can be part of the file", () => {
  for (const line of [
    "# capacity: 9",
    "#Capacity = 9,,",
    "capacity,9",
    "capacity 9",
  ])
    for (const text of [`${line}\n12,34\n5,6`, `12,34\n5,6\n${line}`])
      assert.deepEqual(parseItems(text), { ...items, capacity: 9 }, text);
  // Neither a column nor a remark is the capacity.
  assert.deepEqual(parseItems("# capacity in kg\n12,34\n5,6"), without);
  assert.deepEqual(
    parseItems("capacity,weight,value\n9,12,34\n9,5,6"),
    without,
  );
});

test("mistakes are explained, with their line", () => {
  const benchmark = `6 90\n${"1 2\n".repeat(6)}`;
  for (const [text, message] of [
    ["", /no items/],
    ["weight,value\n", /no items below/],
    ["1,2\n3,x", /^Line 2: the value "x" is not a whole number/],
    ["1,2\n\n3,4.5", /^Line 3: the value 4.5 .* CP-SAT only works with/],
    ["1;2\n3,5;4", /^Line 2: the weight 3,5 is not a whole number, but/],
    ["1,2\n-3,4", /^Line 2: the weight -3 is negative/],
    ["1,2\n3", /^Line 2: the value is missing/],
    ["1,2\n,3", /^Line 2: the weight is missing/],
    // 1000 in some countries, 1 in others.
    ["1;2\n1.000;4", /^Line 2: the weight 1.000 is ambiguous/],
    ["1;2\n1,000;4", /^Line 2: the weight 1,000 is ambiguous/],
    ["# capacity: 2.000.000\n1;2", /^Line 1: .* 2.000.000 is ambiguous/],
    ["1,2\n3,10000000000", /^Line 2: .* larger than 1,000,000,000/],
    ["1\n2", /^Line 1: expected a weight and a value, but found one column/],
    ["1,2,3", /^Line 1: .* 3 columns.* names like weight,value/],
    ["name,value\na,1", /^Line 1: no column is called "weight"/],
    ["# capacity: lots\n1,2", /^Line 1: the capacity "lots"/],
    ["1,2\n".repeat(5001), /5,001 items, but at most 5,000/],
    [benchmark, /number of items and the capacity.*"# capacity: 90"/],
  ])
    assert.throws(() => parseItems(text), { message }, text.slice(0, 40));
});
