// javascript/node_modules/@bufbuild/protobuf/dist/esm/is-message.js
function isMessage(arg, schema2) {
  return arg !== null && typeof arg == "object" && "$typeName" in arg && typeof arg.$typeName == "string" ? schema2 === void 0 ? !0 : schema2.typeName === arg.$typeName : !1;
}

// javascript/node_modules/@bufbuild/protobuf/dist/esm/descriptors.js
var ScalarType;
(function(ScalarType2) {
  ScalarType2[ScalarType2.DOUBLE = 1] = "DOUBLE", ScalarType2[ScalarType2.FLOAT = 2] = "FLOAT", ScalarType2[ScalarType2.INT64 = 3] = "INT64", ScalarType2[ScalarType2.UINT64 = 4] = "UINT64", ScalarType2[ScalarType2.INT32 = 5] = "INT32", ScalarType2[ScalarType2.FIXED64 = 6] = "FIXED64", ScalarType2[ScalarType2.FIXED32 = 7] = "FIXED32", ScalarType2[ScalarType2.BOOL = 8] = "BOOL", ScalarType2[ScalarType2.STRING = 9] = "STRING", ScalarType2[ScalarType2.BYTES = 12] = "BYTES", ScalarType2[ScalarType2.UINT32 = 13] = "UINT32", ScalarType2[ScalarType2.SFIXED32 = 15] = "SFIXED32", ScalarType2[ScalarType2.SFIXED64 = 16] = "SFIXED64", ScalarType2[ScalarType2.SINT32 = 17] = "SINT32", ScalarType2[ScalarType2.SINT64 = 18] = "SINT64";
})(ScalarType || (ScalarType = {}));

// javascript/node_modules/@bufbuild/protobuf/dist/esm/wire/varint.js
function varint64read() {
  let buf = this.buf, pos = this.pos, lo = 0, hi = 0;
  for (let shift = 0; shift < 28; shift += 7) {
    let b = buf[pos++];
    if (lo |= (b & 127) << shift, (b & 128) == 0) {
      this.pos = pos, this.assertBounds(), this.varint64Lo = lo, this.varint64Hi = hi;
      return;
    }
  }
  let middleByte = buf[pos++];
  if (lo |= (middleByte & 15) << 28, hi = (middleByte & 112) >> 4, (middleByte & 128) == 0) {
    this.pos = pos, this.assertBounds(), this.varint64Lo = lo, this.varint64Hi = hi;
    return;
  }
  for (let shift = 3; shift <= 31; shift += 7) {
    let b = buf[pos++];
    if (hi |= (b & 127) << shift, (b & 128) == 0) {
      this.pos = pos, this.assertBounds(), this.varint64Lo = lo, this.varint64Hi = hi;
      return;
    }
  }
  throw new Error("invalid varint");
}
var TWO_PWR_32_DBL = 4294967296;
function int64FromString(dec) {
  let minus = dec[0] === "-";
  minus && (dec = dec.slice(1));
  let base = 1e6, lowBits = 0, highBits = 0;
  function add1e6digit(begin, end) {
    let digit1e6 = Number(dec.slice(begin, end));
    highBits *= base, lowBits = lowBits * base + digit1e6, lowBits >= TWO_PWR_32_DBL && (highBits = highBits + (lowBits / TWO_PWR_32_DBL | 0), lowBits = lowBits % TWO_PWR_32_DBL);
  }
  return add1e6digit(-24, -18), add1e6digit(-18, -12), add1e6digit(-12, -6), add1e6digit(-6), minus ? negate(lowBits, highBits) : newBits(lowBits, highBits);
}
function int64ToString(lo, hi) {
  let bits = newBits(lo, hi), negative = bits.hi & 2147483648;
  negative && (bits = negate(bits.lo, bits.hi));
  let result = uInt64ToString(bits.lo, bits.hi);
  return negative ? "-" + result : result;
}
function uInt64ToString(lo, hi) {
  if ({ lo, hi } = toUnsigned(lo, hi), hi <= 2097151)
    return String(TWO_PWR_32_DBL * hi + lo);
  let low = lo & 16777215, mid = (lo >>> 24 | hi << 8) & 16777215, high = hi >> 16 & 65535, digitA = low + mid * 6777216 + high * 6710656, digitB = mid + high * 8147497, digitC = high * 2, base = 1e7;
  return digitA >= base && (digitB += Math.floor(digitA / base), digitA %= base), digitB >= base && (digitC += Math.floor(digitB / base), digitB %= base), digitC.toString() + decimalFrom1e7WithLeadingZeros(digitB) + decimalFrom1e7WithLeadingZeros(digitA);
}
function toUnsigned(lo, hi) {
  return { lo: lo >>> 0, hi: hi >>> 0 };
}
function newBits(lo, hi) {
  return { lo: lo | 0, hi: hi | 0 };
}
function negate(lowBits, highBits) {
  return highBits = ~highBits, lowBits ? lowBits = ~lowBits + 1 : highBits += 1, newBits(lowBits, highBits);
}
var decimalFrom1e7WithLeadingZeros = (digit1e7) => {
  let partial = String(digit1e7);
  return "0000000".slice(partial.length) + partial;
};
function varint32write(value, bytes) {
  if (value >>> 0 < 128) {
    bytes.push(value);
    return;
  }
  if (value >= 0) {
    for (; value > 127; )
      bytes.push(value & 127 | 128), value = value >>> 7;
    bytes.push(value);
  } else {
    for (let i = 0; i < 9; i++)
      bytes.push(value & 127 | 128), value = value >> 7;
    bytes.push(1);
  }
}
function varint32read() {
  let b = this.buf[this.pos++];
  if ((b & 128) === 0)
    return this.assertBounds(), b;
  let result = b & 127;
  if (b = this.buf[this.pos++], result |= (b & 127) << 7, (b & 128) === 0)
    return this.assertBounds(), result;
  if (b = this.buf[this.pos++], result |= (b & 127) << 14, (b & 128) === 0)
    return this.assertBounds(), result;
  if (b = this.buf[this.pos++], result |= (b & 127) << 21, (b & 128) === 0)
    return this.assertBounds(), result;
  b = this.buf[this.pos++], result |= (b & 15) << 28;
  for (let readBytes = 5; (b & 128) !== 0 && readBytes < 10; readBytes++)
    b = this.buf[this.pos++];
  if ((b & 128) !== 0)
    throw new Error("invalid varint");
  return this.assertBounds(), result >>> 0;
}

// javascript/node_modules/@bufbuild/protobuf/dist/esm/proto-int64.js
var protoInt64 = /* @__PURE__ */ makeInt64Support();
function makeInt64Support() {
  let dv = new DataView(new ArrayBuffer(8));
  if (typeof BigInt == "function" && typeof dv.getBigInt64 == "function" && typeof dv.getBigUint64 == "function" && typeof dv.setBigInt64 == "function" && typeof dv.setBigUint64 == "function" && (!!globalThis.Deno || !!globalThis.Bun || typeof process != "object" || typeof process.env != "object" || process.env.BUF_BIGINT_DISABLE !== "1")) {
    let MIN = BigInt("-9223372036854775808"), MAX = BigInt("9223372036854775807"), UMIN = BigInt("0"), UMAX = BigInt("18446744073709551615");
    return {
      zero: BigInt(0),
      supported: !0,
      parse(value) {
        let bi = typeof value == "bigint" ? value : BigInt(value);
        if (bi > MAX || bi < MIN)
          throw new Error(`invalid int64: ${value}`);
        return bi;
      },
      uParse(value) {
        let bi = typeof value == "bigint" ? value : BigInt(value);
        if (bi > UMAX || bi < UMIN)
          throw new Error(`invalid uint64: ${value}`);
        return bi;
      },
      enc(value) {
        return dv.setBigInt64(0, this.parse(value), !0), {
          lo: dv.getInt32(0, !0),
          hi: dv.getInt32(4, !0)
        };
      },
      uEnc(value) {
        return dv.setBigInt64(0, this.uParse(value), !0), {
          lo: dv.getInt32(0, !0),
          hi: dv.getInt32(4, !0)
        };
      },
      dec(lo, hi) {
        return dv.setInt32(0, lo, !0), dv.setInt32(4, hi, !0), dv.getBigInt64(0, !0);
      },
      uDec(lo, hi) {
        return dv.setInt32(0, lo, !0), dv.setInt32(4, hi, !0), dv.getBigUint64(0, !0);
      }
    };
  }
  return {
    zero: "0",
    supported: !1,
    parse(value) {
      return typeof value != "string" && (value = value.toString()), assertInt64String(value), value;
    },
    uParse(value) {
      return typeof value != "string" && (value = value.toString()), assertUInt64String(value), value;
    },
    enc(value) {
      return typeof value != "string" && (value = value.toString()), assertInt64String(value), int64FromString(value);
    },
    uEnc(value) {
      return typeof value != "string" && (value = value.toString()), assertUInt64String(value), int64FromString(value);
    },
    dec(lo, hi) {
      return int64ToString(lo, hi);
    },
    uDec(lo, hi) {
      return uInt64ToString(lo, hi);
    }
  };
}
function assertInt64String(value) {
  if (!/^-?[0-9]+$/.test(value))
    throw new Error("invalid int64: " + value);
}
function assertUInt64String(value) {
  if (!/^[0-9]+$/.test(value))
    throw new Error("invalid uint64: " + value);
}

// javascript/node_modules/@bufbuild/protobuf/dist/esm/reflect/scalar.js
function scalarZeroValue(type2, longAsString) {
  switch (type2) {
    case ScalarType.STRING:
      return "";
    case ScalarType.BOOL:
      return !1;
    case ScalarType.DOUBLE:
    case ScalarType.FLOAT:
      return 0;
    case ScalarType.INT64:
    case ScalarType.UINT64:
    case ScalarType.SFIXED64:
    case ScalarType.FIXED64:
    case ScalarType.SINT64:
      return longAsString ? "0" : protoInt64.zero;
    case ScalarType.BYTES:
      return new Uint8Array(0);
    default:
      return 0;
  }
}
function isScalarZeroValue(type2, value) {
  switch (type2) {
    case ScalarType.BOOL:
      return value === !1;
    case ScalarType.STRING:
      return value === "";
    case ScalarType.BYTES:
      return value instanceof Uint8Array && !value.byteLength;
    case ScalarType.DOUBLE:
    case ScalarType.FLOAT:
      return Object.is(value, 0);
    default:
      return value == 0;
  }
}

// javascript/node_modules/@bufbuild/protobuf/dist/esm/reflect/unsafe.js
var IMPLICIT = 2;
function unsafeIsSet(target, field) {
  let name = field.localName;
  if (field.oneof)
    return target[field.oneof.localName].case === name;
  if (field.presence != IMPLICIT)
    return target[name] !== void 0 && Object.prototype.hasOwnProperty.call(target, name);
  switch (field.fieldKind) {
    case "list":
      return target[name].length > 0;
    case "map":
      return Object.keys(target[name]).length > 0;
    case "scalar":
      return !isScalarZeroValue(field.scalar, target[name]);
    case "enum":
      return target[name] !== field.enum.values[0].number;
  }
  throw new Error("message field with implicit presence");
}
function unsafeIsSetExplicit(target, localName) {
  return Object.prototype.hasOwnProperty.call(target, localName) && target[localName] !== void 0;
}
function setOwn(obj, key2, value) {
  key2 === "__proto__" ? Object.defineProperty(obj, "__proto__", {
    value,
    writable: !0,
    enumerable: !0,
    configurable: !0
  }) : obj[key2] = value;
}

// javascript/node_modules/@bufbuild/protobuf/dist/esm/reflect/guard.js
function isObject(arg) {
  return arg !== null && typeof arg == "object" && !Array.isArray(arg);
}

// javascript/node_modules/@bufbuild/protobuf/dist/esm/wkt/wrappers.js
function isWrapperDesc(messageDesc2) {
  let f = messageDesc2.fields[0];
  return isWrapperTypeName(messageDesc2.typeName) && f !== void 0 && f.fieldKind == "scalar" && f.name == "value" && f.number == 1;
}
var wrapperTypeNames = /* @__PURE__ */ new Set([
  "google.protobuf.DoubleValue",
  "google.protobuf.FloatValue",
  "google.protobuf.Int64Value",
  "google.protobuf.UInt64Value",
  "google.protobuf.Int32Value",
  "google.protobuf.UInt32Value",
  "google.protobuf.BoolValue",
  "google.protobuf.StringValue",
  "google.protobuf.BytesValue"
]);
function isWrapperTypeName(name) {
  return wrapperTypeNames.has(name);
}

// javascript/node_modules/@bufbuild/protobuf/dist/esm/create.js
var EDITION_PROTO3 = 999, EDITION_PROTO2 = 998, IMPLICIT2 = 2;
function create(schema2, init) {
  return isMessage(init, schema2) ? init : compiledCreate(schema2)(init);
}
var compiledCreates = /* @__PURE__ */ new WeakMap();
function compiledCreate(desc) {
  let compiled = compiledCreates.get(desc);
  return compiled === void 0 && (compiled = compileCreate(desc), compiledCreates.set(desc, compiled)), compiled;
}
var INIT_SINGULAR = 0, INIT_LIST = 1, INIT_MAP = 2, INIT_ONEOF = 3;
function compileCreate(desc) {
  let typeName = desc.typeName, { properties, prototype } = compileInitMessage(desc);
  return (init) => {
    let message;
    prototype !== void 0 ? (message = Object.create(prototype), message.$typeName = typeName) : message = { $typeName: typeName };
    for (let i = 0; i < properties.length; i++) {
      let property = properties[i], name = property.name, initValue = init?.[name];
      switch (property.kind) {
        case INIT_SINGULAR:
          initValue != null ? message[name] = property.convert !== void 0 ? property.convert(initValue) : initValue : property.constant !== void 0 && (message[name] = property.constant);
          break;
        case INIT_LIST:
          message[name] = property.convert !== void 0 && Array.isArray(initValue) ? initValue.map(property.convert) : initValue ?? [];
          break;
        case INIT_MAP:
          if (property.convert === void 0 || !isObject(initValue))
            message[name] = initValue ?? {};
          else {
            let converted = {}, keys = Object.keys(initValue);
            for (let k = 0; k < keys.length; k++)
              setOwn(converted, keys[k], property.convert(initValue[keys[k]]));
            message[name] = converted;
          }
          break;
        case INIT_ONEOF: {
          let oneofValue = initValue;
          if (oneofValue?.case != null) {
            let convert = property.convert.get(oneofValue.case);
            if (convert !== void 0) {
              message[name] = {
                case: oneofValue.case,
                value: convert(oneofValue.value)
              };
              break;
            }
          }
          message[name] = { case: void 0 };
          break;
        }
      }
    }
    return message;
  };
}
function compileInitMessage(desc) {
  var _a, _b;
  let properties = [], prototype = {}, usePrototype = needsPrototypeChain(desc);
  for (let member of desc.members) {
    let name = member.localName;
    if (member.kind == "oneof") {
      properties.push({
        name,
        kind: INIT_ONEOF,
        constant: void 0,
        convert: compileConvertOneof(member)
      });
      continue;
    }
    switch (member.fieldKind) {
      case "message": {
        properties.push({
          name,
          kind: INIT_SINGULAR,
          constant: void 0,
          convert: compileConvertMessage(member)
        });
        break;
      }
      case "list": {
        properties.push({
          name,
          kind: INIT_LIST,
          constant: void 0,
          convert: member.listKind == "message" ? (_a = compileConvertMessage(member)) !== null && _a !== void 0 ? _a : ((value) => value) : member.scalar == ScalarType.BYTES ? toU8Arr : void 0
        });
        break;
      }
      case "map": {
        properties.push({
          name,
          kind: INIT_MAP,
          constant: void 0,
          convert: member.mapKind == "message" ? (_b = compileConvertMessage(member)) !== null && _b !== void 0 ? _b : ((value) => value) : member.scalar == ScalarType.BYTES ? toU8Arr : void 0
        });
        break;
      }
      default: {
        let zeroValue = createZeroValue(member);
        properties.push({
          name,
          kind: INIT_SINGULAR,
          constant: member.presence == IMPLICIT2 ? zeroValue : void 0,
          convert: member.fieldKind == "scalar" && member.scalar == ScalarType.BYTES ? toU8Arr : void 0
        }), usePrototype && (prototype[name] = zeroValue);
        break;
      }
    }
  }
  return {
    properties,
    prototype: usePrototype ? prototype : void 0
  };
}
function compileConvertOneof(oneof) {
  let converters = /* @__PURE__ */ new Map();
  for (let field of oneof.fields) {
    let convert;
    field.fieldKind == "message" ? convert = compileConvertMessage(field) : field.fieldKind == "scalar" && field.scalar == ScalarType.BYTES && (convert = toU8Arr), converters.set(field.localName, convert ?? ((value) => value));
  }
  return converters;
}
function compileConvertMessage(field) {
  if (field.fieldKind == "message" && !field.oneof && isWrapperDesc(field.message))
    return field.message.fields[0].scalar == ScalarType.BYTES ? toU8Arr : void 0;
  if (field.message.typeName == "google.protobuf.Struct" && field.parent.typeName !== "google.protobuf.Value")
    return;
  let messageDesc2 = field.message, compiled;
  return (value) => !isObject(value) || isMessage(value, messageDesc2) ? value : (compiled ?? (compiled = compiledCreate(messageDesc2)), compiled(value));
}
function toU8Arr(value) {
  return Array.isArray(value) ? new Uint8Array(value) : value;
}
function needsPrototypeChain(desc) {
  switch (desc.file.edition) {
    case EDITION_PROTO3:
      return !1;
    case EDITION_PROTO2:
      return !0;
    default:
      return desc.fields.some((f) => f.presence != IMPLICIT2 && f.fieldKind != "message" && !f.oneof);
  }
}
function createZeroValue(field) {
  let defaultValue = field.getDefaultValue();
  return defaultValue !== void 0 ? field.fieldKind == "scalar" && field.longAsString ? defaultValue.toString() : defaultValue : field.fieldKind == "scalar" ? scalarZeroValue(field.scalar, field.longAsString) : field.enum.values[0].number;
}

// javascript/node_modules/@bufbuild/protobuf/dist/esm/reflect/error.js
var FieldError = class extends Error {
  constructor(fieldOrOneof, message, name = "FieldValueInvalidError") {
    super(message), this.name = name, this.field = () => fieldOrOneof;
  }
};

// javascript/node_modules/@bufbuild/protobuf/dist/esm/wire/text-encoding.js
var te;
function configureTextEncoding(textEncoding) {
  var _a;
  te = Object.assign(Object.assign({}, textEncoding), { encodeUtf8Into: (_a = textEncoding.encodeUtf8Into) !== null && _a !== void 0 ? _a : emulateEncodeInto(textEncoding.encodeUtf8.bind(textEncoding)) });
}
function getTextEncoding() {
  if (!te) {
    let globals = globalThis;
    if (!globals.TextEncoder || !globals.TextDecoder)
      throw new Error("encoding API missing: install TextEncoder and TextDecoder on globalThis");
    let textEncoder = new globals.TextEncoder(), textDecoder = new globals.TextDecoder("utf-8", {
      ignoreBOM: !0
    }), textDecoderStrict, config = {
      encodeUtf8(text) {
        return textEncoder.encode(text);
      },
      decodeUtf8(bytes, strict) {
        return strict ? (textDecoderStrict || (textDecoderStrict = new globals.TextDecoder("utf-8", {
          fatal: !0,
          ignoreBOM: !0
        })), textDecoderStrict.decode(bytes)) : textDecoder.decode(bytes);
      },
      checkUtf8(text) {
        try {
          return encodeURIComponent(text), !0;
        } catch {
          return !1;
        }
      }
    };
    textEncoder.encodeInto && (config.encodeUtf8Into = textEncoder.encodeInto.bind(textEncoder));
    let nativeStringIsWellFormed = String.prototype.isWellFormed;
    nativeStringIsWellFormed && (config.checkUtf8 = (text) => nativeStringIsWellFormed.call(text)), configureTextEncoding(config);
  }
  return te;
}
function emulateEncodeInto(encodeUtf8) {
  return (text, dest) => {
    let bytes = encodeUtf8(text);
    return dest.set(bytes), { written: bytes.byteLength };
  };
}

// javascript/node_modules/@bufbuild/protobuf/dist/esm/wire/binary-encoding.js
var WireType;
(function(WireType2) {
  WireType2[WireType2.Varint = 0] = "Varint", WireType2[WireType2.Bit64 = 1] = "Bit64", WireType2[WireType2.LengthDelimited = 2] = "LengthDelimited", WireType2[WireType2.StartGroup = 3] = "StartGroup", WireType2[WireType2.EndGroup = 4] = "EndGroup", WireType2[WireType2.Bit32 = 5] = "Bit32";
})(WireType || (WireType = {}));
var UINT32_MAX = 4294967295, INT32_MAX = 2147483647, INT32_MIN = -2147483648, BinaryWriter = class {
  constructor(encodeUtf8) {
    this.stackPos = [], this.encodeUtf8Into = encodeUtf8 ? emulateEncodeInto(encodeUtf8) : getTextEncoding().encodeUtf8Into, this.buffer = EMPTY_BUFFER, this.viewCache = EMPTY_VIEW, this.pos = 0;
  }
  ensureCapacity(size) {
    let required = this.pos + size;
    if (required > this.buffer.length) {
      let newLen = this.buffer.length || INITIAL_SIZE;
      for (; newLen < required; )
        newLen *= 2;
      let newBuf = new Uint8Array(newLen);
      this.pos > 0 && newBuf.set(this.buffer), this.buffer = newBuf;
    }
  }
  /**
   * The DataView over `buffer`, rebuilt only if the buffer has grown since it
   * was last used.
   */
  view() {
    let bytes = this.buffer, view = this.viewCache;
    if (view.byteLength === bytes.byteLength)
      return view;
    let newView = new DataView(bytes.buffer);
    return this.viewCache = newView, newView;
  }
  /**
   * Return all bytes written and reset this writer.
   */
  finish() {
    let result = this.buffer.slice(0, this.pos);
    return this.pos = 0, this.stackPos = [], result;
  }
  /**
   * Start a new fork for length-delimited data like a message
   * or a packed repeated field.
   *
   * Must be joined later with `join()`.
   */
  fork() {
    return this.stackPos.push(this.pos), this.ensureCapacity(DEFAULT_LEN_PREFIX_SIZE), this.buffer[this.pos++] = 0, this;
  }
  /**
   * Join the last fork. Write its length and bytes, then
   * return to the previous state.
   */
  join() {
    let forkPos = this.stackPos.pop();
    if (forkPos === void 0)
      throw new Error("invalid state, fork stack empty");
    let len = this.pos - forkPos - DEFAULT_LEN_PREFIX_SIZE, lenPrefixSize = varint32Size(len);
    return lenPrefixSize > DEFAULT_LEN_PREFIX_SIZE && (this.ensureCapacity(lenPrefixSize - DEFAULT_LEN_PREFIX_SIZE), this.buffer.copyWithin(forkPos + lenPrefixSize, forkPos + DEFAULT_LEN_PREFIX_SIZE, this.pos)), this.pos = forkPos, this.uint32(len), this.pos += len, this;
  }
  /**
   * Writes a tag (field number and wire type).
   *
   * Equivalent to `uint32( (fieldNo << 3 | type) >>> 0 )`.
   *
   * Generated code should compute the tag ahead of time and call `uint32()`.
   */
  tag(fieldNo, type2) {
    return this.uint32((fieldNo << 3 | type2) >>> 0);
  }
  /**
   * Write a chunk of raw bytes.
   */
  raw(chunk) {
    return this.ensureCapacity(chunk.length), this.buffer.set(chunk, this.pos), this.pos += chunk.length, this;
  }
  /**
   * Write a `uint32` value, an unsigned 32 bit varint.
   */
  uint32(value) {
    if (assertUInt32(value), this.ensureCapacity(5), value < 128)
      return this.buffer[this.pos++] = value, this;
    for (; value > 127; )
      this.buffer[this.pos++] = value & 127 | 128, value >>>= 7;
    return this.buffer[this.pos++] = value, this;
  }
  /**
   * Write a `int32` value, a signed 32 bit varint.
   */
  int32(value) {
    if (assertInt32(value), value >= 0)
      return this.uint32(value);
    this.ensureCapacity(10);
    for (let i = 0; i < 9; i++)
      this.buffer[this.pos++] = value & 127 | 128, value >>= 7;
    return this.buffer[this.pos++] = 1, this;
  }
  /**
   * Write a `bool` value, a varint.
   */
  bool(value) {
    return this.ensureCapacity(1), this.buffer[this.pos++] = value ? 1 : 0, this;
  }
  /**
   * Write a `bytes` value, length-delimited arbitrary data.
   */
  bytes(value) {
    return this.uint32(value.byteLength), this.raw(value);
  }
  /**
   * Write a `string` value, length-delimited data converted to UTF-8 text.
   */
  string(value) {
    typeof value != "string" && (value = String(value));
    let len = value.length;
    if (len <= ASCII_MAX_LENGTH) {
      this.ensureCapacity(len + 1);
      let ascii = this.buffer, pos = this.pos;
      ascii[pos++] = len;
      let i = 0;
      for (; i < len; i++) {
        let code = value.charCodeAt(i);
        if (code > 127)
          break;
        ascii[pos++] = code;
      }
      if (i == len)
        return this.pos = pos, this;
    }
    this.ensureCapacity(len * 3 + 5);
    let lenPrefixSizeGuess = varint32Size(len), buf = this.buffer, start = this.pos, { written } = this.encodeUtf8Into(value, buf.subarray(start + lenPrefixSizeGuess)), lenPrefixSize = varint32Size(written);
    return lenPrefixSize != lenPrefixSizeGuess && buf.copyWithin(start + lenPrefixSize, start + lenPrefixSizeGuess, start + lenPrefixSizeGuess + written), this.uint32(written), this.pos += written, this;
  }
  /**
   * Write a `float` value, 32-bit floating point number.
   */
  float(value) {
    return assertFloat32(value), this.ensureCapacity(4), this.view().setFloat32(this.pos, value, !0), this.pos += 4, this;
  }
  /**
   * Write a `double` value, a 64-bit floating point number.
   */
  double(value) {
    return this.ensureCapacity(8), this.view().setFloat64(this.pos, value, !0), this.pos += 8, this;
  }
  /**
   * Write a `fixed32` value, an unsigned, fixed-length 32-bit integer.
   */
  fixed32(value) {
    return assertUInt32(value), this.ensureCapacity(4), this.view().setUint32(this.pos, value, !0), this.pos += 4, this;
  }
  /**
   * Write a `sfixed32` value, a signed, fixed-length 32-bit integer.
   */
  sfixed32(value) {
    return assertInt32(value), this.ensureCapacity(4), this.view().setInt32(this.pos, value, !0), this.pos += 4, this;
  }
  /**
   * Write a `sint32` value, a signed, zigzag-encoded 32-bit varint.
   */
  sint32(value) {
    return assertInt32(value), this.uint32((value << 1 ^ value >> 31) >>> 0);
  }
  /**
   * Write a `sfixed64` value, a signed, fixed-length 64-bit integer.
   */
  sfixed64(value) {
    let tc = protoInt64.enc(value);
    this.ensureCapacity(8);
    let view = this.view();
    return view.setInt32(this.pos, tc.lo, !0), view.setInt32(this.pos + 4, tc.hi, !0), this.pos += 8, this;
  }
  /**
   * Write a `fixed64` value, an unsigned, fixed-length 64 bit integer.
   */
  fixed64(value) {
    let tc = protoInt64.uEnc(value);
    this.ensureCapacity(8);
    let view = this.view();
    return view.setInt32(this.pos, tc.lo, !0), view.setInt32(this.pos + 4, tc.hi, !0), this.pos += 8, this;
  }
  /**
   * Write a `int64` value, a signed 64-bit varint.
   */
  int64(value) {
    let tc = protoInt64.enc(value);
    return this.writeVarint64(tc.lo, tc.hi);
  }
  /**
   * Write a `sint64` value, a signed, zig-zag-encoded 64-bit varint.
   */
  sint64(value) {
    let tc = protoInt64.enc(value), sign = tc.hi >> 31, lo = tc.lo << 1 ^ sign, hi = (tc.hi << 1 | tc.lo >>> 31) ^ sign;
    return this.writeVarint64(lo, hi);
  }
  /**
   * Write a `uint64` value, an unsigned 64-bit varint.
   */
  uint64(value) {
    let tc = protoInt64.uEnc(value);
    return this.writeVarint64(tc.lo, tc.hi);
  }
  /**
   * Write a 64-bit varint directly into the buffer. Accepts the value as
   * split low/high 32-bit words.
   *
   * Ported from varint64write() to avoid the intermediate number[] buffer.
   * See https://github.com/protocolbuffers/protobuf/blob/8a71927d74a4ce34efe2d8769fda198f52d20d12/js/experimental/runtime/kernel/writer.js#L344
   */
  writeVarint64(lo, hi) {
    this.ensureCapacity(10);
    let buf = this.buffer, pos = this.pos;
    for (let i = 0; i < 28; i = i + 7) {
      let shift = lo >>> i, hasNext = !(!(shift >>> 7) && hi == 0);
      if (buf[pos++] = (hasNext ? shift | 128 : shift) & 255, !hasNext)
        return this.pos = pos, this;
    }
    let splitBits = lo >>> 28 & 15 | (hi & 7) << 4, hasMoreBits = hi >> 3 != 0;
    if (buf[pos++] = (hasMoreBits ? splitBits | 128 : splitBits) & 255, !hasMoreBits)
      return this.pos = pos, this;
    for (let i = 3; i < 31; i = i + 7) {
      let shift = hi >>> i, hasNext = !!(shift >>> 7);
      if (buf[pos++] = (hasNext ? shift | 128 : shift) & 255, !hasNext)
        return this.pos = pos, this;
    }
    return buf[pos++] = hi >>> 31 & 1, this.pos = pos, this;
  }
}, INITIAL_SIZE = 128, DEFAULT_LEN_PREFIX_SIZE = 1, EMPTY_BUFFER = new Uint8Array(0), EMPTY_VIEW = new DataView(EMPTY_BUFFER.buffer), ASCII_MAX_LENGTH = 32;
function varint32Size(value) {
  return value < 128 ? 1 : value < 16384 ? 2 : value < 2097152 ? 3 : value < 268435456 ? 4 : 5;
}
var BinaryReader = class {
  constructor(buf, decodeUtf8 = getTextEncoding().decodeUtf8) {
    this.decodeUtf8 = decodeUtf8, this.varint64Lo = 0, this.varint64Hi = 0, this.varint64 = varint64read, this.uint32 = varint32read, this.buf = buf, this.len = buf.length, this.pos = 0, this.view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  }
  /**
   * Reads a tag - field number and wire type. Tags are uint32 varints; values
   * that do not fit in uint32 are rejected.
   */
  tag() {
    let start = this.pos, tag = this.uint32(), bytesRead = this.pos - start;
    if (bytesRead > 5 || bytesRead == 5 && this.buf[this.pos - 1] > 15)
      throw new Error("illegal tag: varint overflows uint32");
    let fieldNo = tag >>> 3, wireType = tag & 7;
    if (fieldNo <= 0 || wireType > 5)
      throw new Error("illegal tag: field no " + fieldNo + " wire type " + wireType);
    return [fieldNo, wireType];
  }
  /**
   * Skip one element and return the skipped data.
   *
   * When skipping StartGroup, provide the tags field number to check for
   * matching field number in the EndGroup tag. Recursion into nested groups
   * is guarded by the `recursionLimit` argument: When the limit is reached,
   * this method throws.
   */
  skip(wireType, fieldNo, recursionLimit = 100) {
    let start = this.pos;
    switch (wireType) {
      case WireType.Varint:
        for (; this.buf[this.pos++] & 128; )
          ;
        break;
      // @ts-ignore TS7029: Fallthrough case in switch -- ignore instead of expect-error for compiler settings without noFallthroughCasesInSwitch: true
      case WireType.Bit64:
        this.pos += 4;
      case WireType.Bit32:
        this.pos += 4;
        break;
      case WireType.LengthDelimited:
        let len = this.uint32();
        this.pos += len;
        break;
      case WireType.StartGroup:
        if (recursionLimit <= 0)
          throw new Error("maximum recursion depth reached");
        for (; ; ) {
          let [fn, wt] = this.tag();
          if (wt === WireType.EndGroup) {
            if (fieldNo !== void 0 && fn !== fieldNo)
              throw new Error("invalid end group tag");
            break;
          }
          this.skip(wt, fn, recursionLimit - 1);
        }
        break;
      default:
        throw new Error("cant skip wire type " + wireType);
    }
    return this.assertBounds(), this.buf.subarray(start, this.pos);
  }
  /**
   * Throws error if position in byte array is out of range.
   */
  assertBounds() {
    if (this.pos > this.len)
      throw new RangeError("premature EOF");
  }
  /**
   * Read a `int32` field, a signed 32 bit varint.
   */
  int32() {
    return this.uint32() | 0;
  }
  /**
   * Read a `sint32` field, a signed, zigzag-encoded 32-bit varint.
   */
  sint32() {
    let zze = this.uint32();
    return zze >>> 1 ^ -(zze & 1);
  }
  /**
   * Read a `int64` field, a signed 64-bit varint.
   */
  int64() {
    return this.varint64(), protoInt64.dec(this.varint64Lo, this.varint64Hi);
  }
  /**
   * Read a `uint64` field, an unsigned 64-bit varint.
   */
  uint64() {
    return this.varint64(), protoInt64.uDec(this.varint64Lo, this.varint64Hi);
  }
  /**
   * Read a `sint64` field, a signed, zig-zag-encoded 64-bit varint.
   */
  sint64() {
    this.varint64();
    let lo = this.varint64Lo, hi = this.varint64Hi, s = -(lo & 1);
    return lo = (lo >>> 1 | (hi & 1) << 31) ^ s, hi = hi >>> 1 ^ s, protoInt64.dec(lo, hi);
  }
  /**
   * Read a `bool` field, a variant.
   */
  bool() {
    let b = this.buf[this.pos];
    return b < 128 ? (this.pos++, b !== 0) : (this.varint64(), this.varint64Lo !== 0 || this.varint64Hi !== 0);
  }
  /**
   * Read a `fixed32` field, an unsigned, fixed-length 32-bit integer.
   */
  fixed32() {
    return this.view.getUint32((this.pos += 4) - 4, !0);
  }
  /**
   * Read a `sfixed32` field, a signed, fixed-length 32-bit integer.
   */
  sfixed32() {
    return this.view.getInt32((this.pos += 4) - 4, !0);
  }
  /**
   * Read a `fixed64` field, an unsigned, fixed-length 64 bit integer.
   */
  fixed64() {
    return protoInt64.uDec(this.sfixed32(), this.sfixed32());
  }
  /**
   * Read a `fixed64` field, a signed, fixed-length 64-bit integer.
   */
  sfixed64() {
    return protoInt64.dec(this.sfixed32(), this.sfixed32());
  }
  /**
   * Read a `float` field, 32-bit floating point number.
   */
  float() {
    return this.view.getFloat32((this.pos += 4) - 4, !0);
  }
  /**
   * Read a `double` field, a 64-bit floating point number.
   */
  double() {
    return this.view.getFloat64((this.pos += 8) - 8, !0);
  }
  /**
   * Read a `bytes` field, length-delimited arbitrary data.
   */
  bytes() {
    let len = this.uint32(), start = this.pos;
    return this.pos += len, this.assertBounds(), this.buf.subarray(start, start + len);
  }
  /**
   * Read a `string` field, length-delimited data converted to UTF-8 text. If
   * `strict` is true, throw on invalid UTF-8 instead of substituting U+FFFD.
   */
  string(strict) {
    let len = this.uint32(), start = this.pos;
    this.pos += len, this.assertBounds();
    let buf = this.buf;
    if (len <= ASCII_MAX_LENGTH) {
      let codes = new Array(len);
      for (let i = 0; i < len; i++) {
        let byte = buf[start + i];
        if (byte > 127)
          return this.decodeUtf8(buf.subarray(start, this.pos), strict);
        codes[i] = byte;
      }
      return String.fromCharCode.apply(String, codes);
    }
    return this.decodeUtf8(buf.subarray(start, this.pos), strict);
  }
};
function assertInt32(arg) {
  if (typeof arg == "string")
    arg = Number(arg);
  else if (typeof arg != "number")
    throw new Error("invalid int32: " + typeof arg);
  if (!Number.isInteger(arg) || arg > INT32_MAX || arg < INT32_MIN)
    throw new Error("invalid int32: " + arg);
}
function assertUInt32(arg) {
  if (typeof arg == "string")
    arg = Number(arg);
  else if (typeof arg != "number")
    throw new Error("invalid uint32: " + typeof arg);
  if (!Number.isInteger(arg) || arg > UINT32_MAX || arg < 0)
    throw new Error("invalid uint32: " + arg);
}
function assertFloat32(arg) {
  if (typeof arg == "string") {
    let o = arg;
    if (arg = Number(arg), Number.isNaN(arg) && o !== "NaN")
      throw new Error("invalid float32: " + o);
  } else if (typeof arg != "number")
    throw new Error("invalid float32: " + typeof arg);
  if (!Number.isFinite(Math.fround(arg)) && Number.isFinite(arg))
    throw new Error("invalid float32: " + arg);
}

// javascript/node_modules/@bufbuild/protobuf/dist/esm/reflect/message.js
var NULL_VALUE = 0;
function localMessageMapper(field) {
  if (usesJsonRepresentation(field))
    return {
      toMessage: (local) => wktStructToReflect(local),
      toLocal: (message) => wktStructToLocal(message)
    };
  if (field.fieldKind == "message" && !field.oneof && isWrapperDesc(field.message)) {
    let wrapperDesc = field.message, valueLocalName = wrapperDesc.fields[0].localName;
    return {
      toMessage: (local) => {
        let message = create(wrapperDesc);
        return local !== void 0 && (message[valueLocalName] = local), message;
      },
      toLocal: (message) => message[valueLocalName]
    };
  }
  let childDesc = field.message;
  return {
    toMessage: (local) => local === void 0 ? create(childDesc) : local,
    toLocal: (message) => message
  };
}
function usesJsonRepresentation(field) {
  return field.message.typeName == "google.protobuf.Struct" && field.parent.typeName != "google.protobuf.Value";
}
function wktStructToReflect(json) {
  let struct = {
    $typeName: "google.protobuf.Struct",
    fields: {}
  };
  if (isObject(json))
    for (let k of Object.keys(json))
      setOwn(struct.fields, k, wktValueToReflect(json[k]));
  return struct;
}
function wktStructToLocal(val) {
  let json = {};
  for (let k of Object.keys(val.fields))
    setOwn(json, k, wktValueToLocal(val.fields[k]));
  return json;
}
function wktValueToLocal(val) {
  switch (val.kind.case) {
    case "structValue":
      return wktStructToLocal(val.kind.value);
    case "listValue":
      return val.kind.value.values.map(wktValueToLocal);
    case "nullValue":
    case void 0:
      return null;
    default:
      return val.kind.value;
  }
}
function wktValueToReflect(json) {
  let value = {
    $typeName: "google.protobuf.Value",
    kind: { case: void 0 }
  };
  switch (typeof json) {
    case "number":
      value.kind = { case: "numberValue", value: json };
      break;
    case "string":
      value.kind = { case: "stringValue", value: json };
      break;
    case "boolean":
      value.kind = { case: "boolValue", value: json };
      break;
    case "object":
      if (json === null)
        value.kind = { case: "nullValue", value: NULL_VALUE };
      else if (Array.isArray(json)) {
        let listValue = {
          $typeName: "google.protobuf.ListValue",
          values: []
        };
        if (Array.isArray(json))
          for (let e of json)
            listValue.values.push(wktValueToReflect(e));
        value.kind = {
          case: "listValue",
          value: listValue
        };
      } else
        value.kind = {
          case: "structValue",
          value: wktStructToReflect(json)
        };
      break;
  }
  return value;
}

// javascript/node_modules/@bufbuild/protobuf/dist/esm/wire/base64-encoding.js
var nativeSetFromBase64 = Uint8Array.prototype.setFromBase64;
function base64Decode(base64Str) {
  let len = base64Str.length, size = len - (len + 3 >> 2);
  (len & 3) == 0 && base64Str[len - 1] == "=" && (size -= base64Str[len - 2] == "=" ? 2 : 1);
  let bytes = new Uint8Array(size), written = -1;
  if (nativeSetFromBase64)
    try {
      let result = nativeSetFromBase64.call(bytes, base64Str);
      result.read == len && (written = result.written);
    } catch {
    }
  return written < 0 && (written = setFromBase64(bytes, base64Str)), written == size ? bytes : bytes.subarray(0, written);
}
function setFromBase64(bytes, base64Str) {
  let table = getDecodeTable(), bytePos = 0, groupPos = 0, b, p = 0;
  for (let i = 0; i < base64Str.length; i++) {
    if (b = table[base64Str.charCodeAt(i)], b === void 0)
      switch (base64Str[i]) {
        // @ts-ignore TS7029: Fallthrough case in switch -- ignore instead of expect-error for compiler settings without noFallthroughCasesInSwitch: true
        case "=":
          groupPos = 0;
        // reset state when padding found
        case `
`:
        case "\r":
        case "	":
        case " ":
          continue;
        // skip white-space, and padding
        default:
          throw Error("invalid base64 string");
      }
    switch (groupPos) {
      case 0:
        p = b, groupPos = 1;
        break;
      case 1:
        bytes[bytePos++] = p << 2 | (b & 48) >> 4, p = b, groupPos = 2;
        break;
      case 2:
        bytes[bytePos++] = (p & 15) << 4 | (b & 60) >> 2, p = b, groupPos = 3;
        break;
      case 3:
        bytes[bytePos++] = (p & 3) << 6 | b, groupPos = 0;
        break;
    }
  }
  if (groupPos == 1)
    throw Error("invalid base64 string");
  return bytePos;
}
var nativeToBase64 = Uint8Array.prototype.toBase64;
var encodeTableStd, encodeTableUrl, decodeTable;
function getEncodeTable(encoding) {
  return encodeTableStd || (encodeTableStd = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/".split(""), encodeTableUrl = encodeTableStd.slice(0, -2).concat("-", "_")), encoding == "url" ? (
    // biome-ignore lint/style/noNonNullAssertion: TS fails to narrow down
    encodeTableUrl
  ) : encodeTableStd;
}
function getDecodeTable() {
  if (!decodeTable) {
    decodeTable = [];
    let encodeTable = getEncodeTable("std");
    for (let i = 0; i < encodeTable.length; i++)
      decodeTable[encodeTable[i].charCodeAt(0)] = i;
    decodeTable[45] = encodeTable.indexOf("+"), decodeTable[95] = encodeTable.indexOf("/");
  }
  return decodeTable;
}

// javascript/node_modules/@bufbuild/protobuf/dist/esm/reflect/names.js
function protoCamelCase(snakeCase) {
  let capNext = !1, b = [];
  for (let i = 0; i < snakeCase.length; i++) {
    let c = snakeCase.charAt(i);
    switch (c) {
      case "_":
        capNext = !0;
        break;
      case "0":
      case "1":
      case "2":
      case "3":
      case "4":
      case "5":
      case "6":
      case "7":
      case "8":
      case "9":
        b.push(c), capNext = !1;
        break;
      default:
        capNext && (capNext = !1, c = c.toUpperCase()), b.push(c);
        break;
    }
  }
  return b.join("");
}
var reservedObjectProperties = /* @__PURE__ */ new Set([
  // names reserved by JavaScript
  "constructor",
  "toString",
  "toJSON",
  "valueOf"
]);
function safeObjectProperty(name) {
  return reservedObjectProperties.has(name) ? name + "$" : name;
}

// javascript/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/restore-json-names.js
function restoreJsonNames(message) {
  for (let f of message.field)
    unsafeIsSetExplicit(f, "jsonName") || (f.jsonName = protoCamelCase(f.name));
  message.nestedType.forEach(restoreJsonNames);
}

// javascript/node_modules/@bufbuild/protobuf/dist/esm/wire/text-format.js
function parseTextFormatEnumValue(descEnum, value) {
  let enumValue = descEnum.values.find((v) => v.name === value);
  if (!enumValue)
    throw new Error(`cannot parse ${descEnum} default value: ${value}`);
  return enumValue.number;
}
function parseTextFormatScalarValue(type2, value) {
  switch (type2) {
    case ScalarType.STRING:
      return value;
    case ScalarType.BYTES: {
      let u = unescapeBytesDefaultValue(value);
      if (u === !1)
        throw new Error(`cannot parse ${ScalarType[type2]} default value: ${value}`);
      return u;
    }
    case ScalarType.INT64:
    case ScalarType.SFIXED64:
    case ScalarType.SINT64:
      return protoInt64.parse(value);
    case ScalarType.UINT64:
    case ScalarType.FIXED64:
      return protoInt64.uParse(value);
    case ScalarType.DOUBLE:
    case ScalarType.FLOAT:
      switch (value) {
        case "inf":
          return Number.POSITIVE_INFINITY;
        case "-inf":
          return Number.NEGATIVE_INFINITY;
        case "nan":
          return Number.NaN;
        default:
          return parseFloat(value);
      }
    case ScalarType.BOOL:
      return value === "true";
    case ScalarType.INT32:
    case ScalarType.UINT32:
    case ScalarType.SINT32:
    case ScalarType.FIXED32:
    case ScalarType.SFIXED32:
      return parseInt(value, 10);
  }
}
function unescapeBytesDefaultValue(str) {
  let b = [], input = {
    tail: str,
    c: "",
    next() {
      return this.tail.length == 0 ? !1 : (this.c = this.tail[0], this.tail = this.tail.substring(1), !0);
    },
    take(n) {
      if (this.tail.length >= n) {
        let r = this.tail.substring(0, n);
        return this.tail = this.tail.substring(n), r;
      }
      return !1;
    }
  };
  for (; input.next(); )
    switch (input.c) {
      case "\\":
        if (input.next())
          switch (input.c) {
            case "\\":
              b.push(input.c.charCodeAt(0));
              break;
            case "b":
              b.push(8);
              break;
            case "f":
              b.push(12);
              break;
            case "n":
              b.push(10);
              break;
            case "r":
              b.push(13);
              break;
            case "t":
              b.push(9);
              break;
            case "v":
              b.push(11);
              break;
            case "0":
            case "1":
            case "2":
            case "3":
            case "4":
            case "5":
            case "6":
            case "7": {
              let s = input.c, t = input.take(2);
              if (t === !1)
                return !1;
              let n = parseInt(s + t, 8);
              if (Number.isNaN(n))
                return !1;
              b.push(n);
              break;
            }
            case "x": {
              let s = input.c, t = input.take(2);
              if (t === !1)
                return !1;
              let n = parseInt(s + t, 16);
              if (Number.isNaN(n))
                return !1;
              b.push(n);
              break;
            }
            case "u": {
              let s = input.c, t = input.take(4);
              if (t === !1)
                return !1;
              let n = parseInt(s + t, 16);
              if (Number.isNaN(n))
                return !1;
              let chunk = new Uint8Array(4);
              new DataView(chunk.buffer).setInt32(0, n, !0), b.push(chunk[0], chunk[1], chunk[2], chunk[3]);
              break;
            }
            case "U": {
              let s = input.c, t = input.take(8);
              if (t === !1)
                return !1;
              let tc = protoInt64.uEnc(s + t), chunk = new Uint8Array(8), view = new DataView(chunk.buffer);
              view.setInt32(0, tc.lo, !0), view.setInt32(4, tc.hi, !0), b.push(chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7]);
              break;
            }
          }
        break;
      default:
        b.push(input.c.charCodeAt(0));
    }
  return new Uint8Array(b);
}

// javascript/node_modules/@bufbuild/protobuf/dist/esm/reflect/nested-types.js
function* nestedTypes(desc) {
  switch (desc.kind) {
    case "file":
      for (let message of desc.messages)
        yield message, yield* nestedTypes(message);
      yield* desc.enums, yield* desc.services, yield* desc.extensions;
      break;
    case "message":
      for (let message of desc.nestedMessages)
        yield message, yield* nestedTypes(message);
      yield* desc.nestedEnums, yield* desc.nestedExtensions;
      break;
  }
}

// javascript/node_modules/@bufbuild/protobuf/dist/esm/registry.js
function createFileRegistry(...args) {
  return buildFileRegistry(args, assertValidNames);
}
function createEmbeddedFileRegistry(fileDescriptorProto, resolve) {
  return buildFileRegistry([fileDescriptorProto, resolve]);
}
function buildFileRegistry(args, check) {
  let registry = createBaseRegistry();
  if (!args.length)
    return registry;
  if ("$typeName" in args[0] && args[0].$typeName == "google.protobuf.FileDescriptorSet") {
    for (let file2 of args[0].file)
      check?.(file2), addFile(file2, registry);
    return registry;
  }
  if ("$typeName" in args[0]) {
    let recurseDeps = function(file2) {
      let deps = [];
      for (let protoFileName of file2.dependency) {
        if (registry.getFile(protoFileName) != null || seen.has(protoFileName))
          continue;
        let dep = resolve(protoFileName);
        if (!dep)
          throw new Error(`Unable to resolve ${protoFileName}, imported by ${file2.name}`);
        "kind" in dep ? registry.addFile(dep, !1, !0) : (seen.add(dep.name), deps.push(dep));
      }
      return deps.concat(...deps.map(recurseDeps));
    }, input = args[0], resolve = args[1], seen = /* @__PURE__ */ new Set();
    for (let file2 of [input, ...recurseDeps(input)].reverse())
      check?.(file2), addFile(file2, registry);
  } else
    for (let fileReg of args)
      for (let file2 of fileReg.files)
        registry.addFile(file2);
  return registry;
}
var identifierRe = /^[A-Za-z0-9_]+$/;
function assertValidNames(file2) {
  let check = (kind, name) => {
    if (!identifierRe.test(name))
      throw new Error(`${file2.name}: invalid ${kind} name ${JSON.stringify(name)}`);
  }, checkEnum = (enumType) => {
    check("enum", enumType.name);
    for (let value of enumType.value)
      check("enum value", value.name);
  }, checkMessage = (message) => {
    check("message", message.name);
    for (let field of message.field)
      check("field", field.name);
    for (let oneof of message.oneofDecl)
      check("oneof", oneof.name);
    for (let extension of message.extension)
      check("extension", extension.name);
    message.nestedType.forEach(checkMessage), message.enumType.forEach(checkEnum);
  };
  file2.messageType.forEach(checkMessage), file2.enumType.forEach(checkEnum);
  for (let extension of file2.extension)
    check("extension", extension.name);
  for (let service of file2.service) {
    check("service", service.name);
    for (let method of service.method)
      check("method", method.name);
  }
}
function createBaseRegistry() {
  let types = /* @__PURE__ */ new Map(), extendees = /* @__PURE__ */ new Map(), files = /* @__PURE__ */ new Map();
  return {
    kind: "registry",
    types,
    extendees,
    [Symbol.iterator]() {
      return types.values();
    },
    get files() {
      return files.values();
    },
    addFile(file2, skipTypes, withDeps) {
      if (files.set(file2.proto.name, file2), !skipTypes)
        for (let type2 of nestedTypes(file2))
          this.add(type2);
      if (withDeps)
        for (let f of file2.dependencies)
          this.addFile(f, skipTypes, withDeps);
    },
    add(desc) {
      if (desc.kind == "extension") {
        let numberToExt = extendees.get(desc.extendee.typeName);
        numberToExt || extendees.set(
          desc.extendee.typeName,
          // biome-ignore lint/suspicious/noAssignInExpressions: no
          numberToExt = /* @__PURE__ */ new Map()
        ), numberToExt.set(desc.number, desc);
      }
      types.set(desc.typeName, desc);
    },
    get(typeName) {
      return types.get(typeName);
    },
    getFile(fileName) {
      return files.get(fileName);
    },
    getMessage(typeName) {
      let t = types.get(typeName);
      return t?.kind == "message" ? t : void 0;
    },
    getEnum(typeName) {
      let t = types.get(typeName);
      return t?.kind == "enum" ? t : void 0;
    },
    getExtension(typeName) {
      let t = types.get(typeName);
      return t?.kind == "extension" ? t : void 0;
    },
    getExtensionFor(extendee, no) {
      var _a;
      return (_a = extendees.get(extendee.typeName)) === null || _a === void 0 ? void 0 : _a.get(no);
    },
    getService(typeName) {
      let t = types.get(typeName);
      return t?.kind == "service" ? t : void 0;
    }
  };
}
var EDITION_PROTO22 = 998, EDITION_PROTO32 = 999, EDITION_UNSTABLE = 9999, TYPE_STRING = 9, TYPE_GROUP = 10, TYPE_MESSAGE = 11, TYPE_BYTES = 12, TYPE_ENUM = 14, LABEL_REPEATED = 3, LABEL_REQUIRED = 2, JS_STRING = 1, IDEMPOTENCY_UNKNOWN = 0, EXPLICIT = 1, IMPLICIT3 = 2, LEGACY_REQUIRED = 3, PACKED = 1, DELIMITED = 2, OPEN = 1, VERIFY = 2;
var maximumEdition = 1002, featureDefaults = {
  // EDITION_PROTO2
  998: {
    fieldPresence: 1,
    // EXPLICIT,
    enumType: 2,
    // CLOSED,
    repeatedFieldEncoding: 2,
    // EXPANDED,
    utf8Validation: 3,
    // NONE,
    messageEncoding: 1,
    // LENGTH_PREFIXED,
    jsonFormat: 2,
    // LEGACY_BEST_EFFORT,
    enforceNamingStyle: 2,
    // STYLE_LEGACY,
    defaultSymbolVisibility: 1,
    // EXPORT_ALL,
    enforceProtoLimits: 1
    // LEGACY_NO_EXPLICIT_LIMITS,
  },
  // EDITION_PROTO3
  999: {
    fieldPresence: 2,
    // IMPLICIT,
    enumType: 1,
    // OPEN,
    repeatedFieldEncoding: 1,
    // PACKED,
    utf8Validation: 2,
    // VERIFY,
    messageEncoding: 1,
    // LENGTH_PREFIXED,
    jsonFormat: 1,
    // ALLOW,
    enforceNamingStyle: 2,
    // STYLE_LEGACY,
    defaultSymbolVisibility: 1,
    // EXPORT_ALL,
    enforceProtoLimits: 1
    // LEGACY_NO_EXPLICIT_LIMITS,
  },
  // EDITION_2023
  1e3: {
    fieldPresence: 1,
    // EXPLICIT,
    enumType: 1,
    // OPEN,
    repeatedFieldEncoding: 1,
    // PACKED,
    utf8Validation: 2,
    // VERIFY,
    messageEncoding: 1,
    // LENGTH_PREFIXED,
    jsonFormat: 1,
    // ALLOW,
    enforceNamingStyle: 2,
    // STYLE_LEGACY,
    defaultSymbolVisibility: 1,
    // EXPORT_ALL,
    enforceProtoLimits: 1
    // LEGACY_NO_EXPLICIT_LIMITS,
  },
  // EDITION_2024
  1001: {
    fieldPresence: 1,
    // EXPLICIT,
    enumType: 1,
    // OPEN,
    repeatedFieldEncoding: 1,
    // PACKED,
    utf8Validation: 2,
    // VERIFY,
    messageEncoding: 1,
    // LENGTH_PREFIXED,
    jsonFormat: 1,
    // ALLOW,
    enforceNamingStyle: 1,
    // STYLE2024,
    defaultSymbolVisibility: 2,
    // EXPORT_TOP_LEVEL,
    enforceProtoLimits: 1
    // LEGACY_NO_EXPLICIT_LIMITS,
  },
  // EDITION_2026
  1002: {
    fieldPresence: 1,
    // EXPLICIT,
    enumType: 1,
    // OPEN,
    repeatedFieldEncoding: 1,
    // PACKED,
    utf8Validation: 2,
    // VERIFY,
    messageEncoding: 1,
    // LENGTH_PREFIXED,
    jsonFormat: 1,
    // ALLOW,
    enforceNamingStyle: 3,
    // STYLE2026,
    defaultSymbolVisibility: 4,
    // STRICT,
    enforceProtoLimits: 2
    // PROTO_LIMITS2026,
  }
};
function addFile(proto, reg) {
  var _a, _b;
  let file2 = {
    kind: "file",
    proto,
    deprecated: (_b = (_a = proto.options) === null || _a === void 0 ? void 0 : _a.deprecated) !== null && _b !== void 0 ? _b : !1,
    edition: getFileEdition(proto),
    name: proto.name.replace(/\.proto$/, ""),
    dependencies: findFileDependencies(proto, reg),
    enums: [],
    messages: [],
    extensions: [],
    services: [],
    toString() {
      return `file ${proto.name}`;
    }
  }, mapEntriesStore = /* @__PURE__ */ new Map(), mapEntries = {
    get(typeName) {
      return mapEntriesStore.get(typeName);
    },
    add(desc) {
      var _a2;
      assert(((_a2 = desc.proto.options) === null || _a2 === void 0 ? void 0 : _a2.mapEntry) === !0), mapEntriesStore.set(desc.typeName, desc);
    }
  };
  for (let enumProto of proto.enumType)
    addEnum(enumProto, file2, void 0, reg);
  for (let messageProto of proto.messageType)
    addMessage(messageProto, file2, void 0, reg, mapEntries);
  for (let serviceProto of proto.service)
    addService(serviceProto, file2, reg);
  addExtensions(file2, reg);
  for (let mapEntry of mapEntriesStore.values())
    addFields(mapEntry, reg, mapEntries);
  for (let message of file2.messages)
    addFields(message, reg, mapEntries), addExtensions(message, reg);
  reg.addFile(file2, !0);
}
function addExtensions(desc, reg) {
  switch (desc.kind) {
    case "file":
      for (let proto of desc.proto.extension) {
        let ext = newField(proto, desc, reg);
        desc.extensions.push(ext), reg.add(ext);
      }
      break;
    case "message":
      for (let proto of desc.proto.extension) {
        let ext = newField(proto, desc, reg);
        desc.nestedExtensions.push(ext), reg.add(ext);
      }
      for (let message of desc.nestedMessages)
        addExtensions(message, reg);
      break;
  }
}
function addFields(message, reg, mapEntries) {
  let allOneofs = message.proto.oneofDecl.map((proto) => newOneof(proto, message)), oneofsSeen = /* @__PURE__ */ new Set();
  for (let proto of message.proto.field) {
    let oneof = findOneof(proto, allOneofs), field = newField(proto, message, reg, oneof, mapEntries);
    message.fields.push(field), message.field[field.localName] = field, oneof === void 0 ? message.members.push(field) : (oneof.fields.push(field), oneofsSeen.has(oneof) || (oneofsSeen.add(oneof), message.members.push(oneof)));
  }
  for (let oneof of allOneofs.filter((o) => oneofsSeen.has(o)))
    message.oneofs.push(oneof);
  for (let child of message.nestedMessages)
    addFields(child, reg, mapEntries);
}
function addEnum(proto, file2, parent, reg) {
  var _a, _b, _c, _d, _e, _f, _g, _h, _j;
  let sharedPrefix = findEnumSharedPrefix(proto.name, proto.value), desc = {
    kind: "enum",
    proto,
    deprecated: (_b = (_a = proto.options) === null || _a === void 0 ? void 0 : _a.deprecated) !== null && _b !== void 0 ? _b : !1,
    file: file2,
    parent,
    open: !0,
    name: proto.name,
    typeName: makeTypeName(proto, parent, file2),
    value: {},
    values: [],
    sharedPrefix,
    toString() {
      return `enum ${this.typeName}`;
    }
  };
  desc.open = isEnumOpen(desc), reg.add(desc);
  for (let p of proto.value) {
    let name = p.name, value = {
      kind: "enum_value",
      proto: p,
      deprecated: (_d = (_c = p.options) === null || _c === void 0 ? void 0 : _c.deprecated) !== null && _d !== void 0 ? _d : !1,
      parent: desc,
      name,
      localName: safeObjectProperty(sharedPrefix == null ? name : name.substring(sharedPrefix.length)),
      number: p.number,
      jsonName: (_e = findEnumValueJsonName(p)) !== null && _e !== void 0 ? _e : name,
      toString() {
        return `enum value ${desc.typeName}.${name}`;
      }
    };
    desc.values.push(value), (_f = (_h = desc.value)[_j = p.number]) !== null && _f !== void 0 || (_h[_j] = value);
  }
  ((_g = parent?.nestedEnums) !== null && _g !== void 0 ? _g : file2.enums).push(desc);
}
function addMessage(proto, file2, parent, reg, mapEntries) {
  var _a, _b, _c, _d;
  let desc = {
    kind: "message",
    proto,
    deprecated: (_b = (_a = proto.options) === null || _a === void 0 ? void 0 : _a.deprecated) !== null && _b !== void 0 ? _b : !1,
    file: file2,
    parent,
    name: proto.name,
    typeName: makeTypeName(proto, parent, file2),
    fields: [],
    field: {},
    oneofs: [],
    members: [],
    nestedEnums: [],
    nestedMessages: [],
    nestedExtensions: [],
    toString() {
      return `message ${this.typeName}`;
    }
  };
  ((_c = proto.options) === null || _c === void 0 ? void 0 : _c.mapEntry) === !0 ? mapEntries.add(desc) : (((_d = parent?.nestedMessages) !== null && _d !== void 0 ? _d : file2.messages).push(desc), reg.add(desc));
  for (let enumProto of proto.enumType)
    addEnum(enumProto, file2, desc, reg);
  for (let messageProto of proto.nestedType)
    addMessage(messageProto, file2, desc, reg, mapEntries);
}
function addService(proto, file2, reg) {
  var _a, _b;
  let desc = {
    kind: "service",
    proto,
    deprecated: (_b = (_a = proto.options) === null || _a === void 0 ? void 0 : _a.deprecated) !== null && _b !== void 0 ? _b : !1,
    file: file2,
    name: proto.name,
    typeName: makeTypeName(proto, void 0, file2),
    methods: [],
    method: {},
    toString() {
      return `service ${this.typeName}`;
    }
  };
  file2.services.push(desc), reg.add(desc);
  for (let methodProto of proto.method) {
    let method = newMethod(methodProto, desc, reg);
    desc.methods.push(method), desc.method[method.localName] = method;
  }
}
function newMethod(proto, parent, reg) {
  var _a, _b, _c, _d;
  let methodKind;
  proto.clientStreaming && proto.serverStreaming ? methodKind = "bidi_streaming" : proto.clientStreaming ? methodKind = "client_streaming" : proto.serverStreaming ? methodKind = "server_streaming" : methodKind = "unary";
  let input = reg.getMessage(trimLeadingDot(proto.inputType)), output = reg.getMessage(trimLeadingDot(proto.outputType));
  assert(input, `invalid MethodDescriptorProto: input_type ${proto.inputType} not found`), assert(output, `invalid MethodDescriptorProto: output_type ${proto.inputType} not found`);
  let name = proto.name;
  return {
    kind: "rpc",
    proto,
    deprecated: (_b = (_a = proto.options) === null || _a === void 0 ? void 0 : _a.deprecated) !== null && _b !== void 0 ? _b : !1,
    parent,
    name,
    localName: safeObjectProperty(name.length ? safeObjectProperty(name[0].toLowerCase() + name.substring(1)) : name),
    methodKind,
    input,
    output,
    idempotency: (_d = (_c = proto.options) === null || _c === void 0 ? void 0 : _c.idempotencyLevel) !== null && _d !== void 0 ? _d : IDEMPOTENCY_UNKNOWN,
    toString() {
      return `rpc ${parent.typeName}.${name}`;
    }
  };
}
function newOneof(proto, parent) {
  return {
    kind: "oneof",
    proto,
    deprecated: !1,
    parent,
    fields: [],
    name: proto.name,
    localName: safeObjectProperty(protoCamelCase(proto.name)),
    toString() {
      return `oneof ${parent.typeName}.${this.name}`;
    }
  };
}
function newField(proto, parentOrFile, reg, oneof, mapEntries) {
  var _a, _b, _c;
  let isExtension = mapEntries === void 0, field = {
    kind: "field",
    proto,
    deprecated: (_b = (_a = proto.options) === null || _a === void 0 ? void 0 : _a.deprecated) !== null && _b !== void 0 ? _b : !1,
    name: proto.name,
    number: proto.number,
    scalar: void 0,
    message: void 0,
    enum: void 0,
    presence: getFieldPresence(proto, oneof, isExtension, parentOrFile),
    utf8Validation: isUtf8Validated(proto, parentOrFile),
    listKind: void 0,
    mapKind: void 0,
    mapKey: void 0,
    delimitedEncoding: void 0,
    packed: void 0,
    longAsString: !1,
    getDefaultValue: void 0
  }, toStr;
  if (isExtension) {
    let file2 = parentOrFile.kind == "file" ? parentOrFile : parentOrFile.file, parent = parentOrFile.kind == "file" ? void 0 : parentOrFile, typeName = makeTypeName(proto, parent, file2);
    field.kind = "extension", field.file = file2, field.parent = parent, field.oneof = void 0, field.typeName = typeName, field.jsonName = `[${typeName}]`, toStr = () => `extension ${typeName}`;
    let extendee = reg.getMessage(trimLeadingDot(proto.extendee));
    assert(extendee, `invalid FieldDescriptorProto: extendee ${proto.extendee} not found`), field.extendee = extendee;
  } else {
    let parent = parentOrFile;
    assert(parent.kind == "message"), field.parent = parent, field.oneof = oneof, field.localName = oneof ? protoCamelCase(proto.name) : safeObjectProperty(protoCamelCase(proto.name)), field.jsonName = proto.jsonName, toStr = () => `field ${parent.typeName}.${proto.name}`;
  }
  Object.defineProperty(field, "toString", {
    value: toStr,
    writable: !0,
    enumerable: !0,
    configurable: !0
  });
  let label = proto.label, type2 = proto.type, jstype = (_c = proto.options) === null || _c === void 0 ? void 0 : _c.jstype;
  if (label === LABEL_REPEATED) {
    let mapEntry = type2 == TYPE_MESSAGE ? mapEntries?.get(trimLeadingDot(proto.typeName)) : void 0;
    if (mapEntry) {
      field.fieldKind = "map";
      let { key: key2, value } = findMapEntryFields(mapEntry);
      return field.mapKey = key2.scalar, field.mapKind = value.fieldKind, field.message = value.message, field.delimitedEncoding = !1, field.enum = value.enum, field.scalar = value.scalar, field;
    }
    switch (field.fieldKind = "list", type2) {
      case TYPE_MESSAGE:
      case TYPE_GROUP:
        field.listKind = "message", field.message = reg.getMessage(trimLeadingDot(proto.typeName)), assert(field.message), field.delimitedEncoding = isDelimitedEncoding(proto, parentOrFile);
        break;
      case TYPE_ENUM:
        field.listKind = "enum", field.enum = reg.getEnum(trimLeadingDot(proto.typeName)), assert(field.enum);
        break;
      default:
        field.listKind = "scalar", field.scalar = type2, field.longAsString = jstype == JS_STRING;
        break;
    }
    return field.packed = isPackedField(proto, parentOrFile), field;
  }
  switch (type2) {
    case TYPE_MESSAGE:
    case TYPE_GROUP:
      field.fieldKind = "message", field.message = reg.getMessage(trimLeadingDot(proto.typeName)), assert(field.message, `invalid FieldDescriptorProto: type_name ${proto.typeName} not found`), field.delimitedEncoding = isDelimitedEncoding(proto, parentOrFile), field.getDefaultValue = () => {
      };
      break;
    case TYPE_ENUM: {
      let enumeration = reg.getEnum(trimLeadingDot(proto.typeName));
      assert(enumeration !== void 0, `invalid FieldDescriptorProto: type_name ${proto.typeName} not found`), field.fieldKind = "enum", field.enum = reg.getEnum(trimLeadingDot(proto.typeName)), field.getDefaultValue = () => unsafeIsSetExplicit(proto, "defaultValue") ? parseTextFormatEnumValue(enumeration, proto.defaultValue) : void 0;
      break;
    }
    default: {
      field.fieldKind = "scalar", field.scalar = type2, field.longAsString = jstype == JS_STRING, field.getDefaultValue = () => unsafeIsSetExplicit(proto, "defaultValue") ? parseTextFormatScalarValue(type2, proto.defaultValue) : void 0;
      break;
    }
  }
  return field;
}
function getFileEdition(proto) {
  switch (proto.syntax) {
    case "":
    case "proto2":
      return EDITION_PROTO22;
    case "proto3":
      return EDITION_PROTO32;
    case "editions":
      if (proto.edition === EDITION_UNSTABLE)
        return maximumEdition;
      if (proto.edition in featureDefaults)
        return proto.edition;
      throw new Error(`${proto.name}: unsupported edition`);
    default:
      throw new Error(`${proto.name}: unsupported syntax "${proto.syntax}"`);
  }
}
function findFileDependencies(proto, reg) {
  return proto.dependency.map((wantName) => {
    let dep = reg.getFile(wantName);
    if (!dep)
      throw new Error(`Cannot find ${wantName}, imported by ${proto.name}`);
    return dep;
  });
}
function findEnumSharedPrefix(enumName, values) {
  let prefix = camelToSnakeCase(enumName) + "_";
  for (let value of values) {
    if (!value.name.toLowerCase().startsWith(prefix))
      return;
    let shortName = value.name.substring(prefix.length);
    if (shortName.length == 0 || /^\d/.test(shortName))
      return;
  }
  return prefix;
}
function findEnumValueJsonName(proto) {
  var _a, _b;
  let jsonName;
  for (let uf of (_b = (_a = proto.options) === null || _a === void 0 ? void 0 : _a.$unknown) !== null && _b !== void 0 ? _b : []) {
    if (uf.no !== 998 || uf.wireType !== WireType.LengthDelimited)
      continue;
    let reader = new BinaryReader(new BinaryReader(uf.data).bytes());
    for (; reader.pos < reader.len; ) {
      let [no, wireType] = reader.tag();
      no === 1 && wireType === WireType.LengthDelimited ? jsonName = reader.string() : reader.skip(wireType, no);
    }
  }
  return jsonName;
}
function camelToSnakeCase(camel) {
  return (camel.substring(0, 1) + camel.substring(1).replace(/[A-Z]/g, (c) => "_" + c)).toLowerCase();
}
function makeTypeName(proto, parent, file2) {
  let typeName;
  return parent ? typeName = `${parent.typeName}.${proto.name}` : file2.proto.package.length > 0 ? typeName = `${file2.proto.package}.${proto.name}` : typeName = `${proto.name}`, typeName;
}
function trimLeadingDot(typeName) {
  return typeName.startsWith(".") ? typeName.substring(1) : typeName;
}
function findOneof(proto, allOneofs) {
  if (!unsafeIsSetExplicit(proto, "oneofIndex") || proto.proto3Optional)
    return;
  let oneof = allOneofs[proto.oneofIndex];
  return assert(oneof, `invalid FieldDescriptorProto: oneof #${proto.oneofIndex} for field #${proto.number} not found`), oneof;
}
function getFieldPresence(proto, oneof, isExtension, parent) {
  if (proto.label == LABEL_REQUIRED)
    return LEGACY_REQUIRED;
  if (proto.label == LABEL_REPEATED)
    return IMPLICIT3;
  if (oneof || proto.proto3Optional || isExtension)
    return EXPLICIT;
  let resolved = resolveFeature("fieldPresence", { proto, parent });
  return resolved == IMPLICIT3 && (proto.type == TYPE_MESSAGE || proto.type == TYPE_GROUP) ? EXPLICIT : resolved;
}
function isPackedField(proto, parent) {
  if (proto.label != LABEL_REPEATED)
    return !1;
  switch (proto.type) {
    case TYPE_STRING:
    case TYPE_BYTES:
    case TYPE_GROUP:
    case TYPE_MESSAGE:
      return !1;
  }
  let o = proto.options;
  return o && unsafeIsSetExplicit(o, "packed") ? o.packed : PACKED == resolveFeature("repeatedFieldEncoding", {
    proto,
    parent
  });
}
function findMapEntryFields(mapEntry) {
  let key2 = mapEntry.fields.find((f) => f.number === 1), value = mapEntry.fields.find((f) => f.number === 2);
  return assert(key2 && key2.fieldKind == "scalar" && key2.scalar != ScalarType.BYTES && key2.scalar != ScalarType.FLOAT && key2.scalar != ScalarType.DOUBLE && value && value.fieldKind != "list" && value.fieldKind != "map"), { key: key2, value };
}
function isEnumOpen(desc) {
  var _a;
  return OPEN == resolveFeature("enumType", {
    proto: desc.proto,
    parent: (_a = desc.parent) !== null && _a !== void 0 ? _a : desc.file
  });
}
function isDelimitedEncoding(proto, parent) {
  return proto.type == TYPE_GROUP ? !0 : DELIMITED == resolveFeature("messageEncoding", {
    proto,
    parent
  });
}
function isUtf8Validated(proto, parent) {
  return VERIFY == resolveFeature("utf8Validation", {
    proto,
    parent
  });
}
function resolveFeature(name, ref) {
  var _a, _b;
  let featureSet = (_a = ref.proto.options) === null || _a === void 0 ? void 0 : _a.features;
  if (featureSet) {
    let val = featureSet[name];
    if (val != 0)
      return val;
  }
  if ("kind" in ref) {
    if (ref.kind == "message")
      return resolveFeature(name, (_b = ref.parent) !== null && _b !== void 0 ? _b : ref.file);
    let editionDefaults = featureDefaults[ref.edition];
    if (!editionDefaults)
      throw new Error(`feature default for edition ${ref.edition} not found`);
    return editionDefaults[name];
  }
  return resolveFeature(name, ref.parent);
}
function assert(condition, msg) {
  if (!condition)
    throw new Error(msg);
}

// javascript/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/boot.js
function boot(boot2) {
  let root = bootFileDescriptorProto(boot2);
  return root.messageType.forEach(restoreJsonNames), createEmbeddedFileRegistry(root, () => {
  }).getFile(root.name);
}
function bootFileDescriptorProto(init) {
  return Object.assign(/* @__PURE__ */ Object.create({
    syntax: "",
    edition: 0
  }), Object.assign(Object.assign({ $typeName: "google.protobuf.FileDescriptorProto", dependency: [], publicDependency: [], weakDependency: [], optionDependency: [], service: [], extension: [] }, init), { messageType: init.messageType.map(bootDescriptorProto), enumType: init.enumType.map(bootEnumDescriptorProto) }));
}
function bootDescriptorProto(init) {
  var _a, _b, _c, _d, _e, _f, _g, _h;
  return Object.assign(/* @__PURE__ */ Object.create({
    visibility: 0
  }), {
    $typeName: "google.protobuf.DescriptorProto",
    name: init.name,
    field: (_b = (_a = init.field) === null || _a === void 0 ? void 0 : _a.map(bootFieldDescriptorProto)) !== null && _b !== void 0 ? _b : [],
    extension: [],
    nestedType: (_d = (_c = init.nestedType) === null || _c === void 0 ? void 0 : _c.map(bootDescriptorProto)) !== null && _d !== void 0 ? _d : [],
    enumType: (_f = (_e = init.enumType) === null || _e === void 0 ? void 0 : _e.map(bootEnumDescriptorProto)) !== null && _f !== void 0 ? _f : [],
    extensionRange: (_h = (_g = init.extensionRange) === null || _g === void 0 ? void 0 : _g.map((e) => Object.assign({ $typeName: "google.protobuf.DescriptorProto.ExtensionRange" }, e))) !== null && _h !== void 0 ? _h : [],
    oneofDecl: [],
    reservedRange: [],
    reservedName: []
  });
}
function bootFieldDescriptorProto(init) {
  return Object.assign(/* @__PURE__ */ Object.create({
    label: 1,
    typeName: "",
    extendee: "",
    defaultValue: "",
    oneofIndex: 0,
    jsonName: "",
    proto3Optional: !1
  }), Object.assign(Object.assign({ $typeName: "google.protobuf.FieldDescriptorProto" }, init), { options: init.options ? bootFieldOptions(init.options) : void 0 }));
}
function bootFieldOptions(init) {
  var _a, _b, _c;
  return Object.assign(/* @__PURE__ */ Object.create({
    ctype: 0,
    packed: !1,
    jstype: 0,
    lazy: !1,
    unverifiedLazy: !1,
    deprecated: !1,
    weak: !1,
    debugRedact: !1,
    retention: 0
  }), Object.assign(Object.assign({ $typeName: "google.protobuf.FieldOptions" }, init), { targets: (_a = init.targets) !== null && _a !== void 0 ? _a : [], editionDefaults: (_c = (_b = init.editionDefaults) === null || _b === void 0 ? void 0 : _b.map((e) => Object.assign({ $typeName: "google.protobuf.FieldOptions.EditionDefault" }, e))) !== null && _c !== void 0 ? _c : [], uninterpretedOption: [] }));
}
function bootEnumDescriptorProto(init) {
  return Object.assign(/* @__PURE__ */ Object.create({
    visibility: 0
  }), {
    $typeName: "google.protobuf.EnumDescriptorProto",
    name: init.name,
    reservedName: [],
    reservedRange: [],
    value: init.value.map((e) => Object.assign({ $typeName: "google.protobuf.EnumValueDescriptorProto" }, e))
  });
}

// javascript/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/message.js
function messageDesc(file2, path, ...paths) {
  return paths.reduce((acc, cur) => acc.nestedMessages[cur], file2.messages[path]);
}

// javascript/node_modules/@bufbuild/protobuf/dist/esm/wkt/google/protobuf/descriptor_pb.js
var file_google_protobuf_descriptor = /* @__PURE__ */ boot({ name: "google/protobuf/descriptor.proto", package: "google.protobuf", messageType: [{ name: "FileDescriptorSet", field: [{ name: "file", number: 1, type: 11, label: 3, typeName: ".google.protobuf.FileDescriptorProto" }], extensionRange: [{ start: 536e6, end: 536000001 }] }, { name: "FileDescriptorProto", field: [{ name: "name", number: 1, type: 9, label: 1 }, { name: "package", number: 2, type: 9, label: 1 }, { name: "dependency", number: 3, type: 9, label: 3 }, { name: "public_dependency", number: 10, type: 5, label: 3 }, { name: "weak_dependency", number: 11, type: 5, label: 3 }, { name: "option_dependency", number: 15, type: 9, label: 3 }, { name: "message_type", number: 4, type: 11, label: 3, typeName: ".google.protobuf.DescriptorProto" }, { name: "enum_type", number: 5, type: 11, label: 3, typeName: ".google.protobuf.EnumDescriptorProto" }, { name: "service", number: 6, type: 11, label: 3, typeName: ".google.protobuf.ServiceDescriptorProto" }, { name: "extension", number: 7, type: 11, label: 3, typeName: ".google.protobuf.FieldDescriptorProto" }, { name: "options", number: 8, type: 11, label: 1, typeName: ".google.protobuf.FileOptions" }, { name: "source_code_info", number: 9, type: 11, label: 1, typeName: ".google.protobuf.SourceCodeInfo" }, { name: "syntax", number: 12, type: 9, label: 1 }, { name: "edition", number: 14, type: 14, label: 1, typeName: ".google.protobuf.Edition" }] }, { name: "DescriptorProto", field: [{ name: "name", number: 1, type: 9, label: 1 }, { name: "field", number: 2, type: 11, label: 3, typeName: ".google.protobuf.FieldDescriptorProto" }, { name: "extension", number: 6, type: 11, label: 3, typeName: ".google.protobuf.FieldDescriptorProto" }, { name: "nested_type", number: 3, type: 11, label: 3, typeName: ".google.protobuf.DescriptorProto" }, { name: "enum_type", number: 4, type: 11, label: 3, typeName: ".google.protobuf.EnumDescriptorProto" }, { name: "extension_range", number: 5, type: 11, label: 3, typeName: ".google.protobuf.DescriptorProto.ExtensionRange" }, { name: "oneof_decl", number: 8, type: 11, label: 3, typeName: ".google.protobuf.OneofDescriptorProto" }, { name: "options", number: 7, type: 11, label: 1, typeName: ".google.protobuf.MessageOptions" }, { name: "reserved_range", number: 9, type: 11, label: 3, typeName: ".google.protobuf.DescriptorProto.ReservedRange" }, { name: "reserved_name", number: 10, type: 9, label: 3 }, { name: "visibility", number: 11, type: 14, label: 1, typeName: ".google.protobuf.SymbolVisibility" }], nestedType: [{ name: "ExtensionRange", field: [{ name: "start", number: 1, type: 5, label: 1 }, { name: "end", number: 2, type: 5, label: 1 }, { name: "options", number: 3, type: 11, label: 1, typeName: ".google.protobuf.ExtensionRangeOptions" }] }, { name: "ReservedRange", field: [{ name: "start", number: 1, type: 5, label: 1 }, { name: "end", number: 2, type: 5, label: 1 }] }] }, { name: "ExtensionRangeOptions", field: [{ name: "uninterpreted_option", number: 999, type: 11, label: 3, typeName: ".google.protobuf.UninterpretedOption" }, { name: "declaration", number: 2, type: 11, label: 3, typeName: ".google.protobuf.ExtensionRangeOptions.Declaration", options: { retention: 2 } }, { name: "features", number: 50, type: 11, label: 1, typeName: ".google.protobuf.FeatureSet" }, { name: "verification", number: 3, type: 14, label: 1, typeName: ".google.protobuf.ExtensionRangeOptions.VerificationState", defaultValue: "UNVERIFIED", options: { retention: 2 } }], nestedType: [{ name: "Declaration", field: [{ name: "number", number: 1, type: 5, label: 1 }, { name: "full_name", number: 2, type: 9, label: 1 }, { name: "type", number: 3, type: 9, label: 1 }, { name: "reserved", number: 5, type: 8, label: 1 }, { name: "repeated", number: 6, type: 8, label: 1 }] }], enumType: [{ name: "VerificationState", value: [{ name: "DECLARATION", number: 0 }, { name: "UNVERIFIED", number: 1 }] }], extensionRange: [{ start: 990, end: 999 }, { start: 1e3, end: 536870912 }] }, { name: "FieldDescriptorProto", field: [{ name: "name", number: 1, type: 9, label: 1 }, { name: "number", number: 3, type: 5, label: 1 }, { name: "label", number: 4, type: 14, label: 1, typeName: ".google.protobuf.FieldDescriptorProto.Label" }, { name: "type", number: 5, type: 14, label: 1, typeName: ".google.protobuf.FieldDescriptorProto.Type" }, { name: "type_name", number: 6, type: 9, label: 1 }, { name: "extendee", number: 2, type: 9, label: 1 }, { name: "default_value", number: 7, type: 9, label: 1 }, { name: "oneof_index", number: 9, type: 5, label: 1 }, { name: "json_name", number: 10, type: 9, label: 1 }, { name: "options", number: 8, type: 11, label: 1, typeName: ".google.protobuf.FieldOptions" }, { name: "proto3_optional", number: 17, type: 8, label: 1 }], enumType: [{ name: "Type", value: [{ name: "TYPE_DOUBLE", number: 1 }, { name: "TYPE_FLOAT", number: 2 }, { name: "TYPE_INT64", number: 3 }, { name: "TYPE_UINT64", number: 4 }, { name: "TYPE_INT32", number: 5 }, { name: "TYPE_FIXED64", number: 6 }, { name: "TYPE_FIXED32", number: 7 }, { name: "TYPE_BOOL", number: 8 }, { name: "TYPE_STRING", number: 9 }, { name: "TYPE_GROUP", number: 10 }, { name: "TYPE_MESSAGE", number: 11 }, { name: "TYPE_BYTES", number: 12 }, { name: "TYPE_UINT32", number: 13 }, { name: "TYPE_ENUM", number: 14 }, { name: "TYPE_SFIXED32", number: 15 }, { name: "TYPE_SFIXED64", number: 16 }, { name: "TYPE_SINT32", number: 17 }, { name: "TYPE_SINT64", number: 18 }] }, { name: "Label", value: [{ name: "LABEL_OPTIONAL", number: 1 }, { name: "LABEL_REPEATED", number: 3 }, { name: "LABEL_REQUIRED", number: 2 }] }] }, { name: "OneofDescriptorProto", field: [{ name: "name", number: 1, type: 9, label: 1 }, { name: "options", number: 2, type: 11, label: 1, typeName: ".google.protobuf.OneofOptions" }] }, { name: "EnumDescriptorProto", field: [{ name: "name", number: 1, type: 9, label: 1 }, { name: "value", number: 2, type: 11, label: 3, typeName: ".google.protobuf.EnumValueDescriptorProto" }, { name: "options", number: 3, type: 11, label: 1, typeName: ".google.protobuf.EnumOptions" }, { name: "reserved_range", number: 4, type: 11, label: 3, typeName: ".google.protobuf.EnumDescriptorProto.EnumReservedRange" }, { name: "reserved_name", number: 5, type: 9, label: 3 }, { name: "visibility", number: 6, type: 14, label: 1, typeName: ".google.protobuf.SymbolVisibility" }], nestedType: [{ name: "EnumReservedRange", field: [{ name: "start", number: 1, type: 5, label: 1 }, { name: "end", number: 2, type: 5, label: 1 }] }] }, { name: "EnumValueDescriptorProto", field: [{ name: "name", number: 1, type: 9, label: 1 }, { name: "number", number: 2, type: 5, label: 1 }, { name: "options", number: 3, type: 11, label: 1, typeName: ".google.protobuf.EnumValueOptions" }] }, { name: "ServiceDescriptorProto", field: [{ name: "name", number: 1, type: 9, label: 1 }, { name: "method", number: 2, type: 11, label: 3, typeName: ".google.protobuf.MethodDescriptorProto" }, { name: "options", number: 3, type: 11, label: 1, typeName: ".google.protobuf.ServiceOptions" }] }, { name: "MethodDescriptorProto", field: [{ name: "name", number: 1, type: 9, label: 1 }, { name: "input_type", number: 2, type: 9, label: 1 }, { name: "output_type", number: 3, type: 9, label: 1 }, { name: "options", number: 4, type: 11, label: 1, typeName: ".google.protobuf.MethodOptions" }, { name: "client_streaming", number: 5, type: 8, label: 1, defaultValue: "false" }, { name: "server_streaming", number: 6, type: 8, label: 1, defaultValue: "false" }] }, { name: "FileOptions", field: [{ name: "java_package", number: 1, type: 9, label: 1 }, { name: "java_outer_classname", number: 8, type: 9, label: 1 }, { name: "java_multiple_files", number: 10, type: 8, label: 1, defaultValue: "false", options: {} }, { name: "java_generate_equals_and_hash", number: 20, type: 8, label: 1, options: { deprecated: !0 } }, { name: "java_string_check_utf8", number: 27, type: 8, label: 1, defaultValue: "false" }, { name: "optimize_for", number: 9, type: 14, label: 1, typeName: ".google.protobuf.FileOptions.OptimizeMode", defaultValue: "SPEED" }, { name: "go_package", number: 11, type: 9, label: 1 }, { name: "cc_generic_services", number: 16, type: 8, label: 1, defaultValue: "false" }, { name: "java_generic_services", number: 17, type: 8, label: 1, defaultValue: "false" }, { name: "py_generic_services", number: 18, type: 8, label: 1, defaultValue: "false" }, { name: "deprecated", number: 23, type: 8, label: 1, defaultValue: "false" }, { name: "cc_enable_arenas", number: 31, type: 8, label: 1, defaultValue: "true", options: {} }, { name: "objc_class_prefix", number: 36, type: 9, label: 1 }, { name: "csharp_namespace", number: 37, type: 9, label: 1 }, { name: "swift_prefix", number: 39, type: 9, label: 1 }, { name: "php_class_prefix", number: 40, type: 9, label: 1 }, { name: "php_namespace", number: 41, type: 9, label: 1 }, { name: "php_metadata_namespace", number: 44, type: 9, label: 1 }, { name: "ruby_package", number: 45, type: 9, label: 1 }, { name: "features", number: 50, type: 11, label: 1, typeName: ".google.protobuf.FeatureSet" }, { name: "uninterpreted_option", number: 999, type: 11, label: 3, typeName: ".google.protobuf.UninterpretedOption" }], enumType: [{ name: "OptimizeMode", value: [{ name: "SPEED", number: 1 }, { name: "CODE_SIZE", number: 2 }, { name: "LITE_RUNTIME", number: 3 }] }], extensionRange: [{ start: 990, end: 999 }, { start: 1e3, end: 536870912 }] }, { name: "MessageOptions", field: [{ name: "message_set_wire_format", number: 1, type: 8, label: 1, defaultValue: "false" }, { name: "no_standard_descriptor_accessor", number: 2, type: 8, label: 1, defaultValue: "false" }, { name: "deprecated", number: 3, type: 8, label: 1, defaultValue: "false" }, { name: "map_entry", number: 7, type: 8, label: 1 }, { name: "deprecated_legacy_json_field_conflicts", number: 11, type: 8, label: 1, options: { deprecated: !0 } }, { name: "features", number: 12, type: 11, label: 1, typeName: ".google.protobuf.FeatureSet" }, { name: "uninterpreted_option", number: 999, type: 11, label: 3, typeName: ".google.protobuf.UninterpretedOption" }], extensionRange: [{ start: 990, end: 999 }, { start: 1e3, end: 536870912 }] }, { name: "FieldOptions", field: [{ name: "ctype", number: 1, type: 14, label: 1, typeName: ".google.protobuf.FieldOptions.CType", defaultValue: "STRING" }, { name: "packed", number: 2, type: 8, label: 1 }, { name: "jstype", number: 6, type: 14, label: 1, typeName: ".google.protobuf.FieldOptions.JSType", defaultValue: "JS_NORMAL" }, { name: "lazy", number: 5, type: 8, label: 1, defaultValue: "false" }, { name: "unverified_lazy", number: 15, type: 8, label: 1, defaultValue: "false" }, { name: "deprecated", number: 3, type: 8, label: 1, defaultValue: "false" }, { name: "weak", number: 10, type: 8, label: 1, defaultValue: "false", options: { deprecated: !0 } }, { name: "debug_redact", number: 16, type: 8, label: 1, defaultValue: "false" }, { name: "retention", number: 17, type: 14, label: 1, typeName: ".google.protobuf.FieldOptions.OptionRetention" }, { name: "targets", number: 19, type: 14, label: 3, typeName: ".google.protobuf.FieldOptions.OptionTargetType" }, { name: "edition_defaults", number: 20, type: 11, label: 3, typeName: ".google.protobuf.FieldOptions.EditionDefault" }, { name: "features", number: 21, type: 11, label: 1, typeName: ".google.protobuf.FeatureSet" }, { name: "feature_support", number: 22, type: 11, label: 1, typeName: ".google.protobuf.FieldOptions.FeatureSupport" }, { name: "uninterpreted_option", number: 999, type: 11, label: 3, typeName: ".google.protobuf.UninterpretedOption" }], nestedType: [{ name: "EditionDefault", field: [{ name: "edition", number: 3, type: 14, label: 1, typeName: ".google.protobuf.Edition" }, { name: "value", number: 2, type: 9, label: 1 }] }, { name: "FeatureSupport", field: [{ name: "edition_introduced", number: 1, type: 14, label: 1, typeName: ".google.protobuf.Edition" }, { name: "edition_deprecated", number: 2, type: 14, label: 1, typeName: ".google.protobuf.Edition" }, { name: "deprecation_warning", number: 3, type: 9, label: 1 }, { name: "edition_removed", number: 4, type: 14, label: 1, typeName: ".google.protobuf.Edition" }, { name: "removal_error", number: 5, type: 9, label: 1 }] }], enumType: [{ name: "CType", value: [{ name: "STRING", number: 0 }, { name: "CORD", number: 1 }, { name: "STRING_PIECE", number: 2 }] }, { name: "JSType", value: [{ name: "JS_NORMAL", number: 0 }, { name: "JS_STRING", number: 1 }, { name: "JS_NUMBER", number: 2 }] }, { name: "OptionRetention", value: [{ name: "RETENTION_UNKNOWN", number: 0 }, { name: "RETENTION_RUNTIME", number: 1 }, { name: "RETENTION_SOURCE", number: 2 }] }, { name: "OptionTargetType", value: [{ name: "TARGET_TYPE_UNKNOWN", number: 0 }, { name: "TARGET_TYPE_FILE", number: 1 }, { name: "TARGET_TYPE_EXTENSION_RANGE", number: 2 }, { name: "TARGET_TYPE_MESSAGE", number: 3 }, { name: "TARGET_TYPE_FIELD", number: 4 }, { name: "TARGET_TYPE_ONEOF", number: 5 }, { name: "TARGET_TYPE_ENUM", number: 6 }, { name: "TARGET_TYPE_ENUM_ENTRY", number: 7 }, { name: "TARGET_TYPE_SERVICE", number: 8 }, { name: "TARGET_TYPE_METHOD", number: 9 }] }], extensionRange: [{ start: 990, end: 999 }, { start: 1e3, end: 536870912 }] }, { name: "OneofOptions", field: [{ name: "features", number: 1, type: 11, label: 1, typeName: ".google.protobuf.FeatureSet" }, { name: "uninterpreted_option", number: 999, type: 11, label: 3, typeName: ".google.protobuf.UninterpretedOption" }], extensionRange: [{ start: 990, end: 999 }, { start: 1e3, end: 536870912 }] }, { name: "EnumOptions", field: [{ name: "allow_alias", number: 2, type: 8, label: 1 }, { name: "deprecated", number: 3, type: 8, label: 1, defaultValue: "false" }, { name: "deprecated_legacy_json_field_conflicts", number: 6, type: 8, label: 1, options: { deprecated: !0 } }, { name: "features", number: 7, type: 11, label: 1, typeName: ".google.protobuf.FeatureSet" }, { name: "uninterpreted_option", number: 999, type: 11, label: 3, typeName: ".google.protobuf.UninterpretedOption" }], extensionRange: [{ start: 990, end: 999 }, { start: 1e3, end: 536870912 }] }, { name: "EnumValueOptions", field: [{ name: "deprecated", number: 1, type: 8, label: 1, defaultValue: "false" }, { name: "features", number: 2, type: 11, label: 1, typeName: ".google.protobuf.FeatureSet" }, { name: "debug_redact", number: 3, type: 8, label: 1, defaultValue: "false" }, { name: "feature_support", number: 4, type: 11, label: 1, typeName: ".google.protobuf.FieldOptions.FeatureSupport" }, { name: "uninterpreted_option", number: 999, type: 11, label: 3, typeName: ".google.protobuf.UninterpretedOption" }], extensionRange: [{ start: 990, end: 999 }, { start: 1e3, end: 536870912 }] }, { name: "ServiceOptions", field: [{ name: "features", number: 34, type: 11, label: 1, typeName: ".google.protobuf.FeatureSet" }, { name: "deprecated", number: 33, type: 8, label: 1, defaultValue: "false" }, { name: "uninterpreted_option", number: 999, type: 11, label: 3, typeName: ".google.protobuf.UninterpretedOption" }], extensionRange: [{ start: 990, end: 999 }, { start: 1e3, end: 536870912 }] }, { name: "MethodOptions", field: [{ name: "deprecated", number: 33, type: 8, label: 1, defaultValue: "false" }, { name: "idempotency_level", number: 34, type: 14, label: 1, typeName: ".google.protobuf.MethodOptions.IdempotencyLevel", defaultValue: "IDEMPOTENCY_UNKNOWN" }, { name: "features", number: 35, type: 11, label: 1, typeName: ".google.protobuf.FeatureSet" }, { name: "uninterpreted_option", number: 999, type: 11, label: 3, typeName: ".google.protobuf.UninterpretedOption" }], enumType: [{ name: "IdempotencyLevel", value: [{ name: "IDEMPOTENCY_UNKNOWN", number: 0 }, { name: "NO_SIDE_EFFECTS", number: 1 }, { name: "IDEMPOTENT", number: 2 }] }], extensionRange: [{ start: 990, end: 999 }, { start: 1e3, end: 536870912 }] }, { name: "UninterpretedOption", field: [{ name: "name", number: 2, type: 11, label: 3, typeName: ".google.protobuf.UninterpretedOption.NamePart" }, { name: "identifier_value", number: 3, type: 9, label: 1 }, { name: "positive_int_value", number: 4, type: 4, label: 1 }, { name: "negative_int_value", number: 5, type: 3, label: 1 }, { name: "double_value", number: 6, type: 1, label: 1 }, { name: "string_value", number: 7, type: 12, label: 1 }, { name: "aggregate_value", number: 8, type: 9, label: 1 }], nestedType: [{ name: "NamePart", field: [{ name: "name_part", number: 1, type: 9, label: 2 }, { name: "is_extension", number: 2, type: 8, label: 2 }] }] }, { name: "FeatureSet", field: [{ name: "field_presence", number: 1, type: 14, label: 1, typeName: ".google.protobuf.FeatureSet.FieldPresence", options: { retention: 1, targets: [4, 1], editionDefaults: [{ value: "EXPLICIT", edition: 900 }, { value: "IMPLICIT", edition: 999 }, { value: "EXPLICIT", edition: 1e3 }] } }, { name: "enum_type", number: 2, type: 14, label: 1, typeName: ".google.protobuf.FeatureSet.EnumType", options: { retention: 1, targets: [6, 1], editionDefaults: [{ value: "CLOSED", edition: 900 }, { value: "OPEN", edition: 999 }] } }, { name: "repeated_field_encoding", number: 3, type: 14, label: 1, typeName: ".google.protobuf.FeatureSet.RepeatedFieldEncoding", options: { retention: 1, targets: [4, 1], editionDefaults: [{ value: "EXPANDED", edition: 900 }, { value: "PACKED", edition: 999 }] } }, { name: "utf8_validation", number: 4, type: 14, label: 1, typeName: ".google.protobuf.FeatureSet.Utf8Validation", options: { retention: 1, targets: [4, 1], editionDefaults: [{ value: "NONE", edition: 900 }, { value: "VERIFY", edition: 999 }] } }, { name: "message_encoding", number: 5, type: 14, label: 1, typeName: ".google.protobuf.FeatureSet.MessageEncoding", options: { retention: 1, targets: [4, 1], editionDefaults: [{ value: "LENGTH_PREFIXED", edition: 900 }] } }, { name: "json_format", number: 6, type: 14, label: 1, typeName: ".google.protobuf.FeatureSet.JsonFormat", options: { retention: 1, targets: [3, 6, 1], editionDefaults: [{ value: "LEGACY_BEST_EFFORT", edition: 900 }, { value: "ALLOW", edition: 999 }] } }, { name: "enforce_naming_style", number: 7, type: 14, label: 1, typeName: ".google.protobuf.FeatureSet.EnforceNamingStyle", options: { retention: 2, targets: [1, 2, 3, 4, 5, 6, 7, 8, 9], editionDefaults: [{ value: "STYLE_LEGACY", edition: 900 }, { value: "STYLE2024", edition: 1001 }, { value: "STYLE2026", edition: 1002 }] } }, { name: "default_symbol_visibility", number: 8, type: 14, label: 1, typeName: ".google.protobuf.FeatureSet.VisibilityFeature.DefaultSymbolVisibility", options: { retention: 2, targets: [1], editionDefaults: [{ value: "EXPORT_ALL", edition: 900 }, { value: "EXPORT_TOP_LEVEL", edition: 1001 }, { value: "STRICT", edition: 1002 }] } }, { name: "enforce_proto_limits", number: 9, type: 14, label: 1, typeName: ".google.protobuf.FeatureSet.ProtoLimitsFeature.EnforceProtoLimits", options: { retention: 2, targets: [6, 3, 4, 5], editionDefaults: [{ value: "LEGACY_NO_EXPLICIT_LIMITS", edition: 900 }, { value: "PROTO_LIMITS2026", edition: 1002 }] } }], nestedType: [{ name: "VisibilityFeature", enumType: [{ name: "DefaultSymbolVisibility", value: [{ name: "DEFAULT_SYMBOL_VISIBILITY_UNKNOWN", number: 0 }, { name: "EXPORT_ALL", number: 1 }, { name: "EXPORT_TOP_LEVEL", number: 2 }, { name: "LOCAL_ALL", number: 3 }, { name: "STRICT", number: 4 }] }] }, { name: "ProtoLimitsFeature", enumType: [{ name: "EnforceProtoLimits", value: [{ name: "PROTO_LIMITS_UNKNOWN", number: 0 }, { name: "LEGACY_NO_EXPLICIT_LIMITS", number: 1 }, { name: "PROTO_LIMITS2026", number: 2 }] }] }], enumType: [{ name: "FieldPresence", value: [{ name: "FIELD_PRESENCE_UNKNOWN", number: 0 }, { name: "EXPLICIT", number: 1 }, { name: "IMPLICIT", number: 2 }, { name: "LEGACY_REQUIRED", number: 3 }] }, { name: "EnumType", value: [{ name: "ENUM_TYPE_UNKNOWN", number: 0 }, { name: "OPEN", number: 1 }, { name: "CLOSED", number: 2 }] }, { name: "RepeatedFieldEncoding", value: [{ name: "REPEATED_FIELD_ENCODING_UNKNOWN", number: 0 }, { name: "PACKED", number: 1 }, { name: "EXPANDED", number: 2 }] }, { name: "Utf8Validation", value: [{ name: "UTF8_VALIDATION_UNKNOWN", number: 0 }, { name: "VERIFY", number: 2 }, { name: "NONE", number: 3 }] }, { name: "MessageEncoding", value: [{ name: "MESSAGE_ENCODING_UNKNOWN", number: 0 }, { name: "LENGTH_PREFIXED", number: 1 }, { name: "DELIMITED", number: 2 }] }, { name: "JsonFormat", value: [{ name: "JSON_FORMAT_UNKNOWN", number: 0 }, { name: "ALLOW", number: 1 }, { name: "LEGACY_BEST_EFFORT", number: 2 }] }, { name: "EnforceNamingStyle", value: [{ name: "ENFORCE_NAMING_STYLE_UNKNOWN", number: 0 }, { name: "STYLE2024", number: 1 }, { name: "STYLE_LEGACY", number: 2 }, { name: "STYLE2026", number: 3 }] }], extensionRange: [{ start: 1e3, end: 9995 }, { start: 9995, end: 1e4 }, { start: 1e4, end: 10001 }] }, { name: "FeatureSetDefaults", field: [{ name: "defaults", number: 1, type: 11, label: 3, typeName: ".google.protobuf.FeatureSetDefaults.FeatureSetEditionDefault" }, { name: "minimum_edition", number: 4, type: 14, label: 1, typeName: ".google.protobuf.Edition" }, { name: "maximum_edition", number: 5, type: 14, label: 1, typeName: ".google.protobuf.Edition" }], nestedType: [{ name: "FeatureSetEditionDefault", field: [{ name: "edition", number: 3, type: 14, label: 1, typeName: ".google.protobuf.Edition" }, { name: "overridable_features", number: 4, type: 11, label: 1, typeName: ".google.protobuf.FeatureSet" }, { name: "fixed_features", number: 5, type: 11, label: 1, typeName: ".google.protobuf.FeatureSet" }] }] }, { name: "SourceCodeInfo", field: [{ name: "location", number: 1, type: 11, label: 3, typeName: ".google.protobuf.SourceCodeInfo.Location" }], nestedType: [{ name: "Location", field: [{ name: "path", number: 1, type: 5, label: 3, options: { packed: !0 } }, { name: "span", number: 2, type: 5, label: 3, options: { packed: !0 } }, { name: "leading_comments", number: 3, type: 9, label: 1 }, { name: "trailing_comments", number: 4, type: 9, label: 1 }, { name: "leading_detached_comments", number: 6, type: 9, label: 3 }] }], extensionRange: [{ start: 536e6, end: 536000001 }] }, { name: "GeneratedCodeInfo", field: [{ name: "annotation", number: 1, type: 11, label: 3, typeName: ".google.protobuf.GeneratedCodeInfo.Annotation" }], nestedType: [{ name: "Annotation", field: [{ name: "path", number: 1, type: 5, label: 3, options: { packed: !0 } }, { name: "source_file", number: 2, type: 9, label: 1 }, { name: "begin", number: 3, type: 5, label: 1 }, { name: "end", number: 4, type: 5, label: 1 }, { name: "semantic", number: 5, type: 14, label: 1, typeName: ".google.protobuf.GeneratedCodeInfo.Annotation.Semantic" }], enumType: [{ name: "Semantic", value: [{ name: "NONE", number: 0 }, { name: "SET", number: 1 }, { name: "ALIAS", number: 2 }] }] }] }], enumType: [{ name: "Edition", value: [{ name: "EDITION_UNKNOWN", number: 0 }, { name: "EDITION_LEGACY", number: 900 }, { name: "EDITION_PROTO2", number: 998 }, { name: "EDITION_PROTO3", number: 999 }, { name: "EDITION_2023", number: 1e3 }, { name: "EDITION_2024", number: 1001 }, { name: "EDITION_2026", number: 1002 }, { name: "EDITION_UNSTABLE", number: 9999 }, { name: "EDITION_1_TEST_ONLY", number: 1 }, { name: "EDITION_2_TEST_ONLY", number: 2 }, { name: "EDITION_99997_TEST_ONLY", number: 99997 }, { name: "EDITION_99998_TEST_ONLY", number: 99998 }, { name: "EDITION_99999_TEST_ONLY", number: 99999 }, { name: "EDITION_MAX", number: 2147483647 }] }, { name: "SymbolVisibility", value: [{ name: "VISIBILITY_UNSET", number: 0 }, { name: "VISIBILITY_LOCAL", number: 1 }, { name: "VISIBILITY_EXPORT", number: 2 }] }] }), FileDescriptorSetSchema = /* @__PURE__ */ messageDesc(file_google_protobuf_descriptor, 0), FileDescriptorProtoSchema = /* @__PURE__ */ messageDesc(file_google_protobuf_descriptor, 1);
var ExtensionRangeOptions_VerificationState;
(function(ExtensionRangeOptions_VerificationState2) {
  ExtensionRangeOptions_VerificationState2[ExtensionRangeOptions_VerificationState2.DECLARATION = 0] = "DECLARATION", ExtensionRangeOptions_VerificationState2[ExtensionRangeOptions_VerificationState2.UNVERIFIED = 1] = "UNVERIFIED";
})(ExtensionRangeOptions_VerificationState || (ExtensionRangeOptions_VerificationState = {}));
var FieldDescriptorProto_Type;
(function(FieldDescriptorProto_Type2) {
  FieldDescriptorProto_Type2[FieldDescriptorProto_Type2.DOUBLE = 1] = "DOUBLE", FieldDescriptorProto_Type2[FieldDescriptorProto_Type2.FLOAT = 2] = "FLOAT", FieldDescriptorProto_Type2[FieldDescriptorProto_Type2.INT64 = 3] = "INT64", FieldDescriptorProto_Type2[FieldDescriptorProto_Type2.UINT64 = 4] = "UINT64", FieldDescriptorProto_Type2[FieldDescriptorProto_Type2.INT32 = 5] = "INT32", FieldDescriptorProto_Type2[FieldDescriptorProto_Type2.FIXED64 = 6] = "FIXED64", FieldDescriptorProto_Type2[FieldDescriptorProto_Type2.FIXED32 = 7] = "FIXED32", FieldDescriptorProto_Type2[FieldDescriptorProto_Type2.BOOL = 8] = "BOOL", FieldDescriptorProto_Type2[FieldDescriptorProto_Type2.STRING = 9] = "STRING", FieldDescriptorProto_Type2[FieldDescriptorProto_Type2.GROUP = 10] = "GROUP", FieldDescriptorProto_Type2[FieldDescriptorProto_Type2.MESSAGE = 11] = "MESSAGE", FieldDescriptorProto_Type2[FieldDescriptorProto_Type2.BYTES = 12] = "BYTES", FieldDescriptorProto_Type2[FieldDescriptorProto_Type2.UINT32 = 13] = "UINT32", FieldDescriptorProto_Type2[FieldDescriptorProto_Type2.ENUM = 14] = "ENUM", FieldDescriptorProto_Type2[FieldDescriptorProto_Type2.SFIXED32 = 15] = "SFIXED32", FieldDescriptorProto_Type2[FieldDescriptorProto_Type2.SFIXED64 = 16] = "SFIXED64", FieldDescriptorProto_Type2[FieldDescriptorProto_Type2.SINT32 = 17] = "SINT32", FieldDescriptorProto_Type2[FieldDescriptorProto_Type2.SINT64 = 18] = "SINT64";
})(FieldDescriptorProto_Type || (FieldDescriptorProto_Type = {}));
var FieldDescriptorProto_Label;
(function(FieldDescriptorProto_Label2) {
  FieldDescriptorProto_Label2[FieldDescriptorProto_Label2.OPTIONAL = 1] = "OPTIONAL", FieldDescriptorProto_Label2[FieldDescriptorProto_Label2.REPEATED = 3] = "REPEATED", FieldDescriptorProto_Label2[FieldDescriptorProto_Label2.REQUIRED = 2] = "REQUIRED";
})(FieldDescriptorProto_Label || (FieldDescriptorProto_Label = {}));
var FileOptions_OptimizeMode;
(function(FileOptions_OptimizeMode2) {
  FileOptions_OptimizeMode2[FileOptions_OptimizeMode2.SPEED = 1] = "SPEED", FileOptions_OptimizeMode2[FileOptions_OptimizeMode2.CODE_SIZE = 2] = "CODE_SIZE", FileOptions_OptimizeMode2[FileOptions_OptimizeMode2.LITE_RUNTIME = 3] = "LITE_RUNTIME";
})(FileOptions_OptimizeMode || (FileOptions_OptimizeMode = {}));
var FieldOptions_CType;
(function(FieldOptions_CType2) {
  FieldOptions_CType2[FieldOptions_CType2.STRING = 0] = "STRING", FieldOptions_CType2[FieldOptions_CType2.CORD = 1] = "CORD", FieldOptions_CType2[FieldOptions_CType2.STRING_PIECE = 2] = "STRING_PIECE";
})(FieldOptions_CType || (FieldOptions_CType = {}));
var FieldOptions_JSType;
(function(FieldOptions_JSType2) {
  FieldOptions_JSType2[FieldOptions_JSType2.JS_NORMAL = 0] = "JS_NORMAL", FieldOptions_JSType2[FieldOptions_JSType2.JS_STRING = 1] = "JS_STRING", FieldOptions_JSType2[FieldOptions_JSType2.JS_NUMBER = 2] = "JS_NUMBER";
})(FieldOptions_JSType || (FieldOptions_JSType = {}));
var FieldOptions_OptionRetention;
(function(FieldOptions_OptionRetention2) {
  FieldOptions_OptionRetention2[FieldOptions_OptionRetention2.RETENTION_UNKNOWN = 0] = "RETENTION_UNKNOWN", FieldOptions_OptionRetention2[FieldOptions_OptionRetention2.RETENTION_RUNTIME = 1] = "RETENTION_RUNTIME", FieldOptions_OptionRetention2[FieldOptions_OptionRetention2.RETENTION_SOURCE = 2] = "RETENTION_SOURCE";
})(FieldOptions_OptionRetention || (FieldOptions_OptionRetention = {}));
var FieldOptions_OptionTargetType;
(function(FieldOptions_OptionTargetType2) {
  FieldOptions_OptionTargetType2[FieldOptions_OptionTargetType2.TARGET_TYPE_UNKNOWN = 0] = "TARGET_TYPE_UNKNOWN", FieldOptions_OptionTargetType2[FieldOptions_OptionTargetType2.TARGET_TYPE_FILE = 1] = "TARGET_TYPE_FILE", FieldOptions_OptionTargetType2[FieldOptions_OptionTargetType2.TARGET_TYPE_EXTENSION_RANGE = 2] = "TARGET_TYPE_EXTENSION_RANGE", FieldOptions_OptionTargetType2[FieldOptions_OptionTargetType2.TARGET_TYPE_MESSAGE = 3] = "TARGET_TYPE_MESSAGE", FieldOptions_OptionTargetType2[FieldOptions_OptionTargetType2.TARGET_TYPE_FIELD = 4] = "TARGET_TYPE_FIELD", FieldOptions_OptionTargetType2[FieldOptions_OptionTargetType2.TARGET_TYPE_ONEOF = 5] = "TARGET_TYPE_ONEOF", FieldOptions_OptionTargetType2[FieldOptions_OptionTargetType2.TARGET_TYPE_ENUM = 6] = "TARGET_TYPE_ENUM", FieldOptions_OptionTargetType2[FieldOptions_OptionTargetType2.TARGET_TYPE_ENUM_ENTRY = 7] = "TARGET_TYPE_ENUM_ENTRY", FieldOptions_OptionTargetType2[FieldOptions_OptionTargetType2.TARGET_TYPE_SERVICE = 8] = "TARGET_TYPE_SERVICE", FieldOptions_OptionTargetType2[FieldOptions_OptionTargetType2.TARGET_TYPE_METHOD = 9] = "TARGET_TYPE_METHOD";
})(FieldOptions_OptionTargetType || (FieldOptions_OptionTargetType = {}));
var MethodOptions_IdempotencyLevel;
(function(MethodOptions_IdempotencyLevel2) {
  MethodOptions_IdempotencyLevel2[MethodOptions_IdempotencyLevel2.IDEMPOTENCY_UNKNOWN = 0] = "IDEMPOTENCY_UNKNOWN", MethodOptions_IdempotencyLevel2[MethodOptions_IdempotencyLevel2.NO_SIDE_EFFECTS = 1] = "NO_SIDE_EFFECTS", MethodOptions_IdempotencyLevel2[MethodOptions_IdempotencyLevel2.IDEMPOTENT = 2] = "IDEMPOTENT";
})(MethodOptions_IdempotencyLevel || (MethodOptions_IdempotencyLevel = {}));
var FeatureSet_VisibilityFeature_DefaultSymbolVisibility;
(function(FeatureSet_VisibilityFeature_DefaultSymbolVisibility2) {
  FeatureSet_VisibilityFeature_DefaultSymbolVisibility2[FeatureSet_VisibilityFeature_DefaultSymbolVisibility2.DEFAULT_SYMBOL_VISIBILITY_UNKNOWN = 0] = "DEFAULT_SYMBOL_VISIBILITY_UNKNOWN", FeatureSet_VisibilityFeature_DefaultSymbolVisibility2[FeatureSet_VisibilityFeature_DefaultSymbolVisibility2.EXPORT_ALL = 1] = "EXPORT_ALL", FeatureSet_VisibilityFeature_DefaultSymbolVisibility2[FeatureSet_VisibilityFeature_DefaultSymbolVisibility2.EXPORT_TOP_LEVEL = 2] = "EXPORT_TOP_LEVEL", FeatureSet_VisibilityFeature_DefaultSymbolVisibility2[FeatureSet_VisibilityFeature_DefaultSymbolVisibility2.LOCAL_ALL = 3] = "LOCAL_ALL", FeatureSet_VisibilityFeature_DefaultSymbolVisibility2[FeatureSet_VisibilityFeature_DefaultSymbolVisibility2.STRICT = 4] = "STRICT";
})(FeatureSet_VisibilityFeature_DefaultSymbolVisibility || (FeatureSet_VisibilityFeature_DefaultSymbolVisibility = {}));
var FeatureSet_ProtoLimitsFeature_EnforceProtoLimits;
(function(FeatureSet_ProtoLimitsFeature_EnforceProtoLimits2) {
  FeatureSet_ProtoLimitsFeature_EnforceProtoLimits2[FeatureSet_ProtoLimitsFeature_EnforceProtoLimits2.PROTO_LIMITS_UNKNOWN = 0] = "PROTO_LIMITS_UNKNOWN", FeatureSet_ProtoLimitsFeature_EnforceProtoLimits2[FeatureSet_ProtoLimitsFeature_EnforceProtoLimits2.LEGACY_NO_EXPLICIT_LIMITS = 1] = "LEGACY_NO_EXPLICIT_LIMITS", FeatureSet_ProtoLimitsFeature_EnforceProtoLimits2[FeatureSet_ProtoLimitsFeature_EnforceProtoLimits2.PROTO_LIMITS2026 = 2] = "PROTO_LIMITS2026";
})(FeatureSet_ProtoLimitsFeature_EnforceProtoLimits || (FeatureSet_ProtoLimitsFeature_EnforceProtoLimits = {}));
var FeatureSet_FieldPresence;
(function(FeatureSet_FieldPresence2) {
  FeatureSet_FieldPresence2[FeatureSet_FieldPresence2.FIELD_PRESENCE_UNKNOWN = 0] = "FIELD_PRESENCE_UNKNOWN", FeatureSet_FieldPresence2[FeatureSet_FieldPresence2.EXPLICIT = 1] = "EXPLICIT", FeatureSet_FieldPresence2[FeatureSet_FieldPresence2.IMPLICIT = 2] = "IMPLICIT", FeatureSet_FieldPresence2[FeatureSet_FieldPresence2.LEGACY_REQUIRED = 3] = "LEGACY_REQUIRED";
})(FeatureSet_FieldPresence || (FeatureSet_FieldPresence = {}));
var FeatureSet_EnumType;
(function(FeatureSet_EnumType2) {
  FeatureSet_EnumType2[FeatureSet_EnumType2.ENUM_TYPE_UNKNOWN = 0] = "ENUM_TYPE_UNKNOWN", FeatureSet_EnumType2[FeatureSet_EnumType2.OPEN = 1] = "OPEN", FeatureSet_EnumType2[FeatureSet_EnumType2.CLOSED = 2] = "CLOSED";
})(FeatureSet_EnumType || (FeatureSet_EnumType = {}));
var FeatureSet_RepeatedFieldEncoding;
(function(FeatureSet_RepeatedFieldEncoding2) {
  FeatureSet_RepeatedFieldEncoding2[FeatureSet_RepeatedFieldEncoding2.REPEATED_FIELD_ENCODING_UNKNOWN = 0] = "REPEATED_FIELD_ENCODING_UNKNOWN", FeatureSet_RepeatedFieldEncoding2[FeatureSet_RepeatedFieldEncoding2.PACKED = 1] = "PACKED", FeatureSet_RepeatedFieldEncoding2[FeatureSet_RepeatedFieldEncoding2.EXPANDED = 2] = "EXPANDED";
})(FeatureSet_RepeatedFieldEncoding || (FeatureSet_RepeatedFieldEncoding = {}));
var FeatureSet_Utf8Validation;
(function(FeatureSet_Utf8Validation2) {
  FeatureSet_Utf8Validation2[FeatureSet_Utf8Validation2.UTF8_VALIDATION_UNKNOWN = 0] = "UTF8_VALIDATION_UNKNOWN", FeatureSet_Utf8Validation2[FeatureSet_Utf8Validation2.VERIFY = 2] = "VERIFY", FeatureSet_Utf8Validation2[FeatureSet_Utf8Validation2.NONE = 3] = "NONE";
})(FeatureSet_Utf8Validation || (FeatureSet_Utf8Validation = {}));
var FeatureSet_MessageEncoding;
(function(FeatureSet_MessageEncoding2) {
  FeatureSet_MessageEncoding2[FeatureSet_MessageEncoding2.MESSAGE_ENCODING_UNKNOWN = 0] = "MESSAGE_ENCODING_UNKNOWN", FeatureSet_MessageEncoding2[FeatureSet_MessageEncoding2.LENGTH_PREFIXED = 1] = "LENGTH_PREFIXED", FeatureSet_MessageEncoding2[FeatureSet_MessageEncoding2.DELIMITED = 2] = "DELIMITED";
})(FeatureSet_MessageEncoding || (FeatureSet_MessageEncoding = {}));
var FeatureSet_JsonFormat;
(function(FeatureSet_JsonFormat2) {
  FeatureSet_JsonFormat2[FeatureSet_JsonFormat2.JSON_FORMAT_UNKNOWN = 0] = "JSON_FORMAT_UNKNOWN", FeatureSet_JsonFormat2[FeatureSet_JsonFormat2.ALLOW = 1] = "ALLOW", FeatureSet_JsonFormat2[FeatureSet_JsonFormat2.LEGACY_BEST_EFFORT = 2] = "LEGACY_BEST_EFFORT";
})(FeatureSet_JsonFormat || (FeatureSet_JsonFormat = {}));
var FeatureSet_EnforceNamingStyle;
(function(FeatureSet_EnforceNamingStyle2) {
  FeatureSet_EnforceNamingStyle2[FeatureSet_EnforceNamingStyle2.ENFORCE_NAMING_STYLE_UNKNOWN = 0] = "ENFORCE_NAMING_STYLE_UNKNOWN", FeatureSet_EnforceNamingStyle2[FeatureSet_EnforceNamingStyle2.STYLE2024 = 1] = "STYLE2024", FeatureSet_EnforceNamingStyle2[FeatureSet_EnforceNamingStyle2.STYLE_LEGACY = 2] = "STYLE_LEGACY", FeatureSet_EnforceNamingStyle2[FeatureSet_EnforceNamingStyle2.STYLE2026 = 3] = "STYLE2026";
})(FeatureSet_EnforceNamingStyle || (FeatureSet_EnforceNamingStyle = {}));
var GeneratedCodeInfo_Annotation_Semantic;
(function(GeneratedCodeInfo_Annotation_Semantic2) {
  GeneratedCodeInfo_Annotation_Semantic2[GeneratedCodeInfo_Annotation_Semantic2.NONE = 0] = "NONE", GeneratedCodeInfo_Annotation_Semantic2[GeneratedCodeInfo_Annotation_Semantic2.SET = 1] = "SET", GeneratedCodeInfo_Annotation_Semantic2[GeneratedCodeInfo_Annotation_Semantic2.ALIAS = 2] = "ALIAS";
})(GeneratedCodeInfo_Annotation_Semantic || (GeneratedCodeInfo_Annotation_Semantic = {}));
var Edition;
(function(Edition2) {
  Edition2[Edition2.EDITION_UNKNOWN = 0] = "EDITION_UNKNOWN", Edition2[Edition2.EDITION_LEGACY = 900] = "EDITION_LEGACY", Edition2[Edition2.EDITION_PROTO2 = 998] = "EDITION_PROTO2", Edition2[Edition2.EDITION_PROTO3 = 999] = "EDITION_PROTO3", Edition2[Edition2.EDITION_2023 = 1e3] = "EDITION_2023", Edition2[Edition2.EDITION_2024 = 1001] = "EDITION_2024", Edition2[Edition2.EDITION_2026 = 1002] = "EDITION_2026", Edition2[Edition2.EDITION_UNSTABLE = 9999] = "EDITION_UNSTABLE", Edition2[Edition2.EDITION_1_TEST_ONLY = 1] = "EDITION_1_TEST_ONLY", Edition2[Edition2.EDITION_2_TEST_ONLY = 2] = "EDITION_2_TEST_ONLY", Edition2[Edition2.EDITION_99997_TEST_ONLY = 99997] = "EDITION_99997_TEST_ONLY", Edition2[Edition2.EDITION_99998_TEST_ONLY = 99998] = "EDITION_99998_TEST_ONLY", Edition2[Edition2.EDITION_99999_TEST_ONLY = 99999] = "EDITION_99999_TEST_ONLY", Edition2[Edition2.EDITION_MAX = 2147483647] = "EDITION_MAX";
})(Edition || (Edition = {}));
var SymbolVisibility;
(function(SymbolVisibility2) {
  SymbolVisibility2[SymbolVisibility2.VISIBILITY_UNSET = 0] = "VISIBILITY_UNSET", SymbolVisibility2[SymbolVisibility2.VISIBILITY_LOCAL = 1] = "VISIBILITY_LOCAL", SymbolVisibility2[SymbolVisibility2.VISIBILITY_EXPORT = 2] = "VISIBILITY_EXPORT";
})(SymbolVisibility || (SymbolVisibility = {}));

// javascript/node_modules/@bufbuild/protobuf/dist/esm/from-binary.js
function makeReadContext(options) {
  return Object.assign(Object.assign({ readUnknownFields: !0, recursionLimit: 100 }, options), { depth: 0 });
}
function fromBinary(schema2, bytes, options) {
  let message = create(schema2);
  return compiledReader(schema2).read(message, new BinaryReader(bytes), makeReadContext(options), bytes.byteLength), message;
}
var compiledReaders = /* @__PURE__ */ new WeakMap();
function compiledReader(desc) {
  let compiled = compiledReaders.get(desc);
  return compiled === void 0 && (compiled = compileMessage(desc)), compiled;
}
function compileMessage(desc) {
  let descString = String(desc), fieldReaders = /* @__PURE__ */ new Map(), compiled = {
    read: compileMessageReader(descString, fieldReaders),
    readGroup: compileGroupReader(descString, fieldReaders)
  };
  compiledReaders.set(desc, compiled);
  for (let field of desc.fields)
    fieldReaders.set(field.number, compileFieldReader(field));
  return compiled;
}
function compileMessageReader(descString, fieldReaders) {
  return (message, reader, ctx, length) => {
    var _a;
    if (++ctx.depth > ctx.recursionLimit)
      throw new Error(`cannot decode ${descString} from binary: maximum recursion depth of ${ctx.recursionLimit} reached`);
    let end = reader.pos + length, unknownFields = (_a = message.$unknown) !== null && _a !== void 0 ? _a : [];
    for (; reader.pos < end; ) {
      let [fieldNo, wireType] = reader.tag(), fieldReader = fieldReaders.get(fieldNo);
      if (fieldReader === void 0) {
        let data = reader.skip(wireType, fieldNo, ctx.recursionLimit - ctx.depth);
        ctx.readUnknownFields && unknownFields.push({ no: fieldNo, wireType, data });
        continue;
      }
      fieldReader(message, reader, ctx, wireType);
    }
    unknownFields.length > 0 && (message.$unknown = unknownFields), ctx.depth--;
  };
}
function compileGroupReader(descString, fieldReaders) {
  return (message, reader, ctx, fieldNo) => {
    var _a;
    if (++ctx.depth > ctx.recursionLimit)
      throw new Error(`cannot decode ${descString} from binary: maximum recursion depth of ${ctx.recursionLimit} reached`);
    let recordFieldNo, wireType, unknownFields = (_a = message.$unknown) !== null && _a !== void 0 ? _a : [];
    for (; reader.pos < reader.len && ([recordFieldNo, wireType] = reader.tag(), wireType != WireType.EndGroup); ) {
      let fieldReader = fieldReaders.get(recordFieldNo);
      if (fieldReader === void 0) {
        let data = reader.skip(wireType, recordFieldNo, ctx.recursionLimit - ctx.depth);
        ctx.readUnknownFields && unknownFields.push({ no: recordFieldNo, wireType, data });
        continue;
      }
      fieldReader(message, reader, ctx, wireType);
    }
    if (wireType != WireType.EndGroup || recordFieldNo !== fieldNo)
      throw new Error("invalid end group tag");
    unknownFields.length > 0 && (message.$unknown = unknownFields), ctx.depth--;
  };
}
function compileFieldReader(field) {
  switch (field.fieldKind) {
    case "scalar":
      return compileScalarFieldReader(field);
    case "enum":
      return compileEnumFieldReader(field);
    case "message":
      return compileMessageFieldReader(field);
    case "list":
      return compileListFieldReader(field);
    case "map":
      return compileMapFieldReader(field);
  }
}
function compileScalarFieldReader(field) {
  let readScalar = compileScalarReader(field.scalar, field.utf8Validation, field.longAsString), localName = field.localName;
  if (field.oneof) {
    let oneofLocalName = field.oneof.localName;
    return (message, reader) => {
      message[oneofLocalName] = {
        case: localName,
        value: readScalar(reader)
      };
    };
  }
  return (message, reader) => {
    message[localName] = readScalar(reader);
  };
}
function compileEnumFieldReader(field) {
  var _a;
  let localName = field.localName, oneofLocalName = (_a = field.oneof) === null || _a === void 0 ? void 0 : _a.localName;
  if (field.enum.open)
    return oneofLocalName !== void 0 ? (message, reader) => {
      message[oneofLocalName] = { case: localName, value: reader.int32() };
    } : (message, reader) => {
      message[localName] = reader.int32();
    };
  let values = field.enum.values, fieldNo = field.number;
  return (message, reader, ctx, wireType) => {
    var _a2;
    let val = reader.int32();
    if (values.some((v) => v.number === val))
      oneofLocalName !== void 0 ? message[oneofLocalName] = { case: localName, value: val } : message[localName] = val;
    else if (ctx.readUnknownFields) {
      let bytes = [];
      varint32write(val, bytes);
      let unknownFields = (_a2 = message.$unknown) !== null && _a2 !== void 0 ? _a2 : [];
      unknownFields.push({
        no: fieldNo,
        wireType,
        data: new Uint8Array(bytes)
      }), message.$unknown = unknownFields;
    }
  };
}
function compileMessageFieldReader(field) {
  let localName = field.localName, { toMessage, toLocal } = localMessageMapper(field), readChild = compileChildReader(field);
  if (field.oneof) {
    let oneofLocalName = field.oneof.localName;
    return (message, reader, ctx) => {
      let oneof = message[oneofLocalName], child = toMessage(oneof.case === localName ? oneof.value : void 0);
      readChild(child, reader, ctx), message[oneofLocalName] = { case: localName, value: toLocal(child) };
    };
  }
  return (message, reader, ctx) => {
    let child = toMessage(message[localName]);
    readChild(child, reader, ctx), message[localName] = toLocal(child);
  };
}
function compileChildReader(field) {
  let compiledChild = compiledReader(field.message);
  if (field.delimitedEncoding) {
    let fieldNo = field.number;
    return (child, reader, ctx) => compiledChild.readGroup(child, reader, ctx, fieldNo);
  }
  return (child, reader, ctx) => compiledChild.read(child, reader, ctx, reader.uint32());
}
function compileListFieldReader(field) {
  let localName = field.localName;
  if (field.listKind == "message") {
    let { toMessage, toLocal } = localMessageMapper(field), readChild = compileChildReader(field);
    return (message, reader, ctx) => {
      let child = toMessage(void 0);
      readChild(child, reader, ctx), message[localName].push(toLocal(child));
    };
  }
  let scalarType = field.listKind == "enum" ? ScalarType.INT32 : field.scalar, longAsString = field.listKind == "scalar" ? field.longAsString : !1, readScalar = compileScalarReader(scalarType, field.utf8Validation, longAsString), packedPossible = scalarType != ScalarType.STRING && scalarType != ScalarType.BYTES;
  return (message, reader, ctx, wireType) => {
    let items = message[localName];
    if (wireType == WireType.LengthDelimited && packedPossible) {
      let end = reader.uint32() + reader.pos;
      for (; reader.pos < end; )
        items.push(readScalar(reader));
    } else
      items.push(readScalar(reader));
  };
}
function compileMapFieldReader(field) {
  let localName = field.localName, readKey = compileScalarReader(field.mapKey, field.utf8Validation, !1), keyZero = scalarZeroValue(field.mapKey, !1), readValue, valueDefault;
  switch (field.mapKind) {
    case "scalar": {
      let scalar2 = field.scalar, readScalar = compileScalarReader(scalar2, field.utf8Validation, !1);
      if (readValue = (reader) => readScalar(reader), scalar2 == ScalarType.BYTES)
        valueDefault = () => new Uint8Array(0);
      else {
        let zero = scalarZeroValue(scalar2, !1);
        valueDefault = () => zero;
      }
      break;
    }
    case "enum": {
      let zero = field.enum.values[0].number;
      readValue = (reader) => reader.int32(), valueDefault = () => zero;
      break;
    }
    case "message": {
      let { toMessage, toLocal } = localMessageMapper(field), readChild = compiledReader(field.message).read;
      readValue = (reader, ctx, existing) => {
        let child = toMessage(existing);
        return readChild(child, reader, ctx, reader.uint32()), toLocal(child);
      }, valueDefault = () => toLocal(toMessage(void 0));
      break;
    }
  }
  return (message, reader, ctx) => {
    let record = message[localName], key2, val, len = reader.uint32(), end = reader.pos + len;
    for (; reader.pos < end; ) {
      let [fieldNo, wireType] = reader.tag();
      switch (fieldNo) {
        case 1:
          key2 = readKey(reader);
          break;
        case 2:
          val = readValue(reader, ctx, val);
          break;
        default:
          reader.skip(wireType, fieldNo, ctx.recursionLimit - ctx.depth);
      }
    }
    key2 === void 0 && (key2 = keyZero), val === void 0 && (val = valueDefault()), setOwn(record, key2, val);
  };
}
function compileScalarReader(type2, utf8Validation, longAsString) {
  switch (type2) {
    case ScalarType.STRING:
      return (reader) => reader.string(utf8Validation);
    case ScalarType.BOOL:
      return (reader) => reader.bool();
    case ScalarType.DOUBLE:
      return (reader) => reader.double();
    case ScalarType.FLOAT:
      return (reader) => reader.float();
    case ScalarType.INT32:
      return (reader) => reader.int32();
    case ScalarType.INT64:
      return longAsString ? (reader) => String(reader.int64()) : (reader) => reader.int64();
    case ScalarType.UINT64:
      return longAsString ? (reader) => String(reader.uint64()) : (reader) => reader.uint64();
    case ScalarType.FIXED64:
      return longAsString ? (reader) => String(reader.fixed64()) : (reader) => reader.fixed64();
    case ScalarType.BYTES:
      return (reader) => reader.bytes();
    case ScalarType.FIXED32:
      return (reader) => reader.fixed32();
    case ScalarType.SFIXED32:
      return (reader) => reader.sfixed32();
    case ScalarType.SFIXED64:
      return longAsString ? (reader) => String(reader.sfixed64()) : (reader) => reader.sfixed64();
    case ScalarType.SINT64:
      return longAsString ? (reader) => String(reader.sint64()) : (reader) => reader.sint64();
    case ScalarType.UINT32:
      return (reader) => reader.uint32();
    case ScalarType.SINT32:
      return (reader) => reader.sint32();
  }
}

// javascript/node_modules/@bufbuild/protobuf/dist/esm/codegenv2/file.js
function fileDesc(b64, imports) {
  var _a;
  let root = fromBinary(FileDescriptorProtoSchema, base64Decode(b64));
  return root.messageType.forEach(restoreJsonNames), root.dependency = (_a = imports?.map((f) => f.proto.name)) !== null && _a !== void 0 ? _a : [], createEmbeddedFileRegistry(root, (protoFileName) => imports?.find((f) => f.proto.name === protoFileName)).getFile(root.name);
}

// javascript/node_modules/@bufbuild/protobuf/dist/esm/to-binary.js
var IMPLICIT4 = 2, LEGACY_REQUIRED2 = 3, writeDefaults = {
  writeUnknownFields: !0
};
function makeWriteOptions(options) {
  return options ? Object.assign(Object.assign({}, writeDefaults), options) : writeDefaults;
}
function toBinary(schema2, message, options) {
  let writer = new BinaryWriter();
  return compiledWriter(schema2)(writer, makeWriteOptions(options), message), writer.finish();
}
var compiledWriters = /* @__PURE__ */ new WeakMap();
function compiledWriter(desc) {
  let compiled = compiledWriters.get(desc);
  return compiled === void 0 && (compiled = compileMessage2(desc)), compiled;
}
function compileMessage2(desc) {
  let typeName = desc.typeName, sortedFields = desc.fields.concat().sort((a, b) => a.number - b.number), foreignField = sortedFields[0], fieldWriters = [], compiled = (writer, opts, message) => {
    if (message.$typeName !== typeName && foreignField !== void 0)
      throw new FieldError(foreignField, `cannot use ${foreignField} with message ${message.$typeName}`, "ForeignFieldError");
    for (let i = 0; i < fieldWriters.length; i++)
      fieldWriters[i](writer, opts, message);
    let unknown = message.$unknown;
    if (unknown !== void 0 && opts.writeUnknownFields)
      for (let i = 0; i < unknown.length; i++) {
        let { no, wireType, data } = unknown[i];
        writer.tag(no, wireType).raw(data);
      }
  };
  compiledWriters.set(desc, compiled);
  for (let field of sortedFields)
    fieldWriters.push(compileField(field));
  return compiled;
}
function compileField(field) {
  switch (field.fieldKind) {
    case "message":
    case "scalar":
    case "enum":
      return compileSingularField(field);
    case "list":
      return compileListField(field);
    case "map":
      return compileMapField(field);
  }
}
function compileSingularField(field) {
  let writeValue = compileSingularValue(field), localName = field.localName;
  if (field.oneof) {
    let oneofLocalName = field.oneof.localName;
    return (writer, opts, message) => {
      let oneof = message[oneofLocalName];
      oneof.case === localName && writeValue(writer, opts, oneof.value);
    };
  }
  if (field.presence != IMPLICIT4) {
    let requiredError = field.presence == LEGACY_REQUIRED2 ? `cannot encode ${field} to binary: required field not set` : void 0;
    return (writer, opts, message) => {
      let value = message[localName];
      if (value !== void 0 && Object.prototype.hasOwnProperty.call(message, localName))
        writeValue(writer, opts, value);
      else if (requiredError !== void 0)
        throw new Error(requiredError);
    };
  }
  if (field.fieldKind == "enum") {
    let zero = field.enum.values[0].number;
    return (writer, opts, message) => {
      let value = message[localName];
      value !== zero && writeValue(writer, opts, value);
    };
  }
  switch (field.scalar) {
    case ScalarType.BOOL:
      return (writer, opts, message) => {
        let value = message[localName];
        value !== !1 && writeValue(writer, opts, value);
      };
    case ScalarType.STRING:
      return (writer, opts, message) => {
        let value = message[localName];
        value !== "" && writeValue(writer, opts, value);
      };
    case ScalarType.BYTES:
      return (writer, opts, message) => {
        let value = message[localName];
        (!(value instanceof Uint8Array) || value.byteLength > 0) && writeValue(writer, opts, value);
      };
    case ScalarType.DOUBLE:
    case ScalarType.FLOAT:
      return (writer, opts, message) => {
        let value = message[localName];
        Object.is(value, 0) || writeValue(writer, opts, value);
      };
    default:
      return (writer, opts, message) => {
        let value = message[localName];
        value != 0 && writeValue(writer, opts, value);
      };
  }
}
function compileSingularValue(field) {
  switch (field.fieldKind) {
    case "message": {
      let { toMessage } = localMessageMapper(field), writeChild = compileChildWriter(field);
      return (writer, opts, value) => {
        writeChild(writer, opts, toMessage(value));
      };
    }
    case "scalar":
    case "enum": {
      let scalarType = field.fieldKind == "enum" ? ScalarType.INT32 : field.scalar, fieldNo = field.number, wireType = writeTypeOfScalar(scalarType), writeScalar = compileScalarValue(scalarType, field.parent.typeName, field.name);
      return (writer, opts, value) => {
        writer.tag(fieldNo, wireType), writeScalar(writer, value);
      };
    }
  }
}
function compileListField(field) {
  let localName = field.localName, fieldNo = field.number;
  switch (field.listKind) {
    case "message": {
      let { toMessage } = localMessageMapper(field), writeChild = compileChildWriter(field);
      return (writer, opts, message) => {
        let items = message[localName];
        for (let i = 0; i < items.length; i++)
          writeChild(writer, opts, toMessage(items[i]));
      };
    }
    case "scalar":
    case "enum": {
      let scalarType = field.listKind == "enum" ? ScalarType.INT32 : field.scalar, writeScalar = compileScalarValue(scalarType, field.parent.typeName, field.name);
      if (field.packed)
        return (writer, opts, message) => {
          let items = message[localName];
          if (items.length != 0) {
            writer.tag(fieldNo, WireType.LengthDelimited).fork();
            for (let i = 0; i < items.length; i++)
              writeScalar(writer, items[i]);
            writer.join();
          }
        };
      let wireType = writeTypeOfScalar(scalarType);
      return (writer, opts, message) => {
        let items = message[localName];
        for (let i = 0; i < items.length; i++)
          writer.tag(fieldNo, wireType), writeScalar(writer, items[i]);
      };
    }
  }
}
function compileMapField(field) {
  let localName = field.localName, fieldNo = field.number, writeKey = compileMapKey(field);
  if (field.mapKind == "message") {
    let { toMessage } = localMessageMapper(field), writeMessage = compiledWriter(field.message);
    return (writer, opts, message) => {
      let record = message[localName], keys = Object.keys(record);
      for (let i = 0; i < keys.length; i++) {
        let key2 = keys[i];
        writer.tag(fieldNo, WireType.LengthDelimited).fork(), writeKey(writer, key2), writer.tag(2, WireType.LengthDelimited).fork(), writeMessage(writer, opts, toMessage(record[key2])), writer.join(), writer.join();
      }
    };
  }
  let scalarType = field.mapKind == "enum" ? ScalarType.INT32 : field.scalar, valueWireType = writeTypeOfScalar(scalarType), writeScalar = compileScalarValue(scalarType, field.parent.typeName, field.name);
  return (writer, opts, message) => {
    let record = message[localName], keys = Object.keys(record);
    for (let i = 0; i < keys.length; i++) {
      let key2 = keys[i];
      writer.tag(fieldNo, WireType.LengthDelimited).fork(), writeKey(writer, key2), writer.tag(2, valueWireType), writeScalar(writer, record[key2]), writer.join();
    }
  };
}
function compileMapKey(field) {
  let wireType = writeTypeOfScalar(field.mapKey), writeScalar = compileScalarValue(field.mapKey, field.parent.typeName, field.name), convertKey = compileMapKeyConverter(field.mapKey);
  return (writer, key2) => {
    writer.tag(1, wireType), writeScalar(writer, convertKey(key2));
  };
}
function compileMapKeyConverter(type2) {
  switch (type2) {
    case ScalarType.STRING:
      return (key2) => key2;
    case ScalarType.BOOL:
      return (key2) => key2 === "true" ? !0 : key2 === "false" ? !1 : key2;
    case ScalarType.UINT64:
    case ScalarType.FIXED64:
      return (key2) => {
        try {
          return protoInt64.uParse(key2);
        } catch {
          return key2;
        }
      };
    case ScalarType.INT64:
    case ScalarType.SFIXED64:
    case ScalarType.SINT64:
      return (key2) => {
        try {
          return protoInt64.parse(key2);
        } catch {
          return key2;
        }
      };
    default:
      return (key2) => {
        let n = Number.parseInt(key2);
        return Number.isFinite(n) ? n : key2;
      };
  }
}
function compileScalarValue(type2, messageName, fieldName) {
  let writeScalar = compileScalarWrite(type2);
  return (writer, value) => {
    try {
      writeScalar(writer, value);
    } catch (e) {
      throw e instanceof Error ? new Error(`cannot encode field ${messageName}.${fieldName} to binary: ${e.message}`) : e;
    }
  };
}
function compileScalarWrite(type2) {
  switch (type2) {
    case ScalarType.STRING:
      return (writer, value) => writer.string(value);
    case ScalarType.BOOL:
      return (writer, value) => writer.bool(value);
    case ScalarType.DOUBLE:
      return (writer, value) => writer.double(value);
    case ScalarType.FLOAT:
      return (writer, value) => writer.float(value);
    case ScalarType.INT32:
      return (writer, value) => writer.int32(value);
    case ScalarType.INT64:
      return (writer, value) => writer.int64(value);
    case ScalarType.UINT64:
      return (writer, value) => writer.uint64(value);
    case ScalarType.FIXED64:
      return (writer, value) => writer.fixed64(value);
    case ScalarType.BYTES:
      return (writer, value) => writer.bytes(value);
    case ScalarType.FIXED32:
      return (writer, value) => writer.fixed32(value);
    case ScalarType.SFIXED32:
      return (writer, value) => writer.sfixed32(value);
    case ScalarType.SFIXED64:
      return (writer, value) => writer.sfixed64(value);
    case ScalarType.SINT64:
      return (writer, value) => writer.sint64(value);
    case ScalarType.UINT32:
      return (writer, value) => writer.uint32(value);
    case ScalarType.SINT32:
      return (writer, value) => writer.sint32(value);
  }
}
function compileChildWriter(field) {
  let fieldNo = field.number, writeMessage = compiledWriter(field.message);
  return field.delimitedEncoding ? (writer, opts, child) => {
    writer.tag(fieldNo, WireType.StartGroup), writeMessage(writer, opts, child), writer.tag(fieldNo, WireType.EndGroup);
  } : (writer, opts, child) => {
    writer.tag(fieldNo, WireType.LengthDelimited).fork(), writeMessage(writer, opts, child), writer.join();
  };
}
function writeTypeOfScalar(type2) {
  switch (type2) {
    case ScalarType.BYTES:
    case ScalarType.STRING:
      return WireType.LengthDelimited;
    case ScalarType.DOUBLE:
    case ScalarType.FIXED64:
    case ScalarType.SFIXED64:
      return WireType.Bit64;
    case ScalarType.FIXED32:
    case ScalarType.SFIXED32:
    case ScalarType.FLOAT:
      return WireType.Bit32;
    default:
      return WireType.Varint;
  }
}

// javascript/node_modules/@bufbuild/protobuf/dist/esm/fields.js
function isFieldSet(message, field) {
  return field.parent.typeName == message.$typeName && unsafeIsSet(message, field);
}

// javascript/lib/generated/bridge/job_pb.ts
var file_job = /* @__PURE__ */ fileDesc("Cglqb2IucHJvdG8SFm9ydG9vbHNfd2FzbS5icmlkZ2UudjEi7gIKE1NvbHZlckJyaWRnZVJlcXVlc3QSEgoKcmVxdWVzdF9pZBgBIAEoDRIOCgZzb2x2ZXIYAiABKAkSQAoJcmVzb3VyY2VzGAMgASgLMi0ub3J0b29sc193YXNtLmJyaWRnZS52MS5Tb2x2ZXJSZXNvdXJjZVJlcXVlc3QSGQoPZXhlY3V0ZV9wYXlsb2FkGAogASgMSAASPQoGY2FuY2VsGAsgASgLMisub3J0b29sc193YXNtLmJyaWRnZS52MS5Tb2x2ZXJDYW5jZWxSZXF1ZXN0SAASQwoJaW50ZXJydXB0GAwgASgLMi4ub3J0b29sc193YXNtLmJyaWRnZS52MS5Tb2x2ZXJJbnRlcnJ1cHRSZXF1ZXN0SAASRQoOY2FsbGJhY2tfcmVwbHkYDSABKAsyKy5vcnRvb2xzX3dhc20uYnJpZGdlLnYxLlNvbHZlckNhbGxiYWNrUmVwbHlIAEILCglvcGVyYXRpb24iKAoVU29sdmVyUmVzb3VyY2VSZXF1ZXN0Eg8KB3RocmVhZHMYASABKA0iMAoTU29sdmVyQ2FuY2VsUmVxdWVzdBIZChF0YXJnZXRfcmVxdWVzdF9pZBgBIAEoDSIzChZTb2x2ZXJJbnRlcnJ1cHRSZXF1ZXN0EhkKEXRhcmdldF9yZXF1ZXN0X2lkGAEgASgNIjEKFFNvbHZlckpvYkludGVycnVwdGVkEhkKEXRhcmdldF9yZXF1ZXN0X2lkGAEgASgNIj0KFVNvbHZlckNhbGxiYWNrUmVxdWVzdBITCgtjYWxsYmFja19pZBgBIAEoBBIPCgdwYXlsb2FkGAIgASgMIkoKE1NvbHZlckNhbGxiYWNrUmVwbHkSEwoLY2FsbGJhY2tfaWQYASABKAQSDwoHcGF5bG9hZBgCIAEoDBINCgVlcnJvchgDIAEoCSKiBAoUU29sdmVyQnJpZGdlUmVzcG9uc2USEgoKcmVxdWVzdF9pZBgBIAEoDRIOCgZzb2x2ZXIYAiABKAkSDgoGam9iX2lkGAMgASgEEhMKC3NlcXVlbmNlX2lkGAQgASgEEjkKBnN0YXR1cxgKIAEoCzInLm9ydG9vbHNfd2FzbS5icmlkZ2UudjEuU29sdmVySm9iU3RhdHVzSAASOwoHZmFpbHVyZRgLIAEoCzIoLm9ydG9vbHNfd2FzbS5icmlkZ2UudjEuU29sdmVySm9iRmFpbHVyZUgAEhcKDWV2ZW50X3BheWxvYWQYDCABKAxIABIYCg5yZXN1bHRfcGF5bG9hZBgNIAEoDEgAEj8KCWNhbmNlbGxlZBgOIAEoCzIqLm9ydG9vbHNfd2FzbS5icmlkZ2UudjEuU29sdmVySm9iQ2FuY2VsbGVkSAASOgoFcmVhZHkYDyABKAsyKS5vcnRvb2xzX3dhc20uYnJpZGdlLnYxLlNvbHZlcldvcmtlclJlYWR5SAASQwoLaW50ZXJydXB0ZWQYECABKAsyLC5vcnRvb2xzX3dhc20uYnJpZGdlLnYxLlNvbHZlckpvYkludGVycnVwdGVkSAASSQoQY2FsbGJhY2tfcmVxdWVzdBgRIAEoCzItLm9ydG9vbHNfd2FzbS5icmlkZ2UudjEuU29sdmVyQ2FsbGJhY2tSZXF1ZXN0SABCCQoHcGF5bG9hZCITChFTb2x2ZXJXb3JrZXJSZWFkeSIvChJTb2x2ZXJKb2JDYW5jZWxsZWQSGQoRdGFyZ2V0X3JlcXVlc3RfaWQYASABKA0iUwoQU29sdmVyRXZlbnRCYXRjaBI/CglyZXNwb25zZXMYASADKAsyLC5vcnRvb2xzX3dhc20uYnJpZGdlLnYxLlNvbHZlckJyaWRnZVJlc3BvbnNlIs0BCg9Tb2x2ZXJKb2JTdGF0dXMSEgoKcmVxdWVzdF9pZBgBIAEoDRIOCgZzb2x2ZXIYAiABKAkSNQoFc3RhdGUYAyABKA4yJi5vcnRvb2xzX3dhc20uYnJpZGdlLnYxLlNvbHZlckpvYlN0YXRlEhUKDWNyZWF0ZWRfYXRfbXMYBCABKAQSFQoNc3RhcnRlZF9hdF9tcxgFIAEoBBIZChFhbGxvY2F0ZWRfdGhyZWFkcxgGIAEoDRIWCg5xdWV1ZV9wb3NpdGlvbhgHIAEoDSKiAQoQU29sdmVySm9iRmFpbHVyZRISCgpyZXF1ZXN0X2lkGAEgASgNEg4KBnNvbHZlchgCIAEoCRI3CgRraW5kGAMgASgOMikub3J0b29sc193YXNtLmJyaWRnZS52MS5Tb2x2ZXJGYWlsdXJlS2luZBIPCgdtZXNzYWdlGAQgASgJEg0KBXRyYWNlGAUgASgJEhEKCXJldHJ5YWJsZRgGIAEoCCqKAgoOU29sdmVySm9iU3RhdGUSIAocU09MVkVSX0pPQl9TVEFURV9VTlNQRUNJRklFRBAAEhsKF1NPTFZFUl9KT0JfU1RBVEVfUVVFVUVEEAESHQoZU09MVkVSX0pPQl9TVEFURV9TVEFSVElORxACEhwKGFNPTFZFUl9KT0JfU1RBVEVfUlVOTklORxADEh8KG1NPTFZFUl9KT0JfU1RBVEVfQ0FOQ0VMTElORxAEEh4KGlNPTFZFUl9KT0JfU1RBVEVfQ0FOQ0VMTEVEEAUSHgoaU09MVkVSX0pPQl9TVEFURV9TVUNDRUVERUQQBhIbChdTT0xWRVJfSk9CX1NUQVRFX0ZBSUxFRBAHKucDChFTb2x2ZXJGYWlsdXJlS2luZBIjCh9TT0xWRVJfRkFJTFVSRV9LSU5EX1VOU1BFQ0lGSUVEEAASJgoiU09MVkVSX0ZBSUxVUkVfS0lORF9FWEVDVVRPUl9FUlJPUhABEioKJlNPTFZFUl9GQUlMVVJFX0tJTkRfUlVOVElNRV9MT0FEX0VSUk9SEAISJAogU09MVkVSX0ZBSUxVUkVfS0lORF9XT1JLRVJfQ1JBU0gQAxIrCidTT0xWRVJfRkFJTFVSRV9LSU5EX1NFUlZFUl9ESVNDT05ORUNURUQQBBIfChtTT0xWRVJfRkFJTFVSRV9LSU5EX1RJTUVPVVQQBRIhCh1TT0xWRVJfRkFJTFVSRV9LSU5EX0NBTkNFTExFRBAGEiAKHFNPTFZFUl9GQUlMVVJFX0tJTkRfSU5URVJOQUwQBxInCiNTT0xWRVJfRkFJTFVSRV9LSU5EX0lOVkFMSURfUkVRVUVTVBAIEicKI1NPTFZFUl9GQUlMVVJFX0tJTkRfVU5BVVRIRU5USUNBVEVEEAkSIgoeU09MVkVSX0ZBSUxVUkVfS0lORF9RVUVVRV9GVUxMEAoSKgomU09MVkVSX0ZBSUxVUkVfS0lORF9VTlNVUFBPUlRFRF9TT0xWRVIQC2IGcHJvdG8z"), SolverBridgeRequestSchema = /* @__PURE__ */ messageDesc(file_job, 0), SolverResourceRequestSchema = /* @__PURE__ */ messageDesc(file_job, 1), SolverCancelRequestSchema = /* @__PURE__ */ messageDesc(file_job, 2), SolverInterruptRequestSchema = /* @__PURE__ */ messageDesc(file_job, 3);
var SolverCallbackReplySchema = /* @__PURE__ */ messageDesc(file_job, 6), SolverBridgeResponseSchema = /* @__PURE__ */ messageDesc(file_job, 7);
var SolverEventBatchSchema = /* @__PURE__ */ messageDesc(file_job, 10), SolverJobStatusSchema = /* @__PURE__ */ messageDesc(file_job, 11), SolverJobFailureSchema = /* @__PURE__ */ messageDesc(file_job, 12), SolverJobState = /* @__PURE__ */ ((SolverJobState3) => (SolverJobState3[SolverJobState3.UNSPECIFIED = 0] = "UNSPECIFIED", SolverJobState3[SolverJobState3.QUEUED = 1] = "QUEUED", SolverJobState3[SolverJobState3.STARTING = 2] = "STARTING", SolverJobState3[SolverJobState3.RUNNING = 3] = "RUNNING", SolverJobState3[SolverJobState3.CANCELLING = 4] = "CANCELLING", SolverJobState3[SolverJobState3.CANCELLED = 5] = "CANCELLED", SolverJobState3[SolverJobState3.SUCCEEDED = 6] = "SUCCEEDED", SolverJobState3[SolverJobState3.FAILED = 7] = "FAILED", SolverJobState3))(SolverJobState || {});
var SolverFailureKind = /* @__PURE__ */ ((SolverFailureKind3) => (SolverFailureKind3[SolverFailureKind3.UNSPECIFIED = 0] = "UNSPECIFIED", SolverFailureKind3[SolverFailureKind3.EXECUTOR_ERROR = 1] = "EXECUTOR_ERROR", SolverFailureKind3[SolverFailureKind3.RUNTIME_LOAD_ERROR = 2] = "RUNTIME_LOAD_ERROR", SolverFailureKind3[SolverFailureKind3.WORKER_CRASH = 3] = "WORKER_CRASH", SolverFailureKind3[SolverFailureKind3.SERVER_DISCONNECTED = 4] = "SERVER_DISCONNECTED", SolverFailureKind3[SolverFailureKind3.TIMEOUT = 5] = "TIMEOUT", SolverFailureKind3[SolverFailureKind3.CANCELLED = 6] = "CANCELLED", SolverFailureKind3[SolverFailureKind3.INTERNAL = 7] = "INTERNAL", SolverFailureKind3[SolverFailureKind3.INVALID_REQUEST = 8] = "INVALID_REQUEST", SolverFailureKind3[SolverFailureKind3.UNAUTHENTICATED = 9] = "UNAUTHENTICATED", SolverFailureKind3[SolverFailureKind3.QUEUE_FULL = 10] = "QUEUE_FULL", SolverFailureKind3[SolverFailureKind3.UNSUPPORTED_SOLVER = 11] = "UNSUPPORTED_SOLVER", SolverFailureKind3))(SolverFailureKind || {});

// javascript/lib/solver_executor.ts
var DEFAULT_SOLVER_STATUS_INTERVAL_MS = 2e3, SolverJobState2 = SolverJobState, SolverFailureKind2 = SolverFailureKind, SolverExecutorBusyError = class extends Error {
  constructor(solver) {
    super(`${solver} executor already has an active job.`), this.name = "SolverExecutorBusyError";
  }
}, SolverJobCancelledError = class extends Error {
  constructor(solver, requestId) {
    super(`${solver} worker job ${requestId} was cancelled.`), this.name = "AbortError";
  }
}, SolverCancellationUnsupportedError = class extends Error {
  constructor(solver) {
    super(`${solver} direct executor does not support cancellation.`), this.name = "SolverCancellationUnsupportedError";
  }
};
function createSolverJobStatusEvent(solver, requestId, state2, createdAtMs, startedAtMs = 0n, allocatedThreads = 0, queuePosition = 0) {
  return {
    type: "status",
    status: create(SolverJobStatusSchema, {
      requestId,
      solver,
      state: state2,
      createdAtMs,
      startedAtMs,
      allocatedThreads,
      queuePosition
    })
  };
}
function createSolverFailureEvent(solver, requestId, message, kind = SolverFailureKind2.INTERNAL, trace = "", retryable = !1) {
  return {
    type: "failure",
    failure: create(SolverJobFailureSchema, {
      requestId,
      solver,
      kind,
      message,
      trace,
      retryable
    })
  };
}
function trackPendingEvent(pending, result, onFailure) {
  if (result === void 0) return;
  let tracked = Promise.resolve(result).then(
    () => {
      pending.delete(tracked);
    },
    (error) => {
      pending.delete(tracked), onFailure(error);
    }
  );
  pending.add(tracked);
}

// javascript/lib/wasm_memory.ts
function allocateWasm(module, size) {
  let pointer = module._malloc(size);
  if (!pointer) throw new Error("Could not allocate WASM memory.");
  return pointer;
}
function allocateWasmBytes(module, bytes, minimumSize = 0) {
  let size = Math.max(bytes?.length ?? 0, minimumSize);
  if (!size) return 0;
  let pointer = allocateWasm(module, size);
  try {
    return bytes && module.HEAPU8.set(bytes, pointer), pointer;
  } catch (error) {
    throw module._free(pointer), error;
  }
}
async function withWasmAllocations(module, use) {
  let pointers = [];
  try {
    return await use((bytes, minimumSize) => {
      let pointer = allocateWasmBytes(module, bytes, minimumSize);
      return pointer && pointers.push(pointer), pointer;
    });
  } finally {
    for (let pointer of pointers) module._free(pointer);
  }
}
async function readWasmResult(module, invoke, release = (pointer) => module._free(pointer)) {
  let lengthPointer = allocateWasm(module, Uint32Array.BYTES_PER_ELEMENT), resultPointer = 0;
  try {
    resultPointer = await invoke(lengthPointer);
    let length = new DataView(
      module.HEAPU8.buffer,
      lengthPointer,
      Uint32Array.BYTES_PER_ELEMENT
    ).getUint32(0, !0);
    return resultPointer && length ? module.HEAPU8.slice(resultPointer, resultPointer + length) : new Uint8Array();
  } finally {
    try {
      resultPointer && release(resultPointer);
    } finally {
      module._free(lengthPointer);
    }
  }
}

// javascript/lib/wasm_runtime_lock.ts
async function withWasmRuntimeLock(module, run) {
  let previous = module.__ortoolsNativeCallTail ?? Promise.resolve(), release, current = new Promise((resolve) => {
    release = resolve;
  });
  module.__ortoolsNativeCallTail = current, await previous;
  try {
    return await run();
  } finally {
    release(), module.__ortoolsNativeCallTail === current && delete module.__ortoolsNativeCallTail;
  }
}

// javascript/lib/browser_threading.ts
var key = /* @__PURE__ */ Symbol.for("or-tools-wasm.single-thread-warning"), host = globalThis, state = () => host[key] ??= { enabled: !0, printed: !1 };
function isSingleThreadedBrowser() {
  return typeof globalThis.crossOriginIsolated == "boolean" && (globalThis.crossOriginIsolated !== !0 || typeof globalThis.SharedArrayBuffer != "function");
}
function warnSingleThreadedBrowser() {
  if (typeof document > "u") return;
  let notice = state();
  if (!(!isSingleThreadedBrowser() || !notice.enabled || notice.printed)) {
    notice.printed = !0;
    try {
      console.warn("OR-Tools WASM is running with one solver thread because cross-origin isolation is unavailable. Automatic execution runs directly and may block the UI. Enable COOP/COEP headers for parallel solving and shared worker callbacks/cancellation. To hide this warning, call setSingleThreadWarningEnabled(false).");
    } catch {
    }
  }
}

// javascript/lib/runtime_loader_core.ts
function isJspiSupported() {
  return typeof globalThis.WebAssembly?.promising == "function";
}
function preferredRuntimeFlavor() {
  return isJspiSupported() ? "jspi" : "asyncify";
}
function createRuntimeLoader(adapter) {
  let modulePromises = {}, selectedFlavor = null;
  function selectRuntimeFlavor() {
    return selectedFlavor || (selectedFlavor = preferredRuntimeFlavor(), adapter.logFlavorSelection && console.log(
      selectedFlavor === "jspi" ? "JSPI is supported. Using JSPI runtime." : "Using Asyncify runtime."
    ), selectedFlavor);
  }
  async function createRuntime(runtimeName, resolveAsset2, flavor = selectRuntimeFlavor()) {
    let key2 = `${runtimeName}:${flavor}`;
    modulePromises[key2] ??= (async () => {
      let asset = await resolveAsset2(flavor);
      try {
        let createModule = await adapter.loadFactory(asset.jsUrl), moduleOverrides = {
          locateFile: asset.locateFile,
          noExitRuntime: !0
        };
        return asset.wasmBinary && (moduleOverrides.wasmBinary = asset.wasmBinary), asset.mainScriptUrlOrBlob && (moduleOverrides.mainScriptUrlOrBlob = asset.mainScriptUrlOrBlob), await createModule(moduleOverrides);
      } finally {
        asset.cleanupGlobalState?.();
      }
    })();
    let loading = modulePromises[key2];
    try {
      return await loading;
    } catch (error) {
      throw modulePromises[key2] === loading && delete modulePromises[key2], error;
    }
  }
  async function terminateLoadedRuntimeThreads2() {
    let loadedModules = Object.entries(modulePromises), modules = await Promise.allSettled(loadedModules.map(([, module]) => module));
    try {
      for (let moduleResult of modules) {
        if (moduleResult.status !== "fulfilled") continue;
        let module = moduleResult.value;
        try {
          Object.prototype.hasOwnProperty.call(module, "PThread") && module.PThread?.terminateAllThreads?.();
        } catch (error) {
          if (!String(error).includes("PThread")) throw error;
        }
      }
    } finally {
      for (let [key2, loading] of loadedModules)
        modulePromises[key2] === loading && delete modulePromises[key2];
    }
  }
  return {
    terminateLoadedRuntimeThreads: terminateLoadedRuntimeThreads2,
    loadRuntime: createRuntime
  };
}

// javascript/lib/runtime_loader.ts
var loader = createRuntimeLoader({
  logFlavorSelection: !0,
  async loadFactory(runtimeUrl) {
    let { default: createModule } = await import(
      /* webpackIgnore: true */
      /* @vite-ignore */
      runtimeUrl
    );
    return createModule;
  }
}), terminateLoadedRuntimeThreads = loader.terminateLoadedRuntimeThreads;
function loadBrowserRuntime(name, resolveAsset2, flavor) {
  return loader.loadRuntime(name, (selectedFlavor) => {
    warnSingleThreadedBrowser();
    let asset = resolveAsset2(selectedFlavor), baseName = selectedFlavor === "asyncify" ? `${name}_asyncify` : name;
    return {
      jsUrl: asset.jsUrl,
      // Let Emscripten compile the response as it streams instead of buffering it.
      locateFile: (file2) => file2 === `${baseName}.wasm` ? asset.wasmUrl : file2 === `${baseName}.js` ? asset.jsUrl : file2,
      mainScriptUrlOrBlob: asset.jsUrl
    };
  }, flavor);
}

// javascript/lib/runtime/cp_sat.ts
function resolveAsset(flavor) {
  return flavor === "jspi" ? {
    jsUrl: new URL("#internal-wasm/cp_sat_runtime.js?no-inline", import.meta.url).href,
    wasmUrl: new URL("#internal-wasm/cp_sat_runtime.wasm?no-inline", import.meta.url).href
  } : {
    jsUrl: new URL("#internal-wasm/cp_sat_runtime_asyncify.js?no-inline", import.meta.url).href,
    wasmUrl: new URL("#internal-wasm/cp_sat_runtime_asyncify.wasm?no-inline", import.meta.url).href
  };
}
var loadRuntime = () => loadBrowserRuntime("cp_sat_runtime", resolveAsset);

// javascript/lib/cp_sat/direct_executor.ts
var SOLUTION_CALLBACK_FLAG = 1, BEST_BOUND_CALLBACK_FLAG = 2, LOG_CALLBACK_FLAG = 4, SOLUTION_CALLBACK_EVENT = 1, BEST_BOUND_CALLBACK_EVENT = 2, LOG_CALLBACK_EVENT = 3;
function callbackFlags(mask) {
  let flags = 0;
  return mask?.solution && (flags |= SOLUTION_CALLBACK_FLAG), mask?.bestBound && (flags |= BEST_BOUND_CALLBACK_FLAG), mask?.log && (flags |= LOG_CALLBACK_FLAG), flags;
}
function cpSatWasmCallbacks(module) {
  return module.__ortoolsCpSatCallbacks ??= {
    nextId: 1,
    sinks: /* @__PURE__ */ new Map()
  };
}
function cpSatCallbackEvent(eventType, payload) {
  return eventType === SOLUTION_CALLBACK_EVENT ? { type: "solution", response: payload } : eventType === BEST_BOUND_CALLBACK_EVENT ? {
    type: "bestBound",
    bound: new DataView(payload.buffer, payload.byteOffset, payload.byteLength).getFloat64(0, !0)
  } : eventType === LOG_CALLBACK_EVENT ? { type: "log", message: new TextDecoder().decode(payload) } : null;
}
async function nativeStatistics(module, input, response) {
  let pointer = allocateWasmBytes(module, input);
  try {
    let bytes = await readWasmResult(
      module,
      (length) => module.ccall(
        "cp_sat_statistics",
        "number",
        ["number", "number", "number", "number"],
        [pointer, input.length, response ? 1 : 0, length]
      ),
      (pointer2) => module._free_buffer(pointer2)
    ), report = new TextDecoder().decode(bytes);
    if (module.ccall("cp_sat_statistics_failed", "number", [], [])) throw new Error(report || "Failed to generate CP-SAT statistics.");
    if (!report) throw new Error("Failed to generate CP-SAT statistics.");
    return report;
  } finally {
    module._free(pointer);
  }
}
function nowMs() {
  return BigInt(Date.now());
}
function createCpSatJobStatusEvent(requestId, state2, createdAtMs, startedAtMs = 0n) {
  return createSolverJobStatusEvent(
    "cp-sat",
    requestId,
    state2,
    createdAtMs,
    startedAtMs
  );
}
function createCpSatFailureEvent(requestId, message, kind = SolverFailureKind2.INTERNAL, trace = "", retryable = !1) {
  return createSolverFailureEvent("cp-sat", requestId, message, kind, trace, retryable);
}
var DirectCpSatExecutor = class {
  constructor(loadModuleImpl = loadRuntime) {
    this.loadModuleImpl = loadModuleImpl;
    this.solver = "cp-sat";
    this.nextRequestId = 1;
    this.activeJob = null;
  }
  async load() {
    await this.module();
  }
  module() {
    return this.loadModuleImpl();
  }
  execute(payload, options) {
    if (this.activeJob) throw new SolverExecutorBusyError(this.solver);
    let requestId = this.nextCpSatRequestId(), state2 = { cancelled: !1, nativeRunning: !1 };
    this.activeJob = state2;
    let stop = async () => {
      if (payload.type !== "solve") throw new SolverCancellationUnsupportedError(this.solver);
      if (this.activeJob !== state2) return;
      state2.cancelled = !0;
      let module = await this.module();
      this.activeJob === state2 && state2.nativeRunning && this.interrupt(module);
    };
    return {
      requestId,
      result: this.run(requestId, payload, options.onEvent).finally(() => {
        this.activeJob === state2 && (this.activeJob = null);
      }),
      cancel: stop,
      interrupt: stop
    };
  }
  interrupt(module) {
    let address = module.ccall("cp_sat_interrupt_address", "number", [], []);
    Atomics.store(module.HEAPU8, address, 1);
  }
  async run(requestId, payload, onEvent) {
    let createdAtMs = nowMs();
    try {
      await onEvent(createCpSatJobStatusEvent(
        requestId,
        SolverJobState2.STARTING,
        createdAtMs
      ));
      let result;
      switch (payload.type) {
        case "checkSolution": {
          let module = await this.module();
          result = { response: { type: "solutionFeasible", feasible: await withWasmRuntimeLock(module, () => withWasmAllocations(module, async (allocate) => {
            let model = allocate(payload.model), values = allocate(new Uint8Array(new BigInt64Array(payload.values).buffer)), output = allocate(new Uint8Array(4)), error = await readWasmResult(
              module,
              (length) => module.ccall(
                "cp_sat_solution_is_feasible",
                "number",
                ["number", "number", "number", "number", "number", "number"],
                [model, payload.model.length, values, payload.values.length, output, length],
                { async: !0 }
              ),
              (pointer) => module._free_buffer(pointer)
            ), answer = new DataView(module.HEAPU8.buffer).getInt32(output, !0);
            if (answer !== 0 && answer !== 1) throw new Error(new TextDecoder().decode(error) || "Failed to check CP-SAT solution.");
            return answer === 1;
          })) }, terminalState: SolverJobState2.SUCCEEDED };
          break;
        }
        case "solve":
          result = {
            response: await this.solve(requestId, payload, createdAtMs, onEvent),
            terminalState: SolverJobState2.SUCCEEDED
          };
          break;
        case "exportModelText": {
          let module = await this.module();
          result = { response: { type: "modelText", text: await withWasmRuntimeLock(module, async () => {
            let pointer = allocateWasmBytes(module, payload.input);
            try {
              let bytes = await readWasmResult(
                module,
                (length) => module.ccall(
                  "cp_sat_export_model_text",
                  "number",
                  ["number", "number", "number"],
                  [pointer, payload.input.length, length]
                ),
                (pointer2) => module._free_buffer(pointer2)
              ), text2 = new TextDecoder().decode(bytes);
              if (module.ccall("cp_sat_model_text_failed", "number", [], [])) throw new Error(text2 || "Failed to export CP-SAT model text.");
              return text2;
            } finally {
              module._free(pointer);
            }
          }) }, terminalState: SolverJobState2.SUCCEEDED };
          break;
        }
        case "modelStats":
        case "responseStats": {
          let module = await this.module();
          result = { response: { type: "statistics", report: await withWasmRuntimeLock(module, () => nativeStatistics(module, payload.input, payload.type === "responseStats")) }, terminalState: SolverJobState2.SUCCEEDED };
          break;
        }
        case "validate":
          result = {
            response: await this.validate(requestId, payload, createdAtMs, onEvent),
            terminalState: SolverJobState2.SUCCEEDED
          };
          break;
        default:
          throw new Error("Unsupported CP-SAT operation.");
      }
      return await onEvent(createCpSatJobStatusEvent(
        requestId,
        result.terminalState,
        createdAtMs
      )), result.response;
    } catch (error) {
      let message = error instanceof Error ? error.message : String(error), trace = error instanceof Error ? error.stack ?? "" : "", failure = createCpSatFailureEvent(requestId, message, SolverFailureKind2.INTERNAL, trace);
      throw await onEvent(failure), await onEvent(createCpSatJobStatusEvent(
        requestId,
        SolverJobState2.FAILED,
        createdAtMs
      )), error;
    }
  }
  terminate(_reason) {
  }
  nextCpSatRequestId() {
    return this.nextRequestId++;
  }
  async solve(requestId, solveRequest, createdAtMs, onEvent) {
    let module = await this.module(), startedAtMs = nowMs();
    await onEvent(createCpSatJobStatusEvent(
      requestId,
      SolverJobState2.RUNNING,
      createdAtMs,
      startedAtMs
    ));
    let modelBytes = solveRequest.model, paramsBytes = solveRequest.parameters, flags = callbackFlags(solveRequest.callbacks), callbackError, pendingCallbacks = /* @__PURE__ */ new Set(), bytes = await withWasmRuntimeLock(module, () => withWasmAllocations(module, async (allocate) => {
      let modelPtr = allocate(modelBytes), paramsPtr = allocate(paramsBytes), callbackId = 0, interruptAddress, state2 = this.activeJob;
      if (!state2) throw new Error("CP-SAT solve has no active job.");
      try {
        let bytes2 = await readWasmResult(module, async (lengthPointer) => {
          if (interruptAddress = module.ccall("cp_sat_interrupt_address", "number", [], []), state2.nativeRunning = !0, state2.cancelled && Atomics.store(module.HEAPU8, interruptAddress, 1), !flags)
            return await module.ccall(
              "solve_model",
              "number",
              ["number", "number", "number", "number", "number"],
              [modelPtr, modelBytes.length, paramsPtr, paramsBytes.length, lengthPointer],
              { async: !0 }
            );
          let callbacks = cpSatWasmCallbacks(module);
          return callbackId = callbacks.nextId++, callbacks.sinks.set(callbackId, (eventType, payload) => {
            let event = cpSatCallbackEvent(eventType, payload);
            if (!(!event || callbackError))
              try {
                let pending = onEvent(event);
                trackPendingEvent(pendingCallbacks, pending, (error) => {
                  callbackError ??= { error };
                });
              } catch (error) {
                callbackError ??= { error };
              }
          }), await module.ccall(
            "solve_model_with_callback_events",
            "number",
            ["number", "number", "number", "number", "number", "number", "number"],
            [modelPtr, modelBytes.length, paramsPtr, paramsBytes.length, flags, callbackId, lengthPointer],
            { async: !0 }
          );
        }, (pointer) => module._free_buffer(pointer));
        return state2.nativeRunning = !1, { bytes: bytes2, statistics: await nativeStatistics(module, bytes2, !0) };
      } finally {
        state2.nativeRunning = !1, interruptAddress !== void 0 && Atomics.store(module.HEAPU8, interruptAddress, 0), callbackId && cpSatWasmCallbacks(module).sinks.delete(callbackId);
      }
    }));
    if (await Promise.all(pendingCallbacks), callbackError) throw callbackError.error;
    return { type: "solve", response: bytes.bytes, statistics: bytes.statistics };
  }
  async validate(requestId, validateRequest, createdAtMs, onEvent) {
    let module = await this.module(), startedAtMs = nowMs();
    return await onEvent(createCpSatJobStatusEvent(
      requestId,
      SolverJobState2.RUNNING,
      createdAtMs,
      startedAtMs
    )), withWasmRuntimeLock(module, async () => {
      let modelBytes = validateRequest.model, modelPtr = allocateWasmBytes(module, modelBytes);
      try {
        let bytes = await readWasmResult(
          module,
          (lengthPointer) => module.ccall(
            "validate_model",
            "number",
            ["number", "number", "number"],
            [modelPtr, modelBytes.length, lengthPointer],
            { async: !0 }
          ),
          (pointer) => module._free_buffer(pointer)
        ), message = new TextDecoder().decode(bytes);
        return { type: "validate", ok: message.length === 0, message };
      } finally {
        modelPtr && module._free(modelPtr);
      }
    });
  }
};

// javascript/lib/generated/cp_sat_descriptors.ts
var descriptorSet = "CuZCChpvcnRvb2xzL3NhdC9jcF9tb2RlbC5wcm90bxIXb3BlcmF0aW9uc19yZXNlYXJjaC5zYXQiQgoUSW50ZWdlclZhcmlhYmxlUHJvdG8SEgoEbmFtZRgBIAEoCVIEbmFtZRIWCgZkb21haW4YAiADKANSBmRvbWFpbiIvChFCb29sQXJndW1lbnRQcm90bxIaCghsaXRlcmFscxgBIAMoBVIIbGl0ZXJhbHMiWwoVTGluZWFyRXhwcmVzc2lvblByb3RvEhIKBHZhcnMYASADKAVSBHZhcnMSFgoGY29lZmZzGAIgAygDUgZjb2VmZnMSFgoGb2Zmc2V0GAMgASgDUgZvZmZzZXQiowEKE0xpbmVhckFyZ3VtZW50UHJvdG8SRgoGdGFyZ2V0GAEgASgLMi4ub3BlcmF0aW9uc19yZXNlYXJjaC5zYXQuTGluZWFyRXhwcmVzc2lvblByb3RvUgZ0YXJnZXQSRAoFZXhwcnMYAiADKAsyLi5vcGVyYXRpb25zX3Jlc2VhcmNoLnNhdC5MaW5lYXJFeHByZXNzaW9uUHJvdG9SBWV4cHJzImMKG0FsbERpZmZlcmVudENvbnN0cmFpbnRQcm90bxJECgVleHBycxgBIAMoCzIuLm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LkxpbmVhckV4cHJlc3Npb25Qcm90b1IFZXhwcnMiWwoVTGluZWFyQ29uc3RyYWludFByb3RvEhIKBHZhcnMYASADKAVSBHZhcnMSFgoGY29lZmZzGAIgAygDUgZjb2VmZnMSFgoGZG9tYWluGAMgAygDUgZkb21haW4iyAIKFkVsZW1lbnRDb25zdHJhaW50UHJvdG8SFAoFaW5kZXgYASABKAVSBWluZGV4EhYKBnRhcmdldBgCIAEoBVIGdGFyZ2V0EhIKBHZhcnMYAyADKAVSBHZhcnMSUQoMbGluZWFyX2luZGV4GAQgASgLMi4ub3BlcmF0aW9uc19yZXNlYXJjaC5zYXQuTGluZWFyRXhwcmVzc2lvblByb3RvUgtsaW5lYXJJbmRleBJTCg1saW5lYXJfdGFyZ2V0GAUgASgLMi4ub3BlcmF0aW9uc19yZXNlYXJjaC5zYXQuTGluZWFyRXhwcmVzc2lvblByb3RvUgxsaW5lYXJUYXJnZXQSRAoFZXhwcnMYBiADKAsyLi5vcGVyYXRpb25zX3Jlc2VhcmNoLnNhdC5MaW5lYXJFeHByZXNzaW9uUHJvdG9SBWV4cHJzIuUBChdJbnRlcnZhbENvbnN0cmFpbnRQcm90bxJECgVzdGFydBgEIAEoCzIuLm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LkxpbmVhckV4cHJlc3Npb25Qcm90b1IFc3RhcnQSQAoDZW5kGAUgASgLMi4ub3BlcmF0aW9uc19yZXNlYXJjaC5zYXQuTGluZWFyRXhwcmVzc2lvblByb3RvUgNlbmQSQgoEc2l6ZRgGIAEoCzIuLm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LkxpbmVhckV4cHJlc3Npb25Qcm90b1IEc2l6ZSI4ChhOb092ZXJsYXBDb25zdHJhaW50UHJvdG8SHAoJaW50ZXJ2YWxzGAEgAygFUglpbnRlcnZhbHMiXgoaTm9PdmVybGFwMkRDb25zdHJhaW50UHJvdG8SHwoLeF9pbnRlcnZhbHMYASADKAVSCnhJbnRlcnZhbHMSHwoLeV9pbnRlcnZhbHMYAiADKAVSCnlJbnRlcnZhbHMizwEKGUN1bXVsYXRpdmVDb25zdHJhaW50UHJvdG8SSgoIY2FwYWNpdHkYASABKAsyLi5vcGVyYXRpb25zX3Jlc2VhcmNoLnNhdC5MaW5lYXJFeHByZXNzaW9uUHJvdG9SCGNhcGFjaXR5EhwKCWludGVydmFscxgCIAMoBVIJaW50ZXJ2YWxzEkgKB2RlbWFuZHMYAyADKAsyLi5vcGVyYXRpb25zX3Jlc2VhcmNoLnNhdC5MaW5lYXJFeHByZXNzaW9uUHJvdG9SB2RlbWFuZHMipwIKGFJlc2Vydm9pckNvbnN0cmFpbnRQcm90bxIbCgltaW5fbGV2ZWwYASABKANSCG1pbkxldmVsEhsKCW1heF9sZXZlbBgCIAEoA1IIbWF4TGV2ZWwSTQoKdGltZV9leHBycxgDIAMoCzIuLm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LkxpbmVhckV4cHJlc3Npb25Qcm90b1IJdGltZUV4cHJzElMKDWxldmVsX2NoYW5nZXMYBiADKAsyLi5vcGVyYXRpb25zX3Jlc2VhcmNoLnNhdC5MaW5lYXJFeHByZXNzaW9uUHJvdG9SDGxldmVsQ2hhbmdlcxInCg9hY3RpdmVfbGl0ZXJhbHMYBSADKAVSDmFjdGl2ZUxpdGVyYWxzSgQIBBAFImAKFkNpcmN1aXRDb25zdHJhaW50UHJvdG8SFAoFdGFpbHMYAyADKAVSBXRhaWxzEhQKBWhlYWRzGAQgAygFUgVoZWFkcxIaCghsaXRlcmFscxgFIAMoBVIIbGl0ZXJhbHMizgIKFVJvdXRlc0NvbnN0cmFpbnRQcm90bxIUCgV0YWlscxgBIAMoBVIFdGFpbHMSFAoFaGVhZHMYAiADKAVSBWhlYWRzEhoKCGxpdGVyYWxzGAMgAygFUghsaXRlcmFscxIYCgdkZW1hbmRzGAQgAygFUgdkZW1hbmRzEhoKCGNhcGFjaXR5GAUgASgDUghjYXBhY2l0eRJeCgpkaW1lbnNpb25zGAYgAygLMj4ub3BlcmF0aW9uc19yZXNlYXJjaC5zYXQuUm91dGVzQ29uc3RyYWludFByb3RvLk5vZGVFeHByZXNzaW9uc1IKZGltZW5zaW9ucxpXCg9Ob2RlRXhwcmVzc2lvbnMSRAoFZXhwcnMYASADKAsyLi5vcGVyYXRpb25zX3Jlc2VhcmNoLnNhdC5MaW5lYXJFeHByZXNzaW9uUHJvdG9SBWV4cHJzIqIBChRUYWJsZUNvbnN0cmFpbnRQcm90bxISCgR2YXJzGAEgAygFUgR2YXJzEhYKBnZhbHVlcxgCIAMoA1IGdmFsdWVzEkQKBWV4cHJzGAQgAygLMi4ub3BlcmF0aW9uc19yZXNlYXJjaC5zYXQuTGluZWFyRXhwcmVzc2lvblByb3RvUgVleHBycxIYCgduZWdhdGVkGAMgASgIUgduZWdhdGVkIlAKFkludmVyc2VDb25zdHJhaW50UHJvdG8SGQoIZl9kaXJlY3QYASADKAVSB2ZEaXJlY3QSGwoJZl9pbnZlcnNlGAIgAygFUghmSW52ZXJzZSK7AgoYQXV0b21hdG9uQ29uc3RyYWludFByb3RvEiUKDnN0YXJ0aW5nX3N0YXRlGAIgASgDUg1zdGFydGluZ1N0YXRlEiEKDGZpbmFsX3N0YXRlcxgDIAMoA1ILZmluYWxTdGF0ZXMSJwoPdHJhbnNpdGlvbl90YWlsGAQgAygDUg50cmFuc2l0aW9uVGFpbBInCg90cmFuc2l0aW9uX2hlYWQYBSADKANSDnRyYW5zaXRpb25IZWFkEikKEHRyYW5zaXRpb25fbGFiZWwYBiADKANSD3RyYW5zaXRpb25MYWJlbBISCgR2YXJzGAcgAygFUgR2YXJzEkQKBWV4cHJzGAggAygLMi4ub3BlcmF0aW9uc19yZXNlYXJjaC5zYXQuTGluZWFyRXhwcmVzc2lvblByb3RvUgVleHBycyIqChRMaXN0T2ZWYXJpYWJsZXNQcm90bxISCgR2YXJzGAEgAygFUgR2YXJzIuwOCg9Db25zdHJhaW50UHJvdG8SEgoEbmFtZRgBIAEoCVIEbmFtZRIvChNlbmZvcmNlbWVudF9saXRlcmFsGAIgAygFUhJlbmZvcmNlbWVudExpdGVyYWwSRQoHYm9vbF9vchgDIAEoCzIqLm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LkJvb2xBcmd1bWVudFByb3RvSABSBmJvb2xPchJHCghib29sX2FuZBgEIAEoCzIqLm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LkJvb2xBcmd1bWVudFByb3RvSABSB2Jvb2xBbmQSTAoLYXRfbW9zdF9vbmUYGiABKAsyKi5vcGVyYXRpb25zX3Jlc2VhcmNoLnNhdC5Cb29sQXJndW1lbnRQcm90b0gAUglhdE1vc3RPbmUSTQoLZXhhY3RseV9vbmUYHSABKAsyKi5vcGVyYXRpb25zX3Jlc2VhcmNoLnNhdC5Cb29sQXJndW1lbnRQcm90b0gAUgpleGFjdGx5T25lEkcKCGJvb2xfeG9yGAUgASgLMioub3BlcmF0aW9uc19yZXNlYXJjaC5zYXQuQm9vbEFyZ3VtZW50UHJvdG9IAFIHYm9vbFhvchJHCgdpbnRfZGl2GAcgASgLMiwub3BlcmF0aW9uc19yZXNlYXJjaC5zYXQuTGluZWFyQXJndW1lbnRQcm90b0gAUgZpbnREaXYSRwoHaW50X21vZBgIIAEoCzIsLm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LkxpbmVhckFyZ3VtZW50UHJvdG9IAFIGaW50TW9kEkkKCGludF9wcm9kGAsgASgLMiwub3BlcmF0aW9uc19yZXNlYXJjaC5zYXQuTGluZWFyQXJndW1lbnRQcm90b0gAUgdpbnRQcm9kEkcKB2xpbl9tYXgYGyABKAsyLC5vcGVyYXRpb25zX3Jlc2VhcmNoLnNhdC5MaW5lYXJBcmd1bWVudFByb3RvSABSBmxpbk1heBJICgZsaW5lYXIYDCABKAsyLi5vcGVyYXRpb25zX3Jlc2VhcmNoLnNhdC5MaW5lYXJDb25zdHJhaW50UHJvdG9IAFIGbGluZWFyElEKCGFsbF9kaWZmGA0gASgLMjQub3BlcmF0aW9uc19yZXNlYXJjaC5zYXQuQWxsRGlmZmVyZW50Q29uc3RyYWludFByb3RvSABSB2FsbERpZmYSSwoHZWxlbWVudBgOIAEoCzIvLm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LkVsZW1lbnRDb25zdHJhaW50UHJvdG9IAFIHZWxlbWVudBJLCgdjaXJjdWl0GA8gASgLMi8ub3BlcmF0aW9uc19yZXNlYXJjaC5zYXQuQ2lyY3VpdENvbnN0cmFpbnRQcm90b0gAUgdjaXJjdWl0EkgKBnJvdXRlcxgXIAEoCzIuLm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LlJvdXRlc0NvbnN0cmFpbnRQcm90b0gAUgZyb3V0ZXMSRQoFdGFibGUYECABKAsyLS5vcGVyYXRpb25zX3Jlc2VhcmNoLnNhdC5UYWJsZUNvbnN0cmFpbnRQcm90b0gAUgV0YWJsZRJRCglhdXRvbWF0b24YESABKAsyMS5vcGVyYXRpb25zX3Jlc2VhcmNoLnNhdC5BdXRvbWF0b25Db25zdHJhaW50UHJvdG9IAFIJYXV0b21hdG9uEksKB2ludmVyc2UYEiABKAsyLy5vcGVyYXRpb25zX3Jlc2VhcmNoLnNhdC5JbnZlcnNlQ29uc3RyYWludFByb3RvSABSB2ludmVyc2USUQoJcmVzZXJ2b2lyGBggASgLMjEub3BlcmF0aW9uc19yZXNlYXJjaC5zYXQuUmVzZXJ2b2lyQ29uc3RyYWludFByb3RvSABSCXJlc2Vydm9pchJOCghpbnRlcnZhbBgTIAEoCzIwLm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LkludGVydmFsQ29uc3RyYWludFByb3RvSABSCGludGVydmFsElIKCm5vX292ZXJsYXAYFCABKAsyMS5vcGVyYXRpb25zX3Jlc2VhcmNoLnNhdC5Ob092ZXJsYXBDb25zdHJhaW50UHJvdG9IAFIJbm9PdmVybGFwElkKDW5vX292ZXJsYXBfMmQYFSABKAsyMy5vcGVyYXRpb25zX3Jlc2VhcmNoLnNhdC5Ob092ZXJsYXAyRENvbnN0cmFpbnRQcm90b0gAUgtub092ZXJsYXAyZBJUCgpjdW11bGF0aXZlGBYgASgLMjIub3BlcmF0aW9uc19yZXNlYXJjaC5zYXQuQ3VtdWxhdGl2ZUNvbnN0cmFpbnRQcm90b0gAUgpjdW11bGF0aXZlEloKEGR1bW15X2NvbnN0cmFpbnQYHiABKAsyLS5vcGVyYXRpb25zX3Jlc2VhcmNoLnNhdC5MaXN0T2ZWYXJpYWJsZXNQcm90b0gAUg9kdW1teUNvbnN0cmFpbnRCDAoKY29uc3RyYWludCLdAgoQQ3BPYmplY3RpdmVQcm90bxISCgR2YXJzGAEgAygFUgR2YXJzEhYKBmNvZWZmcxgEIAMoA1IGY29lZmZzEhYKBm9mZnNldBgCIAEoAVIGb2Zmc2V0EiUKDnNjYWxpbmdfZmFjdG9yGAMgASgBUg1zY2FsaW5nRmFjdG9yEhYKBmRvbWFpbhgFIAMoA1IGZG9tYWluEioKEXNjYWxpbmdfd2FzX2V4YWN0GAYgASgIUg9zY2FsaW5nV2FzRXhhY3QSMgoVaW50ZWdlcl9iZWZvcmVfb2Zmc2V0GAcgASgDUhNpbnRlZ2VyQmVmb3JlT2Zmc2V0EjAKFGludGVnZXJfYWZ0ZXJfb2Zmc2V0GAkgASgDUhJpbnRlZ2VyQWZ0ZXJPZmZzZXQSNAoWaW50ZWdlcl9zY2FsaW5nX2ZhY3RvchgIIAEoA1IUaW50ZWdlclNjYWxpbmdGYWN0b3IidQoTRmxvYXRPYmplY3RpdmVQcm90bxISCgR2YXJzGAEgAygFUgR2YXJzEhYKBmNvZWZmcxgCIAMoAVIGY29lZmZzEhYKBm9mZnNldBgDIAEoAVIGb2Zmc2V0EhoKCG1heGltaXplGAQgASgIUghtYXhpbWl6ZSLJBQoVRGVjaXNpb25TdHJhdGVneVByb3RvEhwKCXZhcmlhYmxlcxgBIAMoBVIJdmFyaWFibGVzEkQKBWV4cHJzGAUgAygLMi4ub3BlcmF0aW9uc19yZXNlYXJjaC5zYXQuTGluZWFyRXhwcmVzc2lvblByb3RvUgVleHBycxKIAQobdmFyaWFibGVfc2VsZWN0aW9uX3N0cmF0ZWd5GAIgASgOMkgub3BlcmF0aW9uc19yZXNlYXJjaC5zYXQuRGVjaXNpb25TdHJhdGVneVByb3RvLlZhcmlhYmxlU2VsZWN0aW9uU3RyYXRlZ3lSGXZhcmlhYmxlU2VsZWN0aW9uU3RyYXRlZ3kSggEKGWRvbWFpbl9yZWR1Y3Rpb25fc3RyYXRlZ3kYAyABKA4yRi5vcGVyYXRpb25zX3Jlc2VhcmNoLnNhdC5EZWNpc2lvblN0cmF0ZWd5UHJvdG8uRG9tYWluUmVkdWN0aW9uU3RyYXRlZ3lSF2RvbWFpblJlZHVjdGlvblN0cmF0ZWd5IpQBChlWYXJpYWJsZVNlbGVjdGlvblN0cmF0ZWd5EhAKDENIT09TRV9GSVJTVBAAEhUKEUNIT09TRV9MT1dFU1RfTUlOEAESFgoSQ0hPT1NFX0hJR0hFU1RfTUFYEAISGgoWQ0hPT1NFX01JTl9ET01BSU5fU0laRRADEhoKFkNIT09TRV9NQVhfRE9NQUlOX1NJWkUQBCKkAQoXRG9tYWluUmVkdWN0aW9uU3RyYXRlZ3kSFAoQU0VMRUNUX01JTl9WQUxVRRAAEhQKEFNFTEVDVF9NQVhfVkFMVUUQARIVChFTRUxFQ1RfTE9XRVJfSEFMRhACEhUKEVNFTEVDVF9VUFBFUl9IQUxGEAMSFwoTU0VMRUNUX01FRElBTl9WQUxVRRAEEhYKElNFTEVDVF9SQU5ET01fSEFMRhAFIkcKGVBhcnRpYWxWYXJpYWJsZUFzc2lnbm1lbnQSEgoEdmFycxgBIAMoBVIEdmFycxIWCgZ2YWx1ZXMYAiADKANSBnZhbHVlcyJTChZTcGFyc2VQZXJtdXRhdGlvblByb3RvEhgKB3N1cHBvcnQYASADKAVSB3N1cHBvcnQSHwoLY3ljbGVfc2l6ZXMYAiADKAVSCmN5Y2xlU2l6ZXMiYgoQRGVuc2VNYXRyaXhQcm90bxIZCghudW1fcm93cxgBIAEoBVIHbnVtUm93cxIZCghudW1fY29scxgCIAEoBVIHbnVtQ29scxIYCgdlbnRyaWVzGAMgAygFUgdlbnRyaWVzIq0BCg1TeW1tZXRyeVByb3RvElMKDHBlcm11dGF0aW9ucxgBIAMoCzIvLm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LlNwYXJzZVBlcm11dGF0aW9uUHJvdG9SDHBlcm11dGF0aW9ucxJHCglvcmJpdG9wZXMYAiADKAsyKS5vcGVyYXRpb25zX3Jlc2VhcmNoLnNhdC5EZW5zZU1hdHJpeFByb3RvUglvcmJpdG9wZXMihAUKDENwTW9kZWxQcm90bxISCgRuYW1lGAEgASgJUgRuYW1lEksKCXZhcmlhYmxlcxgCIAMoCzItLm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LkludGVnZXJWYXJpYWJsZVByb3RvUgl2YXJpYWJsZXMSSgoLY29uc3RyYWludHMYAyADKAsyKC5vcGVyYXRpb25zX3Jlc2VhcmNoLnNhdC5Db25zdHJhaW50UHJvdG9SC2NvbnN0cmFpbnRzEkcKCW9iamVjdGl2ZRgEIAEoCzIpLm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LkNwT2JqZWN0aXZlUHJvdG9SCW9iamVjdGl2ZRJmChhmbG9hdGluZ19wb2ludF9vYmplY3RpdmUYCSABKAsyLC5vcGVyYXRpb25zX3Jlc2VhcmNoLnNhdC5GbG9hdE9iamVjdGl2ZVByb3RvUhZmbG9hdGluZ1BvaW50T2JqZWN0aXZlElcKD3NlYXJjaF9zdHJhdGVneRgFIAMoCzIuLm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LkRlY2lzaW9uU3RyYXRlZ3lQcm90b1IOc2VhcmNoU3RyYXRlZ3kSVwoNc29sdXRpb25faGludBgGIAEoCzIyLm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LlBhcnRpYWxWYXJpYWJsZUFzc2lnbm1lbnRSDHNvbHV0aW9uSGludBIgCgthc3N1bXB0aW9ucxgHIAMoBVILYXNzdW1wdGlvbnMSQgoIc3ltbWV0cnkYCCABKAsyJi5vcGVyYXRpb25zX3Jlc2VhcmNoLnNhdC5TeW1tZXRyeVByb3RvUghzeW1tZXRyeSIqChBDcFNvbHZlclNvbHV0aW9uEhYKBnZhbHVlcxgBIAMoA1IGdmFsdWVzIsMJChBDcFNvbHZlclJlc3BvbnNlEj8KBnN0YXR1cxgBIAEoDjInLm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LkNwU29sdmVyU3RhdHVzUgZzdGF0dXMSGgoIc29sdXRpb24YAiADKANSCHNvbHV0aW9uEicKD29iamVjdGl2ZV92YWx1ZRgDIAEoAVIOb2JqZWN0aXZlVmFsdWUSMAoUYmVzdF9vYmplY3RpdmVfYm91bmQYBCABKAFSEmJlc3RPYmplY3RpdmVCb3VuZBJcChRhZGRpdGlvbmFsX3NvbHV0aW9ucxgbIAMoCzIpLm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LkNwU29sdmVyU29sdXRpb25SE2FkZGl0aW9uYWxTb2x1dGlvbnMSXgoTdGlnaHRlbmVkX3ZhcmlhYmxlcxgVIAMoCzItLm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LkludGVnZXJWYXJpYWJsZVByb3RvUhJ0aWdodGVuZWRWYXJpYWJsZXMSVwooc3VmZmljaWVudF9hc3N1bXB0aW9uc19mb3JfaW5mZWFzaWJpbGl0eRgXIAMoBVIlc3VmZmljaWVudEFzc3VtcHRpb25zRm9ySW5mZWFzaWJpbGl0eRJWChFpbnRlZ2VyX29iamVjdGl2ZRgcIAEoCzIpLm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LkNwT2JqZWN0aXZlUHJvdG9SEGludGVnZXJPYmplY3RpdmUSPQobaW5uZXJfb2JqZWN0aXZlX2xvd2VyX2JvdW5kGB0gASgDUhhpbm5lck9iamVjdGl2ZUxvd2VyQm91bmQSIQoMbnVtX2ludGVnZXJzGB4gASgDUgtudW1JbnRlZ2VycxIhCgxudW1fYm9vbGVhbnMYCiABKANSC251bUJvb2xlYW5zEiwKEm51bV9maXhlZF9ib29sZWFucxgfIAEoA1IQbnVtRml4ZWRCb29sZWFucxIjCg1udW1fY29uZmxpY3RzGAsgASgDUgxudW1Db25mbGljdHMSIQoMbnVtX2JyYW5jaGVzGAwgASgDUgtudW1CcmFuY2hlcxI2ChdudW1fYmluYXJ5X3Byb3BhZ2F0aW9ucxgNIAEoA1IVbnVtQmluYXJ5UHJvcGFnYXRpb25zEjgKGG51bV9pbnRlZ2VyX3Byb3BhZ2F0aW9ucxgOIAEoA1IWbnVtSW50ZWdlclByb3BhZ2F0aW9ucxIhCgxudW1fcmVzdGFydHMYGCABKANSC251bVJlc3RhcnRzEioKEW51bV9scF9pdGVyYXRpb25zGBkgASgDUg9udW1McEl0ZXJhdGlvbnMSGwoJd2FsbF90aW1lGA8gASgBUgh3YWxsVGltZRIbCgl1c2VyX3RpbWUYECABKAFSCHVzZXJUaW1lEi0KEmRldGVybWluaXN0aWNfdGltZRgRIAEoAVIRZGV0ZXJtaW5pc3RpY1RpbWUSIQoMZ2FwX2ludGVncmFsGBYgASgBUgtnYXBJbnRlZ3JhbBIjCg1zb2x1dGlvbl9pbmZvGBQgASgJUgxzb2x1dGlvbkluZm8SGwoJc29sdmVfbG9nGBogASgJUghzb2x2ZUxvZypbCg5DcFNvbHZlclN0YXR1cxILCgdVTktOT1dOEAASEQoNTU9ERUxfSU5WQUxJRBABEgwKCEZFQVNJQkxFEAISDgoKSU5GRUFTSUJMRRADEgsKB09QVElNQUwQBEJ2ChZjb20uZ29vZ2xlLm9ydG9vbHMuc2F0Qg9DcE1vZGVsUHJvdG9idWZQAVo0Z2l0aHViLmNvbS9nb29nbGUvb3ItdG9vbHMvb3J0b29scy9zYXQvcHJvdG8vY3Btb2RlbKoCEkdvb2dsZS5PclRvb2xzLlNhdGIGcHJvdG8zCumxAQogb3J0b29scy9zYXQvc2F0X3BhcmFtZXRlcnMucHJvdG8SF29wZXJhdGlvbnNfcmVzZWFyY2guc2F0Ir2wAQoNU2F0UGFyYW1ldGVycxIVCgRuYW1lGKsBIAEoCToAUgRuYW1lEngKGHByZWZlcnJlZF92YXJpYWJsZV9vcmRlchgBIAEoDjI0Lm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LlNhdFBhcmFtZXRlcnMuVmFyaWFibGVPcmRlcjoISU5fT1JERVJSFnByZWZlcnJlZFZhcmlhYmxlT3JkZXISagoQaW5pdGlhbF9wb2xhcml0eRgCIAEoDjIvLm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LlNhdFBhcmFtZXRlcnMuUG9sYXJpdHk6DlBPTEFSSVRZX0ZBTFNFUg9pbml0aWFsUG9sYXJpdHkSLgoQdXNlX3BoYXNlX3NhdmluZxgsIAEoCDoEdHJ1ZVIOdXNlUGhhc2VTYXZpbmcSQwoacG9sYXJpdHlfcmVwaGFzZV9pbmNyZW1lbnQYqAEgASgFOgQxMDAwUhhwb2xhcml0eVJlcGhhc2VJbmNyZW1lbnQSQQoZcG9sYXJpdHlfZXhwbG9pdF9sc19oaW50cxi1AiABKAg6BWZhbHNlUhZwb2xhcml0eUV4cGxvaXRMc0hpbnRzEjUKFXJhbmRvbV9wb2xhcml0eV9yYXRpbxgtIAEoAToBMFITcmFuZG9tUG9sYXJpdHlSYXRpbxI1ChVyYW5kb21fYnJhbmNoZXNfcmF0aW8YICABKAE6ATBSE3JhbmRvbUJyYW5jaGVzUmF0aW8SMwoSdXNlX2Vyd2FfaGV1cmlzdGljGEsgASgIOgVmYWxzZVIQdXNlRXJ3YUhldXJpc3RpYxI/Chppbml0aWFsX3ZhcmlhYmxlc19hY3Rpdml0eRhMIAEoAToBMFIYaW5pdGlhbFZhcmlhYmxlc0FjdGl2aXR5EloKJ2Fsc29fYnVtcF92YXJpYWJsZXNfaW5fY29uZmxpY3RfcmVhc29ucxhNIAEoCDoFZmFsc2VSImFsc29CdW1wVmFyaWFibGVzSW5Db25mbGljdFJlYXNvbnMShgEKFm1pbmltaXphdGlvbl9hbGdvcml0aG0YBCABKA4yRC5vcGVyYXRpb25zX3Jlc2VhcmNoLnNhdC5TYXRQYXJhbWV0ZXJzLkNvbmZsaWN0TWluaW1pemF0aW9uQWxnb3JpdGhtOglSRUNVUlNJVkVSFW1pbmltaXphdGlvbkFsZ29yaXRobRKwAQodYmluYXJ5X21pbmltaXphdGlvbl9hbGdvcml0aG0YIiABKA4yQC5vcGVyYXRpb25zX3Jlc2VhcmNoLnNhdC5TYXRQYXJhbWV0ZXJzLkJpbmFyeU1pbml6YXRpb25BbGdvcml0aG06KkJJTkFSWV9NSU5JTUlaQVRJT05fRlJPTV9VSVBfQU5EX0RFQ0lTSU9OU1IbYmluYXJ5TWluaW1pemF0aW9uQWxnb3JpdGhtElUKJHN1YnN1bXB0aW9uX2R1cmluZ19jb25mbGljdF9hbmFseXNpcxg4IAEoCDoEdHJ1ZVIhc3Vic3VtcHRpb25EdXJpbmdDb25mbGljdEFuYWx5c2lzEmEKKmV4dHJhX3N1YnN1bXB0aW9uX2R1cmluZ19jb25mbGljdF9hbmFseXNpcxjfAiABKAg6BHRydWVSJmV4dHJhU3Vic3VtcHRpb25EdXJpbmdDb25mbGljdEFuYWx5c2lzEmcKLWRlY2lzaW9uX3N1YnN1bXB0aW9uX2R1cmluZ19jb25mbGljdF9hbmFseXNpcxjhAiABKAg6BHRydWVSKWRlY2lzaW9uU3Vic3VtcHRpb25EdXJpbmdDb25mbGljdEFuYWx5c2lzEkoKIGVhZ2VybHlfc3Vic3VtZV9sYXN0X25fY29uZmxpY3RzGNcCIAEoBToBNFIcZWFnZXJseVN1YnN1bWVMYXN0TkNvbmZsaWN0cxJFChtzdWJzdW1lX2R1cmluZ192aXZpZmljYXRpb24Y4wIgASgIOgR0cnVlUhlzdWJzdW1lRHVyaW5nVml2aWZpY2F0aW9uEkwKHnVzZV9jaHJvbm9sb2dpY2FsX2JhY2t0cmFja2luZxjKAiABKAg6BWZhbHNlUhx1c2VDaHJvbm9sb2dpY2FsQmFja3RyYWNraW5nEjMKE21heF9iYWNranVtcF9sZXZlbHMYywIgASgFOgI1MFIRbWF4QmFja2p1bXBMZXZlbHMSWAolY2hyb25vbG9naWNhbF9iYWNrdHJhY2tfbWluX2NvbmZsaWN0cxjMAiABKAU6BDEwMDBSImNocm9ub2xvZ2ljYWxCYWNrdHJhY2tNaW5Db25mbGljdHMSOQoVY2xhdXNlX2NsZWFudXBfcGVyaW9kGAsgASgFOgUxMDAwMFITY2xhdXNlQ2xlYW51cFBlcmlvZBJJCh9jbGF1c2VfY2xlYW51cF9wZXJpb2RfaW5jcmVtZW50GNECIAEoBToBMFIcY2xhdXNlQ2xlYW51cFBlcmlvZEluY3JlbWVudBI1ChVjbGF1c2VfY2xlYW51cF90YXJnZXQYDSABKAU6ATBSE2NsYXVzZUNsZWFudXBUYXJnZXQSNgoUY2xhdXNlX2NsZWFudXBfcmF0aW8YvgEgASgBOgMwLjVSEmNsYXVzZUNsZWFudXBSYXRpbxI6ChhjbGF1c2VfY2xlYW51cF9sYmRfYm91bmQYOyABKAU6ATVSFWNsYXVzZUNsZWFudXBMYmRCb3VuZBI7ChhjbGF1c2VfY2xlYW51cF9sYmRfdGllcjEY3QIgASgFOgEwUhVjbGF1c2VDbGVhbnVwTGJkVGllcjESOwoYY2xhdXNlX2NsZWFudXBfbGJkX3RpZXIyGN4CIAEoBToBMFIVY2xhdXNlQ2xlYW51cExiZFRpZXIyEn4KF2NsYXVzZV9jbGVhbnVwX29yZGVyaW5nGDwgASgOMjUub3BlcmF0aW9uc19yZXNlYXJjaC5zYXQuU2F0UGFyYW1ldGVycy5DbGF1c2VPcmRlcmluZzoPQ0xBVVNFX0FDVElWSVRZUhVjbGF1c2VDbGVhbnVwT3JkZXJpbmcSNQoUcGJfY2xlYW51cF9pbmNyZW1lbnQYLiABKAU6AzIwMFIScGJDbGVhbnVwSW5jcmVtZW50Ei0KEHBiX2NsZWFudXBfcmF0aW8YLyABKAE6AzAuNVIOcGJDbGVhbnVwUmF0aW8SOwoXdmFyaWFibGVfYWN0aXZpdHlfZGVjYXkYDyABKAE6AzAuOFIVdmFyaWFibGVBY3Rpdml0eURlY2F5EkUKG21heF92YXJpYWJsZV9hY3Rpdml0eV92YWx1ZRgQIAEoAToGMWUrMTAwUhhtYXhWYXJpYWJsZUFjdGl2aXR5VmFsdWUSMAoRZ2x1Y29zZV9tYXhfZGVjYXkYFiABKAE6BDAuOTVSD2dsdWNvc2VNYXhEZWNheRI8ChdnbHVjb3NlX2RlY2F5X2luY3JlbWVudBgXIAEoAToEMC4wMVIVZ2x1Y29zZURlY2F5SW5jcmVtZW50EkkKHmdsdWNvc2VfZGVjYXlfaW5jcmVtZW50X3BlcmlvZBgYIAEoBToENTAwMFIbZ2x1Y29zZURlY2F5SW5jcmVtZW50UGVyaW9kEjkKFWNsYXVzZV9hY3Rpdml0eV9kZWNheRgRIAEoAToFMC45OTlSE2NsYXVzZUFjdGl2aXR5RGVjYXkSQAoZbWF4X2NsYXVzZV9hY3Rpdml0eV92YWx1ZRgSIAEoAToFMWUrMjBSFm1heENsYXVzZUFjdGl2aXR5VmFsdWUSZgoScmVzdGFydF9hbGdvcml0aG1zGD0gAygOMjcub3BlcmF0aW9uc19yZXNlYXJjaC5zYXQuU2F0UGFyYW1ldGVycy5SZXN0YXJ0QWxnb3JpdGhtUhFyZXN0YXJ0QWxnb3JpdGhtcxJ/ChpkZWZhdWx0X3Jlc3RhcnRfYWxnb3JpdGhtcxhGIAEoCTpBTFVCWV9SRVNUQVJULExCRF9NT1ZJTkdfQVZFUkFHRV9SRVNUQVJULERMX01PVklOR19BVkVSQUdFX1JFU1RBUlRSGGRlZmF1bHRSZXN0YXJ0QWxnb3JpdGhtcxIpCg5yZXN0YXJ0X3BlcmlvZBgeIAEoBToCNTBSDXJlc3RhcnRQZXJpb2QSQQobcmVzdGFydF9ydW5uaW5nX3dpbmRvd19zaXplGD4gASgFOgI1MFIYcmVzdGFydFJ1bm5pbmdXaW5kb3dTaXplEjoKGHJlc3RhcnRfZGxfYXZlcmFnZV9yYXRpbxg/IAEoAToBMVIVcmVzdGFydERsQXZlcmFnZVJhdGlvEjwKGXJlc3RhcnRfbGJkX2F2ZXJhZ2VfcmF0aW8YRyABKAE6ATFSFnJlc3RhcnRMYmRBdmVyYWdlUmF0aW8SNwoUdXNlX2Jsb2NraW5nX3Jlc3RhcnQYQCABKAg6BWZhbHNlUhJ1c2VCbG9ja2luZ1Jlc3RhcnQSRQocYmxvY2tpbmdfcmVzdGFydF93aW5kb3dfc2l6ZRhBIAEoBToENTAwMFIZYmxvY2tpbmdSZXN0YXJ0V2luZG93U2l6ZRJDChtibG9ja2luZ19yZXN0YXJ0X211bHRpcGxpZXIYQiABKAE6AzEuNFIZYmxvY2tpbmdSZXN0YXJ0TXVsdGlwbGllchJTCiVudW1fY29uZmxpY3RzX2JlZm9yZV9zdHJhdGVneV9jaGFuZ2VzGEQgASgFOgEwUiFudW1Db25mbGljdHNCZWZvcmVTdHJhdGVneUNoYW5nZXMSRgoec3RyYXRlZ3lfY2hhbmdlX2luY3JlYXNlX3JhdGlvGEUgASgBOgEwUhtzdHJhdGVneUNoYW5nZUluY3JlYXNlUmF0aW8SMgoTbWF4X3RpbWVfaW5fc2Vjb25kcxgkIAEoAToDaW5mUhBtYXhUaW1lSW5TZWNvbmRzEjkKFm1heF9kZXRlcm1pbmlzdGljX3RpbWUYQyABKAE6A2luZlIUbWF4RGV0ZXJtaW5pc3RpY1RpbWUSRQodbWF4X251bV9kZXRlcm1pbmlzdGljX2JhdGNoZXMYowIgASgFOgEwUhptYXhOdW1EZXRlcm1pbmlzdGljQmF0Y2hlcxJKChdtYXhfbnVtYmVyX29mX2NvbmZsaWN0cxglIAEoAzoTOTIyMzM3MjAzNjg1NDc3NTgwN1IUbWF4TnVtYmVyT2ZDb25mbGljdHMSLgoQbWF4X21lbW9yeV9pbl9tYhgoIAEoAzoFMTAwMDBSDW1heE1lbW9yeUluTWISNQoSYWJzb2x1dGVfZ2FwX2xpbWl0GJ8BIAEoAToGMC4wMDAxUhBhYnNvbHV0ZUdhcExpbWl0EjAKEnJlbGF0aXZlX2dhcF9saW1pdBigASABKAE6ATBSEHJlbGF0aXZlR2FwTGltaXQSIgoLcmFuZG9tX3NlZWQYHyABKAU6ATFSCnJhbmRvbVNlZWQSQgoZcGVybXV0ZV92YXJpYWJsZV9yYW5kb21seRiyASABKAg6BWZhbHNlUhdwZXJtdXRlVmFyaWFibGVSYW5kb21seRJRCiFwZXJtdXRlX3ByZXNvbHZlX2NvbnN0cmFpbnRfb3JkZXIYswEgASgIOgVmYWxzZVIecGVybXV0ZVByZXNvbHZlQ29uc3RyYWludE9yZGVyEi4KD3VzZV9hYnNsX3JhbmRvbRi0ASABKAg6BWZhbHNlUg11c2VBYnNsUmFuZG9tEjUKE2xvZ19zZWFyY2hfcHJvZ3Jlc3MYKSABKAg6BWZhbHNlUhFsb2dTZWFyY2hQcm9ncmVzcxJAChhsb2dfc3Vic29sdmVyX3N0YXRpc3RpY3MYvQEgASgIOgVmYWxzZVIWbG9nU3Vic29sdmVyU3RhdGlzdGljcxIgCgpsb2dfcHJlZml4GLkBIAEoCToAUglsb2dQcmVmaXgSKQoNbG9nX3RvX3N0ZG91dBi6ASABKAg6BHRydWVSC2xvZ1RvU3Rkb3V0Ei4KD2xvZ190b19yZXNwb25zZRi7ASABKAg6BWZhbHNlUg1sb2dUb1Jlc3BvbnNlEjEKEXVzZV9wYl9yZXNvbHV0aW9uGCsgASgIOgVmYWxzZVIPdXNlUGJSZXNvbHV0aW9uElsKJ21pbmltaXplX3JlZHVjdGlvbl9kdXJpbmdfcGJfcmVzb2x1dGlvbhgwIAEoCDoFZmFsc2VSI21pbmltaXplUmVkdWN0aW9uRHVyaW5nUGJSZXNvbHV0aW9uEkgKHmNvdW50X2Fzc3VtcHRpb25fbGV2ZWxzX2luX2xiZBgxIAEoCDoEdHJ1ZVIaY291bnRBc3N1bXB0aW9uTGV2ZWxzSW5MYmQSOQoWcHJlc29sdmVfYnZlX3RocmVzaG9sZBg2IAEoBToDNTAwUhRwcmVzb2x2ZUJ2ZVRocmVzaG9sZBJHChxmaWx0ZXJfc2F0X3Bvc3Rzb2x2ZV9jbGF1c2VzGMQCIAEoCDoFZmFsc2VSGWZpbHRlclNhdFBvc3Rzb2x2ZUNsYXVzZXMSPgoacHJlc29sdmVfYnZlX2NsYXVzZV93ZWlnaHQYNyABKAU6ATNSF3ByZXNvbHZlQnZlQ2xhdXNlV2VpZ2h0EksKIHByb2JpbmdfZGV0ZXJtaW5pc3RpY190aW1lX2xpbWl0GOIBIAEoAToBMVIdcHJvYmluZ0RldGVybWluaXN0aWNUaW1lTGltaXQSXAopcHJlc29sdmVfcHJvYmluZ19kZXRlcm1pbmlzdGljX3RpbWVfbGltaXQYOSABKAE6AjMwUiVwcmVzb2x2ZVByb2JpbmdEZXRlcm1pbmlzdGljVGltZUxpbWl0EjwKF3ByZXNvbHZlX2Jsb2NrZWRfY2xhdXNlGFggASgIOgR0cnVlUhVwcmVzb2x2ZUJsb2NrZWRDbGF1c2USLgoQcHJlc29sdmVfdXNlX2J2YRhIIAEoCDoEdHJ1ZVIOcHJlc29sdmVVc2VCdmESNwoWcHJlc29sdmVfYnZhX3RocmVzaG9sZBhJIAEoBToBMVIUcHJlc29sdmVCdmFUaHJlc2hvbGQSOgoXbWF4X3ByZXNvbHZlX2l0ZXJhdGlvbnMYigEgASgFOgEzUhVtYXhQcmVzb2x2ZUl0ZXJhdGlvbnMSMAoRY3BfbW9kZWxfcHJlc29sdmUYViABKAg6BHRydWVSD2NwTW9kZWxQcmVzb2x2ZRI2ChZjcF9tb2RlbF9wcm9iaW5nX2xldmVsGG4gASgFOgEyUhNjcE1vZGVsUHJvYmluZ0xldmVsEj4KGWNwX21vZGVsX3VzZV9zYXRfcHJlc29sdmUYXSABKAg6BHRydWVSFWNwTW9kZWxVc2VTYXRQcmVzb2x2ZRJOCiFsb2FkX2F0X21vc3Rfb25lc19pbl9zYXRfcHJlc29sdmUYzwIgASgIOgVmYWxzZVIbbG9hZEF0TW9zdE9uZXNJblNhdFByZXNvbHZlEkYKHHJlbW92ZV9maXhlZF92YXJpYWJsZXNfZWFybHkYtgIgASgIOgR0cnVlUhlyZW1vdmVGaXhlZFZhcmlhYmxlc0Vhcmx5EjsKFmRldGVjdF90YWJsZV93aXRoX2Nvc3QY2AEgASgIOgVmYWxzZVITZGV0ZWN0VGFibGVXaXRoQ29zdBI6Chd0YWJsZV9jb21wcmVzc2lvbl9sZXZlbBjZASABKAU6ATJSFXRhYmxlQ29tcHJlc3Npb25MZXZlbBJEChpleHBhbmRfYWxsZGlmZl9jb25zdHJhaW50cxiqASABKAg6BWZhbHNlUhhleHBhbmRBbGxkaWZmQ29uc3RyYWludHMSOwoXbWF4X2FsbGRpZmZfZG9tYWluX3NpemUYwAIgASgFOgMyNTZSFG1heEFsbGRpZmZEb21haW5TaXplEkcKHGV4cGFuZF9yZXNlcnZvaXJfY29uc3RyYWludHMYtgEgASgIOgR0cnVlUhpleHBhbmRSZXNlcnZvaXJDb25zdHJhaW50cxJTCiVtYXhfZG9tYWluX3NpemVfZm9yX2xpbmVhcjJfZXhwYW5zaW9uGNQCIAEoBToBOFIgbWF4RG9tYWluU2l6ZUZvckxpbmVhcjJFeHBhbnNpb24SSwoeZXhwYW5kX3Jlc2Vydm9pcl91c2luZ19jaXJjdWl0GKACIAEoCDoFZmFsc2VSG2V4cGFuZFJlc2Vydm9pclVzaW5nQ2lyY3VpdBJLCh5lbmNvZGVfY3VtdWxhdGl2ZV9hc19yZXNlcnZvaXIYnwIgASgIOgVmYWxzZVIbZW5jb2RlQ3VtdWxhdGl2ZUFzUmVzZXJ2b2lyEkUKHm1heF9saW5fbWF4X3NpemVfZm9yX2V4cGFuc2lvbhiYAiABKAU6ATBSGW1heExpbk1heFNpemVGb3JFeHBhbnNpb24SSAocZGlzYWJsZV9jb25zdHJhaW50X2V4cGFuc2lvbhi1ASABKAg6BWZhbHNlUhpkaXNhYmxlQ29uc3RyYWludEV4cGFuc2lvbhJnCi1lbmNvZGVfY29tcGxleF9saW5lYXJfY29uc3RyYWludF93aXRoX2ludGVnZXIY3wEgASgIOgVmYWxzZVIoZW5jb2RlQ29tcGxleExpbmVhckNvbnN0cmFpbnRXaXRoSW50ZWdlchJMChttZXJnZV9ub19vdmVybGFwX3dvcmtfbGltaXQYkQEgASgBOg0xMDAwMDAwMDAwMDAwUhdtZXJnZU5vT3ZlcmxhcFdvcmtMaW1pdBJJChxtZXJnZV9hdF9tb3N0X29uZV93b3JrX2xpbWl0GJIBIAEoAToJMTAwMDAwMDAwUhdtZXJnZUF0TW9zdE9uZVdvcmtMaW1pdBJCChtwcmVzb2x2ZV9zdWJzdGl0dXRpb25fbGV2ZWwYkwEgASgFOgExUhlwcmVzb2x2ZVN1YnN0aXR1dGlvbkxldmVsElcKJHByZXNvbHZlX2V4dHJhY3RfaW50ZWdlcl9lbmZvcmNlbWVudBiuASABKAg6BWZhbHNlUiFwcmVzb2x2ZUV4dHJhY3RJbnRlZ2VyRW5mb3JjZW1lbnQSTQodcHJlc29sdmVfaW5jbHVzaW9uX3dvcmtfbGltaXQYyQEgASgDOgkxMDAwMDAwMDBSGnByZXNvbHZlSW5jbHVzaW9uV29ya0xpbWl0EigKDGlnbm9yZV9uYW1lcxjKASABKAg6BHRydWVSC2lnbm9yZU5hbWVzEi0KD2luZmVyX2FsbF9kaWZmcxjpASABKAg6BHRydWVSDWluZmVyQWxsRGlmZnMSPAoXZmluZF9iaWdfbGluZWFyX292ZXJsYXAY6gEgASgIOgR0cnVlUhRmaW5kQmlnTGluZWFyT3ZlcmxhcBJOCiFmaW5kX2NsYXVzZXNfdGhhdF9hcmVfZXhhY3RseV9vbmUYzQIgASgIOgR0cnVlUhxmaW5kQ2xhdXNlc1RoYXRBcmVFeGFjdGx5T25lEjcKFHVzZV9zYXRfaW5wcm9jZXNzaW5nGKMBIAEoCDoEdHJ1ZVISdXNlU2F0SW5wcm9jZXNzaW5nEj4KGGlucHJvY2Vzc2luZ19kdGltZV9yYXRpbxiRAiABKAE6AzAuMlIWaW5wcm9jZXNzaW5nRHRpbWVSYXRpbxJAChppbnByb2Nlc3NpbmdfcHJvYmluZ19kdGltZRiSAiABKAE6ATFSGGlucHJvY2Vzc2luZ1Byb2JpbmdEdGltZRJKCh9pbnByb2Nlc3NpbmdfbWluaW1pemF0aW9uX2R0aW1lGJMCIAEoAToBMVIdaW5wcm9jZXNzaW5nTWluaW1pemF0aW9uRHRpbWUSawovaW5wcm9jZXNzaW5nX21pbmltaXphdGlvbl91c2VfY29uZmxpY3RfYW5hbHlzaXMYqQIgASgIOgR0cnVlUitpbnByb2Nlc3NpbmdNaW5pbWl6YXRpb25Vc2VDb25mbGljdEFuYWx5c2lzEmQKK2lucHJvY2Vzc2luZ19taW5pbWl6YXRpb25fdXNlX2FsbF9vcmRlcmluZ3MYqgIgASgIOgVmYWxzZVInaW5wcm9jZXNzaW5nTWluaW1pemF0aW9uVXNlQWxsT3JkZXJpbmdzElQKI2lucHJvY2Vzc2luZ191c2VfY29uZ3J1ZW5jZV9jbG9zdXJlGNYCIAEoCDoEdHJ1ZVIgaW5wcm9jZXNzaW5nVXNlQ29uZ3J1ZW5jZUNsb3N1cmUSSQodaW5wcm9jZXNzaW5nX3VzZV9zYXRfc3dlZXBpbmcY4gIgASgIOgVmYWxzZVIaaW5wcm9jZXNzaW5nVXNlU2F0U3dlZXBpbmcSIwoLbnVtX3dvcmtlcnMYzgEgASgFOgEwUgpudW1Xb3JrZXJzEi8KEm51bV9zZWFyY2hfd29ya2VycxhkIAEoBToBMFIQbnVtU2VhcmNoV29ya2VycxIyChNudW1fZnVsbF9zdWJzb2x2ZXJzGKYCIAEoBToBMFIRbnVtRnVsbFN1YnNvbHZlcnMSHwoKc3Vic29sdmVycxjPASADKAlSCnN1YnNvbHZlcnMSKgoQZXh0cmFfc3Vic29sdmVycxjbASADKAlSD2V4dHJhU3Vic29sdmVycxIsChFpZ25vcmVfc3Vic29sdmVycxjRASADKAlSEGlnbm9yZVN1YnNvbHZlcnMSLAoRZmlsdGVyX3N1YnNvbHZlcnMYpQIgAygJUhBmaWx0ZXJTdWJzb2x2ZXJzElIKEHN1YnNvbHZlcl9wYXJhbXMY0gEgAygLMiYub3BlcmF0aW9uc19yZXNlYXJjaC5zYXQuU2F0UGFyYW1ldGVyc1IPc3Vic29sdmVyUGFyYW1zEjMKEWludGVybGVhdmVfc2VhcmNoGIgBIAEoCDoFZmFsc2VSEGludGVybGVhdmVTZWFyY2gSNgoVaW50ZXJsZWF2ZV9iYXRjaF9zaXplGIYBIAEoBToBMFITaW50ZXJsZWF2ZUJhdGNoU2l6ZRI6ChZzaGFyZV9vYmplY3RpdmVfYm91bmRzGHEgASgIOgR0cnVlUhRzaGFyZU9iamVjdGl2ZUJvdW5kcxI7ChdzaGFyZV9sZXZlbF96ZXJvX2JvdW5kcxhyIAEoCDoEdHJ1ZVIUc2hhcmVMZXZlbFplcm9Cb3VuZHMSOAoUc2hhcmVfbGluZWFyMl9ib3VuZHMYxgIgASgIOgVmYWxzZVISc2hhcmVMaW5lYXIyQm91bmRzEjcKFHNoYXJlX2JpbmFyeV9jbGF1c2VzGMsBIAEoCDoEdHJ1ZVISc2hhcmVCaW5hcnlDbGF1c2VzEjMKEnNoYXJlX2dsdWVfY2xhdXNlcxidAiABKAg6BHRydWVSEHNoYXJlR2x1ZUNsYXVzZXMSPQoXbWluaW1pemVfc2hhcmVkX2NsYXVzZXMYrAIgASgIOgR0cnVlUhVtaW5pbWl6ZVNoYXJlZENsYXVzZXMSOwoYc2hhcmVfZ2x1ZV9jbGF1c2VzX2R0aW1lGMICIAEoAToBMVIVc2hhcmVHbHVlQ2xhdXNlc0R0aW1lEjAKEGNoZWNrX2xyYXRfcHJvb2YY2AIgASgIOgVmYWxzZVIOY2hlY2tMcmF0UHJvb2YSPQoXY2hlY2tfbWVyZ2VkX2xyYXRfcHJvb2YY4AIgASgIOgVmYWxzZVIUY2hlY2tNZXJnZWRMcmF0UHJvb2YSMgoRb3V0cHV0X2xyYXRfcHJvb2YY2QIgASgIOgVmYWxzZVIPb3V0cHV0THJhdFByb29mEjAKEGNoZWNrX2RyYXRfcHJvb2YY2gIgASgIOgVmYWxzZVIOY2hlY2tEcmF0UHJvb2YSMgoRb3V0cHV0X2RyYXRfcHJvb2YY2wIgASgIOgVmYWxzZVIPb3V0cHV0RHJhdFByb29mEjwKGG1heF9kcmF0X3RpbWVfaW5fc2Vjb25kcxjcAiABKAE6A2luZlIUbWF4RHJhdFRpbWVJblNlY29uZHMSTgogZGVidWdfcG9zdHNvbHZlX3dpdGhfZnVsbF9zb2x2ZXIYogEgASgIOgVmYWxzZVIcZGVidWdQb3N0c29sdmVXaXRoRnVsbFNvbHZlchJMCiFkZWJ1Z19tYXhfbnVtX3ByZXNvbHZlX29wZXJhdGlvbnMYlwEgASgFOgEwUh1kZWJ1Z01heE51bVByZXNvbHZlT3BlcmF0aW9ucxI8ChdkZWJ1Z19jcmFzaF9vbl9iYWRfaGludBjDASABKAg6BWZhbHNlUhNkZWJ1Z0NyYXNoT25CYWRIaW50ElMKI2RlYnVnX2NyYXNoX2lmX3ByZXNvbHZlX2JyZWFrc19oaW50GLICIAEoCDoFZmFsc2VSHmRlYnVnQ3Jhc2hJZlByZXNvbHZlQnJlYWtzSGludBJLCh9kZWJ1Z19jcmFzaF9pZl9scmF0X2NoZWNrX2ZhaWxzGNMCIAEoCDoFZmFsc2VSGmRlYnVnQ3Jhc2hJZkxyYXRDaGVja0ZhaWxzEjoKFnVzZV9vcHRpbWl6YXRpb25faGludHMYIyABKAg6BHRydWVSFHVzZU9wdGltaXphdGlvbkhpbnRzEjkKF2NvcmVfbWluaW1pemF0aW9uX2xldmVsGDIgASgFOgEyUhVjb3JlTWluaW1pemF0aW9uTGV2ZWwSNAoTZmluZF9tdWx0aXBsZV9jb3JlcxhUIAEoCDoEdHJ1ZVIRZmluZE11bHRpcGxlQ29yZXMSMwoSY292ZXJfb3B0aW1pemF0aW9uGFkgASgIOgR0cnVlUhFjb3Zlck9wdGltaXphdGlvbhKPAQoYbWF4X3NhdF9hc3N1bXB0aW9uX29yZGVyGDMgASgOMjwub3BlcmF0aW9uc19yZXNlYXJjaC5zYXQuU2F0UGFyYW1ldGVycy5NYXhTYXRBc3N1bXB0aW9uT3JkZXI6GERFRkFVTFRfQVNTVU1QVElPTl9PUkRFUlIVbWF4U2F0QXNzdW1wdGlvbk9yZGVyEk0KIG1heF9zYXRfcmV2ZXJzZV9hc3N1bXB0aW9uX29yZGVyGDQgASgIOgVmYWxzZVIcbWF4U2F0UmV2ZXJzZUFzc3VtcHRpb25PcmRlchKSAQoWbWF4X3NhdF9zdHJhdGlmaWNhdGlvbhg1IAEoDjJELm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LlNhdFBhcmFtZXRlcnMuTWF4U2F0U3RyYXRpZmljYXRpb25BbGdvcml0aG06FlNUUkFUSUZJQ0FUSU9OX0RFU0NFTlRSFG1heFNhdFN0cmF0aWZpY2F0aW9uEk4KIXByb3BhZ2F0aW9uX2xvb3BfZGV0ZWN0aW9uX2ZhY3RvchjdASABKAE6AjEwUh5wcm9wYWdhdGlvbkxvb3BEZXRlY3Rpb25GYWN0b3ISXgopdXNlX3ByZWNlZGVuY2VzX2luX2Rpc2p1bmN0aXZlX2NvbnN0cmFpbnQYSiABKAg6BHRydWVSJXVzZVByZWNlZGVuY2VzSW5EaXNqdW5jdGl2ZUNvbnN0cmFpbnQSUwohdHJhbnNpdGl2ZV9wcmVjZWRlbmNlc193b3JrX2xpbWl0GMcCIAEoBToHMTAwMDAwMFIedHJhbnNpdGl2ZVByZWNlZGVuY2VzV29ya0xpbWl0EnIKNW1heF9zaXplX3RvX2NyZWF0ZV9wcmVjZWRlbmNlX2xpdGVyYWxzX2luX2Rpc2p1bmN0aXZlGOUBIAEoBToCNjBSLm1heFNpemVUb0NyZWF0ZVByZWNlZGVuY2VMaXRlcmFsc0luRGlzanVuY3RpdmUSWAoldXNlX3N0cm9uZ19wcm9wYWdhdGlvbl9pbl9kaXNqdW5jdGl2ZRjmASABKAg6BWZhbHNlUiF1c2VTdHJvbmdQcm9wYWdhdGlvbkluRGlzanVuY3RpdmUSWAoldXNlX2R5bmFtaWNfcHJlY2VkZW5jZV9pbl9kaXNqdW5jdGl2ZRiHAiABKAg6BWZhbHNlUiF1c2VEeW5hbWljUHJlY2VkZW5jZUluRGlzanVuY3RpdmUSVgokdXNlX2R5bmFtaWNfcHJlY2VkZW5jZV9pbl9jdW11bGF0aXZlGIwCIAEoCDoFZmFsc2VSIHVzZUR5bmFtaWNQcmVjZWRlbmNlSW5DdW11bGF0aXZlElEKInVzZV9vdmVybG9hZF9jaGVja2VyX2luX2N1bXVsYXRpdmUYTiABKAg6BWZhbHNlUh51c2VPdmVybG9hZENoZWNrZXJJbkN1bXVsYXRpdmUSXAondXNlX2NvbnNlcnZhdGl2ZV9zY2FsZV9vdmVybG9hZF9jaGVja2VyGJ4CIAEoCDoFZmFsc2VSI3VzZUNvbnNlcnZhdGl2ZVNjYWxlT3ZlcmxvYWRDaGVja2VyElwKKHVzZV90aW1ldGFibGVfZWRnZV9maW5kaW5nX2luX2N1bXVsYXRpdmUYTyABKAg6BWZhbHNlUiN1c2VUaW1ldGFibGVFZGdlRmluZGluZ0luQ3VtdWxhdGl2ZRJiCixtYXhfbnVtX2ludGVydmFsc19mb3JfdGltZXRhYmxlX2VkZ2VfZmluZGluZxiEAiABKAU6AzEwMFImbWF4TnVtSW50ZXJ2YWxzRm9yVGltZXRhYmxlRWRnZUZpbmRpbmcSUgoidXNlX2hhcmRfcHJlY2VkZW5jZXNfaW5fY3VtdWxhdGl2ZRjXASABKAg6BWZhbHNlUh51c2VIYXJkUHJlY2VkZW5jZXNJbkN1bXVsYXRpdmUSPgoXZXhwbG9pdF9hbGxfcHJlY2VkZW5jZXMY3AEgASgIOgVmYWxzZVIVZXhwbG9pdEFsbFByZWNlZGVuY2VzElwKKHVzZV9kaXNqdW5jdGl2ZV9jb25zdHJhaW50X2luX2N1bXVsYXRpdmUYUCABKAg6BHRydWVSJHVzZURpc2p1bmN0aXZlQ29uc3RyYWludEluQ3VtdWxhdGl2ZRJUCiVub19vdmVybGFwXzJkX2Jvb2xlYW5fcmVsYXRpb25zX2xpbWl0GMECIAEoBToCMTBSIG5vT3ZlcmxhcDJkQm9vbGVhblJlbGF0aW9uc0xpbWl0Ek0KIHVzZV90aW1ldGFibGluZ19pbl9ub19vdmVybGFwXzJkGMgBIAEoCDoFZmFsc2VSG3VzZVRpbWV0YWJsaW5nSW5Ob092ZXJsYXAyZBJcCih1c2VfZW5lcmdldGljX3JlYXNvbmluZ19pbl9ub19vdmVybGFwXzJkGNUBIAEoCDoFZmFsc2VSInVzZUVuZXJnZXRpY1JlYXNvbmluZ0luTm9PdmVybGFwMmQSZQotdXNlX2FyZWFfZW5lcmdldGljX3JlYXNvbmluZ19pbl9ub19vdmVybGFwXzJkGI8CIAEoCDoFZmFsc2VSJnVzZUFyZWFFbmVyZ2V0aWNSZWFzb25pbmdJbk5vT3ZlcmxhcDJkElkKJ3VzZV90cnlfZWRnZV9yZWFzb25pbmdfaW5fbm9fb3ZlcmxhcF8yZBirAiABKAg6BWZhbHNlUiB1c2VUcnlFZGdlUmVhc29uaW5nSW5Ob092ZXJsYXAyZBJkCi1tYXhfcGFpcnNfcGFpcndpc2VfcmVhc29uaW5nX2luX25vX292ZXJsYXBfMmQYlAIgASgFOgQxMjUwUiZtYXhQYWlyc1BhaXJ3aXNlUmVhc29uaW5nSW5Ob092ZXJsYXAyZBJyCjZtYXhpbXVtX3JlZ2lvbnNfdG9fc3BsaXRfaW5fZGlzY29ubmVjdGVkX25vX292ZXJsYXBfMmQYuwIgASgFOgEwUi5tYXhpbXVtUmVnaW9uc1RvU3BsaXRJbkRpc2Nvbm5lY3RlZE5vT3ZlcmxhcDJkEl0KKXVzZV9saW5lYXIzX2Zvcl9ub19vdmVybGFwXzJkX3ByZWNlZGVuY2VzGMMCIAEoCDoEdHJ1ZVIjdXNlTGluZWFyM0Zvck5vT3ZlcmxhcDJkUHJlY2VkZW5jZXMSSgoedXNlX2R1YWxfc2NoZWR1bGluZ19oZXVyaXN0aWNzGNYBIAEoCDoEdHJ1ZVIbdXNlRHVhbFNjaGVkdWxpbmdIZXVyaXN0aWNzEkgKHXVzZV9hbGxfZGlmZmVyZW50X2Zvcl9jaXJjdWl0GLcCIAEoCDoFZmFsc2VSGXVzZUFsbERpZmZlcmVudEZvckNpcmN1aXQSaQoxcm91dGluZ19jdXRfc3Vic2V0X3NpemVfZm9yX2JpbmFyeV9yZWxhdGlvbl9ib3VuZBi4AiABKAU6ATBSKnJvdXRpbmdDdXRTdWJzZXRTaXplRm9yQmluYXJ5UmVsYXRpb25Cb3VuZBJ0Cjdyb3V0aW5nX2N1dF9zdWJzZXRfc2l6ZV9mb3JfdGlnaHRfYmluYXJ5X3JlbGF0aW9uX2JvdW5kGLkCIAEoBToBMFIvcm91dGluZ0N1dFN1YnNldFNpemVGb3JUaWdodEJpbmFyeVJlbGF0aW9uQm91bmQSdAo3cm91dGluZ19jdXRfc3Vic2V0X3NpemVfZm9yX2V4YWN0X2JpbmFyeV9yZWxhdGlvbl9ib3VuZBi8AiABKAU6AThSL3JvdXRpbmdDdXRTdWJzZXRTaXplRm9yRXhhY3RCaW5hcnlSZWxhdGlvbkJvdW5kEmcKMHJvdXRpbmdfY3V0X3N1YnNldF9zaXplX2Zvcl9zaG9ydGVzdF9wYXRoc19ib3VuZBi+AiABKAU6AThSKXJvdXRpbmdDdXRTdWJzZXRTaXplRm9yU2hvcnRlc3RQYXRoc0JvdW5kEjwKFXJvdXRpbmdfY3V0X2RwX2VmZm9ydBi6AiABKAE6CDEwMDAwMDAwUhJyb3V0aW5nQ3V0RHBFZmZvcnQSVQomcm91dGluZ19jdXRfbWF4X2luZmVhc2libGVfcGF0aF9sZW5ndGgYvQIgASgFOgE2UiFyb3V0aW5nQ3V0TWF4SW5mZWFzaWJsZVBhdGhMZW5ndGgScwoQc2VhcmNoX2JyYW5jaGluZxhSIAEoDjI2Lm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LlNhdFBhcmFtZXRlcnMuU2VhcmNoQnJhbmNoaW5nOhBBVVRPTUFUSUNfU0VBUkNIUg9zZWFyY2hCcmFuY2hpbmcSMwoTaGludF9jb25mbGljdF9saW1pdBiZASABKAU6AjEwUhFoaW50Q29uZmxpY3RMaW1pdBInCgtyZXBhaXJfaGludBinASABKAg6BWZhbHNlUgpyZXBhaXJIaW50ElMKI2ZpeF92YXJpYWJsZXNfdG9fdGhlaXJfaGludGVkX3ZhbHVlGMABIAEoCDoFZmFsc2VSHmZpeFZhcmlhYmxlc1RvVGhlaXJIaW50ZWRWYWx1ZRI0ChJ1c2VfcHJvYmluZ19zZWFyY2gYsAEgASgIOgVmYWxzZVIQdXNlUHJvYmluZ1NlYXJjaBI3ChR1c2VfZXh0ZW5kZWRfcHJvYmluZxiNAiABKAg6BHRydWVSEnVzZUV4dGVuZGVkUHJvYmluZxJLCh5wcm9iaW5nX251bV9jb21iaW5hdGlvbnNfbGltaXQYkAIgASgFOgUyMDAwMFIbcHJvYmluZ051bUNvbWJpbmF0aW9uc0xpbWl0EmUKLHNoYXZpbmdfZGV0ZXJtaW5pc3RpY190aW1lX2luX3Byb2Jpbmdfc2VhcmNoGMwBIAEoAToFMC4wMDFSJ3NoYXZpbmdEZXRlcm1pbmlzdGljVGltZUluUHJvYmluZ1NlYXJjaBJPCiFzaGF2aW5nX3NlYXJjaF9kZXRlcm1pbmlzdGljX3RpbWUYzQEgASgBOgMwLjFSHnNoYXZpbmdTZWFyY2hEZXRlcm1pbmlzdGljVGltZRI9ChhzaGF2aW5nX3NlYXJjaF90aHJlc2hvbGQYogIgASgDOgI2NFIWc2hhdmluZ1NlYXJjaFRocmVzaG9sZBI9Chd1c2Vfb2JqZWN0aXZlX2xiX3NlYXJjaBjkASABKAg6BWZhbHNlUhR1c2VPYmplY3RpdmVMYlNlYXJjaBJHChx1c2Vfb2JqZWN0aXZlX3NoYXZpbmdfc2VhcmNoGP0BIAEoCDoFZmFsc2VSGXVzZU9iamVjdGl2ZVNoYXZpbmdTZWFyY2gSOwoXdmFyaWFibGVzX3NoYXZpbmdfbGV2ZWwYoQIgASgFOgItMVIVdmFyaWFibGVzU2hhdmluZ0xldmVsEk4KIXBzZXVkb19jb3N0X3JlbGlhYmlsaXR5X3RocmVzaG9sZBh7IAEoAzoDMTAwUh5wc2V1ZG9Db3N0UmVsaWFiaWxpdHlUaHJlc2hvbGQSMwoSb3B0aW1pemVfd2l0aF9jb3JlGFMgASgIOgVmYWxzZVIQb3B0aW1pemVXaXRoQ29yZRJGChxvcHRpbWl6ZV93aXRoX2xiX3RyZWVfc2VhcmNoGLwBIAEoCDoFZmFsc2VSGG9wdGltaXplV2l0aExiVHJlZVNlYXJjaBJKCh9zYXZlX2xwX2Jhc2lzX2luX2xiX3RyZWVfc2VhcmNoGJwCIAEoCDoFZmFsc2VSGXNhdmVMcEJhc2lzSW5MYlRyZWVTZWFyY2gSQQobYmluYXJ5X3NlYXJjaF9udW1fY29uZmxpY3RzGGMgASgFOgItMVIYYmluYXJ5U2VhcmNoTnVtQ29uZmxpY3RzEjYKFG9wdGltaXplX3dpdGhfbWF4X2hzGFUgASgIOgVmYWxzZVIRb3B0aW1pemVXaXRoTWF4SHMSNwoUdXNlX2ZlYXNpYmlsaXR5X2p1bXAYiQIgASgIOgR0cnVlUhJ1c2VGZWFzaWJpbGl0eUp1bXASJgoLdXNlX2xzX29ubHkY8AEgASgIOgVmYWxzZVIJdXNlTHNPbmx5EjsKFmZlYXNpYmlsaXR5X2p1bXBfZGVjYXkY8gEgASgBOgQwLjk1UhRmZWFzaWJpbGl0eUp1bXBEZWNheRJTCiRmZWFzaWJpbGl0eV9qdW1wX2xpbmVhcml6YXRpb25fbGV2ZWwYgQIgASgFOgEyUiFmZWFzaWJpbGl0eUp1bXBMaW5lYXJpemF0aW9uTGV2ZWwSSQofZmVhc2liaWxpdHlfanVtcF9yZXN0YXJ0X2ZhY3RvchiCAiABKAU6ATFSHGZlYXNpYmlsaXR5SnVtcFJlc3RhcnRGYWN0b3ISRQocZmVhc2liaWxpdHlfanVtcF9iYXRjaF9kdGltZRikAiABKAE6AzAuMVIZZmVhc2liaWxpdHlKdW1wQmF0Y2hEdGltZRJpCi5mZWFzaWJpbGl0eV9qdW1wX3Zhcl9yYW5kb21pemF0aW9uX3Byb2JhYmlsaXR5GPcBIAEoAToEMC4wNVIqZmVhc2liaWxpdHlKdW1wVmFyUmFuZG9taXphdGlvblByb2JhYmlsaXR5EmUKLWZlYXNpYmlsaXR5X2p1bXBfdmFyX3BlcmJ1cmJhdGlvbl9yYW5nZV9yYXRpbxj4ASABKAE6AzAuMlIoZmVhc2liaWxpdHlKdW1wVmFyUGVyYnVyYmF0aW9uUmFuZ2VSYXRpbxJOCiBmZWFzaWJpbGl0eV9qdW1wX2VuYWJsZV9yZXN0YXJ0cxj6ASABKAg6BHRydWVSHWZlYXNpYmlsaXR5SnVtcEVuYWJsZVJlc3RhcnRzEmUKLWZlYXNpYmlsaXR5X2p1bXBfbWF4X2V4cGFuZGVkX2NvbnN0cmFpbnRfc2l6ZRiIAiABKAU6AzUwMFIoZmVhc2liaWxpdHlKdW1wTWF4RXhwYW5kZWRDb25zdHJhaW50U2l6ZRIsChBudW1fdmlvbGF0aW9uX2xzGPQBIAEoBToBMFIObnVtVmlvbGF0aW9uTHMSTQogdmlvbGF0aW9uX2xzX3BlcnR1cmJhdGlvbl9wZXJpb2QY+QEgASgFOgMxMDBSHXZpb2xhdGlvbkxzUGVydHVyYmF0aW9uUGVyaW9kElgKJnZpb2xhdGlvbl9sc19jb21wb3VuZF9tb3ZlX3Byb2JhYmlsaXR5GIMCIAEoAToDMC41UiJ2aW9sYXRpb25Mc0NvbXBvdW5kTW92ZVByb2JhYmlsaXR5EjoKF3NoYXJlZF90cmVlX251bV93b3JrZXJzGOsBIAEoBToCLTFSFHNoYXJlZFRyZWVOdW1Xb3JrZXJzEjsKFnVzZV9zaGFyZWRfdHJlZV9zZWFyY2gY7AEgASgIOgVmYWxzZVITdXNlU2hhcmVkVHJlZVNlYXJjaBJeCitzaGFyZWRfdHJlZV93b3JrZXJfbWluX3Jlc3RhcnRzX3Blcl9zdWJ0cmVlGJoCIAEoBToBMVIlc2hhcmVkVHJlZVdvcmtlck1pblJlc3RhcnRzUGVyU3VidHJlZRJaCidzaGFyZWRfdHJlZV93b3JrZXJfZW5hYmxlX3RyYWlsX3NoYXJpbmcYpwIgASgIOgR0cnVlUiJzaGFyZWRUcmVlV29ya2VyRW5hYmxlVHJhaWxTaGFyaW5nEloKJ3NoYXJlZF90cmVlX3dvcmtlcl9lbmFibGVfcGhhc2Vfc2hhcmluZxiwAiABKAg6BHRydWVSInNoYXJlZFRyZWVXb3JrZXJFbmFibGVQaGFzZVNoYXJpbmcSTQoic2hhcmVkX3RyZWVfb3Blbl9sZWF2ZXNfcGVyX3dvcmtlchiZAiABKAE6ATJSHXNoYXJlZFRyZWVPcGVuTGVhdmVzUGVyV29ya2VyEk0KIHNoYXJlZF90cmVlX21heF9ub2Rlc19wZXJfd29ya2VyGO4BIAEoBToFMTAwMDBSG3NoYXJlZFRyZWVNYXhOb2Rlc1BlcldvcmtlchKRAQoac2hhcmVkX3RyZWVfc3BsaXRfc3RyYXRlZ3kY7wEgASgOMj4ub3BlcmF0aW9uc19yZXNlYXJjaC5zYXQuU2F0UGFyYW1ldGVycy5TaGFyZWRUcmVlU3BsaXRTdHJhdGVneToTU1BMSVRfU1RSQVRFR1lfQVVUT1IXc2hhcmVkVHJlZVNwbGl0U3RyYXRlZ3kSRQodc2hhcmVkX3RyZWVfYmFsYW5jZV90b2xlcmFuY2UYsQIgASgFOgExUhpzaGFyZWRUcmVlQmFsYW5jZVRvbGVyYW5jZRJCChtzaGFyZWRfdHJlZV9zcGxpdF9taW5fZHRpbWUYyAIgASgBOgMwLjFSF3NoYXJlZFRyZWVTcGxpdE1pbkR0aW1lEj0KF2VudW1lcmF0ZV9hbGxfc29sdXRpb25zGFcgASgIOgVmYWxzZVIVZW51bWVyYXRlQWxsU29sdXRpb25zElsKJ2tlZXBfYWxsX2ZlYXNpYmxlX3NvbHV0aW9uc19pbl9wcmVzb2x2ZRitASABKAg6BWZhbHNlUiJrZWVwQWxsRmVhc2libGVTb2x1dGlvbnNJblByZXNvbHZlElIKImZpbGxfdGlnaHRlbmVkX2RvbWFpbnNfaW5fcmVzcG9uc2UYhAEgASgIOgVmYWxzZVIeZmlsbFRpZ2h0ZW5lZERvbWFpbnNJblJlc3BvbnNlElgKJWZpbGxfYWRkaXRpb25hbF9zb2x1dGlvbnNfaW5fcmVzcG9uc2UYwgEgASgIOgVmYWxzZVIhZmlsbEFkZGl0aW9uYWxTb2x1dGlvbnNJblJlc3BvbnNlEkAKGWluc3RhbnRpYXRlX2FsbF92YXJpYWJsZXMYaiABKAg6BHRydWVSF2luc3RhbnRpYXRlQWxsVmFyaWFibGVzElkKKGF1dG9fZGV0ZWN0X2dyZWF0ZXJfdGhhbl9hdF9sZWFzdF9vbmVfb2YYXyABKAg6BHRydWVSIWF1dG9EZXRlY3RHcmVhdGVyVGhhbkF0TGVhc3RPbmVPZhJAChlzdG9wX2FmdGVyX2ZpcnN0X3NvbHV0aW9uGGIgASgIOgVmYWxzZVIWc3RvcEFmdGVyRmlyc3RTb2x1dGlvbhI2ChNzdG9wX2FmdGVyX3ByZXNvbHZlGJUBIAEoCDoFZmFsc2VSEXN0b3BBZnRlclByZXNvbHZlEkUKG3N0b3BfYWZ0ZXJfcm9vdF9wcm9wYWdhdGlvbhj8ASABKAg6BWZhbHNlUhhzdG9wQWZ0ZXJSb290UHJvcGFnYXRpb24SOgoWbG5zX2luaXRpYWxfZGlmZmljdWx0eRizAiABKAE6AzAuNVIUbG5zSW5pdGlhbERpZmZpY3VsdHkSSwofbG5zX2luaXRpYWxfZGV0ZXJtaW5pc3RpY19saW1pdBi0AiABKAE6AzAuMVIcbG5zSW5pdGlhbERldGVybWluaXN0aWNMaW1pdBIeCgd1c2VfbG5zGJsCIAEoCDoEdHJ1ZVIGdXNlTG5zEicKDHVzZV9sbnNfb25seRhlIAEoCDoFZmFsc2VSCnVzZUxuc09ubHkSMAoSc29sdXRpb25fcG9vbF9zaXplGMEBIAEoBToBM1IQc29sdXRpb25Qb29sU2l6ZRJGCh1zb2x1dGlvbl9wb29sX2RpdmVyc2l0eV9saW1pdBjJAiABKAU6AjEwUhpzb2x1dGlvblBvb2xEaXZlcnNpdHlMaW1pdBI2ChVhbHRlcm5hdGl2ZV9wb29sX3NpemUYxQIgASgFOgExUhNhbHRlcm5hdGl2ZVBvb2xTaXplEicKDHVzZV9yaW5zX2xucxiBASABKAg6BHRydWVSCnVzZVJpbnNMbnMSNwoUdXNlX2ZlYXNpYmlsaXR5X3B1bXAYpAEgASgIOgR0cnVlUhJ1c2VGZWFzaWJpbGl0eVB1bXASLgoQdXNlX2xiX3JlbGF4X2xucxj/ASABKAg6BHRydWVSDXVzZUxiUmVsYXhMbnMSRwoebGJfcmVsYXhfbnVtX3dvcmtlcnNfdGhyZXNob2xkGKgCIAEoBToCMTZSGmxiUmVsYXhOdW1Xb3JrZXJzVGhyZXNob2xkEm8KC2ZwX3JvdW5kaW5nGKUBIAEoDjI3Lm9wZXJhdGlvbnNfcmVzZWFyY2guc2F0LlNhdFBhcmFtZXRlcnMuRlBSb3VuZGluZ01ldGhvZDoUUFJPUEFHQVRJT05fQVNTSVNURURSCmZwUm91bmRpbmcSOAoUZGl2ZXJzaWZ5X2xuc19wYXJhbXMYiQEgASgIOgVmYWxzZVISZGl2ZXJzaWZ5TG5zUGFyYW1zEjAKEHJhbmRvbWl6ZV9zZWFyY2gYZyABKAg6BWZhbHNlUg9yYW5kb21pemVTZWFyY2gSSQogc2VhcmNoX3JhbmRvbV92YXJpYWJsZV9wb29sX3NpemUYaCABKAM6ATBSHHNlYXJjaFJhbmRvbVZhcmlhYmxlUG9vbFNpemUSRAobcHVzaF9hbGxfdGFza3NfdG93YXJkX3N0YXJ0GIYCIAEoCDoFZmFsc2VSF3B1c2hBbGxUYXNrc1Rvd2FyZFN0YXJ0EjsKFnVzZV9vcHRpb25hbF92YXJpYWJsZXMYbCABKAg6BWZhbHNlUhR1c2VPcHRpb25hbFZhcmlhYmxlcxIzChN1c2VfZXhhY3RfbHBfcmVhc29uGG0gASgIOgR0cnVlUhB1c2VFeGFjdExwUmVhc29uEj0KF3VzZV9jb21iaW5lZF9ub19vdmVybGFwGIUBIAEoCDoFZmFsc2VSFHVzZUNvbWJpbmVkTm9PdmVybGFwEkUKHmF0X21vc3Rfb25lX21heF9leHBhbnNpb25fc2l6ZRiOAiABKAU6ATNSGWF0TW9zdE9uZU1heEV4cGFuc2lvblNpemUSNQoTY2F0Y2hfc2lnaW50X3NpZ25hbBiHASABKAg6BHRydWVSEWNhdGNoU2lnaW50U2lnbmFsEjMKEnVzZV9pbXBsaWVkX2JvdW5kcxiQASABKAg6BHRydWVSEHVzZUltcGxpZWRCb3VuZHMSNAoScG9saXNoX2xwX3NvbHV0aW9uGK8BIAEoCDoFZmFsc2VSEHBvbGlzaExwU29sdXRpb24SNgoTbHBfcHJpbWFsX3RvbGVyYW5jZRiKAiABKAE6BTFlLTA3UhFscFByaW1hbFRvbGVyYW5jZRIyChFscF9kdWFsX3RvbGVyYW5jZRiLAiABKAE6BTFlLTA3Ug9scER1YWxUb2xlcmFuY2USMgoRY29udmVydF9pbnRlcnZhbHMYsQEgASgIOgR0cnVlUhBjb252ZXJ0SW50ZXJ2YWxzEikKDnN5bW1ldHJ5X2xldmVsGLcBIAEoBToBMlINc3ltbWV0cnlMZXZlbBIzChJ1c2Vfc3ltbWV0cnlfaW5fbHAYrQIgASgIOgVmYWxzZVIPdXNlU3ltbWV0cnlJbkxwEkEKGWtlZXBfc3ltbWV0cnlfaW5fcHJlc29sdmUYrwIgASgIOgVmYWxzZVIWa2VlcFN5bW1ldHJ5SW5QcmVzb2x2ZRJgCitzeW1tZXRyeV9kZXRlY3Rpb25fZGV0ZXJtaW5pc3RpY190aW1lX2xpbWl0GK4CIAEoAToBMVInc3ltbWV0cnlEZXRlY3Rpb25EZXRlcm1pbmlzdGljVGltZUxpbWl0EjsKFm5ld19saW5lYXJfcHJvcGFnYXRpb24Y4AEgASgIOgR0cnVlUhRuZXdMaW5lYXJQcm9wYWdhdGlvbhIwChFsaW5lYXJfc3BsaXRfc2l6ZRiAAiABKAU6AzEwMFIPbGluZWFyU3BsaXRTaXplEjIKE2xpbmVhcml6YXRpb25fbGV2ZWwYWiABKAU6ATFSEmxpbmVhcml6YXRpb25MZXZlbBI3ChZib29sZWFuX2VuY29kaW5nX2xldmVsGGsgASgFOgExUhRib29sZWFuRW5jb2RpbmdMZXZlbBJoCjBtYXhfZG9tYWluX3NpemVfd2hlbl9lbmNvZGluZ19lcV9uZXFfY29uc3RyYWludHMYvwEgASgFOgIxNlIpbWF4RG9tYWluU2l6ZVdoZW5FbmNvZGluZ0VxTmVxQ29uc3RyYWludHMSJwoMbWF4X251bV9jdXRzGFsgASgFOgUxMDAwMFIKbWF4TnVtQ3V0cxIfCgljdXRfbGV2ZWwYxAEgASgFOgExUghjdXRMZXZlbBJCChtvbmx5X2FkZF9jdXRzX2F0X2xldmVsX3plcm8YXCABKAg6BWZhbHNlUhZvbmx5QWRkQ3V0c0F0TGV2ZWxaZXJvEjIKEWFkZF9vYmplY3RpdmVfY3V0GMUBIAEoCDoFZmFsc2VSD2FkZE9iamVjdGl2ZUN1dBIkCgthZGRfY2dfY3V0cxh1IAEoCDoEdHJ1ZVIJYWRkQ2dDdXRzEiYKDGFkZF9taXJfY3V0cxh4IAEoCDoEdHJ1ZVIKYWRkTWlyQ3V0cxIyChJhZGRfemVyb19oYWxmX2N1dHMYqQEgASgIOgR0cnVlUg9hZGRaZXJvSGFsZkN1dHMSLQoPYWRkX2NsaXF1ZV9jdXRzGKwBIAEoCDoEdHJ1ZVINYWRkQ2xpcXVlQ3V0cxInCgxhZGRfcmx0X2N1dHMYlwIgASgIOgR0cnVlUgphZGRSbHRDdXRzEjUKFW1heF9hbGxfZGlmZl9jdXRfc2l6ZRiUASABKAU6AjY0UhFtYXhBbGxEaWZmQ3V0U2l6ZRIuChBhZGRfbGluX21heF9jdXRzGJgBIAEoCDoEdHJ1ZVINYWRkTGluTWF4Q3V0cxJEChxtYXhfaW50ZWdlcl9yb3VuZGluZ19zY2FsaW5nGHcgASgFOgM2MDBSGW1heEludGVnZXJSb3VuZGluZ1NjYWxpbmcSPwoZYWRkX2xwX2NvbnN0cmFpbnRzX2xhemlseRhwIAEoCDoEdHJ1ZVIWYWRkTHBDb25zdHJhaW50c0xhemlseRIzChJyb290X2xwX2l0ZXJhdGlvbnMY4wEgASgFOgQyMDAwUhByb290THBJdGVyYXRpb25zElQKJG1pbl9vcnRob2dvbmFsaXR5X2Zvcl9scF9jb25zdHJhaW50cxhzIAEoAToEMC4wNVIgbWluT3J0aG9nb25hbGl0eUZvckxwQ29uc3RyYWludHMSQQocbWF4X2N1dF9yb3VuZHNfYXRfbGV2ZWxfemVybxiaASABKAU6ATFSF21heEN1dFJvdW5kc0F0TGV2ZWxaZXJvEkgKHm1heF9jb25zZWN1dGl2ZV9pbmFjdGl2ZV9jb3VudBh5IAEoBToDMTAwUhttYXhDb25zZWN1dGl2ZUluYWN0aXZlQ291bnQSSAoaY3V0X21heF9hY3RpdmVfY291bnRfdmFsdWUYmwEgASgBOgsxMDAwMDAwMDAwMFIWY3V0TWF4QWN0aXZlQ291bnRWYWx1ZRI5ChZjdXRfYWN0aXZlX2NvdW50X2RlY2F5GJwBIAEoAToDMC44UhNjdXRBY3RpdmVDb3VudERlY2F5EjMKEmN1dF9jbGVhbnVwX3RhcmdldBidASABKAU6BDEwMDBSEGN1dENsZWFudXBUYXJnZXQSPwoabmV3X2NvbnN0cmFpbnRzX2JhdGNoX3NpemUYeiABKAU6AjUwUhduZXdDb25zdHJhaW50c0JhdGNoU2l6ZRJDChtleHBsb2l0X2ludGVnZXJfbHBfc29sdXRpb24YXiABKAg6BHRydWVSGGV4cGxvaXRJbnRlZ2VyTHBTb2x1dGlvbhI7ChdleHBsb2l0X2FsbF9scF9zb2x1dGlvbhh0IAEoCDoEdHJ1ZVIUZXhwbG9pdEFsbExwU29sdXRpb24SOgoVZXhwbG9pdF9iZXN0X3NvbHV0aW9uGIIBIAEoCDoFZmFsc2VSE2V4cGxvaXRCZXN0U29sdXRpb24SRgobZXhwbG9pdF9yZWxheGF0aW9uX3NvbHV0aW9uGKEBIAEoCDoFZmFsc2VSGWV4cGxvaXRSZWxheGF0aW9uU29sdXRpb24SMgoRZXhwbG9pdF9vYmplY3RpdmUYgwEgASgIOgR0cnVlUhBleHBsb2l0T2JqZWN0aXZlEkIKGWRldGVjdF9saW5lYXJpemVkX3Byb2R1Y3QYlQIgASgIOgVmYWxzZVIXZGV0ZWN0TGluZWFyaXplZFByb2R1Y3QSVAojdXNlX25ld19pbnRlZ2VyX2NvbmZsaWN0X3Jlc29sdXRpb24Y0AIgASgIOgVmYWxzZVIfdXNlTmV3SW50ZWdlckNvbmZsaWN0UmVzb2x1dGlvbhJJCh5jcmVhdGVfMXVpcF9ib29sZWFuX2R1cmluZ19pY3IY1QIgASgIOgR0cnVlUhpjcmVhdGUxdWlwQm9vbGVhbkR1cmluZ0ljchIsCg1taXBfbWF4X2JvdW5kGHwgASgBOggxMDAwMDAwMFILbWlwTWF4Qm91bmQSKQoPbWlwX3Zhcl9zY2FsaW5nGH0gASgBOgExUg1taXBWYXJTY2FsaW5nEjsKFm1pcF9zY2FsZV9sYXJnZV9kb21haW4Y4QEgASgIOgVmYWxzZVITbWlwU2NhbGVMYXJnZURvbWFpbhJQCiFtaXBfYXV0b21hdGljYWxseV9zY2FsZV92YXJpYWJsZXMYpgEgASgIOgR0cnVlUh5taXBBdXRvbWF0aWNhbGx5U2NhbGVWYXJpYWJsZXMSKgoNb25seV9zb2x2ZV9pcBjeASABKAg6BWZhbHNlUgtvbmx5U29sdmVJcBI3ChRtaXBfd2FudGVkX3ByZWNpc2lvbhh+IAEoAToFMWUtMDZSEm1pcFdhbnRlZFByZWNpc2lvbhI9ChltaXBfbWF4X2FjdGl2aXR5X2V4cG9uZW50GH8gASgFOgI1M1IWbWlwTWF4QWN0aXZpdHlFeHBvbmVudBI3ChNtaXBfY2hlY2tfcHJlY2lzaW9uGIABIAEoAToGMC4wMDAxUhFtaXBDaGVja1ByZWNpc2lvbhJNCiBtaXBfY29tcHV0ZV90cnVlX29iamVjdGl2ZV9ib3VuZBjGASABKAg6BHRydWVSHG1pcENvbXB1dGVUcnVlT2JqZWN0aXZlQm91bmQSPQoXbWlwX21heF92YWxpZF9tYWduaXR1ZGUYxwEgASgBOgUxZSsyMFIUbWlwTWF4VmFsaWRNYWduaXR1ZGUSYgorbWlwX3RyZWF0X2hpZ2hfbWFnbml0dWRlX2JvdW5kc19hc19pbmZpbml0eRiWAiABKAg6BWZhbHNlUiVtaXBUcmVhdEhpZ2hNYWduaXR1ZGVCb3VuZHNBc0luZmluaXR5EjQKEm1pcF9kcm9wX3RvbGVyYW5jZRjoASABKAE6BTFlLTE2UhBtaXBEcm9wVG9sZXJhbmNlEjAKEm1pcF9wcmVzb2x2ZV9sZXZlbBiFAiABKAU6ATJSEG1pcFByZXNvbHZlTGV2ZWwiSAoNVmFyaWFibGVPcmRlchIMCghJTl9PUkRFUhAAEhQKEElOX1JFVkVSU0VfT1JERVIQARITCg9JTl9SQU5ET01fT1JERVIQAiJGCghQb2xhcml0eRIRCg1QT0xBUklUWV9UUlVFEAASEgoOUE9MQVJJVFlfRkFMU0UQARITCg9QT0xBUklUWV9SQU5ET00QAiJKCh1Db25mbGljdE1pbmltaXphdGlvbkFsZ29yaXRobRIICgROT05FEAASCgoGU0lNUExFEAESDQoJUkVDVVJTSVZFEAIiBAgDEAMimwEKGUJpbmFyeU1pbml6YXRpb25BbGdvcml0aG0SGgoWTk9fQklOQVJZX01JTklNSVpBVElPThAAEiAKHEJJTkFSWV9NSU5JTUlaQVRJT05fRlJPTV9VSVAQARIuCipCSU5BUllfTUlOSU1JWkFUSU9OX0ZST01fVUlQX0FORF9ERUNJU0lPTlMQBSIECAIQAiIECAMQAyIECAQQBCI1Cg5DbGF1c2VPcmRlcmluZxITCg9DTEFVU0VfQUNUSVZJVFkQABIOCgpDTEFVU0VfTEJEEAEihgEKEFJlc3RhcnRBbGdvcml0aG0SDgoKTk9fUkVTVEFSVBAAEhAKDExVQllfUkVTVEFSVBABEh0KGURMX01PVklOR19BVkVSQUdFX1JFU1RBUlQQAhIeChpMQkRfTU9WSU5HX0FWRVJBR0VfUkVTVEFSVBADEhEKDUZJWEVEX1JFU1RBUlQQBCJ0ChVNYXhTYXRBc3N1bXB0aW9uT3JkZXISHAoYREVGQVVMVF9BU1NVTVBUSU9OX09SREVSEAASHQoZT1JERVJfQVNTVU1QVElPTl9CWV9ERVBUSBABEh4KGk9SREVSX0FTU1VNUFRJT05fQllfV0VJR0hUEAIibwodTWF4U2F0U3RyYXRpZmljYXRpb25BbGdvcml0aG0SFwoTU1RSQVRJRklDQVRJT05fTk9ORRAAEhoKFlNUUkFUSUZJQ0FUSU9OX0RFU0NFTlQQARIZChVTVFJBVElGSUNBVElPTl9BU0NFTlQQAiLhAQoPU2VhcmNoQnJhbmNoaW5nEhQKEEFVVE9NQVRJQ19TRUFSQ0gQABIQCgxGSVhFRF9TRUFSQ0gQARIUChBQT1JURk9MSU9fU0VBUkNIEAISDQoJTFBfU0VBUkNIEAMSFgoSUFNFVURPX0NPU1RfU0VBUkNIEAQSJwojUE9SVEZPTElPX1dJVEhfUVVJQ0tfUkVTVEFSVF9TRUFSQ0gQBRIPCgtISU5UX1NFQVJDSBAGEhgKFFBBUlRJQUxfRklYRURfU0VBUkNIEAcSFQoRUkFORE9NSVpFRF9TRUFSQ0gQCCK4AQoXU2hhcmVkVHJlZVNwbGl0U3RyYXRlZ3kSFwoTU1BMSVRfU1RSQVRFR1lfQVVUTxAAEh4KGlNQTElUX1NUUkFURUdZX0RJU0NSRVBBTkNZEAESHwobU1BMSVRfU1RSQVRFR1lfT0JKRUNUSVZFX0xCEAISIAocU1BMSVRfU1RSQVRFR1lfQkFMQU5DRURfVFJFRRADEiEKHVNQTElUX1NUUkFURUdZX0ZJUlNUX1BST1BPU0FMEAQiaAoQRlBSb3VuZGluZ01ldGhvZBITCg9ORUFSRVNUX0lOVEVHRVIQABIOCgpMT0NLX0JBU0VEEAESFQoRQUNUSVZFX0xPQ0tfQkFTRUQQAxIYChRQUk9QQUdBVElPTl9BU1NJU1RFRBACQmsKFmNvbS5nb29nbGUub3J0b29scy5zYXRQAVo6Z2l0aHViLmNvbS9nb29nbGUvb3ItdG9vbHMvb3J0b29scy9zYXQvcHJvdG8vc2F0cGFyYW1ldGVyc6oCEkdvb2dsZS5PclRvb2xzLlNhdA==";

// javascript/lib/native_proto.ts
function nativeSchema(data) {
  let registry = createFileRegistry(fromBinary(FileDescriptorSetSchema, base64Decode(data)));
  return (name) => {
    let type2 = registry.getMessage(name);
    if (!type2) throw new Error("Missing native protobuf message " + name);
    return type2;
  };
}
var fieldAliases = /* @__PURE__ */ new WeakMap();
function publicName(field) {
  return field.name.replace(/_([a-z])/g, (_, c) => c.toUpperCase());
}
function aliases(type2) {
  let fields = fieldAliases.get(type2);
  if (!fields) {
    fields = /* @__PURE__ */ new Map();
    for (let field of type2.fields)
      fields.set(field.name, field), fields.set(field.jsonName, field), fields.set(publicName(field), field);
    fieldAliases.set(type2, fields);
  }
  return fields;
}
function int64(value, unsigned) {
  if (typeof value == "object" && value !== null && "low" in value && "high" in value) {
    let { low, high } = value;
    for (let bits of [low, high])
      if (typeof bits != "number" || !Number.isInteger(bits) || bits < -2147483648 || bits > 4294967295)
        throw new RangeError("Protobuf Long low/high values must fit 32-bit words.");
    let raw = BigInt(high >>> 0) << 32n | BigInt(low >>> 0);
    value = "unsigned" in value && value.unsigned ? raw : BigInt.asIntN(64, raw);
  }
  if (typeof value == "number" && !Number.isSafeInteger(value))
    throw new RangeError("int64 value must be a safe integer number; use bigint for larger integers.");
  if (typeof value != "bigint" && typeof value != "number") throw new TypeError("int64 integer expected");
  let n = BigInt(value);
  if (n !== (unsigned ? BigInt.asUintN(64, n) : BigInt.asIntN(64, n)))
    throw new RangeError(`BigInt value ${n} is outside the ${unsigned ? "unsigned" : "signed"} 64-bit integer range.`);
  return n;
}
function scalar(field, value, path) {
  if (field.enum) {
    if (typeof value == "string") {
      let match = field.enum.values.find((v) => v.name === value);
      if (!match) throw new TypeError(`Unknown ${field.enum.typeName} enum name: ${value}`);
      return match.number;
    }
    if (typeof value != "number" || !field.enum.value[value]) throw new TypeError(path + ": enum value expected");
    return value;
  }
  switch (field.scalar) {
    case ScalarType.UINT64:
    case ScalarType.FIXED64:
      return int64(value, !0);
    case ScalarType.INT64:
    case ScalarType.SINT64:
    case ScalarType.SFIXED64:
      return int64(value, !1);
    case ScalarType.UINT32:
    case ScalarType.FIXED32:
      if (typeof value != "number" || !Number.isInteger(value) || value < 0 || value > 4294967295)
        throw new RangeError(path + ": uint32 value must be an integer in the unsigned 32-bit range.");
      break;
    case ScalarType.INT32:
    case ScalarType.SINT32:
    case ScalarType.SFIXED32:
      if (typeof value != "number" || !Number.isInteger(value) || value < -2147483648 || value > 2147483647)
        throw new RangeError(path + ": int32 value must be an integer in the signed 32-bit range.");
      break;
    case ScalarType.FLOAT:
    case ScalarType.DOUBLE:
      if (typeof value != "number") throw new TypeError(path + ": number expected");
      break;
    case ScalarType.BOOL:
      if (typeof value != "boolean") throw new TypeError(path + ": boolean expected");
      break;
    case ScalarType.STRING:
      if (typeof value != "string") throw new TypeError(path + ": string expected");
      break;
    case ScalarType.BYTES:
      if (typeof value == "string") return base64Decode(value);
      if (Array.isArray(value)) return Uint8Array.from(value);
      if (!(value instanceof Uint8Array)) throw new TypeError(path + ": bytes expected");
  }
  return value;
}
function normalizeProtobufInput(value, type2, path = type2.name) {
  if (!value || typeof value != "object" || Array.isArray(value) || value instanceof Uint8Array)
    throw new TypeError(path + " must be a protobuf message object.");
  let fields = aliases(type2), normalized = {};
  for (let [key2, entry] of Object.entries(value)) {
    if (entry === void 0) continue;
    let field = fields.get(key2), location = path + "." + key2;
    if (!field) throw new TypeError("Unknown protobuf field " + location + ".");
    if (Object.prototype.hasOwnProperty.call(normalized, field.localName)) throw new TypeError("Duplicate protobuf field " + location + ".");
    if (entry === null && field.fieldKind === "message") continue;
    let convert = (v, name) => field.message ? normalizeProtobufInput(v, field.message, name) : scalar(field, v, name);
    if (field.fieldKind === "list") {
      if (!Array.isArray(entry)) throw new TypeError(location + " must be an array.");
      normalized[field.localName] = entry.map((v, i) => convert(v, location + "[" + i + "]"));
    } else if (field.fieldKind === "map") {
      if (!entry || typeof entry != "object" || Array.isArray(entry)) throw new TypeError(location + " must be a map.");
      normalized[field.localName] = Object.fromEntries(Object.entries(entry).map(([k, v]) => {
        if (field.mapKey !== ScalarType.STRING) {
          if (!/^-?(0|[1-9]\d*)$/.test(k)) throw new TypeError(location + ": integer map key expected");
          int64(BigInt(k), field.mapKey === ScalarType.UINT64);
        }
        return [k, convert(v, location + "[" + k + "]")];
      }));
    } else normalized[field.localName] = convert(entry, location);
  }
  return normalized;
}
function messageOf(type2, input) {
  let message = create(type2);
  for (let [name, raw] of Object.entries(input)) {
    let field = type2.field[name], nested = field.message, value = raw;
    if (nested) {
      let convert = (v) => messageOf(nested, v);
      field.fieldKind === "list" ? value = raw.map(convert) : field.fieldKind === "map" ? value = Object.fromEntries(
        Object.entries(raw).map(([k, v]) => [k, convert(v)])
      ) : value = convert(raw);
    }
    if (field.oneof) {
      let group = field.oneof.localName;
      if (message[group].case) throw new TypeError(field.oneof.name + ": multiple values");
      message[group] = { case: name, value };
    } else message[name] = value;
  }
  return message;
}
function encodeNormalized(type2, input) {
  return toBinary(type2, messageOf(type2, input));
}
function encodeNative(type2, input) {
  return encodeNormalized(type2, normalizeProtobufInput(input, type2));
}
function asNodeBuffer(bytes) {
  return typeof Buffer > "u" ? bytes : Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);
}
function decodeNative(type2, bytes, enums = String, defaults = !0) {
  return nativeObject(type2, fromBinary(type2, bytes), enums, defaults);
}
function fieldValue(message, field) {
  let data = message;
  if (!field.oneof) return data[field.localName];
  let selected = data[field.oneof.localName];
  return selected.case === field.localName ? selected.value : void 0;
}
function nativeObject(type2, message, enums = String, defaults = !0) {
  let output = {}, data = message;
  for (let field of type2.fields) {
    let name = publicName(field), convert = (v) => field.message ? nativeObject(field.message, v, enums, defaults) : field.enum && enums === String ? field.enum.value[v]?.name ?? v : v, value = data[field.localName];
    field.fieldKind === "list" ? output[name] = value.map(convert) : field.fieldKind === "map" ? output[name] = Object.fromEntries(
      Object.entries(value).map(([k, v]) => [k, convert(v)])
    ) : isFieldSet(message, field) ? output[name] = convert(fieldValue(message, field)) : defaults && !field.oneof && !field.proto.proto3Optional && (output[name] = field.message ? null : convert(field.getDefaultValue() ?? (field.enum ? field.enum.values[0].number : scalarZeroValue(field.scalar, !1))));
  }
  return output;
}

// javascript/lib/generated/bridge/cp_sat_pb.ts
var file_cp_sat = /* @__PURE__ */ fileDesc("CgxjcF9zYXQucHJvdG8SFm9ydG9vbHNfd2FzbS5icmlkZ2UudjEiuAIKEkNwU2F0QnJpZGdlUmVxdWVzdBI6CgVzb2x2ZRgKIAEoCzIpLm9ydG9vbHNfd2FzbS5icmlkZ2UudjEuQ3BTYXRTb2x2ZVJlcXVlc3RIABJACgh2YWxpZGF0ZRgLIAEoCzIsLm9ydG9vbHNfd2FzbS5icmlkZ2UudjEuQ3BTYXRWYWxpZGF0ZVJlcXVlc3RIABIVCgttb2RlbF9zdGF0cxgMIAEoDEgAEhgKDnJlc3BvbnNlX3N0YXRzGA0gASgMSAASGwoRZXhwb3J0X21vZGVsX3RleHQYDiABKAxIABJLCg5jaGVja19zb2x1dGlvbhgPIAEoCzIxLm9ydG9vbHNfd2FzbS5icmlkZ2UudjEuQ3BTYXRDaGVja1NvbHV0aW9uUmVxdWVzdEgAQgkKB3BheWxvYWQiswIKE0NwU2F0QnJpZGdlUmVzcG9uc2USQAoMc29sdmVfcmVzdWx0GAogASgLMigub3J0b29sc193YXNtLmJyaWRnZS52MS5DcFNhdFNvbHZlUmVzdWx0SAASPgoLc29sdmVfZXZlbnQYCyABKAsyJy5vcnRvb2xzX3dhc20uYnJpZGdlLnYxLkNwU2F0U29sdmVFdmVudEgAEkYKD3ZhbGlkYXRlX3Jlc3VsdBgMIAEoCzIrLm9ydG9vbHNfd2FzbS5icmlkZ2UudjEuQ3BTYXRWYWxpZGF0ZVJlc3VsdEgAEhQKCnN0YXRpc3RpY3MYDSABKAlIABIUCgptb2RlbF90ZXh0GA4gASgJSAASGwoRc29sdXRpb25fZmVhc2libGUYDyABKAhIAEIJCgdwYXlsb2FkIosBChFDcFNhdFNvbHZlUmVxdWVzdBIWCg5jcF9tb2RlbF9wcm90bxgBIAEoDBIcChRzYXRfcGFyYW1ldGVyc19wcm90bxgCIAEoDBJACg1jYWxsYmFja19tYXNrGAMgASgLMikub3J0b29sc193YXNtLmJyaWRnZS52MS5DcFNhdENhbGxiYWNrTWFzayJGChFDcFNhdENhbGxiYWNrTWFzaxIQCghzb2x1dGlvbhgBIAEoCBISCgpiZXN0X2JvdW5kGAIgASgIEgsKA2xvZxgDIAEoCCJuChBDcFNhdFNvbHZlUmVzdWx0EiAKGGNwX3NvbHZlcl9yZXNwb25zZV9wcm90bxgBIAEoDBIgChNyZXNwb25zZV9zdGF0aXN0aWNzGAIgASgJSACIAQFCFgoUX3Jlc3BvbnNlX3N0YXRpc3RpY3MiWwoPQ3BTYXRTb2x2ZUV2ZW50EhgKDnNvbHV0aW9uX3Byb3RvGAEgASgMSAASFAoKYmVzdF9ib3VuZBgCIAEoAUgAEg0KA2xvZxgDIAEoCUgAQgkKB3BheWxvYWQiLgoUQ3BTYXRWYWxpZGF0ZVJlcXVlc3QSFgoOY3BfbW9kZWxfcHJvdG8YASABKAwiMgoTQ3BTYXRWYWxpZGF0ZVJlc3VsdBIKCgJvaxgBIAEoCBIPCgdtZXNzYWdlGAIgASgJIkwKGUNwU2F0Q2hlY2tTb2x1dGlvblJlcXVlc3QSFgoOY3BfbW9kZWxfcHJvdG8YASABKAwSFwoPdmFyaWFibGVfdmFsdWVzGAIgAygDYgZwcm90bzM"), CpSatBridgeRequestSchema = /* @__PURE__ */ messageDesc(file_cp_sat, 0), CpSatBridgeResponseSchema = /* @__PURE__ */ messageDesc(file_cp_sat, 1), CpSatSolveRequestSchema = /* @__PURE__ */ messageDesc(file_cp_sat, 2), CpSatCallbackMaskSchema = /* @__PURE__ */ messageDesc(file_cp_sat, 3), CpSatSolveResultSchema = /* @__PURE__ */ messageDesc(file_cp_sat, 4), CpSatSolveEventSchema = /* @__PURE__ */ messageDesc(file_cp_sat, 5), CpSatValidateRequestSchema = /* @__PURE__ */ messageDesc(file_cp_sat, 6), CpSatValidateResultSchema = /* @__PURE__ */ messageDesc(file_cp_sat, 7), CpSatCheckSolutionRequestSchema = /* @__PURE__ */ messageDesc(file_cp_sat, 8);

// javascript/lib/cp_sat/protocol.ts
function decodeRequest(payload) {
  let request = fromBinary(CpSatBridgeRequestSchema, payload);
  switch (request.payload.case) {
    case "checkSolution":
      return {
        type: "checkSolution",
        model: request.payload.value.cpModelProto,
        values: request.payload.value.variableValues
      };
    case "solve": {
      let { cpModelProto, satParametersProto, callbackMask } = request.payload.value;
      return {
        type: "solve",
        model: cpModelProto,
        parameters: satParametersProto,
        callbacks: {
          solution: callbackMask?.solution ?? !1,
          bestBound: callbackMask?.bestBound ?? !1,
          log: callbackMask?.log ?? !1
        }
      };
    }
    case "exportModelText":
      return { type: "exportModelText", input: request.payload.value };
    case "modelStats":
      return { type: "modelStats", input: request.payload.value };
    case "responseStats":
      return { type: "responseStats", input: request.payload.value };
    case "validate":
      return { type: "validate", model: request.payload.value.cpModelProto };
    default:
      throw new Error("CP-SAT bridge request has no operation.");
  }
}
function decodeResponse(payload) {
  return fromBinary(CpSatBridgeResponseSchema, payload);
}
var cpSatProtocol = {
  solver: "cp-sat",
  label: "CP-SAT",
  encodeRequest: (operation) => {
    let payload = operation.type === "checkSolution" ? { case: "checkSolution", value: create(CpSatCheckSolutionRequestSchema, {
      cpModelProto: operation.model,
      variableValues: operation.values
    }) } : operation.type === "solve" ? {
      case: "solve",
      value: create(CpSatSolveRequestSchema, {
        cpModelProto: operation.model,
        satParametersProto: operation.parameters,
        callbackMask: create(CpSatCallbackMaskSchema, operation.callbacks)
      })
    } : operation.type === "modelStats" || operation.type === "responseStats" || operation.type === "exportModelText" ? { case: operation.type, value: operation.input } : {
      case: "validate",
      value: create(CpSatValidateRequestSchema, {
        cpModelProto: operation.model
      })
    };
    return toBinary(
      CpSatBridgeRequestSchema,
      create(CpSatBridgeRequestSchema, { payload })
    );
  },
  decodeRequest,
  encodeResult: (result) => {
    let payload = result.type === "solutionFeasible" ? { case: "solutionFeasible", value: result.feasible } : result.type === "solve" ? {
      case: "solveResult",
      value: create(CpSatSolveResultSchema, {
        cpSolverResponseProto: result.response,
        responseStatistics: result.statistics
      })
    } : result.type === "modelText" ? { case: "modelText", value: result.text } : result.type === "statistics" ? { case: "statistics", value: result.report } : {
      case: "validateResult",
      value: create(CpSatValidateResultSchema, {
        ok: result.ok,
        message: result.message
      })
    };
    return toBinary(
      CpSatBridgeResponseSchema,
      create(CpSatBridgeResponseSchema, { payload })
    );
  },
  decodeResult: (payload) => {
    let response = decodeResponse(payload);
    switch (response.payload.case) {
      case "solutionFeasible":
        return { type: "solutionFeasible", feasible: response.payload.value };
      case "solveResult":
        return {
          type: "solve",
          response: response.payload.value.cpSolverResponseProto,
          statistics: response.payload.value.responseStatistics
        };
      case "modelText":
        return { type: "modelText", text: response.payload.value };
      case "statistics":
        return { type: "statistics", report: response.payload.value };
      case "validateResult":
        return {
          type: "validate",
          ok: response.payload.value.ok,
          message: response.payload.value.message
        };
      default:
        throw new Error("CP-SAT bridge response has no result.");
    }
  },
  encodeEvent: (event) => {
    let payload = event.type === "solution" ? { case: "solutionProto", value: event.response } : event.type === "bestBound" ? { case: "bestBound", value: event.bound } : { case: "log", value: event.message };
    return toBinary(CpSatBridgeResponseSchema, create(CpSatBridgeResponseSchema, {
      payload: {
        case: "solveEvent",
        value: create(CpSatSolveEventSchema, { payload })
      }
    }));
  },
  decodeEvent: (payload) => {
    let response = decodeResponse(payload);
    if (response.payload.case !== "solveEvent") return null;
    let event = response.payload.value.payload;
    switch (event.case) {
      case "solutionProto":
        return { type: "solution", response: event.value };
      case "bestBound":
        return { type: "bestBound", bound: event.value };
      case "log":
        return { type: "log", message: event.value };
      default:
        return null;
    }
  }
};

// javascript/lib/solver_bridge.ts
function encodeSolverBridgeRequest(input) {
  return toBinary(SolverBridgeRequestSchema, create(SolverBridgeRequestSchema, {
    requestId: input.requestId,
    solver: input.solver,
    resources: create(SolverResourceRequestSchema, {
      threads: input.resources?.threads ?? 0
    }),
    operation: { case: "executePayload", value: input.payload }
  }));
}
function encodeSolverBridgeCancelRequest(requestId, solver, targetRequestId) {
  return toBinary(SolverBridgeRequestSchema, create(SolverBridgeRequestSchema, {
    requestId,
    solver,
    operation: {
      case: "cancel",
      value: create(SolverCancelRequestSchema, { targetRequestId })
    }
  }));
}
function encodeSolverBridgeInterruptRequest(requestId, solver, targetRequestId) {
  return toBinary(SolverBridgeRequestSchema, create(SolverBridgeRequestSchema, {
    requestId,
    solver,
    operation: {
      case: "interrupt",
      value: create(SolverInterruptRequestSchema, { targetRequestId })
    }
  }));
}
function decodeSolverBridgeRequest(bytes) {
  return fromBinary(SolverBridgeRequestSchema, bytes);
}
function encodeSolverBridgeCallbackReply(requestId, solver, callbackId, payload, error = "") {
  return toBinary(SolverBridgeRequestSchema, create(SolverBridgeRequestSchema, {
    requestId,
    solver,
    operation: { case: "callbackReply", value: create(SolverCallbackReplySchema, { callbackId, payload, error }) }
  }));
}
function decodeSolverBridgeResponse(bytes) {
  return fromBinary(SolverBridgeResponseSchema, bytes);
}

// javascript/lib/solver_server_executor.ts
var PROTOBUF_CONTENT_TYPE = "application/x-protobuf", EVENT_STREAM_CONTENT_TYPE = "text/event-stream", JOB_ACCEPTED_STATUS = 202, JOB_NOT_READY_STATUS = 204, JOB_STREAM_NOT_READY_STATUS = 409, CALLBACK_POLL_INTERVAL_MS = 20, CALLBACK_REPLY_TIMEOUT_MS = 3e4, JOB_RELEASE_TIMEOUT_MS = 1e3, JOB_STOP_TIMEOUT_MS = 3e4, RemoteSolverError = class extends Error {
  constructor(failure, emitted = !1) {
    super(failure.message);
    this.failure = failure;
    this.emitted = emitted;
    this.name = failure.kind === SolverFailureKind2.CANCELLED ? "AbortError" : "RemoteSolverError", failure.trace && (this.stack = failure.trace);
  }
}, ServerConnectionError = class extends Error {
  constructor(cause) {
    let error = cause;
    super(error instanceof Error ? error.message : String(error));
    this.cause = cause;
    this.name = error instanceof Error ? error.name : "Error", error instanceof Error && (this.stack = error.stack);
  }
}, ServerHttpError = class extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}, CallbackTransportError = class extends Error {
  constructor(cause) {
    super(cause instanceof Error ? cause.message : String(cause));
    this.cause = cause;
  }
};
function bytesBody(bytes) {
  return bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength ? bytes.buffer : bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
}
async function delay(ms, signal) {
  let timeout;
  try {
    await withAbortSignal(signal, () => new Promise((resolve) => {
      timeout = setTimeout(resolve, ms);
    }));
  } finally {
    clearTimeout(timeout);
  }
}
async function withRequestDeadline(timeoutMs, message, request, parentSignal) {
  let controller = new AbortController(), onAbort = () => controller.abort(parentSignal.reason);
  parentSignal?.addEventListener("abort", onAbort, { once: !0 }), parentSignal?.aborted && onAbort();
  let timeout = setTimeout(() => {
    let reason = new Error(message);
    reason.name = "TimeoutError", controller.abort(reason);
  }, timeoutMs);
  try {
    return await withAbortSignal(controller.signal, () => request(controller.signal));
  } finally {
    clearTimeout(timeout), parentSignal?.removeEventListener("abort", onAbort);
  }
}
async function withAbortSignal(signal, action) {
  if (signal.aborted) throw new ServerConnectionError(signal.reason);
  let onAbort, aborted = new Promise((_, reject) => {
    onAbort = () => reject(new ServerConnectionError(signal.reason)), signal.addEventListener("abort", onAbort, { once: !0 });
  });
  try {
    let result = await Promise.race([action(), aborted]);
    if (signal.aborted) throw new ServerConnectionError(signal.reason);
    return result;
  } finally {
    signal.removeEventListener("abort", onAbort);
  }
}
function decodeBase64Bytes(value) {
  let binary = globalThis.atob(value), bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1)
    bytes[index] = binary.charCodeAt(index);
  return bytes;
}
async function* serverSentEventData(body, signal) {
  let reader = body.getReader(), onAbort = () => {
    reader.cancel(signal.reason).catch(() => {
    });
  };
  signal.addEventListener("abort", onAbort, { once: !0 });
  let decoder = new TextDecoder(), buffer = "";
  try {
    for (; ; ) {
      let chunk = await withAbortSignal(signal, () => reader.read()).catch((error) => {
        throw error instanceof ServerConnectionError ? error : new ServerConnectionError(error);
      });
      buffer += decoder.decode(chunk.value, { stream: !chunk.done }), buffer = buffer.replace(/\r\n/g, `
`);
      let separator = buffer.indexOf(`

`);
      for (; separator >= 0; ) {
        let frame = buffer.slice(0, separator);
        buffer = buffer.slice(separator + 2);
        let data = frame.split(`
`).filter((line) => line.startsWith("data:")).map((line) => line.slice(5).trimStart()).join(`
`);
        data && (yield data), separator = buffer.indexOf(`

`);
      }
      if (chunk.done) return;
    }
  } finally {
    signal.removeEventListener("abort", onAbort), reader.cancel().catch(() => {
    }), reader.releaseLock();
  }
}
var SolverServerExecutor = class {
  constructor(codec, configuration) {
    this.codec = codec;
    this.nextRequestId = 1;
    this.solver = codec.solver;
    let value = String(configuration.url);
    this.baseUrl = value.endsWith("/") ? value : `${value}/`, this.headers = { ...configuration.headers }, configuration.authToken && (this.headers.Authorization = `Bearer ${configuration.authToken}`);
    let fetchImpl = configuration.fetch ?? globalThis.fetch;
    if (typeof fetchImpl != "function") throw new Error(`${codec.label} server executor requires fetch().`);
    this.fetchImpl = fetchImpl.bind(globalThis), this.statusIntervalMs = configuration.statusIntervalMs ?? DEFAULT_SOLVER_STATUS_INTERVAL_MS;
  }
  execute(request, options) {
    let requestId = this.nextRequestId++, controller = new AbortController(), finished = !1, cancelled = !1, interrupted = !1, abandoned = !1, terminal = !1, controlController = new AbortController(), stopTimeout, stopRequest, terminalReceived = () => {
      terminal = !0, clearTimeout(stopTimeout), stopTimeout = void 0, controlController.abort();
    }, submissionSettled = !1, rejectSubmission, submissionCancelled = new Promise((_, reject) => {
      rejectSubmission = reject;
    }), submission = this.submit(
      requestId,
      request,
      options.resources,
      options.onAbandonedResult ? void 0 : controller.signal
    ).then((accepted) => (submissionSettled = !0, controller.signal.aborted && accepted.jobId !== 0n && this.cancel(requestId, Promise.resolve(accepted), this.codec.solver === "mathopt").catch(() => {
    }), interrupted && !abandoned && !controller.signal.aborted && stop(!1).catch(() => {
    }), accepted), (error) => {
      throw submissionSettled = !0, error;
    }), submitted = options.onAbandonedResult ? submission : Promise.race([submission, submissionCancelled]), abandon = (reason) => {
      abandoned = !0, clearTimeout(stopTimeout), stopTimeout = void 0, rejectSubmission(new ServerConnectionError(reason));
    }, stop = (abort) => {
      if (finished || terminal) return Promise.resolve();
      if (cancelled ||= abort, interrupted ||= !abort, abort && options.onAbandonedResult && !abandoned) {
        let reason2 = new Error(`${this.codec.label} server operation was cancelled.`);
        reason2.name = "AbortError", abandon(reason2);
      }
      if (abandoned) return Promise.resolve();
      if ((submissionSettled || !abort) && stopTimeout === void 0 && (stopTimeout = setTimeout(() => {
        let reason2 = new Error(`${this.codec.label} server ${cancelled ? "cancellation" : "interruption"} did not settle within 30 seconds.`);
        if (reason2.name = cancelled ? "AbortError" : "TimeoutError", options.onAbandonedResult) {
          abandon(reason2);
          return;
        }
        controller.abort(reason2), controlController.abort(reason2);
      }, JOB_STOP_TIMEOUT_MS)), submissionSettled)
        return stopRequest || (stopRequest = this.cancel(requestId, submission, this.codec.solver === "mathopt" || !abort, controlController.signal).catch((error) => {
          if (!terminal) throw error;
        })), stopRequest;
      if (!abort) return Promise.resolve();
      let reason = new Error(`${this.codec.label} server submission was cancelled.`);
      return reason.name = "AbortError", rejectSubmission(new ServerConnectionError(reason)), controller.abort(reason), Promise.resolve();
    }, running = this.run(
      requestId,
      submitted,
      { ...options, onEvent: (event) => abandoned ? void 0 : options.onEvent(event) },
      controller.signal,
      terminalReceived
    ).then(async (result) => (abandoned && await options.onAbandonedResult(this.codec.encodeResult(result)), result)).finally(() => {
      finished = !0, terminalReceived();
    });
    return {
      requestId,
      result: options.onAbandonedResult ? Promise.race([running, submissionCancelled]).catch(async (error) => {
        throw abandoned && await options.onEvent(createSolverFailureEvent(
          this.solver,
          requestId,
          error.message,
          error.name === "TimeoutError" ? SolverFailureKind2.TIMEOUT : SolverFailureKind2.CANCELLED,
          error.stack ?? "",
          error.name === "TimeoutError"
        )), error;
      }) : running,
      cancel: () => stop(!0),
      interrupt: this.codec.solver === "mathopt" || this.codec.solver === "cp-sat" ? () => stop(!1) : void 0
    };
  }
  async load() {
    let response = await this.fetch(new URL("healthz", this.baseUrl), { headers: this.headers });
    if (!response.ok)
      throw new Error(`${this.codec.label} server health check failed (${response.status} ${response.statusText}).`);
  }
  terminate(_reason) {
  }
  async fetch(input, init, acceptLateSubmission = !1) {
    try {
      if (init?.signal?.aborted) throw new ServerConnectionError(init.signal.reason);
      let response = await this.fetchImpl(input, init);
      if (init?.signal?.aborted && !acceptLateSubmission)
        throw response.body?.cancel(init.signal.reason).catch(() => {
        }), new ServerConnectionError(init.signal.reason);
      return response;
    } catch (error) {
      throw error instanceof ServerConnectionError ? error : new ServerConnectionError(error);
    }
  }
  async submit(requestId, request, resources, signal) {
    let bytes = encodeSolverBridgeRequest({
      requestId,
      solver: this.solver,
      payload: this.codec.encodeRequest(request),
      resources
    }), response = await this.fetch(new URL("jobs", this.baseUrl), {
      method: "POST",
      headers: { accept: PROTOBUF_CONTENT_TYPE, "content-type": PROTOBUF_CONTENT_TYPE, ...this.headers },
      body: bytesBody(bytes),
      signal
    }, !0);
    return response.ok || await this.throwHttpError("submission", response), decodeSolverBridgeResponse(new Uint8Array(await response.arrayBuffer()));
  }
  async run(requestId, submitted, options, signal, terminalReceived) {
    try {
      return await withAbortSignal(signal, async () => {
        let accepted = await submitted, immediate = await this.handleResponse(accepted, options, signal, terminalReceived);
        if (immediate !== null) return immediate;
        if (accepted.jobId === 0n) throw new Error(`${this.codec.label} server did not return a job id.`);
        if (options.onCallback) return await this.pollResult(accepted.jobId, accepted.sequenceId, options, signal, terminalReceived);
        let streamed = await this.streamResult(accepted.jobId, accepted.sequenceId, options, signal, terminalReceived);
        return streamed.complete ? streamed.result : await this.pollResult(accepted.jobId, streamed.sequenceId, options, signal, terminalReceived);
      });
    } catch (error) {
      if (error instanceof ServerHttpError && error.status === 410 && !options.onAbandonedResult && this.cancel(requestId, submitted).catch(() => {
      }), error instanceof CallbackTransportError && (this.cancel(requestId, submitted).catch(() => {
      }), error = error.cause), error instanceof RemoteSolverError)
        throw error.emitted || await options.onEvent({ type: "failure", failure: error.failure }), error;
      let kind = SolverFailureKind2.EXECUTOR_ERROR, retryable = !1;
      throw error instanceof ServerConnectionError ? (kind = error.name === "TimeoutError" ? SolverFailureKind2.TIMEOUT : error.name === "AbortError" ? SolverFailureKind2.CANCELLED : SolverFailureKind2.SERVER_DISCONNECTED, retryable = kind !== SolverFailureKind2.CANCELLED) : error instanceof ServerHttpError && (error.status === 401 || error.status === 403 ? kind = SolverFailureKind2.UNAUTHENTICATED : error.status === 408 || error.status === 504 ? kind = SolverFailureKind2.TIMEOUT : error.status === 429 ? kind = SolverFailureKind2.QUEUE_FULL : error.status >= 400 && error.status < 500 && (kind = SolverFailureKind2.INVALID_REQUEST), retryable = error.status === 408 || error.status === 429 || error.status >= 500), await options.onEvent(createSolverFailureEvent(
        this.solver,
        requestId,
        error instanceof Error ? error.message : String(error),
        kind,
        error instanceof Error ? error.stack ?? "" : "",
        retryable
      )), error;
    }
  }
  async streamResult(jobId, initialSequenceId, options, signal, terminalReceived) {
    let sequenceId = initialSequenceId, response;
    try {
      response = await this.fetch(
        new URL(`jobs/${jobId}/stream?after=${initialSequenceId}`, this.baseUrl),
        { headers: { accept: EVENT_STREAM_CONTENT_TYPE, ...this.headers }, signal }
      );
    } catch (error) {
      if (signal.aborted) throw error;
      return { complete: !1, sequenceId };
    }
    if (response.status === 404 || response.status === JOB_STREAM_NOT_READY_STATUS || response.status === 503)
      return response.body?.cancel().catch(() => {
      }), { complete: !1, sequenceId };
    if (response.ok || await this.throwHttpError("event stream", response), !response.headers.get("content-type")?.includes(EVENT_STREAM_CONTENT_TYPE) || !response.body)
      return { complete: !1, sequenceId };
    try {
      for await (let data of serverSentEventData(response.body, signal)) {
        let outer = decodeSolverBridgeResponse(decodeBase64Bytes(data));
        outer.sequenceId > sequenceId && (sequenceId = outer.sequenceId);
        let terminal = outer.payload.case === "resultPayload" || outer.payload.case === "failure";
        try {
          let result = await this.handleResponse(outer, options, signal, terminalReceived);
          if (result !== null) return { complete: !0, result };
        } finally {
          terminal && await this.release(jobId);
        }
      }
    } catch (error) {
      if (error instanceof ServerConnectionError && !signal.aborted) return { complete: !1, sequenceId };
      throw error;
    }
    return { complete: !1, sequenceId };
  }
  async pollResult(jobId, initialSequenceId, options, signal, terminalReceived) {
    let sequenceId = initialSequenceId, pollIntervalMs = options.onCallback ? Math.min(this.statusIntervalMs, CALLBACK_POLL_INTERVAL_MS) : this.statusIntervalMs, pollImmediately = !0;
    for (; ; ) {
      if (pollImmediately || await delay(pollIntervalMs, signal), signal.aborted) throw new ServerConnectionError(signal.reason);
      pollImmediately = !1;
      let eventsResponse = await this.fetch(
        new URL(`jobs/${jobId}/events?after=${sequenceId}`, this.baseUrl),
        { headers: { accept: PROTOBUF_CONTENT_TYPE, ...this.headers }, signal }
      );
      eventsResponse.ok || await this.throwHttpError("events", eventsResponse);
      let eventBytes = new Uint8Array(await eventsResponse.arrayBuffer());
      if (eventBytes.byteLength) {
        let batch = fromBinary(SolverEventBatchSchema, eventBytes);
        for (let outer2 of batch.responses) {
          outer2.sequenceId > sequenceId && (sequenceId = outer2.sequenceId);
          let terminal2 = outer2.payload.case === "resultPayload" || outer2.payload.case === "failure";
          try {
            let result = await this.handleResponse(outer2, options, signal, terminalReceived);
            if (result !== null) return result;
            outer2.payload.case === "callbackRequest" && (pollImmediately = !0);
          } finally {
            terminal2 && await this.release(jobId);
          }
        }
      }
      if (pollImmediately) continue;
      let outer = await this.fetchJob(new URL(`jobs/${jobId}/result`, this.baseUrl), "result", signal);
      if (!outer) continue;
      let terminal = outer.payload.case === "resultPayload" || outer.payload.case === "failure";
      try {
        let result = await this.handleResponse(outer, options, signal, terminalReceived);
        if (result !== null) return result;
      } finally {
        terminal && await this.release(jobId);
      }
    }
  }
  async release(jobId) {
    await withRequestDeadline(JOB_RELEASE_TIMEOUT_MS, "Solver job cleanup timed out.", async (signal) => {
      await (await this.fetch(new URL(`jobs/${jobId}`, this.baseUrl), {
        method: "DELETE",
        headers: this.headers,
        signal
      })).arrayBuffer();
    }).catch(() => {
    });
  }
  async fetchJob(url, operation, signal) {
    let response = await this.fetch(url, {
      headers: { accept: PROTOBUF_CONTENT_TYPE, ...this.headers },
      signal
    });
    if (response.status === JOB_NOT_READY_STATUS) return null;
    response.status !== JOB_ACCEPTED_STATUS && !response.ok && await this.throwHttpError(operation, response);
    let bytes = new Uint8Array(await response.arrayBuffer());
    return bytes.byteLength ? decodeSolverBridgeResponse(bytes) : null;
  }
  async handleResponse(outer, options, signal, terminalReceived) {
    if (signal.aborted) throw new ServerConnectionError(signal.reason);
    if (outer.solver && outer.solver !== this.solver)
      throw new Error(`${this.codec.label} server returned response for solver ${outer.solver}.`);
    switch (outer.payload.case) {
      case "callbackRequest": {
        let request = outer.payload.value;
        if (!options.onCallback) throw new CallbackTransportError(new Error("No solver callback handler registered."));
        let payload = new Uint8Array(), error = "";
        try {
          payload = options.onCallback(request.payload);
        } catch (caught) {
          error = (caught instanceof Error ? caught.message : String(caught)) || "Solver callback failed.";
        }
        let bytes = encodeSolverBridgeCallbackReply(outer.requestId, this.solver, request.callbackId, payload, error);
        try {
          await withRequestDeadline(CALLBACK_REPLY_TIMEOUT_MS, "Solver callback reply timed out.", async (replySignal) => {
            let reply = await this.fetch(new URL(`jobs/${outer.jobId}/callback`, this.baseUrl), {
              method: "POST",
              headers: { "content-type": PROTOBUF_CONTENT_TYPE, ...this.headers },
              body: bytesBody(bytes),
              signal: replySignal
            });
            !reply.ok && reply.status !== 409 && await this.throwHttpError("callback reply", reply), await reply.arrayBuffer();
          }, signal);
        } catch (cause) {
          throw new CallbackTransportError(cause);
        }
        return null;
      }
      case "failure":
        throw terminalReceived(), await options.onEvent({ type: "failure", failure: outer.payload.value }), new RemoteSolverError(outer.payload.value, !0);
      case "status":
        return await options.onEvent({ type: "status", status: outer.payload.value }), null;
      case "eventPayload": {
        let event = this.codec.decodeEvent?.(outer.payload.value);
        return event != null && await options.onEvent(event), null;
      }
      case "resultPayload":
        return terminalReceived(), this.codec.decodeResult(outer.payload.value);
      default:
        return null;
    }
  }
  async cancel(targetRequestId, submitted, nativeInterruption = !1, signal) {
    return withRequestDeadline(JOB_STOP_TIMEOUT_MS, `${this.codec.label} server stop request timed out.`, async (controlSignal) => {
      let accepted = await submitted;
      if (accepted.jobId === 0n) throw new Error(`${this.codec.label} server did not return a job id.`);
      let bytes = (nativeInterruption ? encodeSolverBridgeInterruptRequest : encodeSolverBridgeCancelRequest)(this.nextRequestId++, this.solver, targetRequestId), operation = nativeInterruption ? "interrupt" : "cancel", response = await this.fetch(new URL(`jobs/${accepted.jobId}/${operation}`, this.baseUrl), {
        method: "POST",
        headers: { accept: PROTOBUF_CONTENT_TYPE, "content-type": PROTOBUF_CONTENT_TYPE, ...this.headers },
        body: bytesBody(bytes),
        signal: controlSignal
      });
      response.ok || await this.throwHttpError("cancel", response);
      let responseBytes = new Uint8Array(await response.arrayBuffer());
      if (!responseBytes.byteLength) return;
      let acknowledgement = decodeSolverBridgeResponse(responseBytes);
      if (acknowledgement.payload.case === "failure") throw new RemoteSolverError(acknowledgement.payload.value);
      if (acknowledgement.payload.case !== "interrupted" && acknowledgement.payload.case !== "cancelled" || nativeInterruption !== (acknowledgement.payload.case === "interrupted") || acknowledgement.payload.value.targetRequestId !== targetRequestId)
        throw new Error(`${this.codec.label} server returned an invalid cancellation acknowledgement.`);
    }, signal);
  }
  async throwHttpError(operation, response) {
    if ((response.headers.get("content-type") ?? "").includes(PROTOBUF_CONTENT_TYPE)) {
      let bytes = new Uint8Array(await response.arrayBuffer());
      if (bytes.byteLength) {
        let outer = decodeSolverBridgeResponse(bytes);
        if (outer.payload.case === "failure") throw new RemoteSolverError(outer.payload.value);
      }
    }
    let detail = await response.text().catch(() => "");
    throw new ServerHttpError(
      `${this.codec.label} server job ${operation} failed (${response.status} ${response.statusText}): ${detail}`,
      response.status
    );
  }
};

// javascript/lib/solver_worker.ts
var WORKER_CALLBACK_REPLY_CHUNK_SIZE = 65536, CALLBACK_REPLY_TIMEOUT_MS2 = 3e4;

// javascript/lib/worker_helpers.ts
var ManagedWorker = class {
  constructor(options) {
    this.options = options;
    this.worker = null;
    this.workerPromise = null;
    this.rejectCreation = null;
    this.readyPromise = null;
    this.rejectReady = null;
    this.pendingRequests = /* @__PURE__ */ new Map();
    this.generation = 0;
    this.identity = {};
    this.terminationError = new Error("Worker terminated.");
  }
  get runtimeIdentity() {
    return this.identity;
  }
  get isReady() {
    return this.worker !== null && this.readyPromise !== null && this.rejectReady === null;
  }
  async load() {
    let worker = await this.ensureReady();
    this.pendingRequests.size === 0 && worker.unref?.();
  }
  async post(request, onEvent, transfer, beforePost) {
    let generation = this.generation, worker = await this.ensureReady(generation);
    if (generation !== this.generation) throw this.terminationError;
    try {
      beforePost?.();
    } catch (error) {
      throw this.pendingRequests.size === 0 && worker.unref?.(), error;
    }
    return worker.ref?.(), new Promise((resolve, reject) => {
      let id = this.options.getRequestId(request), pending = { resolve, reject, onEvent, eventChain: Promise.resolve() };
      this.pendingRequests.set(id, pending);
      try {
        worker.postMessage(request, transfer);
      } catch (error) {
        this.pendingRequests.get(id) === pending && this.pendingRequests.delete(id), reject(error), this.pendingRequests.size === 0 && worker.unref?.();
      }
    });
  }
  terminate(reason) {
    let error = reason instanceof Error ? reason : new Error(reason ?? "Worker terminated.");
    this.generation++, this.identity = {}, this.terminationError = error, this.options.onTerminate?.(), this.worker?.terminate(), this.worker = null, this.rejectCreation?.(error), this.rejectCreation = null, this.workerPromise = null, this.rejectReady?.(error), this.rejectReady = null, this.readyPromise = null;
    for (let pending of this.pendingRequests.values())
      pending.reject(error);
    this.pendingRequests.clear();
  }
  async ensureReady(generation = this.generation) {
    let worker = await this.ensureWorker(generation);
    if (generation !== this.generation) throw this.terminationError;
    if (!this.readyPromise)
      throw new Error("Worker ready state unavailable.");
    if (await this.readyPromise, generation !== this.generation) throw this.terminationError;
    return worker;
  }
  async ensureWorker(generation) {
    if (generation !== this.generation) throw this.terminationError;
    if (this.worker) return this.worker;
    if (!this.workerPromise) {
      let cancelled = new Promise((_, reject) => {
        this.rejectCreation = reject;
      });
      cancelled.catch(() => {
      });
      let creating = this.options.createWorker().then((worker2) => {
        if (generation !== this.generation)
          throw worker2.terminate(), this.terminationError;
        return worker2;
      });
      this.workerPromise = Promise.race([creating, cancelled]);
    }
    let loading = this.workerPromise, worker;
    try {
      worker = await loading;
    } catch (error) {
      throw this.workerPromise === loading && (this.workerPromise = null, this.rejectCreation = null), error;
    }
    if (generation !== this.generation)
      throw worker.terminate(), this.terminationError;
    return this.worker === worker || (this.worker = worker, this.workerPromise = null, this.rejectCreation = null, this.readyPromise = new Promise((resolve, reject) => {
      this.rejectReady = reject;
      let handleMessage = (message) => {
        if (generation !== this.generation || this.options.handleMessage?.(message)) return;
        if (this.options.isReady?.(message)) {
          this.rejectReady = null, resolve();
          return;
        }
        let id = this.options.getResponseId(message), pending = id === void 0 ? void 0 : this.pendingRequests.get(id);
        if (this.options.isEvent?.(message)) {
          pending?.onEvent && (pending.eventChain = pending.eventChain.then(() => pending.onEvent?.(message)).catch((error) => {
            this.pendingRequests.get(id) === pending && this.pendingRequests.delete(id), pending.reject(error), this.pendingRequests.size === 0 && worker.unref?.();
          }));
          return;
        }
        if (this.options.isError?.(message)) {
          let error = new Error(this.options.errorMessage?.(message) ?? "Worker request failed.");
          pending ? (pending.reject(error), this.pendingRequests.delete(id), this.pendingRequests.size === 0 && worker.unref?.()) : reject(error);
          return;
        }
        pending && (this.pendingRequests.delete(id), pending.eventChain.then(
          () => {
            pending.resolve(message), this.pendingRequests.size === 0 && worker.unref?.();
          },
          (error) => {
            pending.reject(error), this.pendingRequests.size === 0 && worker.unref?.();
          }
        ));
      }, handleError = (errorLike) => {
        if (generation !== this.generation) return;
        let message = this.options.loadErrorMessage?.(errorLike) ?? defaultLoadErrorMessage(errorLike), error = new Error(message);
        Object.defineProperty(error, "cause", { value: errorLike, configurable: !0, writable: !0 }), this.rejectReady = null, reject(error), this.terminate(error);
      };
      typeof worker.on == "function" ? (worker.on("message", handleMessage), worker.on("error", handleError), worker.on("exit", (code) => {
        generation === this.generation && this.terminate(new Error(`Worker exited unexpectedly with code ${code}.`));
      })) : (worker.onmessage = (event) => handleMessage(event.data), worker.onerror = handleError), this.options.isReady || (this.rejectReady = null, resolve());
    }), this.readyPromise.catch(() => {
    })), worker;
  }
};
function defaultLoadErrorMessage(errorLike) {
  return `Worker failed to load: ${errorLike instanceof Error ? errorLike.message : errorLike.error instanceof Error ? errorLike.error.message : errorLike.message || "The runtime blocked or failed to load the worker module."}`;
}
var SolverWorkerExecutor = class {
  constructor(codec, createWorker, supportsSharedCancellation = !1) {
    this.codec = codec;
    this.supportsSharedCancellation = supportsSharedCancellation;
    this.nextRequestId = 1;
    this.activeJob = null;
    this.cancellation = null;
    this.callbackHandler = null;
    this.callbackReplies = /* @__PURE__ */ new Set();
    this.solver = codec.solver, this.worker = new ManagedWorker({
      createWorker,
      isReady: (bytes) => {
        if (!(bytes instanceof Uint8Array)) return !1;
        let response = decodeSolverBridgeResponse(bytes);
        return response.solver === this.solver && response.payload.case === "ready";
      },
      getRequestId: (bytes) => decodeSolverBridgeRequest(bytes).requestId,
      getResponseId: (bytes) => bytes instanceof Uint8Array ? decodeSolverBridgeResponse(bytes).requestId : void 0,
      isEvent: (bytes) => {
        if (!(bytes instanceof Uint8Array)) return !1;
        let payload = decodeSolverBridgeResponse(bytes).payload.case;
        return payload === "eventPayload" || payload === "status";
      },
      handleMessage: (message) => {
        if (message instanceof Uint8Array) return !1;
        if (message.type === "callback") {
          let control = new Int32Array(message.reply, 0, 3);
          if (Atomics.load(control, 0) !== 0) return !0;
          this.callbackReplies.add(control);
          let failureState = -2;
          try {
            let handler = this.callbackHandler;
            if (!handler?.invoke || handler.requestId !== message.requestId || this.activeJob?.cancelled) throw new Error("No active solver callback handler.");
            let reply;
            try {
              reply = handler.invoke(message.payload);
            } catch (error) {
              throw failureState = -1, error;
            }
            if (!(reply instanceof Uint8Array) || reply.length > 2147483647) throw new Error("Invalid solver callback reply.");
            Atomics.store(control, 2, reply.length), this.sendCallbackReply(control, reply);
          } catch {
            Atomics.compareExchange(control, 0, 0, failureState), Atomics.notify(control, 0), this.callbackReplies.delete(control);
          }
          return !0;
        }
        return this.cancellation = message, !0;
      },
      loadErrorMessage: (error) => defaultLoadErrorMessage(error).replace("Worker", `${codec.label} worker`),
      onTerminate: () => {
        this.stopCallbackReplies(), this.cancellation = null;
      }
    });
  }
  execute(request, options) {
    if (this.activeJob) throw new SolverExecutorBusyError(this.codec.label);
    let requestId = this.nextRequestId++, state2 = {
      cancelled: !1,
      dispatched: !1,
      createdAtMs: BigInt(Date.now()),
      request
    };
    return this.activeJob = state2, this.callbackHandler = { requestId, invoke: options.onCallback }, {
      requestId,
      result: this.run(requestId, request, options, state2).finally(() => {
        this.activeJob === state2 && (this.stopCallbackReplies(), this.activeJob = null, this.callbackHandler = null);
      }),
      cancel: () => this.cancel(requestId, options, state2),
      interrupt: () => this.interrupt(state2)
    };
  }
  async load() {
    await this.worker.load();
  }
  terminate(reason) {
    this.worker.terminate(reason ?? `${this.codec.label} worker executor terminated.`);
  }
  stopCallbackReplies() {
    for (let reply of this.callbackReplies)
      Atomics.store(reply, 0, -2), Atomics.notify(reply, 0);
    this.callbackReplies.clear();
  }
  async sendCallbackReply(control, bytes) {
    try {
      let offset = 0, deadline = Date.now() + CALLBACK_REPLY_TIMEOUT_MS2;
      do {
        for (; Atomics.load(control, 0) === 1; ) {
          if (Date.now() >= deadline) {
            Atomics.store(control, 0, -2), Atomics.notify(control, 0);
            return;
          }
          await new Promise((resolve) => setTimeout(resolve, 0));
        }
        if (Atomics.load(control, 0) !== 0) return;
        let count = Math.min(WORKER_CALLBACK_REPLY_CHUNK_SIZE, bytes.length - offset);
        new Uint8Array(control.buffer, 12, count).set(bytes.subarray(offset, offset + count)), Atomics.store(control, 1, count), Atomics.compareExchange(control, 0, 0, 1), Atomics.notify(control, 0), offset += count, deadline = Date.now() + CALLBACK_REPLY_TIMEOUT_MS2;
      } while (offset < bytes.length);
    } finally {
      this.callbackReplies.delete(control);
    }
  }
  async run(requestId, request, options, state2) {
    let bytes = encodeSolverBridgeRequest({
      requestId,
      solver: this.solver,
      payload: this.codec.encodeRequest(request)
    }), failureHandled = !1;
    try {
      let resultBytes = await this.worker.post(bytes, async (eventBytes) => {
        if (!(eventBytes instanceof Uint8Array)) return;
        let outer2 = decodeSolverBridgeResponse(eventBytes);
        if (outer2.payload.case === "status")
          await options.onEvent({ type: "status", status: outer2.payload.value });
        else if (outer2.payload.case === "eventPayload") {
          let event = this.codec.decodeEvent?.(outer2.payload.value);
          event != null && await options.onEvent(event);
        }
      }, [bytes.buffer], () => {
        if (options.onDispatch?.(this.worker.runtimeIdentity), this.cancellation && Atomics.store(
          new Uint8Array(this.cancellation.memory),
          this.cancellation.byteOffset,
          0
        ), state2.cancelled) throw state2.error;
        state2.dispatched = !0;
      });
      if (this.stopCallbackReplies(), !(resultBytes instanceof Uint8Array))
        throw new Error(`${this.codec.label} worker returned an invalid message.`);
      if (state2.cancelled) throw state2.error;
      let outer = decodeSolverBridgeResponse(resultBytes);
      if (outer.payload.case === "failure") {
        failureHandled = !0, await options.onEvent({ type: "failure", failure: outer.payload.value });
        let error = new Error(outer.payload.value.message);
        throw outer.payload.value.trace && (error.stack = outer.payload.value.trace), error;
      }
      if (outer.payload.case !== "resultPayload")
        throw new Error(
          `${this.codec.label} worker returned unexpected response: ${outer.payload.case ?? "empty"}`
        );
      return this.codec.decodeResult(outer.payload.value);
    } catch (error) {
      throw this.stopCallbackReplies(), state2.cancelled ? (await options.onEvent(createSolverJobStatusEvent(
        this.solver,
        requestId,
        SolverJobState2.CANCELLED,
        state2.createdAtMs
      )), state2.error ?? error) : (failureHandled || await options.onEvent(createSolverFailureEvent(
        this.solver,
        requestId,
        error instanceof Error ? error.message : String(error),
        SolverFailureKind2.WORKER_CRASH,
        error instanceof Error ? error.stack ?? "" : "",
        !0
      )), error);
    }
  }
  async interrupt(state2) {
    if (this.activeJob !== state2) return;
    if (!(typeof this.supportsSharedCancellation == "function" ? this.supportsSharedCancellation(state2.request) : this.supportsSharedCancellation)) throw new Error(`${this.codec.label} worker does not support native interruption.`);
    if (await this.worker.load(), !this.cancellation) throw new Error(`${this.codec.label} worker did not provide an interruption signal.`);
    Atomics.store(new Uint8Array(this.cancellation.memory), this.cancellation.byteOffset, 1);
  }
  async cancel(targetRequestId, options, state2) {
    if (this.activeJob !== state2 || state2.cancelled) return;
    if (!state2.dispatched) {
      state2.cancelled = !0, state2.error = new SolverJobCancelledError(this.codec.label, targetRequestId), this.worker.isReady || this.worker.terminate(state2.error);
      return;
    }
    if (this.codec.solver === "mathopt") return this.interrupt(state2);
    if (this.codec.solver === "mp-solver" && ["sessionCreate", "sessionRun", "sessionClose"].includes(state2.request.type ?? "")) {
      (typeof this.supportsSharedCancellation == "function" ? this.supportsSharedCancellation(state2.request) : this.supportsSharedCancellation) && await this.interrupt(state2);
      return;
    }
    if (state2.cancelled = !0, state2.error = new SolverJobCancelledError(this.codec.label, targetRequestId), await options.onEvent(createSolverJobStatusEvent(
      this.solver,
      targetRequestId,
      SolverJobState2.CANCELLING,
      state2.createdAtMs
    )), !(typeof this.supportsSharedCancellation == "function" ? this.supportsSharedCancellation(state2.request) : this.supportsSharedCancellation) || isSingleThreadedBrowser() && !this.cancellation) {
      this.worker.terminate(state2.error);
      return;
    }
    if (await this.worker.load(), !this.cancellation)
      throw new Error(`${this.codec.label} worker did not provide a cancellation signal.`);
    Atomics.store(
      new Uint8Array(this.cancellation.memory),
      this.cancellation.byteOffset,
      1
    );
  }
};

// javascript/lib/generated/cp_sat_schemas.ts
var cpModelProtoSchema = `// Copyright 2010-2025 Google LLC
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Proto describing a general Constraint Programming (CP) problem.

syntax = "proto3";

package operations_research.sat;

option csharp_namespace = "Google.OrTools.Sat";
option go_package = "github.com/google/or-tools/ortools/sat/proto/cpmodel";
option java_package = "com.google.ortools.sat";
option java_multiple_files = true;
option java_outer_classname = "CpModelProtobuf";

// An integer variable.
//
// It will be referred to by an int32 corresponding to its index in a
// CpModelProto variables field.
//
// Depending on the context, a reference to a variable whose domain is in [0, 1]
// can also be seen as a Boolean that will be true if the variable value is 1
// and false if it is 0. When used in this context, the field name will always
// contain the word "literal".
//
// Negative reference (advanced usage): to simplify the creation of a model and
// for efficiency reasons, all the "literal" or "variable" fields can also
// contain a negative index. A negative index i will refer to the negation of
// the integer variable at index -i -1 or to NOT the literal at the same index.
//
// Ex: A variable index 4 will refer to the integer variable model.variables(4)
// and an index of -5 will refer to the negation of the same variable. A literal
// index 4 will refer to the logical fact that model.variable(4) == 1 and a
// literal index of -5 will refer to the logical fact model.variable(4) == 0.
message IntegerVariableProto {
  // For debug/logging only. Can be empty.
  string name = 1;

  // The variable domain given as a sorted list of n disjoint intervals
  // [min, max] and encoded as [min_0, max_0,  ..., min_{n-1}, max_{n-1}].
  //
  // The most common example being just [min, max].
  // If min == max, then this is a constant variable.
  //
  // We have:
  //  - domain_size() is always even.
  //  - min == domain.front();
  //  - max == domain.back();
  //  - for all i < n   :      min_i <= max_i
  //  - for all i < n-1 :  max_i + 1 < min_{i+1}.
  //
  // Note that we check at validation that a variable domain is small enough so
  // that we don't run into integer overflow in our algorithms. Because of that,
  // you cannot just have "unbounded" variable like [0, kint64max] and should
  // try to specify tighter domains.
  repeated int64 domain = 2;
}

// Argument of the constraints of the form OP(literals).
message BoolArgumentProto {
  repeated int32 literals = 1;
}

// Some constraints supports linear expression instead of just using a reference
// to a variable. This is especially useful during presolve to reduce the model
// size.
message LinearExpressionProto {
  repeated int32 vars = 1;
  repeated int64 coeffs = 2;
  int64 offset = 3;
}

message LinearArgumentProto {
  LinearExpressionProto target = 1;
  repeated LinearExpressionProto exprs = 2;
}

// All expressions must take different values.
message AllDifferentConstraintProto {
  repeated LinearExpressionProto exprs = 1;
}

// The linear sum vars[i] * coeffs[i] must fall in the given domain. The domain
// has the same format as the one in IntegerVariableProto.
//
// Note that the validation code currently checks using the domain of the
// involved variables that the sum can always be computed without integer
// overflow and throws an error otherwise.
message LinearConstraintProto {
  repeated int32 vars = 1;
  repeated int64 coeffs = 2;  // Same size as vars.
  repeated int64 domain = 3;
}

// The constraint linear_target = exprs[linear_index].
// This enforces that index takes one of the value in [0, vars_size()).
message ElementConstraintProto {
  int32 index = 1;          // Legacy field.
  int32 target = 2;         // Legacy field.
  repeated int32 vars = 3;  // Legacy field.
  LinearExpressionProto linear_index = 4;
  LinearExpressionProto linear_target = 5;
  repeated LinearExpressionProto exprs = 6;
}

// This is not really a constraint. It is there so it can be referred by other
// constraints using this "interval" concept.
//
// IMPORTANT: For now, this constraint do not enforce any relations on the
// components, and it is up to the client to add in the model:
// - enforcement => start + size == end.
// - enforcement => size >= 0  // Only needed if size is not already >= 0.
message IntervalConstraintProto {
  LinearExpressionProto start = 4;
  LinearExpressionProto end = 5;
  LinearExpressionProto size = 6;
}

// All the intervals (index of IntervalConstraintProto) must be disjoint. More
// formally, there must exist a sequence so that for each consecutive intervals,
// we have end_i <= start_{i+1}. In particular, intervals of size zero do matter
// for this constraint. This is also known as a disjunctive constraint in
// scheduling.
message NoOverlapConstraintProto {
  repeated int32 intervals = 1;
}

// The boxes defined by [start_x, end_x) * [start_y, end_y) cannot overlap.
// Furthermore, one box is optional if at least one of the x or y interval is
// optional.
//
// Note that the case of boxes of size zero is special. The following cases
// violate the constraint:
//   - a point box inside a box with a non zero area
//   - a line box overlapping a box with a non zero area
//   - one vertical line box crossing an horizontal line box.
message NoOverlap2DConstraintProto {
  repeated int32 x_intervals = 1;
  repeated int32 y_intervals = 2;  // Same size as x_intervals.
}

// The sum of the demands of the intervals at each interval point cannot exceed
// a capacity. Note that intervals are interpreted as [start, end) and as
// such intervals like [2,3) and [3,4) do not overlap for the point of view of
// this constraint. Moreover, intervals of size zero are ignored.
//
// All demands must not contain any negative value in their domains. This is
// checked at validation. Even if there are no intervals, this constraint
// implicit enforces capacity >= 0. In other words, a negative capacity is
// considered valid but always infeasible.
message CumulativeConstraintProto {
  LinearExpressionProto capacity = 1;
  repeated int32 intervals = 2;
  repeated LinearExpressionProto demands = 3;  // Same size as intervals.
}

// Maintain a reservoir level within bounds. The water level starts at 0, and at
// any time, it must be within [min_level, max_level].
//
// If the variable active_literals[i] is true, and if the expression
// time_exprs[i] is assigned a value t, then the current level changes by
// level_changes[i] at the time t. Therefore, at any time t:
//
// sum(level_changes[i] * active_literals[i] if time_exprs[i] <= t)
//   in [min_level, max_level]
//
// Note that min level must be <= 0, and the max level must be >= 0. Please use
// fixed level_changes to simulate initial state.
//
// The array of boolean variables 'actives', if defined, indicates which actions
// are actually performed. If this array is not defined, then it is assumed that
// all actions will be performed.
message ReservoirConstraintProto {
  int64 min_level = 1;
  int64 max_level = 2;
  repeated LinearExpressionProto time_exprs = 3;
  repeated LinearExpressionProto level_changes = 6;
  repeated int32 active_literals = 5;
  reserved 4;
}

// The circuit constraint is defined on a graph where the arc presence are
// controlled by literals. Each arc is given by an index in the
// tails/heads/literals lists that must have the same size.
//
// For now, we ignore node indices with no incident arc. All the other nodes
// must have exactly one incoming and one outgoing selected arc (i.e. literal at
// true). All the selected arcs that are not self-loops must form a single
// circuit. Note that multi-arcs are allowed, but only one of them will be true
// at the same time. Multi-self loop are disallowed though.
message CircuitConstraintProto {
  repeated int32 tails = 3;
  repeated int32 heads = 4;
  repeated int32 literals = 5;
}

// The "VRP" (Vehicle Routing Problem) constraint.
//
// The direct graph where arc #i (from tails[i] to head[i]) is present iff
// literals[i] is true must satisfy this set of properties:
// - #incoming arcs == 1 except for node 0.
// - #outgoing arcs == 1 except for node 0.
// - for node zero, #incoming arcs == #outgoing arcs.
// - There are no duplicate arcs.
// - Self-arcs are allowed except for node 0.
// - There is no cycle in this graph, except through node 0.
//
// Note: Currently this constraint expects all the nodes in [0, num_nodes) to
// have at least one incident arc. The model will be considered invalid if it
// is not the case. You can add self-arc fixed to one to ignore some nodes if
// needed.
//
// TODO(user): It is probably possible to generalize this constraint to a
// no-cycle in a general graph, or a no-cycle with sum incoming <= 1 and sum
// outgoing <= 1 (more efficient implementation). On the other hand, having this
// specific constraint allow us to add specific "cuts" to a VRP problem.
message RoutesConstraintProto {
  repeated int32 tails = 1;
  repeated int32 heads = 2;
  repeated int32 literals = 3;

  // DEPRECATED. These fields are no longer used. The solver ignores them.
  repeated int32 demands = 4;
  int64 capacity = 5;

  // A set of linear expressions associated with the nodes.
  message NodeExpressions {
    // The i-th element is the linear expression associated with the i-th node.
    repeated LinearExpressionProto exprs = 1;
  }

  // Expressions associated with the nodes of the graph, such as the load of the
  // vehicle arriving at a node, or the time at which a vehicle arrives at a
  // node. Expressions with the same "dimension" (such as "load" or "time") must
  // be listed together.
  // This field is optional. If it is set, the linear constraints of size 1 or 2
  // between the variables in these expressions will be used to derive cuts for
  // this constraint. If it is not set, the solver will try to automatically
  // derive it, from the linear constraints of size 1 or 2 in the model (this
  // can fail in complex cases).
  repeated NodeExpressions dimensions = 6;
}

// The values of the n-tuple formed by the given expression can only be one of
// the listed n-tuples in values. The n-tuples are encoded in a flattened way:
//     [tuple0_v0, tuple0_v1, ..., tuple0_v{n-1}, tuple1_v0, ...].
// Corner cases:
//  - If all \`vars\`, \`values\` and \`exprs\` are empty, the constraint is trivially
//    true, irrespective of the value of \`negated\`.
//  - If \`values\` is empty but either vars or exprs is not, the constraint is
//    trivially false if \`negated\` is false, and trivially true if \`negated\` is
//    true.
//  - If \`vars\` and \`exprs\` are empty but \`values\` is not, the model is invalid.
message TableConstraintProto {
  repeated int32 vars = 1;  // Legacy field.
  repeated int64 values = 2;
  repeated LinearExpressionProto exprs = 4;

  // If true, the meaning is "negated", that is we forbid any of the given
  // tuple from a feasible assignment.
  bool negated = 3;
}

// The two arrays of variable each represent a function, the second is the
// inverse of the first: f_direct[i] == j <=> f_inverse[j] == i.
message InverseConstraintProto {
  repeated int32 f_direct = 1;
  repeated int32 f_inverse = 2;
}

// This constraint forces a sequence of expressions to be accepted by an
// automaton.
message AutomatonConstraintProto {
  // A state is identified by a non-negative number. It is preferable to keep
  // all the states dense in says [0, num_states). The automaton starts at
  // starting_state and must finish in any of the final states.
  int64 starting_state = 2;
  repeated int64 final_states = 3;

  // List of transitions (all 3 vectors have the same size). Both tail and head
  // are states, label is any variable value. No two outgoing transitions from
  // the same state can have the same label.
  repeated int64 transition_tail = 4;
  repeated int64 transition_head = 5;
  repeated int64 transition_label = 6;

  // Legacy field.
  repeated int32 vars = 7;
  // The sequence of expressions. The automaton is ran for exprs_size() "steps"
  // and the value of exprs[i] corresponds to the transition label at step i.
  repeated LinearExpressionProto exprs = 8;
}

// A list of variables, without any semantics.
message ListOfVariablesProto {
  repeated int32 vars = 1;
}

// Next id: 31
message ConstraintProto {
  // For debug/logging only. Can be empty.
  string name = 1;

  // The constraint will be enforced iff all literals listed here are true. If
  // this is empty, then the constraint will always be enforced. An enforced
  // constraint must be satisfied, and an un-enforced one will simply be
  // ignored.
  //
  // This is also called half-reification. To have an equivalence between a
  // literal and a constraint (full reification), one must add both a constraint
  // (controlled by a literal l) and its negation (controlled by the negation of
  // l).
  //
  // Important: as of September 2025, some constraints might be less efficient
  // with enforcement than without: circuit, routes, no_overlap, no_overlap_2d,
  // and cumulative. If performance is not great, consider using a model without
  // these constraints enforced.
  repeated int32 enforcement_literal = 2;

  // The actual constraint with its arguments.
  oneof constraint {
    // The bool_or constraint forces at least one literal to be true.
    BoolArgumentProto bool_or = 3;

    // The bool_and constraint forces all of the literals to be true.
    //
    // This is a "redundant" constraint in the sense that this can easily be
    // encoded with many bool_or or at_most_one. It is just more space efficient
    // and handled slightly differently internally.
    BoolArgumentProto bool_and = 4;

    // The at_most_one constraint enforces that no more than one literal is
    // true at the same time.
    //
    // Note that an at most one constraint of length n could be encoded with n
    // bool_and constraint with n-1 term on the right hand side. So in a sense,
    // this constraint contribute directly to the "implication-graph" or the
    // 2-SAT part of the model.
    BoolArgumentProto at_most_one = 26;

    // The exactly_one constraint force exactly one literal to true and no more.
    //
    // Anytime a bool_or (it could have been called at_least_one) is included
    // into an at_most_one, then the bool_or is actually an exactly one
    // constraint, and the extra literal in the at_most_one can be set to false.
    // So in this sense, this constraint is not really needed. it is just here
    // for a better description of the problem structure and to facilitate some
    // algorithm.
    BoolArgumentProto exactly_one = 29;

    // The bool_xor constraint forces an odd number of the literals to be true.
    BoolArgumentProto bool_xor = 5;

    // The int_div constraint forces the target to equal exprs[0] / exprs[1].
    // The division is "rounded" towards zero, so we can have for instance
    // (2 = 12 / 5) or (-3 = -10 / 3). If you only want exact integer division,
    // then you should use instead of t = a / b, the int_prod constraint
    // a = b * t.
    //
    // If 0 belongs to the domain of exprs[1], then the model is deemed invalid.
    LinearArgumentProto int_div = 7;

    // The int_mod constraint forces the target to equal exprs[0] % exprs[1].
    // The domain of exprs[1] must be strictly positive. The sign of the target
    // is the same as the sign of exprs[0].
    LinearArgumentProto int_mod = 8;

    // The int_prod constraint forces the target to equal the product of all
    // variables. By convention, because we can just remove term equal to one,
    // the empty product forces the target to be one.
    //
    // Note that the solver checks for potential integer overflow. So the
    // product of the maximum absolute value of all the terms (using the initial
    // domain) should fit on an int64. Otherwise the model will be declared
    // invalid.
    LinearArgumentProto int_prod = 11;

    // The lin_max constraint forces the target to equal the maximum of all
    // linear expressions.
    // Note that this can model a minimum simply by negating all expressions.
    LinearArgumentProto lin_max = 27;

    // The linear constraint enforces a linear inequality among the variables,
    // such as 0 <= x + 2y <= 10.
    LinearConstraintProto linear = 12;

    // The all_diff constraint forces all variables to take different values.
    AllDifferentConstraintProto all_diff = 13;

    // The element constraint forces the variable with the given index
    // to be equal to the target.
    ElementConstraintProto element = 14;

    // The circuit constraint takes a graph and forces the arcs present
    // (with arc presence indicated by a literal) to form a unique cycle.
    CircuitConstraintProto circuit = 15;

    // The routes constraint implements the vehicle routing problem.
    RoutesConstraintProto routes = 23;

    // The table constraint enforces what values a tuple of variables may
    // take.
    TableConstraintProto table = 16;

    // The automaton constraint forces a sequence of variables to be accepted
    // by an automaton.
    AutomatonConstraintProto automaton = 17;

    // The inverse constraint forces two arrays to be inverses of each other:
    // the values of one are the indices of the other, and vice versa.
    InverseConstraintProto inverse = 18;

    // The reservoir constraint forces the sum of a set of active demands
    // to always be between a specified minimum and maximum value during
    // specific times.
    ReservoirConstraintProto reservoir = 24;

    // Constraints on intervals.
    //
    // The first constraint defines what an "interval" is and the other
    // constraints use references to it. All the intervals that have an
    // enforcement_literal set to false are ignored by these constraints.
    //
    // TODO(user): Explain what happen for intervals of size zero. Some
    // constraints ignore them; others do take them into account.

    // The interval constraint takes a start, end, and size, and forces
    // start + size == end.
    IntervalConstraintProto interval = 19;

    // The no_overlap constraint prevents a set of intervals from
    // overlapping; in scheduling, this is called a disjunctive
    // constraint.
    NoOverlapConstraintProto no_overlap = 20;

    // The no_overlap_2d constraint prevents a set of boxes from overlapping.
    NoOverlap2DConstraintProto no_overlap_2d = 21;

    // The cumulative constraint ensures that for any integer point, the sum
    // of the demands of the intervals containing that point does not exceed
    // the capacity.
    CumulativeConstraintProto cumulative = 22;

    // This constraint is not meant to be used and will be rejected by the
    // solver. It is meant to mark variable when testing the presolve code.
    ListOfVariablesProto dummy_constraint = 30;
  }
}

// Optimization objective.
message CpObjectiveProto {
  // The linear terms of the objective to minimize.
  // For a maximization problem, one can negate all coefficients in the
  // objective and set scaling_factor to -1.
  repeated int32 vars = 1;
  repeated int64 coeffs = 4;

  // The displayed objective is always:
  //   scaling_factor * (sum(coefficients[i] * objective_vars[i]) + offset).
  // This is needed to have a consistent objective after presolve or when
  // scaling a double problem to express it with integers.
  //
  // Note that if scaling_factor is zero, then it is assumed to be 1, so that by
  // default these fields have no effect.
  double offset = 2;
  double scaling_factor = 3;

  // If non-empty, only look for an objective value in the given domain.
  // Note that this does not depend on the offset or scaling factor, it is a
  // domain on the sum of the objective terms only.
  repeated int64 domain = 5;

  // Internal field. Do not set. When we scale a FloatObjectiveProto to a
  // integer version, we set this to true if the scaling was exact (i.e. all
  // original coeff were integer for instance).
  //
  // TODO(user): Put the error bounds we computed instead?
  bool scaling_was_exact = 6;

  // Internal fields to recover a bound on the original integer objective from
  // the presolved one. Basically, initially the integer objective fit on an
  // int64 and is in [Initial_lb, Initial_ub]. During presolve, we might change
  // the linear expression to have a new domain [Presolved_lb, Presolved_ub]
  // that will also always fit on an int64.
  //
  // The two domain will always be linked with an affine transformation between
  // the two of the form:
  //   old = (new + before_offset) * integer_scaling_factor + after_offset.
  // Note that we use both offsets to always be able to do the computation while
  // staying in the int64 domain. In particular, the after_offset will always
  // be in (-integer_scaling_factor, integer_scaling_factor).
  int64 integer_before_offset = 7;
  int64 integer_after_offset = 9;
  int64 integer_scaling_factor = 8;
}

// A linear floating point objective: sum coeffs[i] * vars[i] + offset.
// Note that the variable can only still take integer value.
message FloatObjectiveProto {
  repeated int32 vars = 1;
  repeated double coeffs = 2;
  double offset = 3;

  // The optimization direction. The default is to minimize
  bool maximize = 4;
}

// Define the strategy to follow when the solver needs to take a new decision.
// Note that this strategy is only defined on a subset of variables.
message DecisionStrategyProto {
  // The variables to be considered for the next decision. The order matter and
  // is always used as a tie-breaker after the variable selection strategy
  // criteria defined below.
  repeated int32 variables = 1;

  // If this is set, then the variables field must be empty.
  // We currently only support affine expression.
  //
  // Note that this is needed so that if a variable has an affine
  // representative, we can properly transform a DecisionStrategyProto through
  // presolve.
  repeated LinearExpressionProto exprs = 5;

  // The order in which the variables (resp. affine expression) above should be
  // considered. Note that only variables that are not already fixed are
  // considered.
  //
  // TODO(user): extend as needed.
  enum VariableSelectionStrategy {
    CHOOSE_FIRST = 0;
    CHOOSE_LOWEST_MIN = 1;
    CHOOSE_HIGHEST_MAX = 2;
    CHOOSE_MIN_DOMAIN_SIZE = 3;
    CHOOSE_MAX_DOMAIN_SIZE = 4;
  }
  VariableSelectionStrategy variable_selection_strategy = 2;

  // Once a variable (resp. affine expression) has been chosen, this enum
  // describe what decision is taken on its domain.
  //
  // TODO(user): extend as needed.
  enum DomainReductionStrategy {
    SELECT_MIN_VALUE = 0;
    SELECT_MAX_VALUE = 1;
    SELECT_LOWER_HALF = 2;
    SELECT_UPPER_HALF = 3;
    SELECT_MEDIAN_VALUE = 4;
    SELECT_RANDOM_HALF = 5;
  }
  DomainReductionStrategy domain_reduction_strategy = 3;
}

// This message encodes a partial (or full) assignment of the variables of a
// CpModelProto. The variable indices should be unique and valid variable
// indices.
message PartialVariableAssignment {
  repeated int32 vars = 1;
  repeated int64 values = 2;
}

// A permutation of integers encoded as a list of cycles, hence the "sparse"
// format. The image of an element cycle[i] is cycle[(i + 1) % cycle_length].
message SparsePermutationProto {
  // Each cycle is listed one after the other in the support field.
  // The size of each cycle is given (in order) in the cycle_sizes field.
  repeated int32 support = 1;
  repeated int32 cycle_sizes = 2;
}

// A dense matrix of numbers encoded in a flat way, row by row.
// That is matrix[i][j] = entries[i * num_cols + j];
message DenseMatrixProto {
  int32 num_rows = 1;
  int32 num_cols = 2;
  repeated int32 entries = 3;
}

// EXPERIMENTAL. For now, this is meant to be used by the solver and not filled
// by clients.
//
// Hold symmetry information about the set of feasible solutions. If we permute
// the variable values of any feasible solution using one of the permutation
// described here, we should always get another feasible solution.
//
// We usually also enforce that the objective of the new solution is the same.
//
// The group of permutations encoded here is usually computed from the encoding
// of the model, so it is not meant to be a complete representation of the
// feasible solution symmetries, just a valid subgroup.
message SymmetryProto {
  // A list of variable indices permutations that leave the feasible space of
  // solution invariant. Usually, we only encode a set of generators of the
  // group.
  repeated SparsePermutationProto permutations = 1;

  // An orbitope is a special symmetry structure of the solution space. If the
  // variable indices are arranged in a matrix (with no duplicates), then any
  // permutation of the columns will be a valid permutation of the feasible
  // space.
  //
  // This arise quite often. The typical example is a graph coloring problem
  // where for each node i, you have j booleans to indicate its color. If the
  // variables color_of_i_is_j are arranged in a matrix[i][j], then any columns
  // permutations leave the problem invariant.
  repeated DenseMatrixProto orbitopes = 2;
}

// A constraint programming problem.
message CpModelProto {
  // For debug/logging only. Can be empty.
  string name = 1;

  // The associated Protos should be referred by their index in these fields.
  repeated IntegerVariableProto variables = 2;
  repeated ConstraintProto constraints = 3;

  // The objective to minimize. Can be empty for pure decision problems.
  CpObjectiveProto objective = 4;

  // Advanced usage.
  // It is invalid to have both an objective and a floating point objective.
  //
  // The objective of the model, in floating point format. The solver will
  // automatically scale this to integer during expansion and thus convert it to
  // a normal CpObjectiveProto. See the mip* parameters to control how this is
  // scaled. In most situation the precision will be good enough, but you can
  // see the logs to see what are the precision guaranteed when this is
  // converted to a fixed point representation.
  //
  // Note that even if the precision is bad, the returned objective_value and
  // best_objective_bound will be computed correctly. So at the end of the solve
  // you can check the gap if you only want precise optimal.
  FloatObjectiveProto floating_point_objective = 9;

  // Defines the strategy that the solver should follow when the
  // search_branching parameter is set to FIXED_SEARCH. Note that this strategy
  // is also used as a heuristic when we are not in fixed search.
  //
  // Advanced Usage: if not all variables appears and the parameter
  // "instantiate_all_variables" is set to false, then the solver will not try
  // to instantiate the variables that do not appear. Thus, at the end of the
  // search, not all variables may be fixed. Currently, we will set them to
  // their lower bound in the solution.
  repeated DecisionStrategyProto search_strategy = 5;

  // Solution hint.
  //
  // If a feasible or almost-feasible solution to the problem is already known,
  // it may be helpful to pass it to the solver so that it can be used. The
  // solver will try to use this information to create its initial feasible
  // solution.
  //
  // Note that it may not always be faster to give a hint like this to the
  // solver. There is also no guarantee that the solver will use this hint or
  // try to return a solution "close" to this assignment in case of multiple
  // optimal solutions.
  PartialVariableAssignment solution_hint = 6;

  // A list of literals. The model will be solved assuming all these literals
  // are true. Compared to just fixing the domain of these literals, using this
  // mechanism is slower but allows in case the model is INFEASIBLE to get a
  // potentially small subset of them that can be used to explain the
  // infeasibility.
  //
  // Think (IIS), except when you are only concerned by the provided
  // assumptions. This is powerful as it allows to group a set of logically
  // related constraint under only one enforcement literal which can potentially
  // give you a good and interpretable explanation for infeasiblity.
  //
  // Such infeasibility explanation will be available in the
  // sufficient_assumptions_for_infeasibility response field.
  repeated int32 assumptions = 7;

  // For now, this is not meant to be filled by a client writing a model, but
  // by our preprocessing step.
  //
  // Information about the symmetries of the feasible solution space.
  // These usually leaves the objective invariant.
  SymmetryProto symmetry = 8;
}

// The status returned by a solver trying to solve a CpModelProto.
enum CpSolverStatus {
  // The status of the model is still unknown. A search limit has been reached
  // before any of the statuses below could be determined.
  UNKNOWN = 0;

  // The given CpModelProto didn't pass the validation step. You can get a
  // detailed error by calling ValidateCpModel(model_proto).
  MODEL_INVALID = 1;

  // A feasible solution has been found. But the search was stopped before we
  // could prove optimality or before we enumerated all solutions of a
  // feasibility problem (if asked).
  FEASIBLE = 2;

  // The problem has been proven infeasible.
  INFEASIBLE = 3;

  // An optimal feasible solution has been found.
  //
  // More generally, this status represent a success. So we also return OPTIMAL
  // if we find a solution for a pure feasibility problem or if a gap limit has
  // been specified and we return a solution within this limit. In the case
  // where we need to return all the feasible solution, this status will only be
  // returned if we enumerated all of them; If we stopped before, we will return
  // FEASIBLE.
  OPTIMAL = 4;
}

// Just a message used to store dense solution.
// This is used by the additional_solutions field.
message CpSolverSolution {
  repeated int64 values = 1;
}

// The response returned by a solver trying to solve a CpModelProto.
//
// Next id: 32
message CpSolverResponse {
  // The status of the solve.
  CpSolverStatus status = 1;

  // A feasible solution to the given problem. Depending on the returned status
  // it may be optimal or just feasible. This is in one-to-one correspondence
  // with a CpModelProto::variables repeated field and list the values of all
  // the variables.
  repeated int64 solution = 2;

  // Only make sense for an optimization problem. The objective value of the
  // returned solution if it is non-empty. If there is no solution, then for a
  // minimization problem, this will be an upper-bound of the objective of any
  // feasible solution, and a lower-bound for a maximization problem.
  double objective_value = 3;

  // Only make sense for an optimization problem. A proven lower-bound on the
  // objective for a minimization problem, or a proven upper-bound for a
  // maximization problem.
  double best_objective_bound = 4;

  // If the parameter fill_additional_solutions_in_response is set, then we
  // copy all the solutions from our internal solution pool here.
  //
  // Note that the one returned in the solution field will likely appear here
  // too. Do not rely on the solutions order as it depends on our internal
  // representation (after postsolve).
  repeated CpSolverSolution additional_solutions = 27;

  // Advanced usage.
  //
  // If the option fill_tightened_domains_in_response is set, then this field
  // will be a copy of the CpModelProto.variables where each domain has been
  // reduced using the information the solver was able to derive. Note that this
  // is only filled with the info derived during a normal search and we do not
  // have any dedicated algorithm to improve it.
  //
  // Warning: if you didn't set keep_all_feasible_solutions_in_presolve, then
  // these domains might exclude valid feasible solution. Otherwise for a
  // feasibility problem, all feasible solution should be there.
  //
  // Warning: For an optimization problem, these will correspond to valid bounds
  // for the problem of finding an improving solution to the best one found so
  // far. It might be better to solve a feasibility version if one just want to
  // explore the feasible region.
  repeated IntegerVariableProto tightened_variables = 21;

  // A subset of the model "assumptions" field. This will only be filled if the
  // status is INFEASIBLE. This subset of assumption will be enough to still get
  // an infeasible problem.
  //
  // This is related to what is called the irreducible inconsistent subsystem or
  // IIS. Except one is only concerned by the provided assumptions. There is
  // also no guarantee that we return an irreducible (aka minimal subset).
  // However, this is based on SAT explanation and there is a good chance it is
  // not too large.
  //
  // If you really want a minimal subset, a possible way to get one is by
  // changing your model to minimize the number of assumptions at false, but
  // this is likely an harder problem to solve.
  //
  // Important: Currently, this is minimized only in single-thread and if the
  // problem is not an optimization problem, otherwise, it will always include
  // all the assumptions.
  //
  // TODO(user): Allows for returning multiple core at once.
  repeated int32 sufficient_assumptions_for_infeasibility = 23;

  // Contains the integer objective optimized internally. This is only filled if
  // the problem had a floating point objective, and on the final response, not
  // the ones given to callbacks.
  CpObjectiveProto integer_objective = 28;

  // Advanced usage.
  //
  // A lower bound on the integer expression of the objective. This is either a
  // bound on the expression in the returned integer_objective or on the integer
  // expression of the original objective if the problem already has an integer
  // objective.
  //
  // TODO(user): This should be renamed integer_objective_lower_bound.
  int64 inner_objective_lower_bound = 29;

  // Some statistics about the solve.
  //
  // Important: in multithread, this correspond the statistics of the first
  // subsolver. Which is usually the one with the user defined parameters. Or
  // the default-search if none are specified.
  int64 num_integers = 30;
  int64 num_booleans = 10;
  int64 num_fixed_booleans = 31;
  int64 num_conflicts = 11;
  int64 num_branches = 12;
  int64 num_binary_propagations = 13;
  int64 num_integer_propagations = 14;
  int64 num_restarts = 24;
  int64 num_lp_iterations = 25;

  // The time counted from the beginning of the Solve() call.
  double wall_time = 15;
  double user_time = 16;
  double deterministic_time = 17;

  // The integral of log(1 + absolute_objective_gap) over time.
  double gap_integral = 22;

  // Additional information about how the solution was found. It also stores
  // model or parameters errors that caused the model to be invalid.
  string solution_info = 20;

  // The solve log will be filled if the parameter log_to_response is set to
  // true.
  string solve_log = 26;
}
`, satParametersProtoSchema = `// Copyright 2010-2025 Google LLC
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// LINT: LEGACY_NAMES
syntax = "proto2";

package operations_research.sat;

option csharp_namespace = "Google.OrTools.Sat";
option go_package = "github.com/google/or-tools/ortools/sat/proto/satparameters";
option java_package = "com.google.ortools.sat";
option java_multiple_files = true;

// Contains the definitions for all the sat algorithm parameters and their
// default values.
//
// NEXT TAG: 356
message SatParameters {
  // In some context, like in a portfolio of search, it makes sense to name a
  // given parameters set for logging purpose.
  optional string name = 171 [default = ""];

  // ==========================================================================
  // Branching and polarity
  // ==========================================================================

  // Variables without activity (i.e. at the beginning of the search) will be
  // tried in this preferred order.
  enum VariableOrder {
    IN_ORDER = 0;  // As specified by the problem.
    IN_REVERSE_ORDER = 1;
    IN_RANDOM_ORDER = 2;
  }
  optional VariableOrder preferred_variable_order = 1 [default = IN_ORDER];

  // Specifies the initial polarity (true/false) when the solver branches on a
  // variable. This can be modified later by the user, or the phase saving
  // heuristic.
  //
  // Note(user): POLARITY_FALSE is usually a good choice because of the
  // "natural" way to express a linear boolean problem.
  enum Polarity {
    POLARITY_TRUE = 0;
    POLARITY_FALSE = 1;
    POLARITY_RANDOM = 2;
  }
  optional Polarity initial_polarity = 2 [default = POLARITY_FALSE];

  // If this is true, then the polarity of a variable will be the last value it
  // was assigned to, or its default polarity if it was never assigned since the
  // call to ResetDecisionHeuristic().
  //
  // Actually, we use a newer version where we follow the last value in the
  // longest non-conflicting partial assignment in the current phase.
  //
  // This is called 'literal phase saving'. For details see 'A Lightweight
  // Component Caching Scheme for Satisfiability Solvers' K. Pipatsrisawat and
  // A.Darwiche, In 10th International Conference on Theory and Applications of
  // Satisfiability Testing, 2007.
  optional bool use_phase_saving = 44 [default = true];

  // If non-zero, then we change the polarity heuristic after that many number
  // of conflicts in an arithmetically increasing fashion. So x the first time,
  // 2 * x the second time, etc...
  optional int32 polarity_rephase_increment = 168 [default = 1000];

  // If true and we have first solution LS workers, tries in some phase to
  // follow a LS solutions that violates has litle constraints as possible.
  optional bool polarity_exploit_ls_hints = 309 [default = false];

  // The proportion of polarity chosen at random. Note that this take
  // precedence over the phase saving heuristic. This is different from
  // initial_polarity:POLARITY_RANDOM because it will select a new random
  // polarity each time the variable is branched upon instead of selecting one
  // initially and then always taking this choice.
  optional double random_polarity_ratio = 45 [default = 0.0];

  // A number between 0 and 1 that indicates the proportion of branching
  // variables that are selected randomly instead of choosing the first variable
  // from the given variable_ordering strategy.
  optional double random_branches_ratio = 32 [default = 0.0];

  // Whether we use the ERWA (Exponential Recency Weighted Average) heuristic as
  // described in "Learning Rate Based Branching Heuristic for SAT solvers",
  // J.H.Liang, V. Ganesh, P. Poupart, K.Czarnecki, SAT 2016.
  optional bool use_erwa_heuristic = 75 [default = false];

  // The initial value of the variables activity. A non-zero value only make
  // sense when use_erwa_heuristic is true. Experiments with a value of 1e-2
  // together with the ERWA heuristic showed slighthly better result than simply
  // using zero. The idea is that when the "learning rate" of a variable becomes
  // lower than this value, then we prefer to branch on never explored before
  // variables. This is not in the ERWA paper.
  optional double initial_variables_activity = 76 [default = 0.0];

  // When this is true, then the variables that appear in any of the reason of
  // the variables in a conflict have their activity bumped. This is addition to
  // the variables in the conflict, and the one that were used during conflict
  // resolution.
  optional bool also_bump_variables_in_conflict_reasons = 77 [default = false];

  // ==========================================================================
  // Conflict analysis
  // ==========================================================================

  // Do we try to minimize conflicts (greedily) when creating them.
  enum ConflictMinimizationAlgorithm {
    reserved 3;
    NONE = 0;
    SIMPLE = 1;
    RECURSIVE = 2;
  }
  optional ConflictMinimizationAlgorithm minimization_algorithm = 4
      [default = RECURSIVE];

  // Whether to expoit the binary clause to minimize learned clauses further.
  enum BinaryMinizationAlgorithm {
    reserved 2, 3, 4;
    NO_BINARY_MINIMIZATION = 0;
    BINARY_MINIMIZATION_FROM_UIP = 1;
    BINARY_MINIMIZATION_FROM_UIP_AND_DECISIONS = 5;
  }
  optional BinaryMinizationAlgorithm binary_minimization_algorithm = 34
      [default = BINARY_MINIMIZATION_FROM_UIP_AND_DECISIONS];

  // At a really low cost, during the 1-UIP conflict computation, it is easy to
  // detect if some of the involved reasons are subsumed by the current
  // conflict. When this is true, such clauses are detached and later removed
  // from the problem.
  optional bool subsumption_during_conflict_analysis = 56 [default = true];

  // It is possible that "intermediate" clauses during conflict resolution
  // subsumes some of the clauses that propagated. This is quite cheap to detect
  // and result in more subsumption/strengthening of clauses.
  optional bool extra_subsumption_during_conflict_analysis = 351
      [default = true];

  // Try even more subsumption options during conflict analysis.
  optional bool decision_subsumption_during_conflict_analysis = 353
      [default = true];

  // If >=0, each time we have a conflict, we try to subsume the last n learned
  // clause with it.
  optional int32 eagerly_subsume_last_n_conflicts = 343 [default = 4];

  // If we remove clause that we now are "implied" by others. Note that this
  // might not always be good as we might loose some propagation power.
  optional bool subsume_during_vivification = 355 [default = true];

  // If true, try to backtrack as little as possible on conflict and re-imply
  // the clauses later.
  // This means we discard less propagation than traditional backjumping, but
  // requites additional bookkeeping to handle reimplication.
  // See: https://doi.org/10.1007/978-3-319-94144-8_7
  optional bool use_chronological_backtracking = 330 [default = false];

  // If chronological backtracking is enabled, this is the maximum number of
  // levels we will backjump over, otherwise we will backtrack.
  optional int32 max_backjump_levels = 331 [default = 50];

  // If chronological backtracking is enabled, this is the minimum number of
  // conflicts before we will consider backjumping.
  optional int32 chronological_backtrack_min_conflicts = 332 [default = 1000];

  // ==========================================================================
  // Clause database management
  // ==========================================================================

  // Trigger a cleanup when this number of "deletable" clauses is learned.
  optional int32 clause_cleanup_period = 11 [default = 10000];

  // Increase clause_cleanup_period by this amount after each cleanup.
  optional int32 clause_cleanup_period_increment = 337 [default = 0];

  // During a cleanup, we will always keep that number of "deletable" clauses.
  // Note that this doesn't include the "protected" clauses.
  optional int32 clause_cleanup_target = 13 [default = 0];

  // During a cleanup, if clause_cleanup_target is 0, we will delete the
  // clause_cleanup_ratio of "deletable" clauses instead of aiming for a fixed
  // target of clauses to keep.
  optional double clause_cleanup_ratio = 190 [default = 0.5];

  // All the clauses with a LBD (literal blocks distance) lower or equal to this
  // parameters will always be kept.
  //
  // Note that the LBD of a clause that just propagated is 1 + number of
  // different decision levels of its literals. So that the "classic" LBD of a
  // learned conflict is the same as its LBD when we backjump and then propagate
  // it.
  optional int32 clause_cleanup_lbd_bound = 59 [default = 5];

  // All the clause with a LBD lower or equal to this will be kept except if
  // its activity hasn't been bumped in the last 32 cleanup phase. Note that
  // this has no effect if it is <= clause_cleanup_lbd_bound.
  optional int32 clause_cleanup_lbd_tier1 = 349 [default = 0];

  // All the clause with a LBD lower or equal to this will be kept except if its
  // activity hasn't been bumped since the previous cleanup phase. Note that
  // this has no effect if it is <= clause_cleanup_lbd_bound or <=
  // clause_cleanup_lbd_tier1.
  optional int32 clause_cleanup_lbd_tier2 = 350 [default = 0];

  // The clauses that will be kept during a cleanup are the ones that come
  // first under this order. We always keep or exclude ties together.
  enum ClauseOrdering {
    // Order clause by decreasing activity, then by increasing LBD.
    CLAUSE_ACTIVITY = 0;
    // Order clause by increasing LBD, then by decreasing activity.
    CLAUSE_LBD = 1;
  }
  optional ClauseOrdering clause_cleanup_ordering = 60
      [default = CLAUSE_ACTIVITY];

  // Same as for the clauses, but for the learned pseudo-Boolean constraints.
  optional int32 pb_cleanup_increment = 46 [default = 200];
  optional double pb_cleanup_ratio = 47 [default = 0.5];

  // ==========================================================================
  // Variable and clause activities
  // ==========================================================================

  // Each time a conflict is found, the activities of some variables are
  // increased by one. Then, the activity of all variables are multiplied by
  // variable_activity_decay.
  //
  // To implement this efficiently, the activity of all the variables is not
  // decayed at each conflict. Instead, the activity increment is multiplied by
  // 1 / decay. When an activity reach max_variable_activity_value, all the
  // activity are multiplied by 1 / max_variable_activity_value.
  optional double variable_activity_decay = 15 [default = 0.8];
  optional double max_variable_activity_value = 16 [default = 1e100];

  // The activity starts at 0.8 and increment by 0.01 every 5000 conflicts until
  // 0.95. This "hack" seems to work well and comes from:
  //
  // Glucose 2.3 in the SAT 2013 Competition - SAT Competition 2013
  // http://edacc4.informatik.uni-ulm.de/SC13/solver-description-download/136
  optional double glucose_max_decay = 22 [default = 0.95];
  optional double glucose_decay_increment = 23 [default = 0.01];
  optional int32 glucose_decay_increment_period = 24 [default = 5000];

  // Clause activity parameters (same effect as the one on the variables).
  optional double clause_activity_decay = 17 [default = 0.999];
  optional double max_clause_activity_value = 18 [default = 1e20];

  // ==========================================================================
  // Restart
  // ==========================================================================

  // Restart algorithms.
  //
  // A reference for the more advanced ones is:
  // Gilles Audemard, Laurent Simon, "Refining Restarts Strategies for SAT
  // and UNSAT", Principles and Practice of Constraint Programming Lecture
  // Notes in Computer Science 2012, pp 118-126
  enum RestartAlgorithm {
    NO_RESTART = 0;

    // Just follow a Luby sequence times restart_period.
    LUBY_RESTART = 1;

    // Moving average restart based on the decision level of conflicts.
    DL_MOVING_AVERAGE_RESTART = 2;

    // Moving average restart based on the LBD of conflicts.
    LBD_MOVING_AVERAGE_RESTART = 3;

    // Fixed period restart every restart period.
    FIXED_RESTART = 4;
  }

  // The restart strategies will change each time the strategy_counter is
  // increased. The current strategy will simply be the one at index
  // strategy_counter modulo the number of strategy. Note that if this list
  // includes a NO_RESTART, nothing will change when it is reached because the
  // strategy_counter will only increment after a restart.
  //
  // The idea of switching of search strategy tailored for SAT/UNSAT comes from
  // Chanseok Oh with his COMiniSatPS solver, see http://cs.nyu.edu/~chanseok/.
  // But more generally, it seems REALLY beneficial to try different strategy.
  repeated RestartAlgorithm restart_algorithms = 61;
  optional string default_restart_algorithms = 70
      [default =
           "LUBY_RESTART,LBD_MOVING_AVERAGE_RESTART,DL_MOVING_AVERAGE_RESTART"];

  // Restart period for the FIXED_RESTART strategy. This is also the multiplier
  // used by the LUBY_RESTART strategy.
  optional int32 restart_period = 30 [default = 50];

  // Size of the window for the moving average restarts.
  optional int32 restart_running_window_size = 62 [default = 50];

  // In the moving average restart algorithms, a restart is triggered if the
  // window average times this ratio is greater that the global average.
  optional double restart_dl_average_ratio = 63 [default = 1.0];
  optional double restart_lbd_average_ratio = 71 [default = 1.0];

  // Block a moving restart algorithm if the trail size of the current conflict
  // is greater than the multiplier times the moving average of the trail size
  // at the previous conflicts.
  optional bool use_blocking_restart = 64 [default = false];
  optional int32 blocking_restart_window_size = 65 [default = 5000];
  optional double blocking_restart_multiplier = 66 [default = 1.4];

  // After each restart, if the number of conflict since the last strategy
  // change is greater that this, then we increment a "strategy_counter" that
  // can be use to change the search strategy used by the following restarts.
  optional int32 num_conflicts_before_strategy_changes = 68 [default = 0];

  // The parameter num_conflicts_before_strategy_changes is increased by that
  // much after each strategy change.
  optional double strategy_change_increase_ratio = 69 [default = 0.0];

  // ==========================================================================
  // Limits
  // ==========================================================================

  // Maximum time allowed in seconds to solve a problem.
  // The counter will starts at the beginning of the Solve() call.
  optional double max_time_in_seconds = 36 [default = inf];

  // Maximum time allowed in deterministic time to solve a problem.
  // The deterministic time should be correlated with the real time used by the
  // solver, the time unit being as close as possible to a second.
  optional double max_deterministic_time = 67 [default = inf];

  // Stops after that number of batches has been scheduled. This only make sense
  // when interleave_search is true.
  optional int32 max_num_deterministic_batches = 291 [default = 0];

  // Maximum number of conflicts allowed to solve a problem.
  //
  // TODO(user): Maybe change the way the conflict limit is enforced?
  // currently it is enforced on each independent internal SAT solve, rather
  // than on the overall number of conflicts across all solves. So in the
  // context of an optimization problem, this is not really usable directly by a
  // client.
  optional int64 max_number_of_conflicts = 37
      [default = 0x7FFFFFFFFFFFFFFF];  // kint64max

  // Maximum memory allowed for the whole thread containing the solver. The
  // solver will abort as soon as it detects that this limit is crossed. As a
  // result, this limit is approximative, but usually the solver will not go too
  // much over.
  //
  // TODO(user): This is only used by the pure SAT solver, generalize to CP-SAT.
  optional int64 max_memory_in_mb = 40 [default = 10000];

  // Stop the search when the gap between the best feasible objective (O) and
  // our best objective bound (B) is smaller than a limit.
  // The exact definition is:
  // - Absolute: abs(O - B)
  // - Relative: abs(O - B) / max(1, abs(O)).
  //
  // Important: The relative gap depends on the objective offset! If you
  // artificially shift the objective, you will get widely different value of
  // the relative gap.
  //
  // Note that if the gap is reached, the search status will be OPTIMAL. But
  // one can check the best objective bound to see the actual gap.
  //
  // If the objective is integer, then any absolute gap < 1 will lead to a true
  // optimal. If the objective is floating point, a gap of zero make little
  // sense so is is why we use a non-zero default value. At the end of the
  // search, we will display a warning if OPTIMAL is reported yet the gap is
  // greater than this absolute gap.
  optional double absolute_gap_limit = 159 [default = 1e-4];
  optional double relative_gap_limit = 160 [default = 0.0];

  // ==========================================================================
  // Other parameters
  // ==========================================================================

  // At the beginning of each solve, the random number generator used in some
  // part of the solver is reinitialized to this seed. If you change the random
  // seed, the solver may make different choices during the solving process.
  //
  // For some problems, the running time may vary a lot depending on small
  // change in the solving algorithm. Running the solver with different seeds
  // enables to have more robust benchmarks when evaluating new features.
  optional int32 random_seed = 31 [default = 1];

  // This is mainly here to test the solver variability. Note that in tests, if
  // not explicitly set to false, all 3 options will be set to true so that
  // clients do not rely on the solver returning a specific solution if they are
  // many equivalent optimal solutions.
  optional bool permute_variable_randomly = 178 [default = false];
  optional bool permute_presolve_constraint_order = 179 [default = false];
  optional bool use_absl_random = 180 [default = false];

  // Whether the solver should log the search progress. This is the maing
  // logging parameter and if this is false, none of the logging (callbacks,
  // log_to_stdout, log_to_response, ...) will do anything.
  optional bool log_search_progress = 41 [default = false];

  // Whether the solver should display per sub-solver search statistics.
  // This is only useful is log_search_progress is set to true, and if the
  // number of search workers is > 1. Note that in all case we display a bit
  // of stats with one line per subsolver.
  optional bool log_subsolver_statistics = 189 [default = false];

  // Add a prefix to all logs.
  optional string log_prefix = 185 [default = ""];

  // Log to stdout.
  optional bool log_to_stdout = 186 [default = true];

  // Log to response proto.
  optional bool log_to_response = 187 [default = false];

  // Experimental.
  //
  // This is an old experiment, it might cause crashes in multi-thread and you
  // should double check the solver result. It can still be used if you only
  // care about feasible solutions (these are checked) and it gives good result
  // on your problem. We might revive it at some point.
  //
  // Whether to use pseudo-Boolean resolution to analyze a conflict. Note that
  // this option only make sense if your problem is modelized using
  // pseudo-Boolean constraints. If you only have clauses, this shouldn't change
  // anything (except slow the solver down).
  optional bool use_pb_resolution = 43 [default = false];

  // A different algorithm during PB resolution. It minimizes the number of
  // calls to ReduceCoefficients() which can be time consuming. However, the
  // search space will be different and if the coefficients are large, this may
  // lead to integer overflows that could otherwise be prevented.
  optional bool minimize_reduction_during_pb_resolution = 48 [default = false];

  // Whether or not the assumption levels are taken into account during the LBD
  // computation. According to the reference below, not counting them improves
  // the solver in some situation. Note that this only impact solves under
  // assumptions.
  //
  // Gilles Audemard, Jean-Marie Lagniez, Laurent Simon, "Improving Glucose for
  // Incremental SAT Solving with Assumptions: Application to MUS Extraction"
  // Theory and Applications of Satisfiability Testing - SAT 2013, Lecture Notes
  // in Computer Science Volume 7962, 2013, pp 309-317.
  optional bool count_assumption_levels_in_lbd = 49 [default = true];

  // ==========================================================================
  // Presolve
  // ==========================================================================

  // During presolve, only try to perform the bounded variable elimination (BVE)
  // of a variable x if the number of occurrences of x times the number of
  // occurrences of not(x) is not greater than this parameter.
  optional int32 presolve_bve_threshold = 54 [default = 500];

  // Internal parameter. During BVE, if we eliminate a variable x, by default we
  // will push all clauses containing x and all clauses containing not(x) to the
  // postsolve. However, it is possible to write the postsolve code so that only
  // one such set is needed. The idea is that, if we push the set containing a
  // literal l, is to set l to false except if it is needed to satisfy one of
  // the clause in the set. This is always beneficial, but for historical
  // reason, not all our postsolve algorithm support this.
  optional bool filter_sat_postsolve_clauses = 324 [default = false];

  // During presolve, we apply BVE only if this weight times the number of
  // clauses plus the number of clause literals is not increased.
  optional int32 presolve_bve_clause_weight = 55 [default = 3];

  // The maximum "deterministic" time limit to spend in probing. A value of
  // zero will disable the probing.
  //
  // TODO(user): Clean up. The first one is used in CP-SAT, the other in pure
  // SAT presolve.
  optional double probing_deterministic_time_limit = 226 [default = 1.0];
  optional double presolve_probing_deterministic_time_limit = 57
      [default = 30.0];

  // Whether we use an heuristic to detect some basic case of blocked clause
  // in the SAT presolve.
  optional bool presolve_blocked_clause = 88 [default = true];

  // Whether or not we use Bounded Variable Addition (BVA) in the presolve.
  optional bool presolve_use_bva = 72 [default = true];

  // Apply Bounded Variable Addition (BVA) if the number of clauses is reduced
  // by stricly more than this threshold. The algorithm described in the paper
  // uses 0, but quick experiments showed that 1 is a good value. It may not be
  // worth it to add a new variable just to remove one clause.
  optional int32 presolve_bva_threshold = 73 [default = 1];

  // In case of large reduction in a presolve iteration, we perform multiple
  // presolve iterations. This parameter controls the maximum number of such
  // presolve iterations.
  optional int32 max_presolve_iterations = 138 [default = 3];

  // Whether we presolve the cp_model before solving it.
  optional bool cp_model_presolve = 86 [default = true];

  // How much effort do we spend on probing. 0 disables it completely.
  optional int32 cp_model_probing_level = 110 [default = 2];

  // Whether we also use the sat presolve when cp_model_presolve is true.
  optional bool cp_model_use_sat_presolve = 93 [default = true];

  // If we try to load at most ones and exactly ones constraints when running
  // the pure SAT presolve. Or if we just ignore them.
  //
  // If one detects at_most_one via merge_at_most_one_work_limit or exactly one
  // with find_clauses_that_are_exactly_one, it might be good to also set this
  // to true.
  optional bool load_at_most_ones_in_sat_presolve = 335 [default = false];

  // If cp_model_presolve is true and there is a large proportion of fixed
  // variable after the first model copy, remap all the model to a dense set of
  // variable before the full presolve even starts. This should help for LNS on
  // large models.
  optional bool remove_fixed_variables_early = 310 [default = true];

  // If true, we detect variable that are unique to a table constraint and only
  // there to encode a cost on each tuple. This is usually the case when a WCSP
  // (weighted constraint program) is encoded into CP-SAT format.
  //
  // This can lead to a dramatic speed-up for such problems but is still
  // experimental at this point.
  optional bool detect_table_with_cost = 216 [default = false];

  // How much we try to "compress" a table constraint. Compressing more leads to
  // less Booleans and faster propagation but can reduced the quality of the lp
  // relaxation. Values goes from 0 to 3 where we always try to fully compress a
  // table. At 2, we try to automatically decide if it is worth it.
  optional int32 table_compression_level = 217 [default = 2];

  // If true, expand all_different constraints that are not permutations.
  // Permutations (#Variables = #Values) are always expanded.
  optional bool expand_alldiff_constraints = 170 [default = false];

  // Max domain size for all_different constraints to be expanded.
  optional int32 max_alldiff_domain_size = 320 [default = 256];

  // If true, expand the reservoir constraints by creating booleans for all
  // possible precedences between event and encoding the constraint.
  optional bool expand_reservoir_constraints = 182 [default = true];

  // Max domain size for expanding linear2 constraints (ax + by ==/!= c).
  optional int32 max_domain_size_for_linear2_expansion = 340 [default = 8];

  // Mainly useful for testing.
  //
  // If this and expand_reservoir_constraints is true, we use a different
  // encoding of the reservoir constraint using circuit instead of precedences.
  // Note that this is usually slower, but can exercise different part of the
  // solver. Note that contrary to the precedence encoding, this easily support
  // variable demands.
  //
  // WARNING: with this encoding, the constraint takes a slightly different
  // meaning. There must exist a permutation of the events occurring at the same
  // time such that the level is within the reservoir after each of these events
  // (in this permuted order). So we cannot have +100 and -100 at the same time
  // if the level must be between 0 and 10 (as authorized by the reservoir
  // constraint).
  optional bool expand_reservoir_using_circuit = 288 [default = false];

  // Encore cumulative with fixed demands and capacity as a reservoir
  // constraint. The only reason you might want to do that is to test the
  // reservoir propagation code!
  optional bool encode_cumulative_as_reservoir = 287 [default = false];

  // If the number of expressions in the lin_max is less that the max size
  // parameter, model expansion replaces target = max(xi) by linear constraint
  // with the introduction of new booleans bi such that bi => target == xi.
  //
  // This is mainly for experimenting compared to a custom lin_max propagator.
  optional int32 max_lin_max_size_for_expansion = 280 [default = 0];

  // If true, it disable all constraint expansion.
  // This should only be used to test the presolve of expanded constraints.
  optional bool disable_constraint_expansion = 181 [default = false];

  // Linear constraint with a complex right hand side (more than a single
  // interval) need to be expanded, there is a couple of way to do that.
  optional bool encode_complex_linear_constraint_with_integer = 223
      [default = false];

  // During presolve, we use a maximum clique heuristic to merge together
  // no-overlap constraints or at most one constraints. This code can be slow,
  // so we have a limit in place on the number of explored nodes in the
  // underlying graph. The internal limit is an int64, but we use double here to
  // simplify manual input.
  optional double merge_no_overlap_work_limit = 145 [default = 1e12];
  optional double merge_at_most_one_work_limit = 146 [default = 1e8];

  // How much substitution (also called free variable aggregation in MIP
  // litterature) should we perform at presolve. This currently only concerns
  // variable appearing only in linear constraints. For now the value 0 turns it
  // off and any positive value performs substitution.
  optional int32 presolve_substitution_level = 147 [default = 1];

  // If true, we will extract from linear constraints, enforcement literals of
  // the form "integer variable at bound => simplified constraint". This should
  // always be beneficial except that we don't always handle them as efficiently
  // as we could for now. This causes problem on manna81.mps (LP relaxation not
  // as tight it seems) and on neos-3354841-apure.mps.gz (too many literals
  // created this way).
  optional bool presolve_extract_integer_enforcement = 174 [default = false];

  // A few presolve operations involve detecting constraints included in other
  // constraint. Since there can be a quadratic number of such pairs, and
  // processing them usually involve scanning them, the complexity of these
  // operations can be big. This enforce a local deterministic limit on the
  // number of entries scanned. Default is 1e8.
  //
  // A value of zero will disable these presolve rules completely.
  optional int64 presolve_inclusion_work_limit = 201 [default = 100000000];

  // If true, we don't keep names in our internal copy of the user given model.
  optional bool ignore_names = 202 [default = true];

  // Run a max-clique code amongst all the x != y we can find and try to infer
  // set of variables that are all different. This allows to close neos16.mps
  // for instance. Note that we only run this code if there is no all_diff
  // already in the model so that if a user want to add some all_diff, we assume
  // it is well done and do not try to add more.
  //
  // This will also detect and add no_overlap constraints, if all the relations
  // x != y have "offsets" between them. I.e. x > y + offset.
  optional bool infer_all_diffs = 233 [default = true];

  // Try to find large "rectangle" in the linear constraint matrix with
  // identical lines. If such rectangle is big enough, we can introduce a new
  // integer variable corresponding to the common expression and greatly reduce
  // the number of non-zero.
  optional bool find_big_linear_overlap = 234 [default = true];

  // By propagating (or just using binary clauses), one can detect that all
  // literal of a clause are actually in at most one relationship. Thus this
  // constraint can be promoted to an exactly one constraints. This should help
  // as it convey more structure. Note that this is expensive, so we have a
  // deterministic limit in place.
  optional bool find_clauses_that_are_exactly_one = 333 [default = true];

  // ==========================================================================
  // Inprocessing
  // ==========================================================================

  // Enable or disable "inprocessing" which is some SAT presolving done at
  // each restart to the root level.
  optional bool use_sat_inprocessing = 163 [default = true];

  // Proportion of deterministic time we should spend on inprocessing.
  // At each "restart", if the proportion is below this ratio, we will do some
  // inprocessing, otherwise, we skip it for this restart.
  optional double inprocessing_dtime_ratio = 273 [default = 0.2];

  // The amount of dtime we should spend on probing for each inprocessing round.
  optional double inprocessing_probing_dtime = 274 [default = 1.0];

  // Parameters for an heuristic similar to the one described in "An effective
  // learnt clause minimization approach for CDCL Sat Solvers",
  // https://www.ijcai.org/proceedings/2017/0098.pdf
  //
  // This is the amount of dtime we should spend on this technique during each
  // inprocessing phase.
  //
  // The minimization technique is the same as the one used to minimize core in
  // max-sat. We also minimize problem clauses and not just the learned clause
  // that we keep forever like in the paper.
  optional double inprocessing_minimization_dtime = 275 [default = 1.0];
  optional bool inprocessing_minimization_use_conflict_analysis = 297
      [default = true];
  optional bool inprocessing_minimization_use_all_orderings = 298
      [default = false];

  // Whether we use the algorithm described in "Clausal Congruence closure",
  // Armin Biere, Katalin Fazekas, Mathias Fleury, Nils Froleyks, 2024.
  //
  // Note that we only have a basic version currently.
  optional bool inprocessing_use_congruence_closure = 342 [default = true];

  // Whether we use the SAT sweeping algorithm described in "Clausal Equivalence
  // Sweeping", Armin Biere, Katalin Fazekas, Mathias Fleury, Nils Froleyks,
  // 2025.
  optional bool inprocessing_use_sat_sweeping = 354 [default = false];

  // ==========================================================================
  // Multithread
  // ==========================================================================

  // Specify the number of parallel workers (i.e. threads) to use during search.
  // This should usually be lower than your number of available cpus +
  // hyperthread in your machine.
  //
  // A value of 0 means the solver will try to use all cores on the machine.
  // A number of 1 means no parallelism.
  //
  // Note that 'num_workers' is the preferred name, but if it is set to zero,
  // we will still read the deprecated 'num_search_workers'.
  //
  // As of 2020-04-10, if you're using SAT via MPSolver (to solve integer
  // programs) this field is overridden with a value of 8, if the field is not
  // set *explicitly*. Thus, always set this field explicitly or via
  // MPSolver::SetNumThreads().
  optional int32 num_workers = 206 [default = 0];
  optional int32 num_search_workers = 100 [default = 0];

  // We distinguish subsolvers that consume a full thread, and the ones that are
  // always interleaved. If left at zero, we will fix this with a default
  // formula that depends on num_workers. But if you start modifying what runs,
  // you might want to fix that to a given value depending on the num_workers
  // you use.
  optional int32 num_full_subsolvers = 294 [default = 0];

  // In multi-thread, the solver can be mainly seen as a portfolio of solvers
  // with different parameters. This field indicates the names of the parameters
  // that are used in multithread. This only applies to "full" subsolvers.
  //
  // See cp_model_search.cc to see a list of the names and the default value (if
  // left empty) that looks like:
  // - default_lp           (linearization_level:1)
  // - fixed                (only if fixed search specified or scheduling)
  // - no_lp                (linearization_level:0)
  // - max_lp               (linearization_level:2)
  // - pseudo_costs         (only if objective, change search heuristic)
  // - reduced_costs        (only if objective, change search heuristic)
  // - quick_restart        (kind of probing)
  // - quick_restart_no_lp  (kind of probing with linearization_level:0)
  // - lb_tree_search       (to improve lower bound, MIP like tree search)
  // - probing              (continuous probing and shaving)
  //
  // Also, note that some set of parameters will be ignored if they do not make
  // sense. For instance if there is no objective, pseudo_cost or reduced_cost
  // search will be ignored. Core based search will only work if the objective
  // has many terms. If there is no fixed strategy fixed will be ignored. And so
  // on.
  //
  // The order is important, as only the first num_full_subsolvers will be
  // scheduled. You can see in the log which one are selected for a given run.
  repeated string subsolvers = 207;

  // A convenient way to add more workers types.
  // These will be added at the beginning of the list.
  repeated string extra_subsolvers = 219;

  // Rather than fully specifying subsolvers, it is often convenient to just
  // remove the ones that are not useful on a given problem or only keep
  // specific ones for testing. Each string is interpreted as a "glob", so we
  // support '*' and '?'.
  //
  // The way this work is that we will only accept a name that match a filter
  // pattern (if non-empty) and do not match an ignore pattern. Note also that
  // these fields work on LNS or LS names even if these are currently not
  // specified via the subsolvers field.
  repeated string ignore_subsolvers = 209;
  repeated string filter_subsolvers = 293;

  // It is possible to specify additional subsolver configuration. These can be
  // referred by their params.name() in the fields above. Note that only the
  // specified field will "overwrite" the ones of the base parameter. If a
  // subsolver_params has the name of an existing subsolver configuration, the
  // named parameters will be merged into the subsolver configuration.
  repeated SatParameters subsolver_params = 210;

  // Experimental. If this is true, then we interleave all our major search
  // strategy and distribute the work amongst num_workers.
  //
  // The search is deterministic (independently of num_workers!), and we
  // schedule and wait for interleave_batch_size task to be completed before
  // synchronizing and scheduling the next batch of tasks.
  optional bool interleave_search = 136 [default = false];
  optional int32 interleave_batch_size = 134 [default = 0];

  // Allows objective sharing between workers.
  optional bool share_objective_bounds = 113 [default = true];

  // Allows sharing of the bounds of modified variables at level 0.
  optional bool share_level_zero_bounds = 114 [default = true];

  // Allows sharing of the bounds on linear2 discovered at level 0. This is
  // mainly interesting on scheduling type of problems when we branch on
  // precedences.
  //
  // Warning: This currently non-deterministic.
  optional bool share_linear2_bounds = 326 [default = false];

  // Allows sharing of new learned binary clause between workers.
  optional bool share_binary_clauses = 203 [default = true];

  // Allows sharing of short glue clauses between workers.
  // Implicitly disabled if share_binary_clauses is false.
  optional bool share_glue_clauses = 285 [default = true];

  // Minimize and detect subsumption of shared clauses immediately after they
  // are imported.
  optional bool minimize_shared_clauses = 300 [default = true];

  // The amount of dtime between each export of shared glue clauses.
  optional double share_glue_clauses_dtime = 322 [default = 1.0];

  // ==========================================================================
  // Proofs
  // ==========================================================================

  // If true, inferred clauses are checked with an LRAT checker as they are
  // learned, in presolve (reduced to trivial simplifications if
  // cp_model_presolve is false), and in each worker. As of December 2025, this
  // only works with pure SAT problems, with
  //  - cp_model_presolve = false,
  //  - linearization_level <= 1,
  //  - symmetry_level <= 1.
  optional bool check_lrat_proof = 344 [default = false];

  // If true, and if output_lrat_proof is true and the problem is UNSAT, check
  // that the merged proof file is valid, i.e., that clause sharing between
  // workers is correct. This checks each inferred clause, so you might want to
  // disable check_lrat_proof to avoid redundant work. As of November 2025, this
  // only works for pure SAT problems, with num_workers = 1.
  optional bool check_merged_lrat_proof = 352 [default = false];

  // If true, an LRAT proof that all the clauses inferred by the solver are
  // valid is output to several files (one for presolve -- reduced to trivial
  // simplifications if cp_model_presolve is false, one per worker, and one for
  // the merged proof). As of December 2025, this only works for pure SAT
  // problems, with
  //  - cp_model_presolve = false,
  //  - linearization_level <= 1,
  //  - symmetry_level <= 1.
  optional bool output_lrat_proof = 345 [default = false];

  // If true, and if the problem is UNSAT, a DRAT proof of this UNSAT property
  // is checked after the solver has finished. As of November 2025, this only
  // works for pure SAT problems, with
  //  - num_workers = 1,
  //  - cp_model_presolve = false,
  //  - linearization_level <= 1,
  //  - symmetry_level <= 1.
  optional bool check_drat_proof = 346 [default = false];

  // If true, a DRAT proof that all the clauses inferred by the solver are valid
  // is output to a file. As of December 2025, this only works for pure SAT
  // problems, with
  //  - num_workers = 1,
  //  - cp_model_presolve = false,
  //  - linearization_level <= 1,
  //  - symmetry_level <= 1.
  optional bool output_drat_proof = 347 [default = false];

  // The maximum time allowed to check the DRAT proof (this can take more time
  // than the solve itself). Only used if check_drat_proof is true.
  optional double max_drat_time_in_seconds = 348 [default = inf];

  // ==========================================================================
  // Debugging parameters
  // ==========================================================================

  // We have two different postsolve code. The default one should be better and
  // it allows for a more powerful presolve, but it can be useful to postsolve
  // using the full solver instead.
  optional bool debug_postsolve_with_full_solver = 162 [default = false];

  // If positive, try to stop just after that many presolve rules have been
  // applied. This is mainly useful for debugging presolve.
  optional int32 debug_max_num_presolve_operations = 151 [default = 0];

  // Crash if we do not manage to complete the hint into a full solution.
  optional bool debug_crash_on_bad_hint = 195 [default = false];

  // Crash if presolve breaks a feasible hint.
  optional bool debug_crash_if_presolve_breaks_hint = 306 [default = false];

  // Crash if the LRAT UNSAT proof is invalid.
  optional bool debug_crash_if_lrat_check_fails = 339 [default = false];

  // ==========================================================================
  // Max-sat parameters
  // ==========================================================================

  // For an optimization problem, whether we follow some hints in order to find
  // a better first solution. For a variable with hint, the solver will always
  // try to follow the hint. It will revert to the variable_branching default
  // otherwise.
  optional bool use_optimization_hints = 35 [default = true];

  // If positive, we spend some effort on each core:
  // - At level 1, we use a simple heuristic to try to minimize an UNSAT core.
  // - At level 2, we use propagation to minimize the core but also identify
  //   literal in at most one relationship in this core.
  optional int32 core_minimization_level = 50 [default = 2];

  // Whether we try to find more independent cores for a given set of
  // assumptions in the core based max-SAT algorithms.
  optional bool find_multiple_cores = 84 [default = true];

  // If true, when the max-sat algo find a core, we compute the minimal number
  // of literals in the core that needs to be true to have a feasible solution.
  // This is also called core exhaustion in more recent max-SAT papers.
  optional bool cover_optimization = 89 [default = true];

  // In what order do we add the assumptions in a core-based max-sat algorithm
  enum MaxSatAssumptionOrder {
    DEFAULT_ASSUMPTION_ORDER = 0;
    ORDER_ASSUMPTION_BY_DEPTH = 1;
    ORDER_ASSUMPTION_BY_WEIGHT = 2;
  }
  optional MaxSatAssumptionOrder max_sat_assumption_order = 51
      [default = DEFAULT_ASSUMPTION_ORDER];

  // If true, adds the assumption in the reverse order of the one defined by
  // max_sat_assumption_order.
  optional bool max_sat_reverse_assumption_order = 52 [default = false];

  // What stratification algorithm we use in the presence of weight.
  enum MaxSatStratificationAlgorithm {
    // No stratification of the problem.
    STRATIFICATION_NONE = 0;

    // Start with literals with the highest weight, and when SAT, add the
    // literals with the next highest weight and so on.
    STRATIFICATION_DESCENT = 1;

    // Start with all literals. Each time a core is found with a given minimum
    // weight, do not consider literals with a lower weight for the next core
    // computation. If the subproblem is SAT, do like in STRATIFICATION_DESCENT
    // and just add the literals with the next highest weight.
    STRATIFICATION_ASCENT = 2;
  }
  optional MaxSatStratificationAlgorithm max_sat_stratification = 53
      [default = STRATIFICATION_DESCENT];

  // ==========================================================================
  // Constraint programming parameters
  // ==========================================================================

  // Some search decisions might cause a really large number of propagations to
  // happen when integer variables with large domains are only reduced by 1 at
  // each step. If we propagate more than the number of variable times this
  // parameters we try to take counter-measure. Setting this to 0.0 disable this
  // feature.
  //
  // TODO(user): Setting this to something like 10 helps in most cases, but the
  // code is currently buggy and can cause the solve to enter a bad state where
  // no progress is made.
  optional double propagation_loop_detection_factor = 221 [default = 10.0];

  // When this is true, then a disjunctive constraint will try to use the
  // precedence relations between time intervals to propagate their bounds
  // further. For instance if task A and B are both before C and task A and B
  // are in disjunction, then we can deduce that task C must start after
  // duration(A) + duration(B) instead of simply max(duration(A), duration(B)),
  // provided that the start time for all task was currently zero.
  //
  // This always result in better propagation, but it is usually slow, so
  // depending on the problem, turning this off may lead to a faster solution.
  optional bool use_precedences_in_disjunctive_constraint = 74 [default = true];

  // At root level, we might compute the transitive closure of "precedences"
  // relations so that we can exploit that in scheduling problems. Setting this
  // to zero disable the feature.
  optional int32 transitive_precedences_work_limit = 327 [default = 1000000];

  // Create one literal for each disjunction of two pairs of tasks. This slows
  // down the solve time, but improves the lower bound of the objective in the
  // makespan case. This will be triggered if the number of intervals is less or
  // equal than the parameter and if use_strong_propagation_in_disjunctive is
  // true.
  optional int32 max_size_to_create_precedence_literals_in_disjunctive = 229
      [default = 60];

  // Enable stronger and more expensive propagation on no_overlap constraint.
  optional bool use_strong_propagation_in_disjunctive = 230 [default = false];

  // Whether we try to branch on decision "interval A before interval B" rather
  // than on intervals bounds. This usually works better, but slow down a bit
  // the time to find the first solution.
  //
  // These parameters are still EXPERIMENTAL, the result should be correct, but
  // it some corner cases, they can cause some failing CHECK in the solver.
  optional bool use_dynamic_precedence_in_disjunctive = 263 [default = false];
  optional bool use_dynamic_precedence_in_cumulative = 268 [default = false];

  // When this is true, the cumulative constraint is reinforced with overload
  // checking, i.e., an additional level of reasoning based on energy. This
  // additional level supplements the default level of reasoning as well as
  // timetable edge finding.
  //
  // This always result in better propagation, but it is usually slow, so
  // depending on the problem, turning this off may lead to a faster solution.
  optional bool use_overload_checker_in_cumulative = 78 [default = false];

  // Enable a heuristic to solve cumulative constraints using a modified energy
  // constraint. We modify the usual energy definition by applying a
  // super-additive function (also called "conservative scale" or "dual-feasible
  // function") to the demand and the durations of the tasks.
  //
  // This heuristic is fast but for most problems it does not help much to find
  // a solution.
  optional bool use_conservative_scale_overload_checker = 286 [default = false];

  // When this is true, the cumulative constraint is reinforced with timetable
  // edge finding, i.e., an additional level of reasoning based on the
  // conjunction of energy and mandatory parts. This additional level
  // supplements the default level of reasoning as well as overload_checker.
  //
  // This always result in better propagation, but it is usually slow, so
  // depending on the problem, turning this off may lead to a faster solution.
  optional bool use_timetable_edge_finding_in_cumulative = 79 [default = false];

  // Max number of intervals for the timetable_edge_finding algorithm to
  // propagate. A value of 0 disables the constraint.
  optional int32 max_num_intervals_for_timetable_edge_finding = 260
      [default = 100];

  // If true, detect and create constraint for integer variable that are "after"
  // a set of intervals in the same cumulative constraint.
  //
  // Experimental: by default we just use "direct" precedences. If
  // exploit_all_precedences is true, we explore the full precedence graph. This
  // assumes we have a DAG otherwise it fails.
  optional bool use_hard_precedences_in_cumulative = 215 [default = false];
  optional bool exploit_all_precedences = 220 [default = false];

  // When this is true, the cumulative constraint is reinforced with propagators
  // from the disjunctive constraint to improve the inference on a set of tasks
  // that are disjunctive at the root of the problem. This additional level
  // supplements the default level of reasoning.
  //
  // Propagators of the cumulative constraint will not be used at all if all the
  // tasks are disjunctive at root node.
  //
  // This always result in better propagation, but it is usually slow, so
  // depending on the problem, turning this off may lead to a faster solution.
  optional bool use_disjunctive_constraint_in_cumulative = 80 [default = true];

  // If less than this number of boxes are present in a no-overlap 2d, we
  // create 4 Booleans per pair of boxes:
  // - Box 2 is after Box 1 on x.
  // - Box 1 is after Box 2 on x.
  // - Box 2 is after Box 1 on y.
  // - Box 1 is after Box 2 on y.
  //
  // Note that at least one of them must be true, and at most one on x and one
  // on y can be true.
  //
  // This can significantly help in closing small problem. The SAT reasoning
  // can be a lot more powerful when we take decision on such positional
  // relations.
  optional int32 no_overlap_2d_boolean_relations_limit = 321 [default = 10];

  // When this is true, the no_overlap_2d constraint is reinforced with
  // propagators from the cumulative constraints. It consists of ignoring the
  // position of rectangles in one position and projecting the no_overlap_2d on
  // the other dimension to create a cumulative constraint. This is done on both
  // axis. This additional level supplements the default level of reasoning.
  optional bool use_timetabling_in_no_overlap_2d = 200 [default = false];

  // When this is true, the no_overlap_2d constraint is reinforced with
  // energetic reasoning. This additional level supplements the default level of
  // reasoning.
  optional bool use_energetic_reasoning_in_no_overlap_2d = 213
      [default = false];

  // When this is true, the no_overlap_2d constraint is reinforced with
  // an energetic reasoning that uses an area-based energy. This can be combined
  // with the two other overlap heuristics above.
  optional bool use_area_energetic_reasoning_in_no_overlap_2d = 271
      [default = false];

  optional bool use_try_edge_reasoning_in_no_overlap_2d = 299 [default = false];

  // If the number of pairs to look is below this threshold, do an extra step of
  // propagation in the no_overlap_2d constraint by looking at all pairs of
  // intervals.
  optional int32 max_pairs_pairwise_reasoning_in_no_overlap_2d = 276
      [default = 1250];

  // Detects when the space where items of a no_overlap_2d constraint can placed
  // is disjoint (ie., fixed boxes split the domain). When it is the case, we
  // can introduce a boolean for each pair <item, component> encoding whether
  // the item is in the component or not. Then we replace the original
  // no_overlap_2d constraint by one no_overlap_2d constraint for each
  // component, with the new booleans as the enforcement_literal of the
  // intervals. This is equivalent to expanding the original no_overlap_2d
  // constraint into a bin packing problem with each connected component being a
  // bin. This heuristic is only done when the number of regions to split
  // is less than this parameter and <= 1 disables it.
  optional int32 maximum_regions_to_split_in_disconnected_no_overlap_2d = 315
      [default = 0];

  // When set, this activates a propagator for the no_overlap_2d constraint that
  // uses any eventual linear constraints of the model in the form
  // \`{start interval 1} - {end interval 2} + c*w <= ub\` to detect that two
  // intervals must overlap in one dimension for some values of \`w\`. This is
  // particularly useful for problems where the distance between two boxes is
  // part of the model.
  optional bool use_linear3_for_no_overlap_2d_precedences = 323
      [default = true];

  // When set, it activates a few scheduling parameters to improve the lower
  // bound of scheduling problems. This is only effective with multiple workers
  // as it modifies the reduced_cost, lb_tree_search, and probing workers.
  optional bool use_dual_scheduling_heuristics = 214 [default = true];

  // Turn on extra propagation for the circuit constraint.
  // This can be quite slow.
  optional bool use_all_different_for_circuit = 311 [default = false];

  // If the size of a subset of nodes of a RoutesConstraint is less than this
  // value, use linear constraints of size 1 and 2 (such as capacity and time
  // window constraints) enforced by the arc literals to compute cuts for this
  // subset (unless the subset size is less than
  // routing_cut_subset_size_for_tight_binary_relation_bound, in which case the
  // corresponding algorithm is used instead). The algorithm for these cuts has
  // a O(n^3) complexity, where n is the subset size. Hence the value of this
  // parameter should not be too large (e.g. 10 or 20).
  optional int32 routing_cut_subset_size_for_binary_relation_bound = 312
      [default = 0];

  // Similar to above, but with a different algorithm producing better cuts, at
  // the price of a higher O(2^n) complexity, where n is the subset size. Hence
  // the value of this parameter should be small (e.g. less than 10).
  optional int32 routing_cut_subset_size_for_tight_binary_relation_bound = 313
      [default = 0];

  // Similar to above, but with an even stronger algorithm in O(n!). We try to
  // be defensive and abort early or not run that often. Still the value of
  // that parameter shouldn't really be much more than 10.
  optional int32 routing_cut_subset_size_for_exact_binary_relation_bound = 316
      [default = 8];

  // Similar to routing_cut_subset_size_for_exact_binary_relation_bound but
  // use a bound based on shortest path distances (which respect triangular
  // inequality). This allows to derive bounds that are valid for any superset
  // of a given subset. This is slow, so it shouldn't really be larger than 10.
  optional int32 routing_cut_subset_size_for_shortest_paths_bound = 318
      [default = 8];

  // The amount of "effort" to spend in dynamic programming for computing
  // routing cuts. This is in term of basic operations needed by the algorithm
  // in the worst case, so a value like 1e8 should take less than a second to
  // compute.
  optional double routing_cut_dp_effort = 314 [default = 1e7];

  // If the length of an infeasible path is less than this value, a cut will be
  // added to exclude it.
  optional int32 routing_cut_max_infeasible_path_length = 317 [default = 6];

  // The search branching will be used to decide how to branch on unfixed nodes.
  enum SearchBranching {
    // Try to fix all literals using the underlying SAT solver's heuristics,
    // then generate and fix literals until integer variables are fixed. New
    // literals on integer variables are generated using the fixed search
    // specified by the user or our default one.
    AUTOMATIC_SEARCH = 0;

    // If used then all decisions taken by the solver are made using a fixed
    // order as specified in the API or in the CpModelProto search_strategy
    // field.
    FIXED_SEARCH = 1;

    // Simple portfolio search used by LNS workers.
    PORTFOLIO_SEARCH = 2;

    // If used, the solver will use heuristics from the LP relaxation. This
    // exploit the reduced costs of the variables in the relaxation.
    LP_SEARCH = 3;

    // If used, the solver uses the pseudo costs for branching. Pseudo costs
    // are computed using the historical change in objective bounds when some
    // decision are taken. Note that this works whether we use an LP or not.
    PSEUDO_COST_SEARCH = 4;

    // Mainly exposed here for testing. This quickly tries a lot of randomized
    // heuristics with a low conflict limit. It usually provides a good first
    // solution.
    PORTFOLIO_WITH_QUICK_RESTART_SEARCH = 5;

    // Mainly used internally. This is like FIXED_SEARCH, except we follow the
    // solution_hint field of the CpModelProto rather than using the information
    // provided in the search_strategy.
    HINT_SEARCH = 6;

    // Similar to FIXED_SEARCH, but differ in how the variable not listed into
    // the fixed search heuristics are branched on. This will always start the
    // search tree according to the specified fixed search strategy, but will
    // complete it using the default automatic search.
    PARTIAL_FIXED_SEARCH = 7;

    // Randomized search. Used to increase entropy in the search.
    RANDOMIZED_SEARCH = 8;
  }
  optional SearchBranching search_branching = 82 [default = AUTOMATIC_SEARCH];

  // Conflict limit used in the phase that exploit the solution hint.
  optional int32 hint_conflict_limit = 153 [default = 10];

  // If true, the solver tries to repair the solution given in the hint. This
  // search terminates after the 'hint_conflict_limit' is reached and the solver
  // switches to regular search. If false, then  we do a FIXED_SEARCH using the
  // hint until the hint_conflict_limit is reached.
  optional bool repair_hint = 167 [default = false];

  // If true, variables appearing in the solution hints will be fixed to their
  // hinted value.
  optional bool fix_variables_to_their_hinted_value = 192 [default = false];

  // If true, search will continuously probe Boolean variables, and integer
  // variable bounds. This parameter is set to true in parallel on the probing
  // worker.
  optional bool use_probing_search = 176 [default = false];

  // Use extended probing (probe bool_or, at_most_one, exactly_one).
  optional bool use_extended_probing = 269 [default = true];

  // How many combinations of pairs or triplets of variables we want to scan.
  optional int32 probing_num_combinations_limit = 272 [default = 20000];

  // Add a shaving phase (where the solver tries to prove that the lower or
  // upper bound of a variable are infeasible) to the probing search. (<= 0
  // disables it).
  optional double shaving_deterministic_time_in_probing_search = 204
      [default = 0.001];

  // Specifies the amount of deterministic time spent of each try at shaving a
  // bound in the shaving search.
  optional double shaving_search_deterministic_time = 205 [default = 0.1];

  // Specifies the threshold between two modes in the shaving procedure.
  // If the range of the variable/objective is less than this threshold, then
  // the shaving procedure will try to remove values one by one. Otherwise, it
  // will try to remove one range at a time.
  optional int64 shaving_search_threshold = 290 [default = 64];

  // If true, search will search in ascending max objective value (when
  // minimizing) starting from the lower bound of the objective.
  optional bool use_objective_lb_search = 228 [default = false];

  // This search differs from the previous search as it will not use assumptions
  // to bound the objective, and it will recreate a full model with the
  // hardcoded objective value.
  optional bool use_objective_shaving_search = 253 [default = false];

  // This search takes all Boolean or integer variables, and maximize or
  // minimize them in order to reduce their domain. -1 is automatic, otherwise
  // value 0 disables it, and 1, 2, or 3 changes something.
  optional int32 variables_shaving_level = 289 [default = -1];

  // The solver ignores the pseudo costs of variables with number of recordings
  // less than this threshold.
  optional int64 pseudo_cost_reliability_threshold = 123 [default = 100];

  // The default optimization method is a simple "linear scan", each time trying
  // to find a better solution than the previous one. If this is true, then we
  // use a core-based approach (like in max-SAT) when we try to increase the
  // lower bound instead.
  optional bool optimize_with_core = 83 [default = false];

  // Do a more conventional tree search (by opposition to SAT based one) where
  // we keep all the explored node in a tree. This is meant to be used in a
  // portfolio and focus on improving the objective lower bound. Keeping the
  // whole tree allow us to report a better objective lower bound coming from
  // the worst open node in the tree.
  optional bool optimize_with_lb_tree_search = 188 [default = false];

  // Experimental. Save the current LP basis at each node of the search tree so
  // that when we jump around, we can load it and reduce the number of LP
  // iterations needed.
  //
  // It currently works okay if we do not change the lp with cuts or
  // simplification... More work is needed to make it robust in all cases.
  optional bool save_lp_basis_in_lb_tree_search = 284 [default = false];

  // If non-negative, perform a binary search on the objective variable in order
  // to find an [min, max] interval outside of which the solver proved unsat/sat
  // under this amount of conflict. This can quickly reduce the objective domain
  // on some problems.
  optional int32 binary_search_num_conflicts = 99 [default = -1];

  // This has no effect if optimize_with_core is false. If true, use a different
  // core-based algorithm similar to the max-HS algo for max-SAT. This is a
  // hybrid MIP/CP approach and it uses a MIP solver in addition to the CP/SAT
  // one. This is also related to the PhD work of tobyodavies@
  // "Automatic Logic-Based Benders Decomposition with MiniZinc"
  // http://aaai.org/ocs/index.php/AAAI/AAAI17/paper/view/14489
  optional bool optimize_with_max_hs = 85 [default = false];

  // Parameters for an heuristic similar to the one described in the paper:
  // "Feasibility Jump: an LP-free Lagrangian MIP heuristic", Bj\xF8rnar
  // Luteberget, Giorgio Sartor, 2023, Mathematical Programming Computation.
  optional bool use_feasibility_jump = 265 [default = true];

  // Disable every other type of subsolver, setting this turns CP-SAT into a
  // pure local-search solver.
  optional bool use_ls_only = 240 [default = false];

  // On each restart, we randomly choose if we use decay (with this parameter)
  // or no decay.
  optional double feasibility_jump_decay = 242 [default = 0.95];

  // How much do we linearize the problem in the local search code.
  optional int32 feasibility_jump_linearization_level = 257 [default = 2];

  // This is a factor that directly influence the work before each restart.
  // Increasing it leads to longer restart.
  optional int32 feasibility_jump_restart_factor = 258 [default = 1];

  // How much dtime for each LS batch.
  optional double feasibility_jump_batch_dtime = 292 [default = 0.1];

  // Probability for a variable to have a non default value upon restarts or
  // perturbations.
  optional double feasibility_jump_var_randomization_probability = 247
      [default = 0.05];

  // Max distance between the default value and the pertubated value relative to
  // the range of the domain of the variable.
  optional double feasibility_jump_var_perburbation_range_ratio = 248
      [default = 0.2];

  // When stagnating, feasibility jump will either restart from a default
  // solution (with some possible randomization), or randomly pertubate the
  // current solution. This parameter selects the first option.
  optional bool feasibility_jump_enable_restarts = 250 [default = true];

  // Maximum size of no_overlap or no_overlap_2d constraint for a quadratic
  // expansion. This might look a lot, but by expanding such constraint, we get
  // a linear time evaluation per single variable moves instead of a slow O(n
  // log n) one.
  optional int32 feasibility_jump_max_expanded_constraint_size = 264
      [default = 500];

  // This will create incomplete subsolvers (that are not LNS subsolvers)
  // that use the feasibility jump code to find improving solution, treating
  // the objective improvement as a hard constraint.
  optional int32 num_violation_ls = 244 [default = 0];

  // How long violation_ls should wait before perturbating a solution.
  optional int32 violation_ls_perturbation_period = 249 [default = 100];

  // Probability of using compound move search each restart.
  // TODO(user): Add reference to paper when published.
  optional double violation_ls_compound_move_probability = 259 [default = 0.5];

  // Enables shared tree search.
  // If positive, start this many complete worker threads to explore a shared
  // search tree. These workers communicate objective bounds and simple decision
  // nogoods relating to the shared prefix of the tree, and will avoid exploring
  // the same subtrees as one another.
  // Specifying a negative number uses a heuristic to select an appropriate
  // number of shared tree workeres based on the total number of workers.
  optional int32 shared_tree_num_workers = 235 [default = -1];

  // Set on shared subtree workers. Users should not set this directly.
  optional bool use_shared_tree_search = 236 [default = false];

  // Minimum restarts before a worker will replace a subtree
  // that looks "bad" based on the average LBD of learned clauses.
  optional int32 shared_tree_worker_min_restarts_per_subtree = 282
      [default = 1];

  // If true, workers share more of the information from their local trail.
  // Specifically, literals implied by the shared tree decisions.
  optional bool shared_tree_worker_enable_trail_sharing = 295 [default = true];

  // If true, shared tree workers share their target phase when returning an
  // assigned subtree for the next worker to use.
  optional bool shared_tree_worker_enable_phase_sharing = 304 [default = true];

  // How many open leaf nodes should the shared tree maintain per worker.
  optional double shared_tree_open_leaves_per_worker = 281 [default = 2.0];

  // In order to limit total shared memory and communication overhead, limit the
  // total number of nodes that may be generated in the shared tree. If the
  // shared tree runs out of unassigned leaves, workers act as portfolio
  // workers. Note: this limit includes interior nodes, not just leaves.
  optional int32 shared_tree_max_nodes_per_worker = 238 [default = 10000];

  enum SharedTreeSplitStrategy {
    // Uses the default strategy, currently equivalent to
    // SPLIT_STRATEGY_DISCREPANCY.
    SPLIT_STRATEGY_AUTO = 0;
    // Only accept splits if the node to be split's depth+discrepancy is minimal
    // for the desired number of leaves.
    // The preferred child for discrepancy calculation is the one with the
    // lowest objective lower bound or the original branch direction if the
    // bounds are equal. This rule allows twice as many workers to work in the
    // preferred subtree as non-preferred.
    SPLIT_STRATEGY_DISCREPANCY = 1;
    // Only split nodes with an objective lb equal to the global lb. If there is
    // no objective, this is equivalent to SPLIT_STRATEGY_FIRST_PROPOSAL.
    SPLIT_STRATEGY_OBJECTIVE_LB = 2;
    // Attempt to keep the shared tree balanced.
    SPLIT_STRATEGY_BALANCED_TREE = 3;
    // Workers race to split their subtree, the winner's proposal is accepted.
    SPLIT_STRATEGY_FIRST_PROPOSAL = 4;
  }
  optional SharedTreeSplitStrategy shared_tree_split_strategy = 239
      [default = SPLIT_STRATEGY_AUTO];

  // How much deeper compared to the ideal max depth of the tree is considered
  // "balanced" enough to still accept a split. Without such a tolerance,
  // sometimes the tree can only be split by a single worker, and they may not
  // generate a split for some time. In contrast, with a tolerance of 1, at
  // least half of all workers should be able to split the tree as soon as a
  // split becomes required. This only has an effect on
  // SPLIT_STRATEGY_BALANCED_TREE and SPLIT_STRATEGY_DISCREPANCY.
  optional int32 shared_tree_balance_tolerance = 305 [default = 1];

  // How much dtime a worker will wait between proposing splits.
  // This limits the contention in splitting the shared tree, and also reduces
  // the number of too-easy subtrees that are generates.
  optional double shared_tree_split_min_dtime = 328 [default = 0.1];

  // Whether we enumerate all solutions of a problem without objective.
  //
  // WARNING:
  // - This can be used with num_workers > 1 but then each solutions can be
  //   found more than once, so it is up to the client to deduplicate them.
  // - If keep_all_feasible_solutions_in_presolve is unset, we will set it to
  //   true as otherwise, many feasible solution can just be removed by the
  //   presolve. It is still possible to manually set this to false if one only
  //   wants to enumerate all solutions of the presolved model.
  optional bool enumerate_all_solutions = 87 [default = false];

  // If true, we disable the presolve reductions that remove feasible solutions
  // from the search space. Such solution are usually dominated by a "better"
  // solution that is kept, but depending on the situation, we might want to
  // keep all solutions.
  //
  // A trivial example is when a variable is unused. If this is true, then the
  // presolve will not fix it to an arbitrary value and it will stay in the
  // search space.
  optional bool keep_all_feasible_solutions_in_presolve = 173 [default = false];

  // If true, add information about the derived variable domains to the
  // CpSolverResponse. It is an option because it makes the response slighly
  // bigger and there is a bit more work involved during the postsolve to
  // construct it, but it should still have a low overhead. See the
  // tightened_variables field in CpSolverResponse for more details.
  optional bool fill_tightened_domains_in_response = 132 [default = false];

  // If true, the final response addition_solutions field will be filled with
  // all solutions from our solutions pool.
  //
  // Note that if both this field and enumerate_all_solutions is true, we will
  // copy to the pool all of the solution found. So if solution_pool_size is big
  // enough, you can get all solutions this way instead of using the solution
  // callback.
  //
  // Note that this only affect the "final" solution, not the one passed to the
  // solution callbacks.
  optional bool fill_additional_solutions_in_response = 194 [default = false];

  // If true, the solver will add a default integer branching strategy to the
  // already defined search strategy. If not, some variable might still not be
  // fixed at the end of the search. For now we assume these variable can just
  // be set to their lower bound.
  optional bool instantiate_all_variables = 106 [default = true];

  // If true, then the precedences propagator try to detect for each variable if
  // it has a set of "optional incoming arc" for which at least one of them is
  // present. This is usually useful to have but can be slow on model with a lot
  // of precedence.
  optional bool auto_detect_greater_than_at_least_one_of = 95 [default = true];

  // For an optimization problem, stop the solver as soon as we have a solution.
  optional bool stop_after_first_solution = 98 [default = false];

  // Mainly used when improving the presolver. When true, stops the solver after
  // the presolve is complete (or after loading and root level propagation).
  optional bool stop_after_presolve = 149 [default = false];
  optional bool stop_after_root_propagation = 252 [default = false];

  // LNS parameters.

  // Initial parameters for neighborhood generation.
  optional double lns_initial_difficulty = 307 [default = 0.5];
  optional double lns_initial_deterministic_limit = 308 [default = 0.1];

  // Testing parameters used to disable all lns workers.
  optional bool use_lns = 283 [default = true];

  // Experimental parameters to disable everything but lns.
  optional bool use_lns_only = 101 [default = false];

  // Size of the top-n different solutions kept by the solver.
  // This parameter must be > 0. Currently, having this larger than one mainly
  // impact the "base" solution chosen for a LNS/LS fragment.
  optional int32 solution_pool_size = 193 [default = 3];

  // If solution_pool_size is <= this, we will use DP to keep a "diverse" set
  // of solutions (the one further apart via hamming distance) in the pool.
  // Setting this to large value might be slow, especially if your solution are
  // large.
  optional int32 solution_pool_diversity_limit = 329 [default = 10];

  // In order to not get stuck in local optima, when this is non-zero, we try to
  // also work on "older" solutions with a worse objective value so we get a
  // chance to follow a different LS/LNS trajectory.
  optional int32 alternative_pool_size = 325 [default = 1];

  // Turns on relaxation induced neighborhood generator.
  optional bool use_rins_lns = 129 [default = true];

  // Adds a feasibility pump subsolver along with lns subsolvers.
  optional bool use_feasibility_pump = 164 [default = true];

  // Turns on neighborhood generator based on local branching LP. Based on Huang
  // et al., "Local Branching Relaxation Heuristics for Integer Linear
  // Programs", 2023.
  optional bool use_lb_relax_lns = 255 [default = true];

  // Only use lb-relax if we have at least that many workers.
  optional int32 lb_relax_num_workers_threshold = 296 [default = 16];

  // Rounding method to use for feasibility pump.
  enum FPRoundingMethod {
    // Rounds to the nearest integer value.
    NEAREST_INTEGER = 0;

    // Counts the number of linear constraints restricting the variable in the
    // increasing values (up locks) and decreasing values (down locks). Rounds
    // the variable in the direction of lesser locks.
    LOCK_BASED = 1;

    // Similar to lock based rounding except this only considers locks of active
    // constraints from the last lp solve.
    ACTIVE_LOCK_BASED = 3;

    // This is expensive rounding algorithm. We round variables one by one and
    // propagate the bounds in between. If none of the rounded values fall in
    // the continuous domain specified by lower and upper bound, we use the
    // current lower/upper bound (whichever one is closest) instead of rounding
    // the fractional lp solution value. If both the rounded values are in the
    // domain, we round to nearest integer.
    PROPAGATION_ASSISTED = 2;
  }
  optional FPRoundingMethod fp_rounding = 165 [default = PROPAGATION_ASSISTED];

  // If true, registers more lns subsolvers with different parameters.
  optional bool diversify_lns_params = 137 [default = false];

  // Randomize fixed search.
  optional bool randomize_search = 103 [default = false];

  // Search randomization will collect the top
  // 'search_random_variable_pool_size' valued variables, and pick one randomly.
  // The value of the variable is specific to each strategy.
  optional int64 search_random_variable_pool_size = 104 [default = 0];

  // Experimental code: specify if the objective pushes all tasks toward the
  // start of the schedule.
  optional bool push_all_tasks_toward_start = 262 [default = false];

  // If true, we automatically detect variables whose constraint are always
  // enforced by the same literal and we mark them as optional. This allows
  // to propagate them as if they were present in some situation.
  //
  // TODO(user): This is experimental and seems to lead to wrong optimal in
  // some situation. It should however gives correct solutions. Fix.
  optional bool use_optional_variables = 108 [default = false];

  // The solver usually exploit the LP relaxation of a model. If this option is
  // true, then whatever is infered by the LP will be used like an heuristic to
  // compute EXACT propagation on the IP. So with this option, there is no
  // numerical imprecision issues.
  optional bool use_exact_lp_reason = 109 [default = true];

  // This can be beneficial if there is a lot of no-overlap constraints but a
  // relatively low number of different intervals in the problem. Like 1000
  // intervals, but 1M intervals in the no-overlap constraints covering them.
  optional bool use_combined_no_overlap = 133 [default = false];

  // All at_most_one constraints with a size <= param will be replaced by a
  // quadratic number of binary implications.
  optional int32 at_most_one_max_expansion_size = 270 [default = 3];

  // Indicates if the CP-SAT layer should catch Control-C (SIGINT) signals
  // when calling solve. If set, catching the SIGINT signal will terminate the
  // search gracefully, as if a time limit was reached.
  optional bool catch_sigint_signal = 135 [default = true];

  // Stores and exploits "implied-bounds" in the solver. That is, relations of
  // the form literal => (var >= bound). This is currently used to derive
  // stronger cuts.
  optional bool use_implied_bounds = 144 [default = true];

  // Whether we try to do a few degenerate iteration at the end of an LP solve
  // to minimize the fractionality of the integer variable in the basis. This
  // helps on some problems, but not so much on others. It also cost of bit of
  // time to do such polish step.
  optional bool polish_lp_solution = 175 [default = false];

  // The internal LP tolerances used by CP-SAT. These applies to the internal
  // and scaled problem. If the domains of your variables are large it might be
  // good to use lower tolerances. If your problem is binary with low
  // coefficients, it might be good to use higher ones to speed-up the lp
  // solves.
  optional double lp_primal_tolerance = 266 [default = 1e-7];
  optional double lp_dual_tolerance = 267 [default = 1e-7];

  // Temporary flag util the feature is more mature. This convert intervals to
  // the newer proto format that support affine start/var/end instead of just
  // variables.
  optional bool convert_intervals = 177 [default = true];

  // Whether we try to automatically detect the symmetries in a model and
  // exploit them. Currently, at level 1 we detect them in presolve and try
  // to fix Booleans. At level 2, we also do some form of dynamic symmetry
  // breaking during search. At level 3, we also detect symmetries for very
  // large models, which can be slow. At level 4, we try to break as much
  // symmetry as possible in presolve.
  optional int32 symmetry_level = 183 [default = 2];

  // When we have symmetry, it is possible to "fold" all variables from the same
  // orbit into a single variable, while having the same power of LP relaxation.
  // This can help significantly on symmetric problem. However there is
  // currently a bit of overhead as the rest of the solver need to do some
  // translation between the folded LP and the rest of the problem.
  optional bool use_symmetry_in_lp = 301 [default = false];

  // Experimental. This will compute the symmetry of the problem once and for
  // all. All presolve operations we do should keep the symmetry group intact
  // or modify it properly. For now we have really little support for this. We
  // will disable a bunch of presolve operations that could be supported.
  optional bool keep_symmetry_in_presolve = 303 [default = false];

  // Deterministic time limit for symmetry detection.
  optional double symmetry_detection_deterministic_time_limit = 302
      [default = 1.0];

  // The new linear propagation code treat all constraints at once and use
  // an adaptation of Bellman-Ford-Tarjan to propagate constraint in a smarter
  // order and potentially detect propagation cycle earlier.
  optional bool new_linear_propagation = 224 [default = true];

  // Linear constraints that are not pseudo-Boolean and that are longer than
  // this size will be split into sqrt(size) intermediate sums in order to have
  // faster propation in the CP engine.
  optional int32 linear_split_size = 256 [default = 100];

  // ==========================================================================
  // Linear programming relaxation
  // ==========================================================================

  // A non-negative level indicating the type of constraints we consider in the
  // LP relaxation. At level zero, no LP relaxation is used. At level 1, only
  // the linear constraint and full encoding are added. At level 2, we also add
  // all the Boolean constraints.
  optional int32 linearization_level = 90 [default = 1];

  // A non-negative level indicating how much we should try to fully encode
  // Integer variables as Boolean.
  optional int32 boolean_encoding_level = 107 [default = 1];

  // When loading a*x + b*y ==/!= c when x and y are both fully encoded.
  // The solver may decide to replace the linear equation by a set of clauses.
  // This is triggered if the sizes of the domains of x and y are below the
  // threshold.
  optional int32 max_domain_size_when_encoding_eq_neq_constraints = 191
      [default = 16];

  // The limit on the number of cuts in our cut pool. When this is reached we do
  // not generate cuts anymore.
  //
  // TODO(user): We should probably remove this parameters, and just always
  // generate cuts but only keep the best n or something.
  optional int32 max_num_cuts = 91 [default = 10000];

  // Control the global cut effort. Zero will turn off all cut. For now we just
  // have one level. Note also that most cuts are only used at linearization
  // level >= 2.
  optional int32 cut_level = 196 [default = 1];

  // For the cut that can be generated at any level, this control if we only
  // try to generate them at the root node.
  optional bool only_add_cuts_at_level_zero = 92 [default = false];

  // When the LP objective is fractional, do we add the cut that forces the
  // linear objective expression to be greater or equal to this fractional value
  // rounded up? We can always do that since our objective is integer, and
  // combined with MIR heuristic to reduce the coefficient of such cut, it can
  // help.
  optional bool add_objective_cut = 197 [default = false];

  // Whether we generate and add Chvatal-Gomory cuts to the LP at root node.
  // Note that for now, this is not heavily tuned.
  optional bool add_cg_cuts = 117 [default = true];

  // Whether we generate MIR cuts at root node.
  // Note that for now, this is not heavily tuned.
  optional bool add_mir_cuts = 120 [default = true];

  // Whether we generate Zero-Half cuts at root node.
  // Note that for now, this is not heavily tuned.
  optional bool add_zero_half_cuts = 169 [default = true];

  // Whether we generate clique cuts from the binary implication graph. Note
  // that as the search goes on, this graph will contains new binary clauses
  // learned by the SAT engine.
  optional bool add_clique_cuts = 172 [default = true];

  // Whether we generate RLT cuts. This is still experimental but can help on
  // binary problem with a lot of clauses of size 3.
  optional bool add_rlt_cuts = 279 [default = true];

  // Cut generator for all diffs can add too many cuts for large all_diff
  // constraints. This parameter restricts the large all_diff constraints to
  // have a cut generator.
  optional int32 max_all_diff_cut_size = 148 [default = 64];

  // For the lin max constraints, generates the cuts described in "Strong
  // mixed-integer programming formulations for trained neural networks" by Ross
  // Anderson et. (https://arxiv.org/pdf/1811.01988.pdf)
  optional bool add_lin_max_cuts = 152 [default = true];

  // In the integer rounding procedure used for MIR and Gomory cut, the maximum
  // "scaling" we use (must be positive). The lower this is, the lower the
  // integer coefficients of the cut will be. Note that cut generated by lower
  // values are not necessarily worse than cut generated by larger value. There
  // is no strict dominance relationship.
  //
  // Setting this to 2 result in the "strong fractional rouding" of Letchford
  // and Lodi.
  optional int32 max_integer_rounding_scaling = 119 [default = 600];

  // If true, we start by an empty LP, and only add constraints not satisfied
  // by the current LP solution batch by batch. A constraint that is only added
  // like this is known as a "lazy" constraint in the literature, except that we
  // currently consider all constraints as lazy here.
  optional bool add_lp_constraints_lazily = 112 [default = true];

  // Even at the root node, we do not want to spend too much time on the LP if
  // it is "difficult". So we solve it in "chunks" of that many iterations. The
  // solve will be continued down in the tree or the next time we go back to the
  // root node.
  optional int32 root_lp_iterations = 227 [default = 2000];

  // While adding constraints, skip the constraints which have orthogonality
  // less than 'min_orthogonality_for_lp_constraints' with already added
  // constraints during current call. Orthogonality is defined as 1 -
  // cosine(vector angle between constraints). A value of zero disable this
  // feature.
  optional double min_orthogonality_for_lp_constraints = 115 [default = 0.05];

  // Max number of time we perform cut generation and resolve the LP at level 0.
  optional int32 max_cut_rounds_at_level_zero = 154 [default = 1];

  // If a constraint/cut in LP is not active for that many consecutive OPTIMAL
  // solves, remove it from the LP. Note that it might be added again later if
  // it become violated by the current LP solution.
  optional int32 max_consecutive_inactive_count = 121 [default = 100];

  // These parameters are similar to sat clause management activity parameters.
  // They are effective only if the number of generated cuts exceed the storage
  // limit. Default values are based on a few experiments on miplib instances.
  optional double cut_max_active_count_value = 155 [default = 1e10];
  optional double cut_active_count_decay = 156 [default = 0.8];

  // Target number of constraints to remove during cleanup.
  optional int32 cut_cleanup_target = 157 [default = 1000];

  // Add that many lazy constraints (or cuts) at once in the LP. Note that at
  // the beginning of the solve, we do add more than this.
  optional int32 new_constraints_batch_size = 122 [default = 50];

  // All the "exploit_*" parameters below work in the same way: when branching
  // on an IntegerVariable, these parameters affect the value the variable is
  // branched on. Currently the first heuristic that triggers win in the order
  // in which they appear below.
  //
  // TODO(user): Maybe do like for the restart algorithm, introduce an enum
  // and a repeated field that control the order on which these are applied?

  // If true and the Lp relaxation of the problem has an integer optimal
  // solution, try to exploit it. Note that since the LP relaxation may not
  // contain all the constraints, such a solution is not necessarily a solution
  // of the full problem.
  optional bool exploit_integer_lp_solution = 94 [default = true];

  // If true and the Lp relaxation of the problem has a solution, try to exploit
  // it. This is same as above except in this case the lp solution might not be
  // an integer solution.
  optional bool exploit_all_lp_solution = 116 [default = true];

  // When branching on a variable, follow the last best solution value.
  optional bool exploit_best_solution = 130 [default = false];

  // When branching on a variable, follow the last best relaxation solution
  // value. We use the relaxation with the tightest bound on the objective as
  // the best relaxation solution.
  optional bool exploit_relaxation_solution = 161 [default = false];

  // When branching an a variable that directly affect the objective,
  // branch on the value that lead to the best objective first.
  optional bool exploit_objective = 131 [default = true];

  // Infer products of Boolean or of Boolean time IntegerVariable from the
  // linear constrainst in the problem. This can be used in some cuts, altough
  // for now we don't really exploit it.
  optional bool detect_linearized_product = 277 [default = false];

  // This should be better on integer problems.
  // But it is still work in progress.
  optional bool use_new_integer_conflict_resolution = 336 [default = false];

  // If true, and during integer conflict resolution (icr) the 1-UIP is an
  // integer literal for which we do not have an associated Boolean. Create one.
  optional bool create_1uip_boolean_during_icr = 341 [default = true];

  // ==========================================================================
  // MIP -> CP-SAT (i.e. IP with integer coeff) conversion parameters that are
  // used by our automatic "scaling" algorithm.
  //
  // Note that it is hard to do a meaningful conversion automatically and if
  // you have a model with continuous variables, it is best if you scale the
  // domain of the variable yourself so that you have a relevant precision for
  // the application at hand. Same for the coefficients and constraint bounds.
  // ==========================================================================

  // We need to bound the maximum magnitude of the variables for CP-SAT, and
  // that is the bound we use. If the MIP model expect larger variable value in
  // the solution, then the converted model will likely not be relevant.
  optional double mip_max_bound = 124 [default = 1e7];

  // All continuous variable of the problem will be multiplied by this factor.
  // By default, we don't do any variable scaling and rely on the MIP model to
  // specify continuous variable domain with the wanted precision.
  optional double mip_var_scaling = 125 [default = 1.0];

  // If this is false, then mip_var_scaling is only applied to variables with
  // "small" domain. If it is true, we scale all floating point variable
  // independenlty of their domain.
  optional bool mip_scale_large_domain = 225 [default = false];

  // If true, some continuous variable might be automatically scaled. For now,
  // this is only the case where we detect that a variable is actually an
  // integer multiple of a constant. For instance, variables of the form k * 0.5
  // are quite frequent, and if we detect this, we will scale such variable
  // domain by 2 to make it implied integer.
  optional bool mip_automatically_scale_variables = 166 [default = true];

  // If one try to solve a MIP model with CP-SAT, because we assume all variable
  // to be integer after scaling, we will not necessarily have the correct
  // optimal. Note however that all feasible solutions are valid since we will
  // just solve a more restricted version of the original problem.
  //
  // This parameters is here to prevent user to think the solution is optimal
  // when it might not be. One will need to manually set this to false to solve
  // a MIP model where the optimal might be different.
  //
  // Note that this is tested after some MIP presolve steps, so even if not
  // all original variable are integer, we might end up with a pure IP after
  // presolve and after implied integer detection.
  optional bool only_solve_ip = 222 [default = false];

  // When scaling constraint with double coefficients to integer coefficients,
  // we will multiply by a power of 2 and round the coefficients. We will choose
  // the lowest power such that we have no potential overflow (see
  // mip_max_activity_exponent) and the worst case constraint activity error
  // does not exceed this threshold.
  //
  // Note that we also detect constraint with rational coefficients and scale
  // them accordingly when it seems better instead of using a power of 2.
  //
  // We also relax all constraint bounds by this absolute value. For pure
  // integer constraint, if this value if lower than one, this will not change
  // anything. However it is needed when scaling MIP problems.
  //
  // If we manage to scale a constraint correctly, the maximum error we can make
  // will be twice this value (once for the scaling error and once for the
  // relaxed bounds). If we are not able to scale that well, we will display
  // that fact but still scale as best as we can.
  optional double mip_wanted_precision = 126 [default = 1e-6];

  // To avoid integer overflow, we always force the maximum possible constraint
  // activity (and objective value) according to the initial variable domain to
  // be smaller than 2 to this given power. Because of this, we cannot always
  // reach the "mip_wanted_precision" parameter above.
  //
  // This can go as high as 62, but some internal algo currently abort early if
  // they might run into integer overflow, so it is better to keep it a bit
  // lower than this.
  optional int32 mip_max_activity_exponent = 127 [default = 53];

  // As explained in mip_precision and mip_max_activity_exponent, we cannot
  // always reach the wanted precision during scaling. We use this threshold to
  // enphasize in the logs when the precision seems bad.
  optional double mip_check_precision = 128 [default = 1e-4];

  // Even if we make big error when scaling the objective, we can always derive
  // a correct lower bound on the original objective by using the exact lower
  // bound on the scaled integer version of the objective. This should be fast,
  // but if you don't care about having a precise lower bound, you can turn it
  // off.
  optional bool mip_compute_true_objective_bound = 198 [default = true];

  // Any finite values in the input MIP must be below this threshold, otherwise
  // the model will be reported invalid. This is needed to avoid floating point
  // overflow when evaluating bounds * coeff for instance. We are a bit more
  // defensive, but in practice, users shouldn't use super large values in a
  // MIP.
  optional double mip_max_valid_magnitude = 199 [default = 1e20];

  // By default, any variable/constraint bound with a finite value and a
  // magnitude greater than the mip_max_valid_magnitude will result with a
  // invalid model. This flags change the behavior such that such bounds are
  // silently transformed to +\u221E or -\u221E.
  //
  // It is recommended to keep it at false, and create valid bounds.
  optional bool mip_treat_high_magnitude_bounds_as_infinity = 278
      [default = false];

  // Any value in the input mip with a magnitude lower than this will be set to
  // zero. This is to avoid some issue in LP presolving.
  optional double mip_drop_tolerance = 232 [default = 1e-16];

  // When solving a MIP, we do some basic floating point presolving before
  // scaling the problem to integer to be handled by CP-SAT. This control how
  // much of that presolve we do. It can help to better scale floating point
  // model, but it is not always behaving nicely.
  optional int32 mip_presolve_level = 261 [default = 2];
}
`;

// javascript/lib/executor_configuration.ts
var isBrowserMainThread = typeof window < "u" && typeof document < "u", isWorkerAvailable = typeof Worker < "u";
function resolveExecutorConfiguration(selection = "auto") {
  let configuration = typeof selection == "string" ? { type: selection } : selection;
  if (configuration.type !== "auto") {
    if (configuration.type === "server") return configuration;
    if (configuration.type !== "direct" && configuration.type !== "worker")
      throw new TypeError("Unsupported executor type.");
    if (typeof __ORTOOLS_WORKERD__ < "u" && __ORTOOLS_WORKERD__ && configuration.type === "worker")
      throw new Error("Cloudflare Workers only support single-threaded execution. Use the direct executor.");
    return warnSingleThreadedBrowser(), configuration;
  }
  return isSingleThreadedBrowser() ? (warnSingleThreadedBrowser(), { type: "direct" }) : { type: isBrowserMainThread && isWorkerAvailable ? "worker" : "direct" };
}

// javascript/lib/solver_job.ts
function createAbortError(signal) {
  if (signal.reason instanceof Error) return signal.reason;
  let message = signal.reason === void 0 ? "The solver job was aborted." : String(signal.reason);
  if (typeof DOMException < "u") return new DOMException(message, "AbortError");
  let error = new Error(message);
  return error.name = "AbortError", error;
}
async function executeSolverJob(executor2, request, options) {
  if (options.signal?.aborted) throw createAbortError(options.signal);
  let callbackFailure, nativeCallbackFailure, eventChain = Promise.resolve(), job, observersStopped = !1, releaseObservers, releaseCurrentObserver, observerStop = new Promise((resolve) => {
    releaseObservers = resolve;
  }), stopObservers = () => {
    observersStopped = !0, releaseCurrentObserver?.(), releaseObservers();
  }, failObserver = (error) => {
    callbackFailure || (callbackFailure = { error }, stopObservers(), job ? job.cancel().catch(() => {
    }) : queueMicrotask(() => {
      job?.cancel().catch(() => {
      });
    }));
  }, onEvent = (event) => {
    if (!(observersStopped || options.signal?.aborted)) {
      if (!callbackFailure)
        try {
          options.onEventSync?.(event);
        } catch (error) {
          failObserver(error);
        }
      !options.onEvent || observersStopped || (eventChain = eventChain.then(async () => {
        if (!observersStopped)
          try {
            let observed = options.onEvent(event), cancelled = new Promise((resolve) => {
              observersStopped ? resolve() : releaseCurrentObserver = resolve;
            });
            try {
              await Promise.race([observed, cancelled]);
            } finally {
              releaseCurrentObserver = void 0;
            }
          } catch (error) {
            failObserver(error);
          }
      }));
    }
  };
  job = executor2.execute(request, {
    resources: options.resources,
    onDispatch: options.onDispatch,
    onAbandonedResult: options.onAbandonedResult,
    onEvent,
    onCallback: options.onCallback ? (payload) => {
      if (nativeCallbackFailure) throw nativeCallbackFailure.error;
      try {
        return options.onCallback(payload);
      } catch (error) {
        throw nativeCallbackFailure ??= { error }, stopObservers(), error;
      }
    } : void 0
  });
  let abortFailure, onAbort = () => {
    !options.signal || abortFailure || (abortFailure = { error: createAbortError(options.signal) }, stopObservers(), job?.cancel().catch(() => {
    }));
  }, onInterrupt = () => {
    job && (job.interrupt?.() ?? job.cancel()).catch(() => {
    });
  };
  options.interruptSignal?.aborted ? job.interrupt?.().catch(() => {
  }) : options.interruptSignal?.addEventListener("abort", onInterrupt, { once: !0 }), options.signal?.addEventListener("abort", onAbort, { once: !0 }), options.signal?.aborted && onAbort();
  try {
    let response;
    try {
      response = await job.result;
    } catch (error) {
      if (stopObservers(), await Promise.race([eventChain, observerStop]), nativeCallbackFailure) throw nativeCallbackFailure.error;
      if (error instanceof Error && (error.name === "AbortError" || error.name === "TimeoutError" && abortFailure)) {
        if (callbackFailure) throw callbackFailure.error;
        if (abortFailure) throw abortFailure.error;
      }
      throw error;
    }
    if (await Promise.race([eventChain, observerStop]), await options.onSuccess?.(response), nativeCallbackFailure) throw nativeCallbackFailure.error;
    if (callbackFailure) throw callbackFailure.error;
    if (abortFailure) throw abortFailure.error;
    return response;
  } finally {
    stopObservers(), options.signal?.removeEventListener("abort", onAbort), options.interruptSignal?.removeEventListener("abort", onInterrupt);
  }
}

// javascript/lib/int64.ts
var INT64_MIN = -9223372036854775808n, INT64_MAX = 9223372036854775807n;
function toInt64(value, label = "integer") {
  let exact;
  if (typeof value == "number") {
    if (!Number.isSafeInteger(value))
      throw new RangeError(`${label} must be a safe integer or bigint, got ${value}`);
    exact = BigInt(value);
  } else if (typeof value == "bigint")
    exact = value;
  else
    throw new TypeError(`${label} must be a safe integer or bigint`);
  if (exact < INT64_MIN || exact > INT64_MAX)
    throw new RangeError(`${label} is outside signed int64 range: ${exact}`);
  return exact;
}

// javascript/lib/generated/cp_model.ts
var CpSolverStatus = /* @__PURE__ */ ((CpSolverStatus2) => (CpSolverStatus2[CpSolverStatus2.UNKNOWN = 0] = "UNKNOWN", CpSolverStatus2[CpSolverStatus2.MODEL_INVALID = 1] = "MODEL_INVALID", CpSolverStatus2[CpSolverStatus2.FEASIBLE = 2] = "FEASIBLE", CpSolverStatus2[CpSolverStatus2.INFEASIBLE = 3] = "INFEASIBLE", CpSolverStatus2[CpSolverStatus2.OPTIMAL = 4] = "OPTIMAL", CpSolverStatus2))(CpSolverStatus || {});

// javascript/lib/cp_sat/api.ts
var isBrowserMainThread2 = typeof window < "u" && typeof document < "u";
async function createCpSatWorker() {
  return new Worker(
    new URL("./worker.js", import.meta.url),
    { type: "module", name: "ortools-executor-cp-sat" }
  );
}
var directCpSatExecutor = new DirectCpSatExecutor(), workerCpSatExecutor = new SolverWorkerExecutor(
  cpSatProtocol,
  createCpSatWorker,
  !0
), ignoreCpSatProgress = () => {
};
function createCpSatExecutor(selection = "auto") {
  return createResolvedCpSatExecutor(resolveExecutorConfiguration(selection));
}
function createResolvedCpSatExecutor(executor2) {
  switch (executor2.type) {
    case "direct":
      return directCpSatExecutor;
    case "worker":
      return workerCpSatExecutor;
    case "server":
      return new SolverServerExecutor(cpSatProtocol, executor2);
  }
}
var protobufContext;
function createProtobufContext() {
  let schemas = {
    cp_model: cpModelProtoSchema,
    sat_parameters: satParametersProtoSchema
  }, lookup = nativeSchema(descriptorSet);
  return {
    schemas,
    modelType: lookup("operations_research.sat.CpModelProto"),
    responseType: lookup("operations_research.sat.CpSolverResponse"),
    parametersType: lookup("operations_research.sat.SatParameters")
  };
}
function getProtobufContext() {
  return protobufContext ??= createProtobufContext();
}
async function getSchemas() {
  return getProtobufContext().schemas;
}
function normalizeSatParameters(value, type2, path = "") {
  if (Array.isArray(value)) return value.map((entry) => normalizeSatParameters(entry, type2, path));
  if (value === null || typeof value != "object") return value;
  let names = /* @__PURE__ */ new Set();
  return Object.fromEntries(Object.entries(value).map(([key2, entry]) => {
    let name = key2.replace(/_([0-9])/g, "$1"), field = Object.prototype.hasOwnProperty.call(type2.field, name) ? type2.field[name] : void 0, qualifiedName = path ? `${path}.${key2}` : key2;
    if (!field) throw new Error(`CpSat.solve: unknown solver parameter "${qualifiedName}".`);
    if (names.has(field.name)) throw new Error(`CpSat.solve: duplicate solver parameter "${qualifiedName}".`);
    names.add(field.name);
    let resolved = field.message;
    return [field.jsonName, resolved !== void 0 ? normalizeSatParameters(entry, resolved, qualifiedName) : entry];
  }));
}
function encodeSatParameters(parametersType, params) {
  let normalized = normalizeSatParameters(params, parametersType);
  return encodeNative(parametersType, normalized);
}
function toCpSolverResponse(solverType, bytes) {
  return decodeNative(solverType, bytes);
}
function decodeCpSatEvent(solverType, event) {
  if (event.type === "solution") {
    let bytes = event.response;
    return { type: "solution", response: toCpSolverResponse(solverType, bytes), bytes };
  }
  return event;
}
async function createModel(model) {
  let { modelType: type2 } = getProtobufContext();
  return asNodeBuffer(encodeNative(type2, model));
}
async function solutionIsFeasible(model, values, options = {}) {
  return model.solutionIsFeasible(values, options);
}
async function solutionIsFeasibleProto(model, values, options = {}) {
  let captured = Array.from(values, (value) => toInt64(value, "solution value")), bytes = model instanceof Uint8Array ? new Uint8Array(model) : await createModel(model), result = await executeSolverJob(
    createCpSatExecutor(options.executor),
    { type: "checkSolution", model: bytes, values: captured },
    { onEvent: ignoreCpSatProgress, signal: options.signal }
  );
  if (result.type !== "solutionFeasible") throw new Error("CP-SAT executor returned the wrong solution-check payload.");
  return result.feasible;
}
async function exportModelText(model, options = {}) {
  let bytes = model instanceof Uint8Array ? new Uint8Array(model) : await createModel(model), result = await executeSolverJob(createCpSatExecutor(options.executor), { type: "exportModelText", input: bytes }, {
    onEvent: ignoreCpSatProgress,
    signal: options.signal
  });
  if (result.type !== "modelText") throw new Error("CP-SAT executor returned the wrong model export payload.");
  return result.text;
}
async function statistics(type2, input, options) {
  let result = await executeSolverJob(createCpSatExecutor(options.executor), { type: type2, input }, {
    onEvent: ignoreCpSatProgress,
    signal: options.signal
  });
  if (result.type !== "statistics") throw new Error("CP-SAT executor returned the wrong statistics payload.");
  return result.report;
}
async function modelStats(model, options = {}) {
  return statistics("modelStats", new Uint8Array(model), options);
}
async function responseStats(response, options = {}) {
  let bytes;
  if (response instanceof Uint8Array) bytes = new Uint8Array(response);
  else {
    let type2 = getProtobufContext().responseType;
    bytes = encodeNative(type2, response);
  }
  return statistics("responseStats", bytes, options);
}
async function executeSolve(modelBytes, options) {
  let eventMask = options.onEvent ? options.eventMask ?? { solution: !0, bestBound: !0, log: !0 } : {}, executor2 = options.executor, onEvent = async (event) => {
    let mappedEvent = decodeCpSatEvent(options.solverType, event);
    await options.onEvent?.(mappedEvent);
  }, response = await executeSolverJob(executor2, {
    type: "solve",
    model: modelBytes,
    parameters: options.solverParametersBytes,
    callbacks: {
      solution: !!eventMask.solution,
      bestBound: !!eventMask.bestBound,
      log: !!eventMask.log
    }
  }, {
    resources: options.resources,
    onEvent,
    signal: options.signal,
    interruptSignal: options.interruptSignal
  });
  if (response.type !== "solve")
    throw new Error("CP-SAT executor returned the wrong solve payload.");
  return response;
}
function schedulerResourcesFromParameters(parameters) {
  let threads = parameters.numWorkers;
  return threads !== void 0 && threads > 0 ? { threads } : void 0;
}
async function solveProto(modelBytes, options = {}) {
  let {
    executor: executor2,
    onEvent,
    eventMask,
    signal,
    interruptSignal,
    ...solverParameters
  } = options;
  if (solverParameters.numSearchWorkers !== void 0)
    throw new Error("numSearchWorkers is not supported; use numWorkers.");
  let { parametersType, responseType } = getProtobufContext(), solverParametersBytes = encodeSatParameters(parametersType, solverParameters), result = await executeSolve(new Uint8Array(modelBytes), {
    executor: createCpSatExecutor(executor2),
    solverParametersBytes,
    solverType: responseType,
    onEvent,
    eventMask,
    resources: schedulerResourcesFromParameters(solverParameters),
    signal,
    interruptSignal
  }), bytes = result.response, response = toCpSolverResponse(responseType, bytes);
  return { bytes, response, statistics: result.statistics };
}
async function solve(model, options = {}) {
  if (model instanceof Uint8Array)
    throw new TypeError("CpSat.solve() accepts a CpModel; use CpSat.solveProto() for serialized models.");
  return solveCpModel(model, options);
}
async function validate(model, options = {}) {
  let executor2 = createCpSatExecutor(options.executor), response = await executeSolverJob(executor2, {
    type: "validate",
    model: new Uint8Array(model)
  }, {
    onEvent: ignoreCpSatProgress,
    signal: options.signal
  });
  if (response.type !== "validate")
    throw new Error("CP-SAT executor returned the wrong validate payload.");
  return {
    ok: response.ok,
    message: response.message
  };
}
var CpSat = {
  solutionIsFeasible,
  solutionIsFeasibleProto,
  solve,
  solveProto,
  validate,
  exportModelText,
  modelStats,
  responseStats,
  getSchemas,
  createModel
};
isBrowserMainThread2 && (window.CpSat = CpSat);

// javascript/lib/callback_validation.ts
function synchronousCallbackResult(result, errorMessage) {
  if (result && typeof result.then == "function")
    throw Promise.resolve(result).catch(() => {
    }), new TypeError(errorMessage);
  return result;
}

// javascript/lib/cp_sat/high_level_api.ts
var INT64_MIN2 = INT64_MIN, INT64_MAX2 = INT64_MAX;
function assert2(condition, message) {
  if (!condition)
    throw new Error(message);
}
function rangeError(condition, message) {
  if (!condition)
    throw new RangeError(message);
}
function stateError(condition, message) {
  if (!condition)
    throw new Error(message);
}
function asInt64(value) {
  let exact = toInt64(value);
  return exact >= BigInt(Number.MIN_SAFE_INTEGER) && exact <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(exact) : exact;
}
function protoInt64ToBigInt(value) {
  return toInt64(value);
}
function protoInt64ToString(value) {
  return protoInt64ToBigInt(value).toString();
}
function compareProtoInt64(left, right) {
  let leftValue = protoInt64ToBigInt(left), rightValue = protoInt64ToBigInt(right);
  return leftValue < rightValue ? -1 : leftValue > rightValue ? 1 : 0;
}
function isInt64Min(value) {
  return protoInt64ToBigInt(value) === INT64_MIN;
}
function isInt64Max(value) {
  return protoInt64ToBigInt(value) === INT64_MAX;
}
function isProtoInt64Constant(value) {
  return typeof value == "number" || typeof value == "bigint";
}
function adjustedProtoInt64ToBigInt(value, offset) {
  return rangeError(isExactInteger(offset), "integer bounds require an integer expression offset"), protoInt64ToBigInt(value) - offset;
}
function adjustedProtoInt64ToString(value, offset) {
  return isExactInteger(offset) ? adjustedProtoInt64ToBigInt(value, offset).toString() : String(protoInt64ToNumber(value) - offset);
}
function compareAdjustedProtoInt64(left, right, offset) {
  if (!isExactInteger(offset)) {
    let leftValue2 = protoInt64ToNumber(left) - offset, rightValue2 = protoInt64ToNumber(right) - offset;
    return leftValue2 < rightValue2 ? -1 : leftValue2 > rightValue2 ? 1 : 0;
  }
  let leftValue = adjustedProtoInt64ToBigInt(left, offset), rightValue = adjustedProtoInt64ToBigInt(right, offset);
  return leftValue < rightValue ? -1 : leftValue > rightValue ? 1 : 0;
}
function adjustDomainEndpoint(value, offset) {
  if (isInt64Min(value) || isInt64Max(value))
    return value;
  rangeError(isExactInteger(offset), "integer constraints require an integer expression offset");
  let adjusted = protoInt64ToBigInt(value) - offset;
  return asInt64(adjusted < INT64_MIN ? INT64_MIN : adjusted > INT64_MAX ? INT64_MAX : adjusted);
}
function protoInt64ToNumber(value) {
  if (value === void 0) return 0;
  let exact = protoInt64ToBigInt(value);
  return rangeError(
    exact >= BigInt(Number.MIN_SAFE_INTEGER) && exact <= BigInt(Number.MAX_SAFE_INTEGER),
    `integer cannot be represented exactly as a JavaScript number: ${exact}`
  ), Number(exact);
}
function cloneProto(value) {
  return structuredClone(value);
}
var liveModelProtos = /* @__PURE__ */ new WeakMap();
function liveModelProto(model) {
  let proto = liveModelProtos.get(model);
  return assert2(proto, "CpModel has no internal proto"), proto;
}
function normalizeNumeric(value) {
  if (typeof value == "bigint") return toInt64(value);
  if (!Number.isFinite(value)) throw new TypeError(`expected finite numeric value, got ${value}`);
  return Number.isInteger(value) ? toInt64(value) : value;
}
function isExactInteger(value) {
  return typeof value == "bigint";
}
function numericIsZero(value) {
  return value === 0 || value === 0n;
}
function numericIsOne(value) {
  return value === 1 || value === 1n;
}
function numericIsNegativeOne(value) {
  return value === -1 || value === -1n;
}
function numericAdd(left, right) {
  if (isExactInteger(left) && isExactInteger(right)) return left + right;
  if (isExactInteger(left) || isExactInteger(right)) {
    let integer = isExactInteger(left) ? left : right, floating = isExactInteger(left) ? right : left;
    return rangeError(
      integer >= BigInt(Number.MIN_SAFE_INTEGER) && integer <= BigInt(Number.MAX_SAFE_INTEGER),
      "cannot combine an out-of-safe-range integer with a floating-point value"
    ), Number(integer) + floating;
  }
  return left + right;
}
function numericMultiply(left, right) {
  if (isExactInteger(left) && isExactInteger(right)) return left * right;
  if (isExactInteger(left) || isExactInteger(right)) {
    let integer = isExactInteger(left) ? left : right, floating = isExactInteger(left) ? right : left;
    return rangeError(
      integer >= BigInt(Number.MIN_SAFE_INTEGER) && integer <= BigInt(Number.MAX_SAFE_INTEGER),
      "cannot combine an out-of-safe-range integer with a floating-point value"
    ), Number(integer) * floating;
  }
  return left * right;
}
function numericNegate(value) {
  return -value;
}
function numericAbs(value) {
  return typeof value == "bigint" ? value < 0n ? -value : value : Math.abs(value);
}
function numericIsNegative(value) {
  return typeof value == "bigint" ? value < 0n : value < 0;
}
function numericToNumber(value) {
  return typeof value == "number" ? value : (rangeError(
    value >= BigInt(Number.MIN_SAFE_INTEGER) && value <= BigInt(Number.MAX_SAFE_INTEGER),
    `integer cannot be represented exactly as a JavaScript number: ${value}`
  ), Number(value));
}
function evaluateLinearExpression(response, expression) {
  let expr = LinearExpr.from(expression), value = expr.offset;
  for (let [index, coeff] of expr.terms) {
    let variableValue = response.solution?.[index];
    assert2(typeof variableValue == "bigint", `missing exact integer solution value for variable ${index}`), value = numericAdd(value, numericMultiply(coeff, variableValue));
  }
  return value;
}
function evaluateBooleanLiteral(response, literal) {
  let reference = literalIndex(literal);
  if (typeof reference == "boolean") return reference;
  let index = reference < 0 ? -reference - 1 : reference, value = response.solution?.[index];
  assert2(typeof value == "bigint", `missing exact integer solution value for literal ${index}`);
  let truth = value !== 0n;
  return reference < 0 ? !truth : truth;
}
function literalIndex(literal) {
  if (typeof literal == "number") {
    if (literal === 0) return !1;
    if (literal === 1) return !0;
    throw new TypeError("literal numeric constants must be 0 or 1");
  }
  if (literal === !0) return !0;
  if (literal === !1) return !1;
  if (!(literal instanceof NotBoolVar ? literal.variable.isBoolean() : literal instanceof IntVar && literal.isBoolean()))
    throw new TypeError("literal must be a Boolean variable or its negation");
  return literal.index;
}
function literalReferences(model, literals) {
  return Array.from(literals, (literal) => {
    let index = literalIndex(literal);
    return index === !0 ? model.newConstant(1).index : index === !1 ? model.newConstant(0).index : (assert2(literal instanceof IntVar || literal instanceof NotBoolVar, "literal must be a Boolean variable or its negation"), requireSameModel(model, literal.model, "literal"), index);
  });
}
function requireSameModel(model, owner, what) {
  if (model !== owner)
    throw new Error(`${what} belongs to a different CpModel`);
}
function mergeTerms(terms, index, coeff) {
  let next = numericAdd(terms.get(index) ?? 0n, coeff);
  numericIsZero(next) ? terms.delete(index) : terms.set(index, next);
}
function variableDisplayName(model, index) {
  return model === null ? `var${index}` : liveModelProto(model).variables?.[index]?.name || `var${index}`;
}
function renderLinearExprDisplay(node, model) {
  switch (node.kind) {
    case "const":
      return String(node.value);
    case "var":
      return variableDisplayName(model, node.index);
    case "not":
      return `not(${variableDisplayName(model, node.index)})`;
    case "mul": {
      let value = renderLinearExprDisplay(node.value, model);
      return numericIsOne(node.coeff) ? value : numericIsNegativeOne(node.coeff) ? `(-${value})` : `(${node.coeff} * ${value})`;
    }
    case "sum":
      return formatDisplaySum(node.values, model);
    case "weighted":
      return formatWeightedDisplaySum(node.values, node.coeffs, model);
  }
}
function renderLinearExprDisplayRepr(node, model) {
  switch (node.kind) {
    case "const":
      return isExactInteger(node.value) ? `IntConstant(${node.value})` : `FloatConstant(${node.value})`;
    case "var":
      return model?.getIntVarFromProtoIndex(node.index)?.repr() ?? `var${node.index}`;
    case "not":
      return `NotBooleanVariable(var_index=${node.index})`;
    case "mul": {
      let valueRepr = renderLinearExprDisplayRepr(node.value, model);
      return `${isExactInteger(node.coeff) ? "IntAffine" : "FloatAffine"}(expr=${valueRepr}, coeff=${node.coeff}, offset=0)`;
    }
    case "sum": {
      let values = [], integerOffset = 0n, floatOffset = 0, hasFloatOffset = !1;
      for (let value of node.values)
        value.kind === "const" ? isExactInteger(value.value) && !hasFloatOffset ? integerOffset += value.value : (hasFloatOffset = !0, floatOffset += numericToNumber(value.value)) : values.push(renderLinearExprDisplayRepr(value, model));
      return hasFloatOffset ? `SumArray(${values.join(", ")}, float_offset=${floatOffset + Number(integerOffset)})` : integerOffset !== 0n ? `SumArray(${values.join(", ")}, int_offset=${integerOffset})` : `SumArray(${values.join(", ")})`;
    }
    case "weighted":
      return `WeightedSum(${node.values.map((value) => renderLinearExprDisplayRepr(value, model)).join(", ")}, coeffs=[${node.coeffs.join(", ")}])`;
  }
}
function formatDisplaySum(values, model) {
  let nonConstantValues = [], constant = 0n;
  for (let value of values)
    value.kind === "const" ? constant = numericAdd(constant, value.value) : nonConstantValues.push(value);
  if ((!numericIsZero(constant) || nonConstantValues.length === 0) && nonConstantValues.push({ kind: "const", value: constant }), nonConstantValues.length === 0)
    return "0";
  let [first, ...rest] = nonConstantValues, text = renderLinearExprDisplay(first, model);
  for (let value of rest)
    value.kind === "const" && numericIsNegative(value.value) ? text += ` - ${numericAbs(value.value)}` : text += ` + ${renderLinearExprDisplay(value, model)}`;
  return nonConstantValues.length > 1 ? `(${text})` : text;
}
function formatWeightedDisplaySum(values, coeffs, model) {
  let pieces = [];
  for (let index = 0; index < values.length; index += 1) {
    let coeff = coeffs[index];
    if (numericIsZero(coeff))
      continue;
    let value = values[index];
    if (value.kind === "const") {
      let scaled = numericMultiply(value.value, coeff);
      numericIsZero(scaled) || pieces.push({ sign: numericIsNegative(scaled) ? -1 : 1, text: String(numericAbs(scaled)) });
      continue;
    }
    let sign = numericIsNegative(coeff) ? -1 : 1, absCoeff = numericAbs(coeff), valueText = renderLinearExprDisplay(value, model);
    pieces.push({ sign, text: numericIsOne(absCoeff) ? valueText : `${absCoeff} * ${valueText}` });
  }
  if (pieces.length === 0)
    return "0";
  let [first, ...rest] = pieces, text = first.sign < 0 ? `-${first.text}` : first.text;
  for (let piece of rest)
    text += piece.sign < 0 ? ` - ${piece.text}` : ` + ${piece.text}`;
  return pieces.length > 1 || pieces[0].sign < 0 ? `(${text})` : text;
}
function appendDisplaySumValues(values, node) {
  if (node.kind === "sum")
    for (let value of node.values) values.push(value);
  else
    values.push(node);
}
function unsupportedNativeOperatorCoercion() {
  throw new TypeError("native JavaScript operators are not supported for CP-SAT expressions; use the explicit high-level API methods");
}
function expressionList(first, rest) {
  return rest.length > 0 ? [first, ...rest] : typeof first == "number" || typeof first == "bigint" || first instanceof IntVar || first instanceof NotBoolVar || first instanceof LinearExpr ? [first] : Array.from(first);
}
function iterableValues(first, rest) {
  return rest.length > 0 ? [first, ...rest] : typeof first == "number" || typeof first == "bigint" || first instanceof IntVar || first instanceof NotBoolVar || first instanceof LinearExpr ? [first] : Array.from(first);
}
function literalList(first, rest) {
  return rest.length > 0 ? [first, ...rest] : typeof first == "number" || typeof first == "boolean" || first instanceof IntVar || first instanceof NotBoolVar ? [first] : Array.from(first);
}
var LinearExpr = class _LinearExpr {
  constructor(model, terms = /* @__PURE__ */ new Map(), offset = 0n, display = null) {
    this.model = model, this.terms = new Map(terms), this.offset = offset, this.display = display;
  }
  static constant(value) {
    let normalized = normalizeNumeric(value);
    return new _LinearExpr(null, /* @__PURE__ */ new Map(), normalized, { kind: "const", value: normalized });
  }
  static sum(values, ...rest) {
    return sum(values, ...rest);
  }
  static weightedSum(values, coeffs) {
    return weightedSum(values, coeffs);
  }
  static term(variable, coeff) {
    return term(variable, coeff);
  }
  static affine(expression, coeff, offset) {
    return _LinearExpr.from(expression).times(coeff).plus(offset);
  }
  static from(value) {
    if (typeof value == "number" || typeof value == "bigint")
      return _LinearExpr.constant(value);
    if (value instanceof _LinearExpr)
      return value;
    if (value instanceof NotBoolVar)
      return value.expr();
    if (!(value instanceof IntVar))
      throw new TypeError("expected integer variable or linear expression");
    return value.expr();
  }
  plus(value, coeff = 1n) {
    let normalizedCoeff = normalizeNumeric(coeff), other = numericIsOne(normalizedCoeff) ? _LinearExpr.from(value) : _LinearExpr.from(value).times(normalizedCoeff), model = this.model ?? other.model;
    this.model && other.model && requireSameModel(this.model, other.model, "linear expression");
    let terms = new Map(this.terms);
    for (let [index, termCoeff] of other.terms)
      mergeTerms(terms, index, termCoeff);
    let displayValues = [];
    return appendDisplaySumValues(displayValues, this.displayNodeForRendering()), appendDisplaySumValues(displayValues, other.displayNodeForRendering()), new _LinearExpr(model, terms, numericAdd(this.offset, other.offset), { kind: "sum", values: displayValues });
  }
  minus(value) {
    return this.plus(value, -1n);
  }
  times(coeff) {
    let normalizedCoeff = normalizeNumeric(coeff), terms = /* @__PURE__ */ new Map();
    for (let [index, termCoeff] of this.terms)
      mergeTerms(terms, index, numericMultiply(termCoeff, normalizedCoeff));
    let displayCoeff = normalizedCoeff, displayValue = this.displayNodeForRendering();
    return displayValue.kind === "mul" && (displayCoeff = numericMultiply(displayCoeff, displayValue.coeff), displayValue = displayValue.value), new _LinearExpr(this.model, terms, numericMultiply(this.offset, normalizedCoeff), {
      kind: "mul",
      coeff: displayCoeff,
      value: displayValue
    });
  }
  neg() {
    return this.times(-1n);
  }
  eq(value) {
    return new BoundedLinearExpr(this.minus(value), 0, 0);
  }
  ne(value) {
    return isProtoInt64Constant(value) && isInt64Min(value) ? new BoundedLinearExpr(this, asInt64(-9223372036854775807n), INT64_MAX2) : isProtoInt64Constant(value) && isInt64Max(value) ? new BoundedLinearExpr(this, INT64_MIN2, asInt64(9223372036854775806n)) : new BoundedLinearExpr(this.minus(value), INT64_MIN2, -1, [INT64_MIN2, -1, 1, INT64_MAX2]);
  }
  le(value) {
    return isProtoInt64Constant(value) ? new BoundedLinearExpr(this, INT64_MIN2, value) : new BoundedLinearExpr(this.minus(value), INT64_MIN2, 0);
  }
  lt(value) {
    if (isProtoInt64Constant(value) && isInt64Min(value))
      throw new RangeError("integer expressions cannot be less than INT_MIN");
    return new BoundedLinearExpr(this.minus(value), INT64_MIN2, -1);
  }
  ge(value) {
    return isProtoInt64Constant(value) ? new BoundedLinearExpr(this, value, INT64_MAX2) : new BoundedLinearExpr(this.minus(value), 0, INT64_MAX2);
  }
  gt(value) {
    if (isProtoInt64Constant(value) && isInt64Max(value))
      throw new RangeError("integer expressions cannot be greater than INT_MAX");
    return new BoundedLinearExpr(this.minus(value), 1, INT64_MAX2);
  }
  toProto() {
    let vars = [], coeffs = [];
    for (let [index, coeff] of this.terms)
      vars.push(index), rangeError(isExactInteger(coeff), "integer constraints require integer coefficients"), coeffs.push(asInt64(coeff));
    let proto = { vars, coeffs };
    return numericIsZero(this.offset) || (rangeError(isExactInteger(this.offset), "integer constraints require an integer offset"), proto.offset = asInt64(this.offset)), proto;
  }
  toString() {
    if (this.display)
      return renderLinearExprDisplay(this.display, this.model);
    if (this.terms.size === 1 && !numericIsZero(this.offset)) {
      let [[index, coeff]] = Array.from(this.terms), variable = this.model?.getIntVarFromProtoIndex(index);
      if (variable instanceof BoolVar && coeff === numericNegate(this.offset))
        return `(${this.offset} * not(${variable}))`;
    }
    let pieces = [], singleTermNeedsParens = !1;
    for (let [index, coeff] of this.terms) {
      let name = this.model === null ? `var${index}` : liveModelProto(this.model).variables?.[index]?.name || `var${index}`;
      numericIsOne(coeff) ? pieces.push(name) : numericIsNegativeOne(coeff) ? (pieces.push(`-${name}`), singleTermNeedsParens = !0) : (pieces.push(`${coeff} * ${name}`), singleTermNeedsParens = !0);
    }
    (!numericIsZero(this.offset) || pieces.length === 0) && (pieces.push(String(this.offset)), singleTermNeedsParens = !1);
    let [first, ...rest] = pieces, value = rest.reduce((text, piece) => piece.startsWith("-") ? `${text} - ${piece.slice(1)}` : `${text} + ${piece}`, first);
    return pieces.length > 1 || singleTermNeedsParens ? `(${value})` : value;
  }
  [Symbol.toPrimitive](hint) {
    return hint === "string" ? this.toString() : unsupportedNativeOperatorCoercion();
  }
  displayNodeForRendering() {
    if (this.display)
      return this.display;
    if (this.terms.size === 0)
      return { kind: "const", value: this.offset };
    let values = Array.from(this.terms, ([index, coeff]) => {
      let variable = { kind: "var", index };
      return numericIsOne(coeff) ? variable : { kind: "mul", coeff, value: variable };
    });
    return numericIsZero(this.offset) || values.push({ kind: "const", value: this.offset }), values.length === 1 ? values[0] : { kind: "sum", values };
  }
  hasFloatingPointTerms() {
    return !isExactInteger(this.offset) || Array.from(this.terms.values()).some((coeff) => !isExactInteger(coeff));
  }
  isInteger() {
    return !this.hasFloatingPointTerms();
  }
  repr() {
    if (this.terms.size === 0)
      return isExactInteger(this.offset) ? `IntConstant(${this.offset})` : `FloatConstant(${this.offset})`;
    if (this.terms.size === 1) {
      let [[index, coeff]] = Array.from(this.terms);
      if (numericIsOne(coeff) && numericIsZero(this.offset))
        return this.model?.getIntVarFromProtoIndex(index)?.repr() ?? String(this);
      let variableRepr = this.model?.getIntVarFromProtoIndex(index)?.repr() ?? `var${index}`;
      return isExactInteger(coeff) && isExactInteger(this.offset) ? `IntAffine(expr=${variableRepr}, coeff=${coeff}, offset=${this.offset})` : `FloatAffine(expr=${variableRepr}, coeff=${coeff}, offset=${this.offset})`;
    }
    if (this.display?.kind === "sum")
      return renderLinearExprDisplayRepr(this.display, this.model);
    let variables = Array.from(this.terms, ([index]) => this.model?.getIntVarFromProtoIndex(index)?.repr() ?? `var${index}`), coeffs = Array.from(this.terms.values());
    return numericIsZero(this.offset) && coeffs.every(numericIsOne) ? `SumArray(${variables.join(", ")})` : coeffs.every(isExactInteger) && isExactInteger(this.offset) ? `IntWeightedSum([${variables.join(", ")}], [${coeffs.join(", ")}], ${this.offset})` : `FloatWeightedSum([${variables.join(", ")}], [${coeffs.join(", ")}], ${this.offset})`;
  }
  toFloatObjective(maximize = !1) {
    return {
      vars: Array.from(this.terms.keys()),
      coeffs: Array.from(this.terms.values(), numericToNumber),
      offset: numericToNumber(this.offset),
      maximize
    };
  }
}, BoundedLinearExpr = class {
  constructor(expression, lowerOrDomain, upperBound, domain) {
    if (this.expression = LinearExpr.from(expression), lowerOrDomain instanceof Domain) {
      let flat = lowerOrDomain.flatIntervals;
      this.lowerBound = flat[0] ?? 0, this.upperBound = flat[flat.length - 1] ?? -1, this.domain = flat.length === 2 ? void 0 : flat;
    } else
      this.lowerBound = asInt64(lowerOrDomain), this.upperBound = asInt64(upperBound), this.domain = domain === void 0 ? void 0 : Domain.fromFlatIntervals(domain).flatIntervals;
  }
  get bounds() {
    return Domain.fromFlatIntervals(this.domain ?? [this.lowerBound, this.upperBound]);
  }
  get vars() {
    return Array.from(this.expression.terms.keys()).sort((a, b) => a - b).map((index) => (assert2(this.expression.model, "expression variables require a model"), this.expression.model.getIntVarFromProtoIndex(index)));
  }
  get coeffs() {
    return Array.from(this.expression.terms).sort(([a], [b]) => a - b).map(([, coefficient]) => coefficient);
  }
  get offset() {
    return this.expression.offset;
  }
  get ok() {
    if (!this.expression.isInteger()) return !1;
    try {
      toInt64(this.expression.offset);
      for (let [index, coefficient] of this.expression.terms) {
        if (!this.expression.model || !Number.isInteger(index) || index < 0 || index >= (liveModelProto(this.expression.model).variables?.length ?? 0)) return !1;
        toInt64(coefficient);
      }
      return !0;
    } catch {
      return !1;
    }
  }
  toString() {
    let normalizedExpression = new LinearExpr(this.expression.model, this.expression.terms, 0), expressionText = String(normalizedExpression), lower = adjustedProtoInt64ToString(this.lowerBound, this.expression.offset), upper = adjustedProtoInt64ToString(this.upperBound, this.expression.offset);
    if (this.domain !== void 0) {
      if (this.domain.length === 0) return `${expressionText} in []`;
      if (this.domain.length === 4 && isInt64Min(this.domain[0]) && protoInt64ToNumber(this.domain[1]) === -1 && protoInt64ToNumber(this.domain[2]) === 1 && isInt64Max(this.domain[3]))
        return `${expressionText} != ${numericNegate(this.expression.offset)}`;
      let [, firstUpper, secondLower] = this.domain.map(
        (value) => adjustedProtoInt64ToString(value, this.expression.offset)
      );
      if (isInt64Min(this.domain[0]) && secondLower !== void 0 && isInt64Max(this.domain[3])) {
        let firstUpperEnd = (BigInt(firstUpper) + 1n).toString(), secondLowerStart = (BigInt(secondLower) - 1n).toString();
        return `(${expressionText}) not in [${firstUpperEnd}, ${secondLowerStart}]`;
      }
      return `${expressionText} in [${this.domain.map((value) => adjustedProtoInt64ToString(value, this.expression.offset)).join(", ")}]`;
    }
    return isInt64Min(this.lowerBound) && isInt64Max(this.upperBound) ? `True (unbounded expr ${expressionText})` : isInt64Min(this.lowerBound) ? `${expressionText} <= ${upper}` : isInt64Max(this.upperBound) ? `${expressionText} >= ${lower}` : compareAdjustedProtoInt64(this.lowerBound, this.upperBound, this.expression.offset) === 0 ? `${expressionText} == ${lower}` : `${lower} <= ${expressionText} <= ${upper}`;
  }
  [Symbol.toPrimitive](hint) {
    return hint === "string" ? this.toString() : unsupportedNativeOperatorCoercion();
  }
};
function setProtoName(proto, name, kind) {
  if (typeof name != "string") throw new TypeError(`${kind} name must be a string`);
  assert2(proto, `${kind} no longer exists in model`), name === "" ? delete proto.name : proto.name = name;
}
var IntVar = class {
  constructor(model, index) {
    this.model = model;
    this.index = index;
  }
  get name() {
    return liveModelProto(this.model).variables?.[this.index]?.name ?? "";
  }
  set name(name) {
    setProtoName(liveModelProto(this.model).variables?.[this.index], name, "variable");
  }
  withName(name) {
    return this.name = name, this;
  }
  get domain() {
    let variable = liveModelProto(this.model).variables?.[this.index];
    return assert2(variable, "variable no longer exists in model"), Domain.fromFlatIntervals((variable.domain ?? []).map(protoInt64ToBigInt));
  }
  set domain(domain) {
    if (!(domain instanceof Domain)) throw new TypeError("variable domain must be a Domain");
    let variable = liveModelProto(this.model).variables?.[this.index];
    assert2(variable, "variable no longer exists in model"), variable.domain = domain.flatIntervals;
  }
  withDomain(domain) {
    return this.domain = domain, this;
  }
  /** Detached variable protobuf; edit a modelProto snapshot and rebuild to apply changes. */
  get proto() {
    let variable = liveModelProto(this.model).variables?.[this.index];
    return assert2(variable, "variable no longer exists in model"), cloneProto(variable);
  }
  get modelProto() {
    return this.model.modelProto;
  }
  expr() {
    return new LinearExpr(this.model, /* @__PURE__ */ new Map([[this.index, 1n]]), 0n, { kind: "var", index: this.index });
  }
  plus(value, coeff = 1n) {
    return this.expr().plus(value, coeff);
  }
  minus(value) {
    return this.expr().minus(value);
  }
  times(coeff) {
    return this.expr().times(coeff);
  }
  neg() {
    return this.expr().neg();
  }
  isInteger() {
    return !0;
  }
  isBoolean() {
    let domain = liveModelProto(this.model).variables?.[this.index]?.domain ?? [];
    return isBooleanDomain(domain);
  }
  negated() {
    if (!this.isBoolean())
      throw new TypeError("negated() is only supported for Boolean variables.");
    return new NotBoolVar(this);
  }
  toString() {
    let variable = liveModelProto(this.model).variables?.[this.index];
    if (variable?.name)
      return variable.name;
    let domain = variable?.domain ?? [];
    return domain.length >= 2 && protoInt64ToString(domain[0]) === protoInt64ToString(domain[1]) ? protoInt64ToString(domain[0]) : this.isBoolean() ? `b${this.index}` : `x${this.index}`;
  }
  [Symbol.toPrimitive](hint) {
    return hint === "string" ? this.toString() : unsupportedNativeOperatorCoercion();
  }
  debugString() {
    let name = String(this), domain = liveModelProto(this.model).variables?.[this.index]?.domain ?? [];
    return `${name}(${formatDomain(domain)})`;
  }
  repr() {
    return this.debugString();
  }
  eq(value) {
    return this.expr().eq(value);
  }
  ne(value) {
    return this.expr().ne(value);
  }
  le(value) {
    return this.expr().le(value);
  }
  lt(value) {
    return this.expr().lt(value);
  }
  ge(value) {
    return this.expr().ge(value);
  }
  gt(value) {
    return this.expr().gt(value);
  }
}, BoolVar = class extends IntVar {
  get literalIndex() {
    return this.index;
  }
  not() {
    return this.negated();
  }
}, NotBoolVar = class {
  constructor(variable) {
    this.variable = variable;
    this.model = variable.model, this.index = -variable.index - 1;
  }
  get name() {
    return this.variable.name ? `not(${this.variable.name})` : "";
  }
  get modelProto() {
    return this.model.modelProto;
  }
  not() {
    return this.variable;
  }
  negated() {
    return this.variable;
  }
  plus(value, coeff = 1n) {
    return this.expr().plus(value, coeff);
  }
  minus(value) {
    return this.expr().minus(value);
  }
  times(coeff) {
    return this.expr().times(coeff);
  }
  neg() {
    return this.expr().neg();
  }
  isInteger() {
    return !0;
  }
  expr() {
    return new LinearExpr(this.model, /* @__PURE__ */ new Map([[this.variable.index, -1n]]), 1n, {
      kind: "not",
      index: this.variable.index
    });
  }
  toString() {
    return `not(${this.variable})`;
  }
  [Symbol.toPrimitive](hint) {
    return hint === "string" ? this.toString() : unsupportedNativeOperatorCoercion();
  }
  repr() {
    return `NotBooleanVariable(var_index=${this.variable.index})`;
  }
}, IntervalVar = class {
  constructor(model, index, start, size, end, isPresent) {
    this.model = model;
    this.index = index;
    this.start = start;
    this.size = size;
    this.end = end;
    this.isPresent = isPresent;
  }
  get name() {
    return liveModelProto(this.model).constraints?.[this.index]?.name ?? "";
  }
  set name(name) {
    let constraint = liveModelProto(this.model).constraints?.[this.index];
    assert2(constraint?.interval !== void 0, "interval no longer exists in model"), setProtoName(constraint, name, "interval");
  }
  withName(name) {
    return this.name = name, this;
  }
  /** Detached interval protobuf, excluding its containing constraint metadata. */
  get proto() {
    let interval = liveModelProto(this.model).constraints?.[this.index]?.interval;
    return assert2(interval, "interval no longer exists in model"), cloneProto(interval);
  }
  get modelProto() {
    return this.model.modelProto;
  }
  startExpr() {
    return this.start;
  }
  sizeExpr() {
    return this.size;
  }
  endExpr() {
    return this.end;
  }
  presenceLiterals() {
    return this.isPresent === void 0 ? [] : [this.isPresent];
  }
  toString() {
    return this.name || `interval${this.index}`;
  }
  repr() {
    let pieces = [
      `start = ${this.start}`,
      `size = ${this.size}`,
      `end = ${this.end}`
    ];
    return this.isPresent !== void 0 && pieces.push(`is_present = ${this.isPresent}`), `${this}(${pieces.join(", ")})`;
  }
}, Constraint = class {
  constructor(model, index) {
    this.model = model;
    this.index = index;
  }
  /** Detached constraint protobuf; nested fields and arrays are copied. */
  get proto() {
    let constraint = liveModelProto(this.model).constraints?.[this.index];
    return assert2(constraint, "constraint no longer exists in model"), cloneProto(constraint);
  }
  get modelProto() {
    return this.model.modelProto;
  }
  get name() {
    return liveModelProto(this.model).constraints?.[this.index]?.name ?? "";
  }
  set name(name) {
    setProtoName(liveModelProto(this.model).constraints?.[this.index], name, "constraint");
  }
  withName(name) {
    return this.name = name, this;
  }
  onlyEnforceIf(literals, ...rest) {
    let values = literalList(literals, rest), constraint = liveModelProto(this.model).constraints?.[this.index];
    return assert2(constraint, "constraint no longer exists in model"), constraint.enforcementLiteral = [
      ...constraint.enforcementLiteral ?? [],
      ...literalReferences(this.model, values)
    ], this;
  }
};
function simplifyLinearSum(values) {
  let constant = 0n, nonConstantValues = [];
  for (let value of values)
    typeof value == "number" || typeof value == "bigint" ? constant = numericAdd(constant, normalizeNumeric(value)) : nonConstantValues.push(value);
  return nonConstantValues.length === 0 ? LinearExpr.constant(constant) : numericIsZero(constant) && nonConstantValues.length === 1 ? nonConstantValues[0] : null;
}
function combineLinearExpressions(values, scaleByIndex, display) {
  let model = null, terms = /* @__PURE__ */ new Map(), offset = 0n, index = 0;
  for (let value of values) {
    let scale = normalizeNumeric(scaleByIndex?.(index) ?? 1n), expression = LinearExpr.from(value);
    model && expression.model && requireSameModel(model, expression.model, "linear expression"), model ??= expression.model;
    for (let [termIndex, termCoeff] of expression.terms)
      mergeTerms(terms, termIndex, numericMultiply(termCoeff, scale));
    offset = numericAdd(offset, numericMultiply(expression.offset, scale)), index += 1;
  }
  return new LinearExpr(model, terms, offset, display ?? null);
}
function sum(values, ...rest) {
  let valueList = iterableValues(values, rest), simplified = simplifyLinearSum(valueList);
  if (simplified !== null)
    return simplified;
  let displayValues = valueList.map((value) => LinearExpr.from(value).displayNodeForRendering());
  return combineLinearExpressions(valueList, void 0, { kind: "sum", values: displayValues });
}
function weightedSum(values, coeffs) {
  let valueList = Array.from(values), coeffList = Array.from(coeffs);
  rangeError(valueList.length === coeffList.length, "weightedSum requires the same number of expressions and coefficients");
  let displayValues = valueList.map((value) => LinearExpr.from(value).displayNodeForRendering()), result = combineLinearExpressions(valueList, (index) => coeffList[index], {
    kind: "weighted",
    values: displayValues,
    coeffs: coeffList
  }), simplified = simplifyLinearSum([result]);
  return simplified !== null ? simplified : result;
}
function term(variable, coeff) {
  return LinearExpr.from(variable).times(coeff);
}
function formatDomain(domain) {
  let pieces = [];
  for (let index = 0; index < domain.length; index += 2) {
    let lower = domain[index], upper = domain[index + 1];
    if (upper === void 0)
      break;
    let lowerText = protoInt64ToString(lower), upperText = protoInt64ToString(upper);
    pieces.push(lowerText === upperText ? lowerText : `${lowerText}..${upperText}`);
  }
  return pieces.join(", ");
}
function isBooleanDomain(domain) {
  return domain.length === 2 && compareProtoInt64(domain[0], 0) >= 0 && compareProtoInt64(domain[1], 1) <= 0;
}
var Domain = class _Domain {
  constructor(lowerOrIntervals = [], upper) {
    let flat = upper !== void 0 ? [toInt64(lowerOrIntervals), toInt64(upper)] : typeof lowerOrIntervals == "number" || typeof lowerOrIntervals == "bigint" ? [toInt64(lowerOrIntervals), toInt64(lowerOrIntervals)] : Array.from(lowerOrIntervals, (value) => toInt64(value));
    rangeError(flat.length % 2 === 0, "flat domain intervals must contain pairs of bounds");
    let pairs = [];
    for (let index = 0; index < flat.length; index += 2)
      flat[index] <= flat[index + 1] && pairs.push([flat[index], flat[index + 1]]);
    pairs.sort(([left], [right]) => left < right ? -1 : left > right ? 1 : 0), this.intervals = [];
    for (let [lower, upperBound] of pairs) {
      let last = this.intervals.length - 1;
      last >= 0 && lower <= this.intervals[last] + 1n ? upperBound > this.intervals[last] && (this.intervals[last] = upperBound) : this.intervals.push(lower, upperBound);
    }
  }
  /** Detached bounds; editing them does not change this domain. */
  get flatIntervals() {
    return this.intervals.map(asInt64);
  }
  flattenedIntervals() {
    return this.flatIntervals;
  }
  static allValues() {
    return new _Domain(INT64_MIN, INT64_MAX);
  }
  static greaterOrEqual(value) {
    return new _Domain(value, INT64_MAX);
  }
  static lowerOrEqual(value) {
    return new _Domain(INT64_MIN, value);
  }
  static fromFlatIntervals(intervals) {
    return new _Domain(intervals);
  }
  static fromIntervals(intervals) {
    let flat = [];
    for (let interval of intervals) {
      let values = Array.from(interval, (value) => toInt64(value));
      rangeError(values.length === 1 || values.length === 2, "domain intervals must contain one or two bounds"), flat.push(values[0], values[1] ?? values[0]);
    }
    return new _Domain(flat);
  }
  static fromValues(values) {
    return new _Domain(Array.from(values, (value) => toInt64(value)).flatMap((value) => [value, value]));
  }
  isEmpty() {
    return this.intervals.length === 0;
  }
  contains(value) {
    let exact = toInt64(value);
    for (let index = 0; index < this.intervals.length; index += 2) {
      if (exact < this.intervals[index]) return !1;
      if (exact <= this.intervals[index + 1]) return !0;
    }
    return !1;
  }
  /** Like Python Domain.size(), cardinality saturates at INT64_MAX. */
  size() {
    let count = 0n;
    for (let index = 0; index < this.intervals.length; index += 2)
      if (count += this.intervals[index + 1] - this.intervals[index] + 1n, count >= INT64_MAX) return INT64_MAX;
    return count;
  }
  min() {
    return stateError(!this.isEmpty(), "empty domain has no minimum"), this.intervals[0];
  }
  max() {
    return stateError(!this.isEmpty(), "empty domain has no maximum"), this.intervals[this.intervals.length - 1];
  }
  isIncludedIn(domain) {
    let other = 0;
    for (let index = 0; index < this.intervals.length; index += 2) {
      for (; other < domain.intervals.length && this.intervals[index + 1] > domain.intervals[other + 1]; ) other += 2;
      if (other === domain.intervals.length || this.intervals[index] < domain.intervals[other]) return !1;
    }
    return !0;
  }
  overlapsWith(domain) {
    return !this.intersectionWith(domain).isEmpty();
  }
  intersectionWith(domain) {
    let flat = [];
    for (let left = 0, right = 0; left < this.intervals.length && right < domain.intervals.length; ) {
      let lower = this.intervals[left] > domain.intervals[right] ? this.intervals[left] : domain.intervals[right], upper = this.intervals[left + 1] < domain.intervals[right + 1] ? this.intervals[left + 1] : domain.intervals[right + 1];
      lower <= upper && flat.push(lower, upper), this.intervals[left + 1] < domain.intervals[right + 1] ? left += 2 : right += 2;
    }
    return new _Domain(flat);
  }
  unionWith(domain) {
    return new _Domain([...this.intervals, ...domain.intervals]);
  }
  additionWith(domain) {
    let flat = [];
    for (let left = 0; left < this.intervals.length; left += 2)
      for (let right = 0; right < domain.intervals.length; right += 2) {
        let lower = this.intervals[left] + domain.intervals[right], upper = this.intervals[left + 1] + domain.intervals[right + 1];
        lower > INT64_MAX || upper < INT64_MIN || flat.push(
          lower < INT64_MIN ? INT64_MIN : lower,
          upper > INT64_MAX ? INT64_MAX : upper
        );
      }
    return new _Domain(flat);
  }
  complement() {
    let flat = [], next = INT64_MIN;
    for (let index = 0; index < this.intervals.length; index += 2) {
      if (next < this.intervals[index] && flat.push(next, this.intervals[index] - 1n), this.intervals[index + 1] === INT64_MAX) return new _Domain(flat);
      next = this.intervals[index + 1] + 1n;
    }
    return flat.push(next, INT64_MAX), new _Domain(flat);
  }
  negation() {
    let flat = [];
    for (let index = this.intervals.length - 2; index >= 0; index -= 2)
      this.intervals[index + 1] !== INT64_MIN && flat.push(-this.intervals[index + 1], this.intervals[index] === INT64_MIN ? INT64_MAX : -this.intervals[index]);
    return new _Domain(flat);
  }
  toString() {
    if (this.isEmpty()) return "[]";
    let pieces = [];
    for (let index = 0; index < this.intervals.length; index += 2) {
      let lower = this.intervals[index], upper = this.intervals[index + 1];
      pieces.push(lower === upper ? `[${lower}]` : `[${lower},${upper}]`);
    }
    return pieces.join("");
  }
  repr() {
    return `Domain(${this})`;
  }
}, CpModel = class _CpModel {
  constructor(model) {
    this.constantIndexes = /* @__PURE__ */ new Map();
    this.intVariables = /* @__PURE__ */ new Map();
    this.model = model === void 0 ? { variables: [], constraints: [] } : cloneProto(model), liveModelProtos.set(this, this.model);
    for (let [index, variable] of (this.model.variables ?? []).entries()) {
      let domain = variable.domain ?? [];
      domain.length === 2 && compareProtoInt64(domain[0], domain[1]) === 0 && this.constantIndexes.set(protoInt64ToBigInt(domain[0]), index);
    }
  }
  get name() {
    return this.model.name ?? "";
  }
  set name(name) {
    this.model.name = name;
  }
  get modelProto() {
    return cloneProto(this.model);
  }
  clone() {
    return new _CpModel(this.model);
  }
  removeAllNames() {
    this.model.name = "";
    for (let variable of this.model.variables ?? [])
      variable.name = "";
    for (let constraint of this.model.constraints ?? [])
      constraint.name = "";
  }
  newIntVar(lb, ub, name = "") {
    let index = this.model.variables?.length ?? 0, domain = [asInt64(lb), asInt64(ub)];
    this.model.variables?.push(compareProtoInt64(domain[0], domain[1]) <= 0 ? { name, domain } : { name });
    let variable = new IntVar(this, index);
    return this.intVariables.set(index, variable), variable;
  }
  newIntVarFromDomain(domain, name = "") {
    let index = this.model.variables?.length ?? 0, flatDomain = [...domain.flatIntervals];
    this.model.variables?.push({ name, domain: flatDomain });
    let variable = new IntVar(this, index);
    return this.intVariables.set(index, variable), variable;
  }
  newBoolVar(name = "") {
    let index = this.model.variables?.length ?? 0;
    this.model.variables?.push({ name, domain: [0, 1] });
    let variable = new BoolVar(this, index);
    return this.intVariables.set(index, variable), variable;
  }
  newConstant(value, name = "") {
    return name ? this.newIntVar(value, value, name) : this.getIntVarFromProtoIndex(this.constantIndex(value));
  }
  getIntVarFromProtoIndex(index) {
    rangeError(Number.isInteger(index), `variable index must be an integer, got ${index}`);
    let variables = this.model.variables ?? [];
    rangeError(index >= 0 && index < variables.length, `getIntVarFromProtoIndex: out of bound index ${index}`);
    let existing = this.intVariables.get(index);
    if (existing !== void 0)
      return existing;
    let variable = new IntVar(this, index);
    return this.intVariables.set(index, variable), variable;
  }
  getBoolVarFromProtoIndex(index) {
    let variable = this.getIntVarFromProtoIndex(index);
    if (!variable.isBoolean())
      throw new TypeError(`getBoolVarFromProtoIndex: index ${index} is not Boolean`);
    if (variable instanceof BoolVar)
      return variable;
    let boolVariable = new BoolVar(this, index);
    return this.intVariables.set(index, boolVariable), boolVariable;
  }
  getIntervalVarFromProtoIndex(index) {
    rangeError(Number.isInteger(index), `interval index must be an integer, got ${index}`);
    let constraints = this.model.constraints ?? [];
    rangeError(index >= 0 && index < constraints.length, `getIntervalVarFromProtoIndex: out of bound index ${index}`);
    let constraint = constraints[index];
    if (constraint?.interval === void 0)
      throw new TypeError(`getIntervalVarFromProtoIndex: index ${index} is not an interval`);
    let interval = constraint.interval;
    return new IntervalVar(
      this,
      index,
      this.expressionFromProto(interval.start),
      this.expressionFromProto(interval.size),
      this.expressionFromProto(interval.end),
      constraint.enforcementLiteral?.[0] === void 0 ? void 0 : this.literalFromProtoIndex(constraint.enforcementLiteral[0])
    );
  }
  constantIndex(value) {
    let exact = toInt64(value), existingIndex = this.constantIndexes.get(exact);
    if (existingIndex !== void 0) {
      let domain2 = this.model.variables?.[existingIndex]?.domain ?? [];
      if (domain2.length === 2 && protoInt64ToBigInt(domain2[0]) === exact && protoInt64ToBigInt(domain2[1]) === exact) return existingIndex;
      this.constantIndexes.delete(exact);
    }
    let index = this.model.variables?.length ?? 0, protoValue = asInt64(exact), domain = [protoValue, protoValue];
    return this.model.variables?.push({ domain }), this.constantIndexes.set(exact, index), index;
  }
  add(bound) {
    return bound === !0 ? this.addBoolOr([!0]) : bound === !1 ? this.addBoolOr([]) : this.addLinearConstraint(
      bound.expression,
      protoInt64ToBigInt(bound.lowerBound),
      protoInt64ToBigInt(bound.upperBound),
      bound.domain
    );
  }
  addLinearConstraint(expression, lb, ub, domain) {
    let expr = LinearExpr.from(expression);
    this.checkExpressionModel(expr), rangeError(expr.isInteger(), "linear constraints require integer expressions");
    let normalizedLb = asInt64(lb), normalizedUb = asInt64(ub);
    if (expr.terms.size === 0 && domain === void 0) {
      let exactOffset = expr.offset;
      return exactOffset >= protoInt64ToBigInt(normalizedLb) && exactOffset <= protoInt64ToBigInt(normalizedUb) ? this.pushConstraint({ boolAnd: { literals: [] } }) : this.pushConstraint({ boolOr: { literals: [] } });
    }
    let proto = expr.toProto(), adjustedDomain = (domain ?? [normalizedLb, normalizedUb]).map((value) => adjustDomainEndpoint(value, expr.offset));
    return this.pushConstraint({
      linear: {
        vars: proto.vars,
        coeffs: proto.coeffs,
        domain: adjustedDomain
      }
    });
  }
  /** Constrain an integer linear expression to a possibly sparse domain. */
  addLinearExpressionInDomain(expression, domain) {
    if (!(domain instanceof Domain)) throw new TypeError("addLinearExpressionInDomain requires a Domain");
    let expr = LinearExpr.from(expression);
    return this.checkExpressionModel(expr), rangeError(expr.isInteger(), "linear constraints require integer expressions"), expr.terms.size === 0 ? this.pushConstraint(domain.contains(expr.offset) ? { boolAnd: { literals: [] } } : { boolOr: { literals: [] } }) : this.addLinearConstraint(expr, INT64_MIN, INT64_MAX, domain.flatIntervals);
  }
  addEquality(left, right) {
    return this.add(LinearExpr.from(left).eq(right));
  }
  addAllDifferent(expressions, ...rest) {
    return this.pushConstraint({
      allDiff: { exprs: this.expressionProtos(expressionList(expressions, rest)) }
    });
  }
  addElement(index, expressions, target) {
    let exprs = Array.from(expressions);
    if (rangeError(exprs.length > 0, "addElement requires at least one expression"), typeof index == "number" || typeof index == "bigint") {
      let exactIndex = toInt64(index, "element index");
      return rangeError(exactIndex >= 0n && exactIndex < BigInt(exprs.length), `element index ${index} is out of range`), this.add(LinearExpr.from(target).eq(exprs[Number(exactIndex)]));
    }
    return this.pushConstraint({
      element: {
        linearIndex: this.expressionProto(index),
        exprs: this.expressionProtos(exprs),
        linearTarget: this.expressionProto(target)
      }
    });
  }
  addAllowedAssignments(expressions, tuples) {
    let exprs = this.expressionProtos(expressions);
    rangeError(exprs.length > 0, "addAllowedAssignments requires at least one expression");
    let values = Array.from(tuples, (tupleValue) => Array.from(tupleValue));
    for (let tupleValue of values)
      rangeError(tupleValue.length === exprs.length, "tuple arity does not match expression count");
    return this.pushConstraint({
      table: {
        exprs,
        values: values.flat().map(asInt64)
      }
    });
  }
  addForbiddenAssignments(expressions, tuples) {
    let constraint = this.addAllowedAssignments(expressions, tuples), proto = this.model.constraints?.[constraint.index];
    return assert2(proto?.table, "table constraint was not created"), proto.table.negated = !0, constraint;
  }
  addAutomaton(expressions, startingState, finalStates, transitions) {
    let exprs = this.expressionProtos(expressions), finalStateValues = Array.from(finalStates, asInt64), transitionValues = Array.from(transitions);
    rangeError(exprs.length > 0, "addAutomaton requires at least one expression"), rangeError(finalStateValues.length > 0, "addAutomaton requires at least one final state"), rangeError(transitionValues.length > 0, "addAutomaton requires at least one transition");
    let tails = [], labels = [], heads = [];
    for (let transition of transitionValues) {
      rangeError(transition.length === 3, "automaton transitions must contain tail, label, and head");
      let [tail, label, head] = transition;
      tails.push(asInt64(tail)), labels.push(asInt64(label)), heads.push(asInt64(head));
    }
    return this.pushConstraint({
      automaton: {
        exprs,
        startingState: asInt64(startingState),
        finalStates: finalStateValues,
        transitionTail: tails,
        transitionLabel: labels,
        transitionHead: heads
      }
    });
  }
  addCircuit(arcs) {
    let arcValues = Array.from(arcs);
    rangeError(arcValues.length > 0, "addCircuit requires at least one arc");
    let tails = [], heads = [], literals = [];
    for (let [tail, head, literal] of arcValues) {
      let [literalRef] = literalReferences(this, [literal]);
      tails.push(tail), heads.push(head), literals.push(literalRef);
    }
    return this.pushConstraint({ circuit: { tails, heads, literals } });
  }
  addMultipleCircuit(arcs) {
    let arcValues = Array.from(arcs);
    rangeError(arcValues.length > 0, "addMultipleCircuit requires at least one arc");
    let tails = [], heads = [], literals = [];
    for (let [tail, head, literal] of arcValues) {
      let [literalRef] = literalReferences(this, [literal]);
      tails.push(tail), heads.push(head), literals.push(literalRef);
    }
    return this.pushConstraint({ routes: { tails, heads, literals } });
  }
  addInverse(direct, inverse) {
    return this.pushConstraint({
      inverse: {
        fDirect: this.variableIndexes(direct),
        fInverse: this.variableIndexes(inverse)
      }
    });
  }
  addMaxEquality(target, expressions, ...rest) {
    return this.pushConstraint({
      linMax: {
        target: this.expressionProto(target),
        exprs: this.expressionProtos(expressionList(expressions, rest))
      }
    });
  }
  addMinEquality(target, expressions, ...rest) {
    let values = expressionList(expressions, rest);
    return this.pushConstraint({
      linMax: {
        target: LinearExpr.from(target).neg().toProto(),
        exprs: values.map((expression) => LinearExpr.from(expression).neg().toProto())
      }
    });
  }
  addAbsEquality(target, expression) {
    let expr = LinearExpr.from(expression);
    return this.addMaxEquality(target, [expr, expr.neg()]);
  }
  addDivisionEquality(target, numerator, denominator) {
    return this.pushConstraint({
      intDiv: {
        target: this.expressionProto(target),
        exprs: [this.expressionProto(numerator), this.expressionProto(denominator)]
      }
    });
  }
  addModuloEquality(target, expression, modulo) {
    return this.pushConstraint({
      intMod: {
        target: this.expressionProto(target),
        exprs: [this.expressionProto(expression), this.expressionProto(modulo)]
      }
    });
  }
  addMultiplicationEquality(target, expressions, ...rest) {
    return this.pushConstraint({
      intProd: {
        target: this.expressionProto(target),
        exprs: this.expressionProtos(expressionList(expressions, rest))
      }
    });
  }
  addImplication(left, right) {
    return this.pushConstraint({
      enforcementLiteral: literalReferences(this, [left]),
      boolAnd: { literals: literalReferences(this, [right]) }
    });
  }
  addBoolOr(literals, ...rest) {
    return this.pushConstraint({ boolOr: { literals: literalReferences(this, literalList(literals, rest)) } });
  }
  addAtLeastOne(literals, ...rest) {
    return this.addBoolOr(literals, ...rest);
  }
  addBoolAnd(literals) {
    return this.pushConstraint({ boolAnd: { literals: literalReferences(this, literals) } });
  }
  addBoolXor(literals) {
    return this.pushConstraint({ boolXor: { literals: literalReferences(this, literals) } });
  }
  addAtMostOne(literals) {
    return this.pushConstraint({ atMostOne: { literals: literalReferences(this, literals) } });
  }
  addExactlyOne(literals) {
    return this.pushConstraint({ exactlyOne: { literals: literalReferences(this, literals) } });
  }
  addMapDomain(variable, booleanVariables, offset = 0n) {
    requireSameModel(this, variable.model, "map domain variable");
    let exactOffset = toInt64(offset), literals = Array.from(booleanVariables);
    literalReferences(this, literals), literals.length && toInt64(exactOffset + BigInt(literals.length - 1), "map domain value");
    for (let [index, literal] of literals.entries()) {
      let value = exactOffset + BigInt(index), domain = new Domain(value);
      this.addLinearExpressionInDomain(variable, domain).onlyEnforceIf(literal), this.addLinearExpressionInDomain(variable, domain.complement()).onlyEnforceIf(literal.negated());
    }
  }
  newIntervalVar(start, size, end, name = "") {
    return this.pushInterval({ start, size, end, name });
  }
  newFixedSizeIntervalVar(start, size, name = "") {
    return this.pushInterval({ start, size, end: LinearExpr.from(start).plus(size), name });
  }
  newOptionalFixedSizeIntervalVar(start, size, isPresent, name = "") {
    return this.newOptionalIntervalVar(start, size, LinearExpr.from(start).plus(size), isPresent, name);
  }
  newOptionalIntervalVar(start, size, end, isPresent, name = "") {
    if (!(isPresent instanceof IntVar && isPresent.isBoolean() || isPresent instanceof NotBoolVar || typeof isPresent == "boolean" || isPresent === 0 || isPresent === 1))
      throw new TypeError("optional interval presence literal must be Boolean");
    return this.pushInterval({ start, size, end, isPresent, name });
  }
  addNoOverlap(intervals) {
    return this.pushConstraint({ noOverlap: { intervals: this.intervalIndexes(intervals) } });
  }
  addNoOverlap2D(xIntervals, yIntervals) {
    return this.pushConstraint({
      noOverlap2d: {
        xIntervals: this.intervalIndexes(xIntervals),
        yIntervals: this.intervalIndexes(yIntervals)
      }
    });
  }
  addCumulative(intervals, demands, capacity) {
    return this.pushConstraint({
      cumulative: {
        intervals: this.intervalIndexes(intervals),
        demands: this.expressionProtos(demands),
        capacity: this.expressionProto(capacity)
      }
    });
  }
  addReservoirConstraint(times, levelChanges, minLevel, maxLevel, activeLiterals) {
    let exactMinLevel = toInt64(minLevel), exactMaxLevel = toInt64(maxLevel);
    rangeError(exactMaxLevel >= exactMinLevel, "reservoir max level must be greater than or equal to min level"), rangeError(exactMaxLevel >= 0n, "reservoir max level must be nonnegative"), rangeError(exactMinLevel <= 0n, "reservoir min level must be nonpositive");
    let timeValues = Array.from(times), levelChangeValues = Array.from(levelChanges), activeLiteralValues = activeLiterals === void 0 ? void 0 : Array.from(activeLiterals);
    return rangeError(timeValues.length === levelChangeValues.length, "reservoir times and level changes must have the same length"), rangeError(
      activeLiteralValues === void 0 || activeLiteralValues.length === timeValues.length,
      "reservoir active literals and times must have the same length"
    ), this.pushConstraint({
      reservoir: {
        timeExprs: this.expressionProtos(timeValues),
        levelChanges: this.expressionProtos(levelChangeValues),
        minLevel: asInt64(exactMinLevel),
        maxLevel: asInt64(exactMaxLevel),
        activeLiterals: activeLiteralValues === void 0 ? void 0 : literalReferences(this, activeLiteralValues)
      }
    });
  }
  addDecisionStrategy(expressions, variableSelectionStrategy, domainReductionStrategy) {
    this.model.searchStrategy ??= [], this.model.searchStrategy.push({
      exprs: this.expressionProtos(expressions),
      variableSelectionStrategy,
      domainReductionStrategy
    });
  }
  addHint(variable, value) {
    let hintedValue = typeof value == "boolean" ? value ? 1n : 0n : toInt64(value), hintVariable = variable instanceof NotBoolVar ? variable.variable : variable, hintValue = variable instanceof NotBoolVar ? 1n - hintedValue : hintedValue;
    requireSameModel(this, hintVariable.model, "hint variable"), this.model.solutionHint ??= { vars: [], values: [] }, this.model.solutionHint.vars?.push(hintVariable.index), this.model.solutionHint.values?.push(asInt64(hintValue));
  }
  clearHints() {
    delete this.model.solutionHint;
  }
  addAssumption(literal) {
    let index = literalIndex(literal);
    assert2(typeof index == "number", "assumptions require variable literals"), assert2(
      literal instanceof IntVar || literal instanceof NotBoolVar,
      "assumptions require variable literals"
    ), requireSameModel(this, literal.model, "assumption literal"), this.model.assumptions ??= [], this.model.assumptions.push(index);
  }
  addAssumptions(literals) {
    for (let literal of literals)
      this.addAssumption(literal);
  }
  clearAssumptions() {
    this.model.assumptions = [];
  }
  minimize(expression) {
    let expr = LinearExpr.from(expression);
    if (this.checkExpressionModel(expr), expr.hasFloatingPointTerms()) {
      this.model.objective = void 0, this.model.floatingPointObjective = expr.toFloatObjective(!1);
      return;
    }
    let proto = expr.toProto();
    this.model.floatingPointObjective = void 0, this.model.objective = {
      vars: proto.vars,
      coeffs: proto.coeffs,
      offset: proto.offset === void 0 ? void 0 : numericToNumber(protoInt64ToBigInt(proto.offset))
    };
  }
  maximize(expression) {
    let originalExpr = LinearExpr.from(expression);
    if (this.checkExpressionModel(originalExpr), originalExpr.hasFloatingPointTerms()) {
      this.model.objective = void 0, this.model.floatingPointObjective = originalExpr.toFloatObjective(!0);
      return;
    }
    let expr = originalExpr.neg();
    this.checkExpressionModel(expr);
    let proto = expr.toProto();
    this.model.floatingPointObjective = void 0, this.model.objective = {
      vars: proto.vars,
      coeffs: proto.coeffs,
      offset: proto.offset === void 0 ? void 0 : numericToNumber(protoInt64ToBigInt(proto.offset)),
      scalingFactor: -1
    };
  }
  clearObjective() {
    delete this.model.objective, delete this.model.floatingPointObjective;
  }
  hasObjective() {
    return this.model.objective !== void 0 || this.model.floatingPointObjective !== void 0;
  }
  exportModelProto() {
    return CpSat.createModel(liveModelProto(this));
  }
  /** Check explicit values in native variable-index order, including constants. */
  solutionIsFeasible(values, options = {}) {
    return CpSat.solutionIsFeasibleProto(liveModelProto(this), values, options);
  }
  exportModelText(options = {}) {
    return CpSat.exportModelText(liveModelProto(this), options);
  }
  async modelStats(options = {}) {
    let modelBytes = await CpSat.createModel(liveModelProto(this));
    return CpSat.modelStats(modelBytes, options);
  }
  async validate(options = {}) {
    let modelBytes = await CpSat.createModel(this.model), validation = await CpSat.validate(modelBytes, options);
    return validation.ok ? "" : validation.message;
  }
  pushInterval(input) {
    let constraint = {
      name: input.name,
      interval: {
        start: this.expressionProto(input.start),
        size: this.expressionProto(input.size),
        end: this.expressionProto(input.end)
      }
    };
    for (let [part, expression] of Object.entries(constraint.interval))
      if ((expression.vars?.length ?? 0) > 1) throw new TypeError(`interval ${part} must be affine or constant`);
    input.isPresent !== void 0 && (constraint.enforcementLiteral = literalReferences(this, [input.isPresent]));
    let index = this.model.constraints?.length ?? 0;
    return this.model.constraints?.push(constraint), new IntervalVar(this, index, input.start, input.size, input.end, input.isPresent);
  }
  pushConstraint(constraint) {
    let index = this.model.constraints?.length ?? 0;
    return this.model.constraints?.push(constraint), new Constraint(this, index);
  }
  checkExpressionModel(expression) {
    expression.model && requireSameModel(this, expression.model, "linear expression");
  }
  expressionProto(expression) {
    let expr = LinearExpr.from(expression);
    return this.checkExpressionModel(expr), expr.toProto();
  }
  rebuildFromLinearExpressionProto(proto) {
    if (!proto || typeof proto != "object" || Array.isArray(proto) || proto instanceof Uint8Array) throw new TypeError("expected a LinearExpressionProto object");
    let vars = proto.vars ?? [], coeffs = proto.coeffs ?? [];
    if (!Array.isArray(vars) || !Array.isArray(coeffs)) throw new TypeError("expression vars and coeffs must be arrays");
    rangeError(vars.length === coeffs.length, "expression vars and coeffs lengths must match");
    let terms = /* @__PURE__ */ new Map();
    for (let index = 0; index < vars.length; index += 1) {
      let variable = this.getIntVarFromProtoIndex(vars[index]);
      mergeTerms(terms, variable.index, protoInt64ToBigInt(coeffs[index]));
    }
    let expression = new LinearExpr(this, terms, protoInt64ToBigInt(proto.offset ?? 0));
    return expression.toProto(), expression;
  }
  expressionFromProto(proto) {
    return proto === void 0 ? 0n : this.rebuildFromLinearExpressionProto(proto);
  }
  literalFromProtoIndex(index) {
    return index >= 0 ? this.getBoolVarFromProtoIndex(index) : this.getBoolVarFromProtoIndex(-index - 1).negated();
  }
  expressionProtos(expressions) {
    return Array.from(expressions, (expression) => this.expressionProto(expression));
  }
  variableIndexes(variables) {
    return Array.from(variables, (variable) => (requireSameModel(this, variable.model, "variable"), variable.index));
  }
  intervalIndexes(intervals) {
    return Array.from(intervals, (interval) => {
      if (!(interval instanceof IntervalVar))
        throw new TypeError("expected interval variable");
      return requireSameModel(this, interval.model, "interval"), interval.index;
    });
  }
}, setCallbackStopAction, runSolutionCallback, CpSolverSolutionCallback = class {
  constructor() {
    this.stopAction = null;
    this.currentResponse = null;
  }
  stopSearch() {
    this.stopAction?.();
  }
  /** Must return synchronously; use solve options.onEvent for asynchronous observers. */
  onSolutionCallback() {
  }
  value(expression) {
    return evaluateLinearExpression(this.requireCurrentResponse(), expression);
  }
  booleanValue(literal) {
    return evaluateBooleanLiteral(this.requireCurrentResponse(), literal);
  }
  get objectiveValue() {
    let response = this.requireCurrentResponse();
    return stateError(typeof response.objectiveValue == "number", "missing objective value"), response.objectiveValue;
  }
  get bestObjectiveBound() {
    let response = this.requireCurrentResponse();
    return stateError(typeof response.bestObjectiveBound == "number", "missing best objective bound"), response.bestObjectiveBound;
  }
  get wallTime() {
    return this.requireCurrentResponse().wallTime ?? 0;
  }
  hasResponse() {
    return this.currentResponse !== null;
  }
  get responseProto() {
    return structuredClone(this.requireCurrentResponse());
  }
  get numBooleans() {
    return protoInt64ToNumber(this.requireCurrentResponse().numBooleans);
  }
  get numConflicts() {
    return protoInt64ToNumber(this.requireCurrentResponse().numConflicts);
  }
  get numBranches() {
    return protoInt64ToNumber(this.requireCurrentResponse().numBranches);
  }
  get numIntegerPropagations() {
    return protoInt64ToNumber(this.requireCurrentResponse().numIntegerPropagations);
  }
  get numBinaryPropagations() {
    return protoInt64ToNumber(this.requireCurrentResponse().numBinaryPropagations);
  }
  get deterministicTime() {
    return this.requireCurrentResponse().deterministicTime ?? 0;
  }
  get userTime() {
    return this.requireCurrentResponse().userTime ?? 0;
  }
  static {
    setCallbackStopAction = (callback, action) => {
      callback.stopAction = action;
    }, runSolutionCallback = (callback, response) => {
      callback.currentResponse = structuredClone(response), synchronousCallbackResult(
        callback.onSolutionCallback(),
        "CP-SAT onSolutionCallback must return synchronously; use onEvent for asynchronous observers."
      );
    };
  }
  requireCurrentResponse() {
    if (!this.currentResponse)
      throw new Error("callback has not received a solver response");
    return this.currentResponse;
  }
}, createCpResult, captureCpResult;
async function solveCpModel(model, options = {}) {
  let variableCount = liveModelProto(model).variables?.length ?? 0, solver = new CpSolver();
  return await solver.solve(model, options), captureCpResult(solver, model, variableCount);
}
var CpResult = class _CpResult {
  constructor(model, response, variableCount, statistics2) {
    this.model = model;
    this.variableCount = variableCount;
    this.statistics = statistics2;
    this.answer = response === null ? null : cloneProto(response), this.status = this.answer?.status;
  }
  static {
    createCpResult = (model, response, variableCount, statistics2) => new _CpResult(model, response, variableCount, statistics2);
  }
  get response() {
    return this.answer === null ? null : cloneProto(this.answer);
  }
  get hasSolution() {
    return this.status === 4 /* OPTIMAL */ || this.status === 2 /* FEASIBLE */ || this.status === "OPTIMAL" || this.status === "FEASIBLE";
  }
  value(expression) {
    let expr = LinearExpr.from(expression);
    if (expr.model !== null && expr.model !== this.model)
      throw new Error("Expression belongs to a different CpModel.");
    if ([...expr.terms.keys()].some((index) => index >= this.variableCount))
      throw new Error("Expression uses a variable added after this solve.");
    return evaluateLinearExpression(this.requireSolution(), expression);
  }
  booleanValue(literal) {
    if (literal instanceof IntVar && literal.model !== this.model || literal instanceof NotBoolVar && literal.variable.model !== this.model)
      throw new Error("Literal belongs to a different CpModel.");
    if ((literal instanceof NotBoolVar ? literal.variable.index : literal instanceof IntVar ? literal.index : -1) >= this.variableCount) throw new Error("Literal was added after this solve.");
    return evaluateBooleanLiteral(this.requireSolution(), literal);
  }
  get objectiveValue() {
    return this.hasSolution ? this.answer?.objectiveValue ?? null : null;
  }
  get bestObjectiveBound() {
    return this.answer?.bestObjectiveBound ?? null;
  }
  get wallTime() {
    return this.requireResponse().wallTime ?? 0;
  }
  get userTime() {
    return this.requireResponse().userTime ?? 0;
  }
  get deterministicTime() {
    return this.requireResponse().deterministicTime ?? 0;
  }
  get numIntegers() {
    return protoInt64ToNumber(this.requireResponse().numIntegers);
  }
  get numBooleans() {
    return protoInt64ToNumber(this.requireResponse().numBooleans);
  }
  get numConflicts() {
    return protoInt64ToNumber(this.requireResponse().numConflicts);
  }
  get numBranches() {
    return protoInt64ToNumber(this.requireResponse().numBranches);
  }
  get numIntegerPropagations() {
    return protoInt64ToNumber(this.requireResponse().numIntegerPropagations);
  }
  get numBinaryPropagations() {
    return protoInt64ToNumber(this.requireResponse().numBinaryPropagations);
  }
  get solveLog() {
    return this.requireResponse().solveLog;
  }
  get solutionInfo() {
    return this.requireResponse().solutionInfo ?? "";
  }
  statusName() {
    return cpSolverStatusName(this.status);
  }
  sufficientAssumptionsForInfeasibility() {
    return [...this.requireResponse().sufficientAssumptionsForInfeasibility ?? []];
  }
  responseStats() {
    return this.requireResponse(), stateError(this.statistics !== null, "native response statistics are unavailable"), this.statistics;
  }
  requireResponse() {
    return stateError(this.answer !== null, "solve result has no solver response"), this.answer;
  }
  requireSolution() {
    return stateError(this.hasSolution && this.answer !== null, "solve result has no solution"), this.answer;
  }
}, CpSolver = class {
  constructor() {
    this.stopAction = null;
    this.lastResponse = null;
    this.lastResult = null;
    this.lastResponseStatistics = null;
    this.solving = !1;
    this.parameters = {};
    /** Must return synchronously; use solve options.onEvent for asynchronous observers. */
    this.bestBoundCallback = null;
    /** Must return synchronously; use solve options.onEvent for asynchronous observers. */
    this.logCallback = null;
  }
  static {
    captureCpResult = (solver, model, variableCount) => createCpResult(model, solver.lastResponse, variableCount, solver.lastResponseStatistics);
  }
  stopSearch() {
    this.stopAction?.();
  }
  async solve(model, options = {}) {
    if (this.solving)
      throw new Error("CpSolver.solve() is already in progress.");
    this.solving = !0;
    try {
      return await this.solveOnce(model, options);
    } finally {
      this.solving = !1;
    }
  }
  async solveOnce(model, options) {
    let {
      executor: executor2,
      solutionCallback = null,
      onEvent,
      eventMask: requestedEventMask,
      signal,
      ...solverParameters
    } = options, controller = new AbortController(), stopped = !1;
    this.lastResponse = null, this.lastResult = null, this.lastResponseStatistics = null, this.stopAction = () => {
      stopped = !0, controller.abort();
    }, solutionCallback && setCallbackStopAction(solutionCallback, this.stopAction);
    try {
      let mergedParams = { ...this.parameters, ...solverParameters }, variableCount = liveModelProto(model).variables?.length ?? 0, modelBytes = await CpSat.createModel(liveModelProto(model)), userEventMask = requestedEventMask ?? (onEvent ? { solution: !0, bestBound: !0, log: !0 } : {}), eventMask = {
        solution: !!solutionCallback || !!userEventMask.solution,
        bestBound: !!this.bestBoundCallback || !!userEventMask.bestBound,
        log: !!this.logCallback || !!userEventMask.log
      }, result = await CpSat.solveProto(modelBytes, {
        ...mergedParams,
        executor: executor2,
        signal,
        interruptSignal: controller.signal,
        eventMask,
        onEvent: async (event) => {
          stopped && (event.type === "solution" || event.type === "bestBound" || event.type === "log") || (event.type === "solution" ? solutionCallback && runSolutionCallback(solutionCallback, event.response) : event.type === "bestBound" ? synchronousCallbackResult(
            this.bestBoundCallback?.(event.bound),
            "CP-SAT bestBoundCallback must return synchronously; use onEvent for asynchronous observers."
          ) : event.type === "log" && synchronousCallbackResult(
            this.logCallback?.(event.message),
            "CP-SAT logCallback must return synchronously; use onEvent for asynchronous observers."
          ), (event.type !== "solution" && event.type !== "bestBound" && event.type !== "log" || userEventMask[event.type]) && await onEvent?.(event));
        }
      });
      return this.lastResponse = result.response, this.lastResponseStatistics = result.statistics ?? null, this.lastResult = createCpResult(model, this.lastResponse, variableCount, this.lastResponseStatistics), result.response?.status;
    } finally {
      this.stopAction = null, solutionCallback && setCallbackStopAction(solutionCallback, null);
    }
  }
  /** @deprecated Use response on the CpResult returned by CpSat.solve(model). */
  get response() {
    return this.lastResponse === null ? null : cloneProto(this.lastResponse);
  }
  /** @deprecated Use responseStats() on the CpResult returned by CpSat.solve(model). */
  responseStats() {
    return this.requireResponse(), stateError(this.lastResponseStatistics !== null, "native response statistics are unavailable"), this.lastResponseStatistics;
  }
  /** @deprecated Use deterministicTime on the CpResult returned by CpSat.solve(model). */
  get deterministicTime() {
    let response = this.requireResponse();
    return stateError(typeof response.deterministicTime == "number", "missing deterministic time"), response.deterministicTime;
  }
  /** @deprecated Use numBinaryPropagations on the CpResult returned by CpSat.solve(model). */
  get numBinaryPropagations() {
    return protoInt64ToNumber(this.requireResponse().numBinaryPropagations);
  }
  /** @deprecated Use numIntegerPropagations on the CpResult returned by CpSat.solve(model). */
  get numIntegerPropagations() {
    return protoInt64ToNumber(this.requireResponse().numIntegerPropagations);
  }
  /** @deprecated Use userTime on the CpResult returned by CpSat.solve(model). */
  get userTime() {
    let response = this.requireResponse();
    return stateError(typeof response.userTime == "number", "missing user time"), response.userTime;
  }
  /** @deprecated Use solveLog on the CpResult returned by CpSat.solve(model). */
  get solveLog() {
    return this.requireResponse().solveLog;
  }
  /** @deprecated Use numIntegers on the CpResult returned by CpSat.solve(model). */
  get numIntegers() {
    return protoInt64ToNumber(this.requireResponse().numIntegers);
  }
  /** @deprecated Use solutionInfo on the CpResult returned by CpSat.solve(model). */
  get solutionInfo() {
    return this.requireResponse().solutionInfo ?? "";
  }
  /** @deprecated Use numBooleans on the CpResult returned by CpSat.solve(model). */
  get numBooleans() {
    return protoInt64ToNumber(this.requireResponse().numBooleans);
  }
  /** @deprecated Use numConflicts on the CpResult returned by CpSat.solve(model). */
  get numConflicts() {
    return protoInt64ToNumber(this.requireResponse().numConflicts);
  }
  /** @deprecated Use numBranches on the CpResult returned by CpSat.solve(model). */
  get numBranches() {
    return protoInt64ToNumber(this.requireResponse().numBranches);
  }
  /** @deprecated Use wallTime on the CpResult returned by CpSat.solve(model). */
  get wallTime() {
    return this.requireResponse().wallTime ?? 0;
  }
  /** @deprecated Use value() on the CpResult returned by CpSat.solve(model). */
  value(expression) {
    return this.requireResponse(), this.lastResult.value(expression);
  }
  /** @deprecated Use booleanValue() on the CpResult returned by CpSat.solve(model). */
  booleanValue(literal) {
    return this.requireResponse(), this.lastResult.booleanValue(literal);
  }
  /** @deprecated Use objectiveValue on the CpResult returned by CpSat.solve(model). */
  get objectiveValue() {
    let response = this.requireResponse();
    return stateError(typeof response.objectiveValue == "number", "missing objective value"), response.objectiveValue;
  }
  /** @deprecated Use bestObjectiveBound on the CpResult returned by CpSat.solve(model). */
  get bestObjectiveBound() {
    let response = this.requireResponse();
    return stateError(typeof response.bestObjectiveBound == "number", "missing best objective bound"), response.bestObjectiveBound;
  }
  statusName(status = this.lastResponse?.status) {
    return cpSolverStatusName(status);
  }
  /** @deprecated Use sufficientAssumptionsForInfeasibility() on the CpResult returned by CpSat.solve(model). */
  sufficientAssumptionsForInfeasibility() {
    return [...this.requireResponse().sufficientAssumptionsForInfeasibility ?? []];
  }
  requireResponse() {
    return stateError(this.lastResponse !== null, "solve() has not completed with a solver response"), this.lastResponse;
  }
};
function cpSolverStatusName(status) {
  return typeof status == "string" ? status : CpSolverStatus[status] ?? String(status);
}
function rebuildFromLinearExpressionProto(proto, model) {
  if (!(model instanceof CpModel)) throw new TypeError("expression reconstruction requires a CpModel");
  return model.rebuildFromLinearExpressionProto(proto);
}

// javascript/primer/ortools.ts
var file = (name) => new URL(name, import.meta.url).href, loader2 = createRuntimeLoader({
  loadFactory: async (url) => (await import(url)).default
}), load = async () => {
  try {
    return await loader2.loadRuntime("cp_sat_runtime", (flavor) => ({ jsUrl: file(`cp_sat_runtime${flavor === "jspi" ? "" : "_asyncify"}.js`), locateFile: file }));
  } catch (cause) {
    throw new Error(
      "CP-SAT could not be loaded. Check your connection and try again.",
      { cause }
    );
  }
}, executor = new DirectCpSatExecutor(load), schema = nativeSchema(descriptorSet), type = (name) => schema(`operations_research.sat.${name}`), encode = (name, value) => encodeNative(type(name), value), decode = (bytes) => decodeNative(type("CpSolverResponse"), bytes);
async function solve2(model, parameters = {}, { onLog, onSolution, onBound } = {}) {
  let module = await load(), stopFlag = module.ccall("cp_sat_interrupt_address", "number", [], []), stop = () => {
    Atomics.store(module.HEAPU8, stopFlag, 1);
  }, failure, operation = {
    type: "solve",
    model: encode("CpModelProto", model),
    parameters: encode("SatParameters", {
      ...singleThread(model, parameters),
      logToStdout: !1,
      logSearchProgress: !!onLog
    }),
    callbacks: {
      log: !!onLog,
      solution: !!onSolution,
      bestBound: !!onBound
    }
  }, onEvent = (event) => {
    if (!failure)
      try {
        event.type === "log" && onLog?.(event.message, stop), event.type === "bestBound" && onBound?.(event.bound, stop), event.type === "solution" && onSolution?.(decode(event.response), stop);
      } catch (error) {
        failure = { error }, stop();
      }
  }, result = await executor.execute(operation, { onEvent }).result;
  if (failure) throw failure.error;
  if (result.type !== "solve") throw new Error("Unexpected answer.");
  let response = decode(result.response);
  if (response.status === "MODEL_INVALID")
    throw new Error(`Model: ${await validate2(model) || response.solutionInfo}`);
  return { ...response, statistics: result.statistics };
}
function singleThread(model, parameters) {
  let isSingle = parameters.enumerateAllSolutions || parameters.enumerate_all_solutions || model.assumptions?.length, isChosen = "interleaveSearch" in parameters || "interleave_search" in parameters;
  return {
    ...parameters,
    ...isChosen && !isSingle ? {} : { interleaveSearch: !isSingle },
    interleaveBatchSize: 1,
    numWorkers: 1
  };
}
async function validate2(model) {
  let operation = { type: "validate", model: encode("CpModelProto", model) }, result = await executor.execute(operation, { onEvent() {
  } }).result;
  return result.type === "validate" ? result.message : "";
}
async function describeModel(model) {
  let operation = { type: "modelStats", input: encode("CpModelProto", model) }, result = await executor.execute(operation, { onEvent() {
  } }).result;
  return result.type === "statistics" ? result.report : "";
}
export {
  BoolVar,
  BoundedLinearExpr,
  Constraint,
  CpModel,
  CpResult,
  CpSolver,
  CpSolverSolutionCallback,
  Domain,
  IntVar,
  IntervalVar,
  LinearExpr,
  NotBoolVar,
  describeModel,
  rebuildFromLinearExpressionProto,
  solve2 as solve,
  solveCpModel,
  sum,
  term,
  validate2 as validate,
  weightedSum
};
