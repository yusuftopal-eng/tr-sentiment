// Browser/Node port of trsent.text and trsent.model. Must stay identical to the Python version:
// tests/test_parity.py runs this file with Node and compares scores to 1e-9.

const URL_RE = /https?:\/\/\S+|www\.\S+/g;
const FOLD = { ç: "c", ğ: "g", ı: "i", ö: "o", ş: "s", ü: "u", â: "a", î: "i", û: "u" };
const FOLD_RE = /[çğıöşüâîû]/g;
const ALNUM = /^[\p{L}\p{N}]$/u;
const SYMBOL = /^\p{So}$/u;
const CHAR_MIN = 3;
const CHAR_MAX = 5;

export function normalize(text) {
  let t = text.normalize("NFC").replace(URL_RE, " ");
  t = t.replaceAll("I", "ı").replaceAll("İ", "i").toLowerCase();
  t = t.replace(FOLD_RE, (c) => FOLD[c]);
  t = t.replace(/[0-9]+/g, "0");
  return t.replace(/(.)\1{2,}/gsu, "$1");
}

export function tokenize(text) {
  const tokens = [];
  let word = "";
  for (const ch of normalize(text)) {
    if (ALNUM.test(ch)) {
      word += ch;
      continue;
    }
    if (word) {
      tokens.push(word);
      word = "";
    }
    if (ch === "!" || ch === "?" || SYMBOL.test(ch)) tokens.push(ch);
  }
  if (word) tokens.push(word);
  return tokens;
}

export function tokenFeatures(tokens) {
  const out = [];
  tokens.forEach((tok, i) => {
    out.push(["w:" + tok, i, i]);
    if (i + 1 < tokens.length) out.push(["b:" + tok + " " + tokens[i + 1], i, i + 1]);
    const chars = Array.from(tok);
    if (chars.every((c) => ALNUM.test(c))) {
      const padded = [" ", ...chars, " "];
      for (let n = CHAR_MIN; n <= CHAR_MAX; n++) {
        for (let j = 0; j + n <= padded.length; j++) out.push(["c:" + padded.slice(j, j + n).join(""), i, i]);
      }
    }
  });
  return out;
}

export class Model {
  constructor(spec) {
    if (spec.format !== "trsent-linear/1") throw new Error(`unsupported model format: ${spec.format}`);
    this.spec = spec;
    this.features = new Map(Object.entries(spec.features));
    this.intercept = spec.intercept;
    this.threshold = spec.threshold;
    this.margin = spec.margin ?? 0.15;
  }

  logit(text) {
    const tokens = tokenize(text);
    const occurrences = new Map();
    for (const [name, first, last] of tokenFeatures(tokens)) {
      if (!this.features.has(name)) continue;
      if (!occurrences.has(name)) occurrences.set(name, []);
      occurrences.get(name).push([first, last]);
    }
    const x = new Map();
    for (const [name, spans] of occurrences) x.set(name, (1 + Math.log(spans.length)) * this.features.get(name)[0]);
    let sq = 0;
    for (const v of x.values()) sq += v * v;
    const norm = Math.sqrt(sq) || 1;

    let z = this.intercept;
    const scores = new Array(tokens.length).fill(0);
    for (const [name, spans] of occurrences) {
      const term = (x.get(name) / norm) * this.features.get(name)[1];
      z += term;
      const share = term / spans.length;
      for (const [first, last] of spans) {
        const width = last - first + 1;
        for (let i = first; i <= last; i++) scores[i] += share / width;
      }
    }
    return { z, tokens, scores };
  }

  predict(text) {
    const { z, tokens, scores } = this.logit(text);
    const p = z > -700 ? 1 / (1 + Math.exp(-z)) : 0;
    return {
      label: p >= this.threshold ? "positive" : "negative",
      positiveProbability: p,
      confident: Math.abs(p - this.threshold) >= this.margin,
      tokens,
      tokenScores: scores,
    };
  }
}
