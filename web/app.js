import { Model } from "./trsent.js";

const EXAMPLES = [
  "Ürün güzel ama kargo çok geç geldi",
  "Hiç beğenmedim, param çöpe gitti",
  "cok iyi tavsiye ederim 👍",
  "Tadı iyi değil, bir daha almam",
  "Fiyatına göre idare eder",
  "Orijinal ürün, hızlı teslimat, teşekkürler!",
];

const $ = (id) => document.getElementById(id);
const text = $("text");
let model;

function render() {
  const value = text.value.trim();
  $("result").hidden = !model || !value;
  if (!model || !value) return;

  const p = model.predict(value);
  const pct = (p.positiveProbability * 100).toFixed(1);
  const badge = $("badge");
  badge.className = "badge " + (p.confident ? p.label : "unsure");
  badge.textContent = (p.label === "positive" ? "Positive" : "Negative") + (p.confident ? "" : " (unsure)");
  $("prob").textContent = `P(positive) = ${pct}%`;
  $("fill").style.width = `${pct}%`;
  $("fill").className = "fill " + p.label;

  const box = $("tokens");
  box.replaceChildren();
  const max = Math.max(0.5, ...p.tokenScores.map(Math.abs));
  p.tokens.forEach((tok, i) => {
    const s = p.tokenScores[i];
    const span = document.createElement("span");
    span.className = "tok";
    span.textContent = tok;
    span.title = `${s >= 0 ? "+" : ""}${s.toFixed(3)}`;
    const a = Math.min(1, Math.abs(s) / max) * 0.85;
    span.style.background = s >= 0 ? `rgba(22, 163, 74, ${a})` : `rgba(220, 38, 38, ${a})`;
    if (a > 0.45) span.style.color = "#fff";
    box.append(span);
  });
}

for (const ex of EXAMPLES) {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = ex;
  b.addEventListener("click", () => {
    text.value = ex;
    render();
  });
  $("examples").append(b);
}
text.addEventListener("input", render);

fetch("model.json")
  .then((r) => {
    if (!r.ok) throw new Error(r.statusText);
    return r.json();
  })
  .then((spec) => {
    model = new Model(spec);
    $("tick").style.left = `${model.threshold * 100}%`;
    const m = spec.metrics.test;
    $("about").textContent =
      `Version ${spec.version}, ${Object.keys(spec.features).length.toLocaleString("en")} features. ` +
      `On ${m.n.toLocaleString("en")} held-out reviews (products never seen in training): ` +
      `accuracy ${(m.accuracy * 100).toFixed(1)}%, macro-F1 ${m.macro_f1.toFixed(3)}, ` +
      `negative-class F1 ${m.negative.f1.toFixed(3)}.`;
    if (!text.value) text.value = EXAMPLES[0];
    render();
  })
  .catch((e) => {
    $("about").textContent = `Could not load the model: ${e.message}`;
  });
