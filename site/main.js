// Draws the page from data.json, which build_data.py generates from the notebook's result files.

const SVG = "http://www.w3.org/2000/svg";

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  Object.assign(node, props);
  node.append(...children);
  return node;
}

const percent = (value) => `${(100 * value).toFixed(1)}%`;
const lower = (name) => name.toLowerCase();

// One square per test record. Each row of the confusion matrix becomes a block.
function drawField(data) {
  const names = data.perClass.map((entry) => entry.name);
  const perLine = innerWidth < 640 ? 40 : 80;
  return data.confusion.map((counts, truth) => {
    const total = counts.reduce((a, b) => a + b, 0);
    const wrong = counts.map((count, i) => [count, i]).filter(([count, i]) => i !== truth && count > 0);
    const text = wrong.length
      ? `${counts[truth]} right. ${wrong.map(([count, i]) => `${count} taken for ${lower(names[i])}`).join(", ")}.`
      : `All ${total} right.`;

    // Mistakes come first, so they are easy to find.
    const order = [...wrong.flatMap(([count, i]) => Array(count).fill(i)), ...Array(counts[truth]).fill(truth)];
    const svg = document.createElementNS(SVG, "svg");
    svg.setAttribute("class", "squares");
    svg.setAttribute("viewBox", `0 0 ${perLine * 10} ${Math.ceil(total / perLine) * 10}`);
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", `${names[truth]}, ${total} records. ${text}`);
    order.forEach((predicted, i) => {
      const square = document.createElementNS(SVG, "rect");
      square.setAttribute("x", (i % perLine) * 10);
      square.setAttribute("y", Math.floor(i / perLine) * 10);
      square.setAttribute("width", 8);
      square.setAttribute("height", 8);
      square.setAttribute("class", `class-${predicted}${predicted === truth ? " right" : ""}`);
      svg.append(square);
    });
    return el("div", { className: "group" }, el("h3", {}, `${names[truth]}, ${total} records`), el("p", {}, text), svg);
  });
}

function table(caption, head, body) {
  const row = (cells, tag) => el("tr", {}, ...cells.map((cell, i) => el(i === 0 || tag === "th" ? "th" : "td", { scope: tag === "th" ? "col" : i === 0 ? "row" : "" }, cell)));
  const box = el("div", { className: "scroll", tabIndex: 0 }, el("table", {}, el("thead", {}, row(head, "th")), el("tbody", {}, ...body.map((cells) => row(cells, "td")))));
  box.setAttribute("role", "group");
  box.setAttribute("aria-label", caption);
  return el("div", {}, el("p", { className: "caption" }, caption), box);
}

function drawMetrics({ metrics, perClass }) {
  const interval = ([, low, high]) => `${low.toFixed(3)} to ${high.toFixed(3)}`;
  const shown = { macro_f1: "Macro F1", balanced_accuracy: "Balanced accuracy", accuracy: "Accuracy" };
  return el(
    "div",
    { className: "tables" },
    table("All classes", ["Score", "Value", "95% interval"], Object.entries(shown).map(([key, label]) => [label, metrics[key][0].toFixed(3), interval(metrics[key])])),
    table(
      "By class. Recall is the share of a class that was found; precision is the share of answers that were right.",
      ["Class", "Records", "Recall", "95% interval of recall", "Precision"],
      perClass.map((entry) => [entry.name, String(entry.support), percent(entry.recall), entry.recallInterval.map(percent).join(" to "), percent(entry.precision)]),
    ),
  );
}

function chart(entries) {
  return el("div", { className: "chart" }, ...entries.map(({ label, value, chosen, marks }) => {
    const track = el("span", { className: `track${chosen ? " chosen" : ""}` }, ...marks.map(([name, style]) => {
      const mark = el("i", { className: name });
      Object.assign(mark.style, style);
      return mark;
    }));
    track.setAttribute("aria-hidden", "true");
    return el("div", { className: "entry" }, el("span", { className: `label${chosen ? " chosen" : ""}` }, label), track, el("span", { className: "value" }, value));
  }));
}

function drawModels({ models, finalModel }) {
  const at = (value) => `${100 * value}%`;
  return chart(
    models.toSorted((a, b) => b.macroF1 - a.macroF1).map(({ name, macroF1, sd }) => ({
      label: name === finalModel ? `${name}, chosen` : name.replace(" (optional)", ""),
      chosen: name === finalModel,
      value: `${macroF1.toFixed(3)} ± ${sd.toFixed(3)}`,
      marks: [["spread", { left: at(macroF1 - sd), width: at(2 * sd) }], ["dot", { left: at(macroF1) }]],
    })),
  );
}

function drawImportance({ importance }) {
  const units = { FTI: "FTI (free thyroxine index)", TT4: "TT4 (total thyroxine)", T3: "T3 (triiodothyronine)" };
  const main = importance.filter((entry) => entry.drop >= 0.01);
  const rest = importance.filter((entry) => entry.drop < 0.01);
  const largest = main[0].drop;
  return el(
    "div",
    {},
    chart(main.map(({ name, drop }) => ({ label: units[name] ?? name, value: drop.toFixed(3), marks: [["bar", { width: `${(100 * drop) / largest}%` }]] }))),
    el("p", { className: "intro" }, `The other ${rest.length} inputs (${rest.map((entry) => entry.name).join(", ")}) change the score by at most ${Math.max(...rest.map((entry) => Math.abs(entry.drop))).toFixed(3)} each.`),
  );
}

const get = (id) => document.getElementById(id);

try {
  const response = await fetch("data.json");
  if (!response.ok) throw new Error(`data.json: HTTP ${response.status}`);
  const data = await response.json();
  const right = data.confusion.reduce((sum, row, i) => sum + row[i], 0);
  get("summary").textContent = `One square is one of ${data.records.test.toLocaleString("en")} records kept aside for testing. Pale squares were sorted correctly (${right.toLocaleString("en")}). Solid squares are the ${data.records.test - right} mistakes, in the colour of the class the model chose.`;
  const draw = () => get("field").replaceChildren(...drawField(data));
  draw();
  matchMedia("(max-width: 639px)").addEventListener("change", draw);
  get("metrics").append(drawMetrics(data));
  get("comparison").append(drawModels(data));
  get("importance").append(drawImportance(data));
} catch (error) {
  console.error(error);
  get("field").replaceChildren(el("p", { className: "status" }, "The results could not be loaded. Reload the page, or read the same numbers in the README on GitHub."));
}
