const fields = {
  weekday: document.querySelector("#weekday"),
  month: document.querySelector("#month"),
  leap: document.querySelector("#leap"),
  decade: document.querySelector("#decade"),
  count: document.querySelector("#count"),
  maxAttempts: document.querySelector("#maxAttempts"),
  strict: document.querySelector("#strict"),
};

const form = document.querySelector("#generatorForm");
const deviceLine = document.querySelector("#deviceLine");
const conditionTitle = document.querySelector("#conditionTitle");
const summaryLine = document.querySelector("#summaryLine");
const metrics = document.querySelector("#metrics");
const resultGrid = document.querySelector("#resultGrid");
const rawOutput = document.querySelector("#rawOutput");
const quickExample = document.querySelector("#quickExample");

function optionList(select, values) {
  select.innerHTML = "";
  values.forEach((value) => {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    select.appendChild(option);
  });
}

function setDefaults() {
  fields.weekday.value = "THU";
  fields.month.value = "NOV";
  fields.leap.value = "False";
  fields.decade.value = "217";
  fields.count.value = "8";
  fields.maxAttempts.value = "512";
  fields.strict.checked = true;
}

function conditionText() {
  return `[${fields.weekday.value}] [${fields.month.value}] [${fields.leap.value}] [${fields.decade.value}]`;
}

function metricCard(label, value) {
  const node = document.createElement("div");
  node.className = "metric";
  node.innerHTML = `<span>${label}</span><strong>${value}</strong>`;
  return node;
}

function rate(value) {
  if (value === undefined || value === null) return "-";
  return `${(Number(value) * 100).toFixed(1)}%`;
}

function renderMetrics(finalMetrics) {
  metrics.innerHTML = "";
  metrics.append(
    metricCard("Raw All Pass", rate(finalMetrics.raw_all_pass_rate)),
    metricCard("Raw Weekday", rate(finalMetrics.raw_weekday_pass_rate)),
    metricCard("Raw Month", rate(finalMetrics.raw_month_pass_rate)),
    metricCard("Strict Pass", rate(finalMetrics.strict_all_pass_rate)),
    metricCard("Fallback", rate(finalMetrics.strict_fallback_rate))
  );
}

function renderResults(payload) {
  conditionTitle.textContent = conditionText();
  const fallbackCount = payload.results.filter((result) => result.used_fallback).length;
  summaryLine.textContent = `${payload.results.length} generated date${payload.results.length === 1 ? "" : "s"} on ${payload.device}. ${fallbackCount} fallback.`;
  resultGrid.innerHTML = "";

  payload.results.forEach((result) => {
    const node = document.createElement("article");
    node.className = "result";
    const badgeClass = result.used_fallback ? "warn" : "ok";
    const badgeText = result.used_fallback ? "fallback" : "model sample";
    node.innerHTML = `
      <div class="date">${result.date}</div>
      <div class="meta">${result.attempts} attempt${result.attempts === 1 ? "" : "s"}</div>
      <span class="badge ${badgeClass}">${badgeText}</span>
    `;
    resultGrid.appendChild(node);
  });

  rawOutput.textContent = JSON.stringify(payload, null, 2);
}

async function loadSummary() {
  const response = await fetch("/api/summary");
  const payload = await response.json();
  optionList(fields.weekday, payload.available.weekdays);
  optionList(fields.month, payload.available.months);
  optionList(fields.leap, payload.available.leaps);
  optionList(fields.decade, payload.available.decades);
  setDefaults();
  renderMetrics(payload.final_metrics || {});
  deviceLine.textContent = `Model loaded on ${payload.device}; trained for ${payload.checkpoint_epochs} epochs.`;
}

async function generate() {
  const body = {
    weekday: fields.weekday.value,
    month: fields.month.value,
    leap: fields.leap.value,
    decade: fields.decade.value,
    count: Number(fields.count.value),
    max_attempts: Number(fields.maxAttempts.value),
    strict: fields.strict.checked,
  };

  const button = form.querySelector("button");
  button.disabled = true;
  button.textContent = "Generating...";
  try {
    const response = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "Generation failed");
    renderResults(payload);
  } catch (error) {
    summaryLine.textContent = error.message;
  } finally {
    button.disabled = false;
    button.textContent = "Generate Dates";
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  generate();
});

quickExample.addEventListener("click", () => {
  setDefaults();
  generate();
});

loadSummary().then(generate);

