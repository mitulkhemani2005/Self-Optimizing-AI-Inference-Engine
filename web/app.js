const form = document.querySelector("#prompt-form");
const prompt = document.querySelector("#prompt");
const run = document.querySelector("#run");
const runLabel = document.querySelector("#run-label");
const answer = document.querySelector("#answer");
const status = document.querySelector("#status");
const responseRoute = document.querySelector("#response-route");
const copy = document.querySelector("#copy");
const clearKeys = document.querySelector("#clear-keys");
const keyStatus = document.querySelector("#key-status");
const priority = document.querySelector("#priority");
const customWeights = document.querySelector("#custom-weights");
const weightSummary = document.querySelector("#weight-summary");
const decisionPanel = document.querySelector("#decision");
const decisionCandidates = document.querySelector("#decision-candidates");
const weightInputs = [...customWeights.querySelectorAll("input")];
const keyInputs = {
  groq: document.querySelector("#groq-key"),
  gemini: document.querySelector("#gemini-key"),
};
const routeRows = document.querySelectorAll("[data-provider]");
const modelNames = {
  "gemma3:270m": "Gemma 3 270M",
  "qwen/qwen3.8-27b": "Qwen 3.8 27B",
  "gemini-3.8-flash": "Gemini 3.8 Flash",
};
const providerNames = { ollama: "Ollama", groq: "Groq", gemini: "Gemini" };
const tierNames = { low: "Low", medium: "Medium", high: "High" };
const percent = new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 1 });
const dollars = new Intl.NumberFormat(undefined, { style: "currency", currency: "USD", maximumFractionDigits: 6 });
const milliseconds = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 });
let presets = {};
let priorityChanged = false;

function rawWeights() {
  return Object.fromEntries(weightInputs.map((input) => [input.name, input.valueAsNumber]));
}

function weightText(weights) {
  return "Quality " + percent.format(weights.quality) + " · Latency " + percent.format(weights.latency)
    + " · Cost " + percent.format(weights.cost);
}

function showPriority() {
  const custom = priority.value === "custom";
  customWeights.disabled = !custom;
  customWeights.hidden = !custom;
  weightSummary.dataset.error = "false";
  if (!custom) {
    const weights = presets[priority.value];
    weightSummary.textContent = weights ? weightText(weights) : "";
    return;
  }
  const weights = rawWeights();
  const values = Object.values(weights);
  const scale = Math.max(...values);
  if (values.some((value) => !Number.isFinite(value) || value < 0) || scale === 0) {
    weightSummary.textContent = "Use non-negative numbers and set at least one weight above zero.";
    weightSummary.dataset.error = "true";
    return;
  }
  const total = values.reduce((sum, value) => sum + value / scale, 0);
  weightSummary.textContent = weightText(Object.fromEntries(
    Object.entries(weights).map(([name, value]) => [name, value / scale / total]),
  ));
}

function routeName(route) {
  return modelNames[route.model] ?? route.model;
}

function decisionRow(label, detail) {
  const item = document.createElement("li");
  const title = document.createElement("strong");
  const description = document.createElement("span");
  title.textContent = label;
  description.textContent = detail;
  item.append(title, description);
  return item;
}

function showDecision(decision, classification, attempts = [], expand = false) {
  decisionPanel.hidden = !decision;
  if (!decision) return;
  decisionPanel.open = decisionPanel.open || expand;
  document.querySelector("#decision-method").textContent = decision.method === "benchmark" ? "Weighted Score" : "Rule-Based";
  document.querySelector("#decision-explanation").textContent = decision.explanation;
  document.querySelector("#decision-probabilities").textContent = Object.entries(classification.probabilities)
    .map(([label, probability]) => label + " " + percent.format(probability)).join(" · ");
  document.querySelector("#decision-weights").textContent = weightText(decision.preferences.weights);
  document.querySelector("#decision-time").textContent = milliseconds.format(decision.decision_latency_ms) + " ms";

  const rows = decision.eligible_candidates.map(({ route, metrics, score }) => {
    const isSelected = route.provider === decision.selected_model?.provider && route.model === decision.selected_model?.model;
    const quality = metrics.quality == null ? "unknown" : percent.format(metrics.quality);
    const latency = metrics.latency_ms == null ? "unknown" : milliseconds.format(metrics.latency_ms) + " ms";
    const cost = metrics.estimated_cost_usd == null ? "unknown" : dollars.format(metrics.estimated_cost_usd);
    const costLabel = metrics.cost_basis === "api_plus_local_compute" ? "Est. API + compute cost" : "Est. API cost";
    const scoreText = score == null ? "unavailable" : score.toFixed(3);
    return decisionRow(
      routeName(route) + (isSelected ? " · Selected" : ""),
      "Quality " + quality + " · Latency " + latency + " · " + costLabel + " " + cost + " · Score " + scoreText,
    );
  });
  for (const { route, exclusions } of decision.excluded_models) {
    rows.push(decisionRow(routeName(route) + " · Excluded", exclusions.map(({ reason }) => reason).join(" ")));
  }
  decisionCandidates.replaceChildren(...rows);

  const fallback = document.querySelector("#decision-fallback");
  fallback.hidden = !decision.fallback_ranking.length;
  fallback.textContent = "Fallback order: " + decision.fallback_ranking.map(routeName).join(" → ");

  const attemptDetail = document.querySelector("#decision-attempts");
  attemptDetail.hidden = !attempts.some(({ status: attemptStatus }) => attemptStatus === "failed");
  attemptDetail.textContent = "Attempts: " + attempts
    .map(({ route, error_code }) => routeName(route) + " (" + (error_code?.replaceAll("_", " ") ?? "answered") + ")").join(" → ");
}

function setStatus(message, state = "") {
  status.textContent = message;
  status.dataset.state = state;
  status.classList.toggle("visually-hidden", state === "success");
  status.hidden = !message;
}

function setRoute(route) {
  for (const row of routeRows) {
    if (row.dataset.provider === route?.provider) row.setAttribute("aria-current", "true");
    else row.removeAttribute("aria-current");
  }
  responseRoute.hidden = !route;
  responseRoute.textContent = route
    ? `${tierNames[route.tier]} · ${modelNames[route.model] ?? route.model} · ${providerNames[route.provider]}`
    : "";
}

function updateKeyAction() {
  clearKeys.disabled = !Object.values(keyInputs).some((input) => input.value);
}

function clearSessionKeys() {
  for (const input of Object.values(keyInputs)) input.value = "";
  updateKeyAction();
}

for (const input of Object.values(keyInputs)) input.addEventListener("input", updateKeyAction);
priority.addEventListener("change", () => {
  priorityChanged = true;
  showPriority();
});
customWeights.addEventListener("input", showPriority);
window.addEventListener("pageshow", clearSessionKeys);
window.addEventListener("pagehide", clearSessionKeys);
clearKeys.addEventListener("click", () => {
  clearSessionKeys();
  keyInputs.groq.focus();
  keyStatus.textContent = "Session keys cleared.";
});

document.querySelector("#example").addEventListener("click", () => {
  if (prompt.readOnly) return;
  prompt.value = "What is the capital of France?";
  prompt.focus();
});

prompt.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && !event.isComposing) {
    event.preventDefault();
    if (!run.disabled) form.requestSubmit();
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (run.disabled) return;
  if (!prompt.value.trim()) {
    setStatus("Enter a prompt to continue.", "error");
    prompt.focus();
    return;
  }

  showPriority();
  if (weightSummary.dataset.error === "true") {
    weightInputs[0].focus();
    return;
  }
  const preferences = priority.value === "custom" ? { preset: "custom", weights: rawWeights() } : { preset: priority.value };
  run.disabled = true;
  runLabel.textContent = "Running…";
  prompt.readOnly = true;
  answer.hidden = true;
  answer.textContent = "";
  copy.disabled = true;
  copy.textContent = "Copy";
  setRoute(null);
  showDecision(null);
  setStatus("Classifying your prompt and waiting for an answer…");

  const headers = { "Content-Type": "application/json" };
  for (const [provider, input] of Object.entries(keyInputs)) {
    if (input.value.trim()) headers[`X-${provider}-API-Key`] = input.value.trim();
  }

  try {
    const response = await fetch("/generate", {
      method: "POST",
      headers,
      cache: "no-store",
      body: JSON.stringify({ prompt: prompt.value, preferences }),
    });
    const result = await response.json();
    if (!response.ok) {
      const detail = result.detail;
      setRoute(detail?.route);
      showDecision(detail?.decision, detail?.classification, detail?.attempts, true);
      setStatus(detail?.message ?? "The request could not be completed. Check the prompt and try again.", "error");
      if (detail?.code === "key_required" || detail?.code === "key_rejected") {
        keyInputs[detail.route?.provider]?.focus();
      }
      return;
    }
    setRoute(result.route);
    showDecision(result.decision, result.classification, result.attempts);
    answer.textContent = result.answer;
    answer.hidden = false;
    copy.disabled = false;
    setStatus("Answer ready.", "success");
  } catch {
    setStatus("Could not reach the prompt router. Check that FastAPI is running and try again.", "error");
  } finally {
    run.disabled = false;
    runLabel.textContent = "Run Prompt";
    prompt.readOnly = false;
  }
});

copy.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(answer.textContent);
    copy.textContent = "Copied";
  } catch {
    setStatus("Could not copy automatically. Select the response text to copy it.", "error");
  }
});

async function loadRoutes() {
  try {
    const response = await fetch("/routes");
    if (!response.ok) return;
    const routes = Object.values(await response.json());
    for (const row of routeRows) {
      const route = routes.find(({ provider }) => provider === row.dataset.provider);
      if (route) row.querySelector("[data-model]").textContent = modelNames[route.model] ?? route.model;
    }
  } catch {
    // The prompt form reports a connection error if the user submits a request.
  }
}

loadRoutes();

async function loadPresets() {
  try {
    const response = await fetch("/routing-settings");
    if (!response.ok) return;
    const settings = await response.json();
    presets = settings.presets;
    if (!priorityChanged) priority.value = settings.default_preset;
    showPriority();
  } catch {
    // Named presets remain available through the generation endpoint.
  }
}

loadPresets();
