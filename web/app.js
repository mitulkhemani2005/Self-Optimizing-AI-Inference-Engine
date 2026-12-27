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

  run.disabled = true;
  runLabel.textContent = "Running…";
  prompt.readOnly = true;
  answer.hidden = true;
  answer.textContent = "";
  copy.disabled = true;
  copy.textContent = "Copy";
  setRoute(null);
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
      body: JSON.stringify({ prompt: prompt.value }),
    });
    const result = await response.json();
    if (!response.ok) {
      const detail = result.detail;
      setRoute(detail?.route);
      setStatus(detail?.message ?? "The request could not be completed. Check the prompt and try again.", "error");
      if (detail?.code === "key_required" || detail?.code === "key_rejected") {
        keyInputs[detail.route?.provider]?.focus();
      }
      return;
    }
    setRoute(result.route);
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
