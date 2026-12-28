# Self-Optimizing AI Inference Engine

Cortex AI uses BERT Tiny to estimate prompt difficulty. The Hybrid Decision Engine filters the available models, ranks them using the guest’s preferences, and returns the answer and routing details through FastAPI.

## Model routing

| BERT label | Route | Provider | Model ID |
| --- | --- | --- | --- |
| `easy` | Low | Ollama | `gemma3:270m` |
| `medium` | Medium | Groq | `qwen/qwen3.8-27b` |
| `hard` | High | Gemini | `gemini-3.8-flash` |

The tier is a minimum. Easy prompts may use any tier, medium prompts may use medium or high, and hard prompts require high. The engine raises the minimum by one tier when BERT confidence falls below the configured threshold, which defaults to 75%. It also checks required capabilities, estimated context and output limits, available credentials, and provider availability. Ollama is checked locally. Cloud availability and any guest-specific rate limit are discovered when the provider is called.

| Routing priority | Quality | Latency | Cost |
| --- | ---: | ---: | ---: |
| Balanced | 50% | 25% | 25% |
| Best Quality | 80% | 10% | 10% |
| Fastest | 30% | 60% | 10% |
| Lowest Cost | 30% | 10% | 60% |

Select a preset or choose **Custom** to enter three non-negative weights. Cortex normalizes them to sum to one. Custom weights require at least one positive value.

## Prompt classifier

[BERT Tiny](https://huggingface.co/prajjwal1/bert-tiny) was fine-tuned from its original pretrained weights for three epochs on 80,000 prompts. Macro F1 on 10,000 validation examples selected the checkpoint before either evaluation set was scored. [Private model repository](https://huggingface.co/MitulKhemani/Bert-Tiny-Task-Classification-Model)

| ID | Predicted difficulty |
| --- | --- |
| `0` | `easy` |
| `1` | `medium` |
| `2` | `hard` |

| Evaluation split | Examples | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Held-out synthetic test | 10,000 | 99.99% | 0.9999 |
| Separately authored challenge | 90 | 90.00% | 0.9004 |

The synthetic splits use rule-based labels and can share task templates across topic groups. The challenge labels are author-assigned. These results measure agreement with the dataset labels. [Dataset and methodology](train/data/README.md) · [Evaluation metrics](train/model/Bert-Tiny-Task-Classification-Model/metrics.json)

## Run the backend and frontend

Run these commands from the repository root in PowerShell. On Windows with an NVIDIA GPU, create the Python 3.11 environment and install the pinned dependencies. If `cortex-ai` already exists, skip the creation command.

```powershell
conda create --prefix .\cortex-ai python=3.11 -y
.\cortex-ai\python.exe -m pip install torch==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\cortex-ai\python.exe -m pip install -r requirements.txt
```

If you need the local BERT export, sign in with a Hugging Face read token that can access the private repository, then download the verified revision. This login is separate from the Groq and Gemini keys used in the frontend.

```powershell
.\cortex-ai\Scripts\hf.exe auth login
.\cortex-ai\Scripts\hf.exe download MitulKhemani/Bert-Tiny-Task-Classification-Model --revision d3d02937aabca2658db54e9a2e811c159224fe9a --local-dir train/model/Bert-Tiny-Task-Classification-Model
```

For the low route, start Ollama and pull Gemma 3. If Ollama is installed but its server is stopped, run `ollama serve` in a separate terminal first.

```powershell
ollama pull gemma3:270m
```

Start FastAPI. It serves the frontend and the API from the same address.

```powershell
.\cortex-ai\python.exe -m uvicorn inference_api:app --host 127.0.0.1 --port 8000
```

Open the [Prompt Router](http://127.0.0.1:8000/). Use **Try an Example** and **Run Prompt** to test the local route. Choose a **Routing Priority** before submitting. Expand **Routing Details** under the response to see the score or rule used, candidate metrics, exclusions, and fallback attempts.

## Enter API keys for the session

1. In the Prompt Router, find **Session Keys**.
2. Paste a key into **Groq API Key**, **Gemini API Key**, or both to make those providers eligible. The Ollama route uses the local server.
3. Enter your prompt and select **Run Prompt**. If a missing key blocks all eligible routes, the page asks for one and focuses the corresponding field. Enter the key and run the prompt again.

The frontend keeps keys in page memory. **Clear Keys**, reloading, or leaving the page clears them. FastAPI forwards only the selected provider’s key for that request.

## API usage

Open [Swagger UI](http://127.0.0.1:8000/docs) for the endpoints. `POST /predict` returns the BERT difficulty, confidence, and probabilities. `POST /generate` returns the answer, actual route, classification, routing decision, and provider attempts. Both accept a `prompt` and optional `context`. Generation also accepts `preferences` and optional `required_capabilities`. Supply `X-Groq-API-Key` and `X-Gemini-API-Key` to make those providers eligible for the request. `GET /routes` lists the configured models, `GET /routing-settings` returns the presets, and `GET /health` checks service readiness.

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/generate -ContentType 'application/json' -Body '{"prompt":"What is the capital of France?","preferences":{"preset":"custom","weights":{"quality":5,"latency":2.5,"cost":2.5}}}'
```

Provider timeouts, temporary errors, rate limits, and unavailable models can trigger another eligible provider in rank order. Cortex tries each candidate at most once and defaults to a maximum of three attempts. Credential rejection is returned immediately with the provider name and an attempt record.

## Scoring and benchmark configuration

Cortex scores eligible models as `Wq × quality − Wl × latency − Wc × cost`. It uses the benchmark quality score for BERT’s predicted difficulty by default. If you configure a temperature fitted on held-out calibration data, it uses calibrated class probabilities to compute expected quality across all three difficulties. Latency and cost use fixed scales shared by all candidates, with defaults of 10,000 ms and USD $0.01 per request. Each normalized value is capped at 1.

The repository ships without response-quality or latency benchmarks. If any eligible model lacks a metric with a positive weight, Cortex reports rule-based routing. It uses the lowest eligible tier by default, the highest eligible tier when quality has a majority weight, and the lowest known latency or cost when that objective has a majority weight and comparable values exist for every candidate.

Cost estimates use approximate input and output token counts and published standard API prices where available. Local Ollama has no API token charge. Optional local compute cost is tracked separately and enters the estimate only when configured. Guest plans and actual token counts affect billed cost. [Groq model pricing](https://console.groq.com/docs/model/qwen/qwen3.8-27b) · [Gemini model pricing](https://aistudio.google.com/docs/pricing#gemini-3.8-flash)

Set `CORTEX_ROUTING_CONFIG` to a JSON file before startup to override thresholds, presets, normalization scales, and registry fields. Model overrides are keyed by `easy`, `medium`, and `hard`. Leave measurement fields empty until you have comparable results for the configured model on your workload.

```json
{
  "confidence_threshold": 0.75,
  "default_preset": "balanced",
  "presets": {
    "balanced": {"quality": 0.50, "latency": 0.25, "cost": 0.25}
  },
  "models": {
    "easy": {
      "local_compute_usd_per_request": null,
      "benchmark": {
        "quality_by_difficulty": {},
        "average_latency_ms": null,
        "p95_latency_ms": null,
        "tokens_per_second": null,
        "sample_size": null,
        "last_benchmark_at": null,
        "source": null
      }
    }
  }
}
```

Other settings include `latency_scale_ms`, `cost_scale_usd`, `estimated_output_tokens`, `max_output_tokens`, `max_attempts`, `provider_timeout_seconds`, and optional `probability_temperature`. Model overrides also support `model`, `enabled`, `capabilities`, `context_window_tokens`, `max_output_tokens`, and `pricing` with rates per million input and output tokens and a source. The local route defaults to a configured 4,096-token runtime window. The adapters currently handle text input and output.

Set `CORTEX_MODEL_PATH` to use a different local BERT export and `CORTEX_OLLAMA_URL` for an Ollama host other than `http://127.0.0.1:11434`. Use `CORTEX_OLLAMA_MODEL`, `CORTEX_GROQ_MODEL`, or `CORTEX_GEMINI_MODEL` to override a model ID. A custom model starts with a conservative context limit and needs its own pricing and benchmarks.

Run the routing unit tests from the project root.

```powershell
.\cortex-ai\python.exe -m unittest discover -s tests -v
```

## Reproduce fine-tuning

The training script reads the supplied `train.csv`, `validation.csv`, `test.csv`, and `challenge.csv` files under `train/data/`. It uses `prompt` as input and `label_id` as the target, caps inputs at 256 tokens, and exports the selected model and tokenizer under `train/model/Bert-Tiny-Task-Classification-Model/`.

```powershell
.\cortex-ai\python.exe .\train\finetune_bert_tiny.py --load-only
.\cortex-ai\python.exe .\train\finetune_bert_tiny.py
```
