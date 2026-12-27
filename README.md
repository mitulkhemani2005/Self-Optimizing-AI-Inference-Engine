# Self-Optimizing AI Inference Engine

Cortex AI uses a fine-tuned BERT Tiny classifier to label prompts `easy`, `medium`, or `hard`. FastAPI uses that label to select a model and returns its answer to the web interface.

## Model routing

| BERT label | Route | Provider | Model ID |
| --- | --- | --- | --- |
| `easy` | Low | Ollama | `gemma3:270m` |
| `medium` | Medium | Groq | `qwen/qwen3.8-27b` |
| `hard` | High | Gemini | `gemini-3.8-flash` |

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

Open the [Prompt Router](http://127.0.0.1:8000/). Use **Try an Example** and **Run Prompt** to test the local route. The **Response** panel displays the answer and the model that produced it.

## Enter API keys for the session

1. In the Prompt Router, find **Session Keys**.
2. Paste a Groq key into **Groq API Key** for medium prompts, a Gemini key into **Gemini API Key** for hard prompts, or both. The local Ollama route works without a key.
3. Enter your prompt and select **Run Prompt**. If the selected cloud route needs a key, the page asks for it and focuses the corresponding field. Enter the key and run the prompt again.

The frontend keeps keys in page memory. **Clear Keys**, reloading, or leaving the page clears them. FastAPI forwards only the selected provider’s key for that request.

## API usage

Open [Swagger UI](http://127.0.0.1:8000/docs) for the available endpoints. `POST /generate` returns the answer, route, and BERT classification. `POST /predict` returns the BERT difficulty and scores. Both endpoints accept a `prompt` and optional `context`. For direct cloud generation requests, use `X-Groq-API-Key` or `X-Gemini-API-Key` when the selected route requires it. Use `GET /routes` for the active configuration and `GET /health` to check service readiness.

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/generate -ContentType 'application/json' -Body '{"prompt":"What is the capital of France?"}'
```

Set `CORTEX_MODEL_PATH` before startup to load a different local BERT export. Use `CORTEX_OLLAMA_URL` if Ollama runs somewhere other than `http://127.0.0.1:11434`. Use `CORTEX_GEMINI_MODEL` to change the Gemini model ID.

## Reproduce fine-tuning

The training script reads the supplied `train.csv`, `validation.csv`, `test.csv`, and `challenge.csv` files under `train/data/`. It uses `prompt` as input and `label_id` as the target, caps inputs at 256 tokens, and exports the selected model and tokenizer under `train/model/Bert-Tiny-Task-Classification-Model/`.

```powershell
.\cortex-ai\python.exe .\train\finetune_bert_tiny.py --load-only
.\cortex-ai\python.exe .\train\finetune_bert_tiny.py
```
