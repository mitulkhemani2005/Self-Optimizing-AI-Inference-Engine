# Self-Optimizing AI Inference Engine

Cortex AI uses a fine-tuned BERT Tiny classifier to label prompts `easy`, `medium`, or `hard`. The project includes the prompt difficulty dataset, the fine-tuning script, and a local FastAPI prediction service.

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

## Run the API locally

From a fresh clone on Windows with an NVIDIA GPU, create the Python 3.11 environment and install the pinned dependencies. If `cortex-ai` already exists, skip the creation command.

```powershell
conda create --prefix .\cortex-ai python=3.11 -y
.\cortex-ai\python.exe -m pip install torch==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\cortex-ai\python.exe -m pip install -r requirements.txt
```

Sign in with a Hugging Face read token that can access the private repository, then download the verified model revision. If you already have the local export from training, skip the download.

```powershell
.\cortex-ai\Scripts\hf.exe auth login
.\cortex-ai\Scripts\hf.exe download MitulKhemani/Bert-Tiny-Task-Classification-Model --revision d3d02937aabca2658db54e9a2e811c159224fe9a --local-dir train/model/Bert-Tiny-Task-Classification-Model
.\cortex-ai\python.exe -m uvicorn inference_api:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs) and try `POST /predict`. Pass a `prompt` and, when relevant, a `context` string. The API returns the predicted difficulty in `label` along with its ID, confidence, and probabilities for `easy`, `medium`, and `hard`. The reported evaluation uses prompts without added context. Use `GET /health` to check that the service is ready.

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType 'application/json' -Body '{"prompt":"What is seven plus five?"}'
```

Set `CORTEX_MODEL_PATH` before startup to load an export from a different local directory.

## Reproduce fine-tuning

The training script reads the supplied `train.csv`, `validation.csv`, `test.csv`, and `challenge.csv` files under `train/data/`. It uses `prompt` as input and `label_id` as the target, caps inputs at 256 tokens, and exports the selected model and tokenizer under `train/model/Bert-Tiny-Task-Classification-Model/`.

```powershell
.\cortex-ai\python.exe .\train\finetune_bert_tiny.py --load-only
.\cortex-ai\python.exe .\train\finetune_bert_tiny.py
```
