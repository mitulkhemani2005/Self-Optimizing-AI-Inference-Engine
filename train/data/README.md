# Cortex AI prompt difficulty dataset

## Goal

Estimate a prompt's difficulty from the reasoning, work, and constraints involved in answering it. A short prompt can be hard, and a long prompt can be easy.

| Label | ID | Examples of requirements |
|---|---:|---|
| easy | 0 | Direct facts, definitions, basic arithmetic, minor edits, single-step instructions |
| medium | 1 | Standard coding, ordinary explanation, straightforward multi-step calculations, short plans, basic analysis |
| hard | 2 | Advanced reasoning, nuanced design, rigorous analysis, multi-constraint optimization, debugging interacting systems |

## Files

- `train.csv`: 80,000 labeled examples
- `validation.csv`: 10,000 examples for selection and calibration
- `test.csv`: 10,000 examples for final held-out evaluation
- `dataset.csv`: combined 100,000-row dataset with a `split` column
- `challenge.csv`: 90 separately authored prompts (30 per class), intended as an additional evaluation set, not training data.
- `label_map.json`: case-sensitive label-to-ID mapping
- `dataset_stats.json`: computed validation results and class/domain distributions
- `generate_dataset.py`, `build_challenge.py`: reproducible generation scripts (Python standard library only, seed 20261228)

The full dataset is English-language, including technical and everyday domains. No private messages or external corpora were used.

## Class distribution

| Split | Easy | Medium | Hard | Total |
|---|---:|---:|---:|---:|
| Train | 26,667 | 26,667 | 26,666 | 80,000 |
| Validation | 3,333 | 3,333 | 3,334 | 10,000 |
| Test | 3,334 | 3,333 | 3,333 | 10,000 |
| Total | 33,334 | 33,333 | 33,333 | 100,000 |

The three classes differ by at most one row overall because 100,000 is not divisible by 3.

## Columns

| Field | Meaning |
|---|---|
| prompt | Original classifier input |
| text | Identical alias for prompt, provided for compatibility with text-based training scripts. Use ONE input column only. |
| label | String class: easy, medium, hard |
| label_id | Integer class: 0, 1, 2 |
| domain | Generation domain; analysis only |
| topic | Subject of prompt; analysis only |
| group_id | Topic-group identifier; audit split isolation |
| intent_id | Canonical topic/request-family identifier |
| split | Original grouped split membership |

Never feed domain, topic, IDs, split, or label fields as model input. Do not randomly split the combined CSV; use the supplied files and group isolation.

## Quick start with Hugging Face Datasets

```python
from datasets import load_dataset
from transformers import AutoTokenizer

files = {s: f"{s}.csv" for s in ("train", "validation", "test")}
data = load_dataset("csv", data_files=files)
model_inputs = data.select_columns(["prompt", "label_id"]).rename_column("label_id", "labels")
tokenizer = AutoTokenizer.from_pretrained("prajjwal1/bert-tiny")

def tokenize(batch):
    return tokenizer(batch["prompt"], truncation=True, max_length=256)

data = model_inputs.map(tokenize, batched=True, remove_columns=["prompt"])
# Model config: num_labels=3, label2id={"easy":0,"medium":1,"hard":2}
```

These settings match the [BERT Tiny fine-tuning script](../finetune_bert_tiny.py). Evaluate longer real-world prompts before selecting production truncation.

## Quality and limitations

- 100,000 unique normalized prompt strings; balanced classes and 16 task domains.
- All paraphrases or wrapper variations of the same subject remain within one split; shared subject strings are also assigned consistently across domains.
- The split checks verify exact normalized deduplication, topic isolation and canonical intent isolation. Similar templates recur across subject groups and splits.
- This is **synthetic, template-generated and rule-labeled** data. Many prompts are variations of authored task families, so unique strings do not imply independent semantic requests. There is a substantial risk of learning template wording or difficulty-correlated length. The dataset is not a manually verified corpus of real user prompts.
- The separate challenge set contains more naturally phrased requests, including short difficult prompts and verbose direct requests. Its labels are author-assigned and not independently adjudicated. Do not tune against it repeatedly.
- Difficulty labels are heuristic estimates. Context, ambiguity, and tool requirements can affect how much work a request takes. A held-out sample of independently labeled real prompts would help evaluate accuracy beyond this corpus.
- The [BERT Tiny evaluation report](../model/Bert-Tiny-Task-Classification-Model/metrics.json) records results for this dataset and its challenge set.

## Regenerate

```bash
python generate_dataset.py
python build_challenge.py
```

Both scripts require only Python 3.8+ and write files in their own directory. The challenge corpus is separate from the main train/validation/test set.
