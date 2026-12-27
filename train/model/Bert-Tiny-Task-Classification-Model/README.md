---
license: mit
base_model: prajjwal1/bert-tiny
library_name: transformers
pipeline_tag: text-classification
language:
- en
tags:
- difficulty-classification
---

# Bert-Tiny-Task-Classification-Model

This BERT Tiny classifier labels an English prompt `easy`, `medium`, or `hard` based on the reasoning and work required. Tokenize the prompt as a single sequence with `truncation=True` and `max_length=256`.

| ID | Difficulty | Synthetic test recall | Challenge recall |
| --- | --- | ---: | ---: |
| 0 | `easy` | 99.97% | 93.33% |
| 1 | `medium` | 100.00% | 93.33% |
| 2 | `hard` | 100.00% | 83.33% |

The model trained on 80,000 examples. Validation macro F1 on 10,000 examples selected the checkpoint.

| Evaluation split | Examples | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Synthetic test | 10,000 | 99.99% | 0.9999 |
| Authored challenge | 90 | 90.00% | 0.9004 |

The synthetic splits use rule-based labels and can share task templates across topic groups. The separate challenge prompts use author-assigned labels. The scores measure agreement with those labels.
