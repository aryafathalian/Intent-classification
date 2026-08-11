# YadYar Lite — T-04
## Dialogue Management and Intent Understanding

YadYar Lite is a lightweight intent-classification project designed to identify the intent behind natural-language user requests.

The project focuses on **single-turn intent classification** using the English (`en-US`) subset of the MASSIVE dataset.

---

## Research Question

**How effectively can a lightweight machine-learning model classify user utterances into predefined intent categories?**

---

## Task

The system receives a natural-language user utterance as input and predicts one of the predefined intent labels.

Example input:

```text
wake me up tomorrow at seven
```

Example output:

```text
alarm_set
```

The current project focuses only on intent classification. It does not implement slot filling, multi-turn dialogue history, or a complete dialogue-management system.

---

## Dataset

The project uses the English (`en-US`) subset of the **MASSIVE** dataset published by AmazonScience.

- Training samples: **11,514**
- Validation samples: **2,033**
- Test samples: **2,974**
- Total samples: **16,521**
- Intent classes: **60**
- Scenarios: **18**

Main fields used:

- `utt` — user utterance
- `intent` — target intent label
- `scenario` — higher-level semantic category

A fixed dataset revision is used in the notebook to improve reproducibility.

---

## Baseline Model

The baseline uses:

1. **TF-IDF**
2. **Logistic Regression**

```text
User Utterance
      ↓
TF-IDF
      ↓
Logistic Regression
      ↓
Predicted Intent
```

---

## Baseline Results

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 80.23% | 73.89% |

---

## Analysis

### Intent Frequency

Median training frequency: **128.5 samples**

| Group | Test Samples | Accuracy | Macro F1 |
|---|---:|---:|---:|
| High-frequency intents | 2382 | 82.91% | 84.18% |
| Low-frequency intents | 592 | 69.43% | 65.02% |

### Utterance Length

Median training utterance length: **6 words**

| Group | Test Samples | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Short utterances | 1564 | 78.96% | 72.70% |
| Long utterances | 1410 | 81.63% | 77.17% |

---

## Error Analysis

The baseline produced **588 total test errors**.

| Error Type | Count | Percentage |
|---|---:|---:|
| Within-scenario | 161 | 27.38% |
| Cross-scenario | 427 | 72.62% |

Representative examples:

| Utterance | True Intent | Predicted Intent | Error Type |
|---|---|---|---|
| `delete the alarm i just set` | `alarm_remove` | `alarm_set` | Within-scenario |
| `set lights brightness higher` | `iot_hue_lightup` | `iot_hue_lightdim` | Within-scenario |
| `i like senatra songs` | `music_likeness` | `play_music` | Cross-scenario |
| `i can't hear you` | `audio_volume_up` | `play_music` | Cross-scenario |
| `pink is all we need` | `iot_hue_lightchange` | `weather_query` | Cross-scenario |

Known limitation example:

```text
Do not wake me up
```

Predictions:

```text
Logistic Regression → general_quirky
SGDClassifier        → alarm_set
Bigram Model         → general_quirky
```

---

# Bonus Experiments

## 1. Simple Model Comparison

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression | 80.23% | 73.89% |
| SGDClassifier | 83.05% | 78.80% |

The SGDClassifier achieved better overall performance.

---

## 2. Lightweight Improvement Attempt

A unigram + bigram TF-IDF representation was tested:

```python
TfidfVectorizer(ngram_range=(1, 2))
```

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Standard TF-IDF + Logistic Regression | 80.23% | 73.89% |
| Bigram TF-IDF + Logistic Regression | 77.98% | 70.53% |

The bigram modification did not improve overall performance.

---

## 3. Additional Dataset Slice

| Scenario | Test Samples | Accuracy | Macro F1 |
|---|---:|---:|---:|
| alarm | 96 | 78.13% | 81.97% |
| iot | 220 | 83.18% | 75.92% |
| music | 81 | 51.85% | 36.36% |
| weather | 156 | 92.95% | 96.35% |

---

## Interactive Demo

The notebook contains an interactive UI built with `ipywidgets`.

The UI accepts a user request and displays predictions from:

1. Logistic Regression
2. SGDClassifier
3. Bigram + Logistic Regression

Example input:

```text
what is the weather today
```

Example output:

```text
Logistic Regression: weather_query
SGDClassifier: weather_query
Bigram + Logistic Regression: weather_query
```

---

## Example Demo Inputs

```text
wake me up tomorrow at seven
what is the weather today
play some music
remove my morning alarm
what do I have on my calendar
check temperature
do not wake me up
```

---

## Requirements

Python 3 is required.

```bash
pip install datasets huggingface_hub pyarrow scikit-learn pandas numpy ipywidgets
```

---

## How to Run

1. Open the project notebook.
2. Install the required packages if necessary.
3. Run the notebook cells from top to bottom.
4. Allow the MASSIVE dataset to download.
5. Train the Logistic Regression baseline.
6. Run the baseline evaluation and analysis.
7. Train and evaluate the SGDClassifier.
8. Train and evaluate the Bigram model.
9. Run the scenario-slice analysis.
10. Run the interactive demo.
11. Enter a natural-language request.
12. Click **Predict Intent**.

---

## Project Structure

```text
YadYar_T04/
├── data/
├── models/
├── notebooks/
├── results/
├── report/
├── src/
└── README.md
```

---

## Input and Output

Example input:

```text
what is the weather today
```

Example structured output:

```json
{
  "utterance": "what is the weather today",
  "predicted_intent": "weather_query"
}
```

---

## Future Integration

```text
User Request
      ↓
Intent Classifier
      ↓
Predicted Intent
      ↓
Dialogue Manager
      ↓
Appropriate System Component
```

The current project does not implement the downstream components.

---

## Limitations

- TF-IDF mainly captures lexical patterns rather than deep semantic meaning.
- Low-frequency intents have lower performance.
- Short and implicit utterances can be difficult to classify.
- Negation may not be interpreted correctly.
- Cross-scenario errors are common.
- The system handles only single-turn utterances.
- Dialogue history and slot filling are outside the current scope.

---

## Future Work

Possible future improvements include:

- pretrained language-model representations,
- improved handling of low-frequency intents,
- more examples for difficult classes,
- contextual embeddings,
- dialogue history,
- slot filling,
- integration with a larger dialogue-management system.

---

## Reproducibility

- A fixed dataset revision is used.
- Train, validation, and test splits remain separate.
- Fixed `random_state` values are used where applicable.
- All models are evaluated on the same test set.
- Installation and execution instructions are included.

---

## AI Assistance Acknowledgement

External AI assistance was used to support code organization, debugging, explanation, and documentation during development.

The project implementation, experiments, execution of the models, evaluation results, and final analysis were reviewed and verified by the student.

---

## Summary

Baseline Logistic Regression:

```text
Accuracy: 80.23%
Macro F1: 73.89%
```

Best tested lightweight model, SGDClassifier:

```text
Accuracy: 83.05%
Macro F1: 78.80%
```
