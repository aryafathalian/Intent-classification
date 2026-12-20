# Intent Classification Using Machine Learning

**Arya Fathalian and Mobin Fallahi** · T-04, Dialogue Management and Intent Understanding

Given a request such as “wake me up tomorrow at seven”, which action does the speaker intend? The model predicts one of 60 English intent labels, such as `alarm_set`. It classifies a single turn without extracting time slots or tracking conversation history.

[Explore the notebook](notebooks/intent_classification.ipynb) · [Study design](reports/phase-1.pdf) · [Findings](reports/phase-2.pdf) · [Raw scores](results/metrics.csv)

## Which model worked best?

The linear classifier trained with stochastic gradient descent achieved **83.05% accuracy** and **78.80% macro F1**. Compared with logistic regression on the same unigram features, it gained 2.82 percentage points in accuracy and 4.91 in macro F1. Adding bigrams to logistic regression lowered both scores.

![Test accuracy and macro F1 for the three TF-IDF pipelines](results/comparison.png)

| TF-IDF features | Classifier | Accuracy | Macro F1 |
| --- | --- | ---: | ---: |
| Unigrams | Logistic regression | 80.23% | 73.89% |
| Unigrams | SGDClassifier, hinge loss | **83.05%** | **78.80%** |
| Unigrams and bigrams | Logistic regression | 77.98% | 70.53% |

Scores and chart reflect the original saved notebook outputs. The offline checks below use synthetic examples and do not reproduce the benchmark.

## What went wrong?

On **“Do not wake me up”**, the SGD model predicted `alarm_set`. Both logistic models predicted `general_quirky`. This example illustrates why a predicted label alone is insufficient to trigger an action. A useful next experiment is to compare matched requests with and without negation.

For the baseline, accuracy fell from **82.91%** on frequent intents to **69.43%** on rare ones. The split uses the median training count (128.5). Of 588 mistakes, 427 crossed scenario boundaries. The notebook also examines request length and individual scenarios.

## Reproduce the experiment

Use Python 3.11 in a fresh environment. From the repository root on macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m jupyterlab notebooks/intent_classification.ipynb
```

Choose **Run → Run All Cells**. The first run downloads three Parquet files from [Amazon Science MASSIVE](https://huggingface.co/datasets/AmazonScience/massive/tree/0bd9da89cf338b4481baf431430431e56b460853/en-US). The notebook pins the dataset revision and uses seed 42. The original software environment was not locked, so rerun scores may vary.

| English split | Requests | Use |
| --- | ---: | --- |
| Train | 11,514 | Fit TF-IDF and classifiers |
| Validation | 2,033 | Loaded, unused for tuning |
| Test | 2,974 | Compare models and inspect errors |

At the bottom of the running notebook, enter an English request and select **Predict intent**. Try “what is the weather today” and compare the three outputs. GitHub's static preview cannot run the widget.

## Project notes

The original reports retain both authors' names. Student ID numbers were removed for public sharing. AI assistance supported code organization, debugging, explanations, and documentation.
