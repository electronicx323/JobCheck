# JobCheck — Screening fraudulent job advertisements

JobCheck flags potentially fraudulent job postings by combining contextual language analysis with numerical text and listing features. This is a university AI/ML research prototype, not an employer verification service.

**Live demonstration:** [jobcheck-diwirt.streamlit.app](https://jobcheck-diwirt.streamlit.app/) (the team's existing app URL; check that it is still running and points to the correct repository before presenting).

## Problem and dataset

Job seekers and recruitment platforms need to prioritize potentially fraudulent postings for review. JobCheck uses the [Employment Scam Aegean Dataset (EMSCAD), available on Kaggle](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction), with English-language postings collected in 2012–2014. See the [dataset paper](https://doi.org/10.3390/fi9010006).

- Original: 17,880 advertisements, 866 labelled fraudulent.
- Cleaned and deduplicated: 15,584 advertisements, including 667 frauds (4.28%) and 14,917 legitimate ads.
- An always-legitimate classifier would attain 95.72% accuracy and detect no fraud. We therefore emphasize Average Precision and fraud-class F1.
- The single-split experiment normalized whitespace and case, removed duplicate title/description combinations and conflicting labels. The CV experiment additionally cleaned HTML and formatting artifacts. The two experiments should not be treated as identical preprocessing pipelines.

## Models

| Model | Role | Inputs and method |
|---|---|---|
| Logistic Regression | Baseline benchmark | TF-IDF word and bigram features; class-weighted linear classifier |
| DistilBERT | Language model | Pretrained `distilbert-base-uncased` fine-tuned for binary classification; tokenization, embeddings, positional information and self-attention |
| LightGBM | Feature-based model | Gradient-boosted decision trees using TF-IDF and encoded listing features; feature groups selected on validation data |
| Ensemble | Final screening model | Weighted combination of DistilBERT and LightGBM log-odds scores |

DistilBERT has 6 Transformer layers, 12 attention heads **per layer**, hidden size 768 and 66,954,241 parameters in the saved classifier. BERT-base has 12 layers, 12 heads per layer and roughly 110 million parameters; this is an architecture comparison only, not a separately trained alternative experiment.

LightGBM's saved model contains 532 trees. Its selected feature groups are description, company profile, benefits, requirements (TF-IDF unigrams/bigrams), binary flags (remote work, logo and screening questions) and required experience (encoded category). Logistic Regression was also used for validation-based feature-group selection; it is not part of the deployed ensemble.

DistilBERT uses weighted binary cross-entropy, LightGBM uses `scale_pos_weight`, and Logistic Regression uses balanced class weights. This increases the training importance of fraudulent examples without changing the dataset's class distribution.

## Training and evaluation: two separate experiments

| Setting | Five-fold cross-validation (presentation results) | Single split (saved app model) |
|---|---|---|
| Data split | ~68% train / 12% validation / 20% test per fold | 70% / 15% / 15%; 10,908 / 2,338 / 2,338 rows |
| DistilBERT input | Title, company profile, description, requirements | Title and description |
| Maximum tokens | 512 | 256 |
| Maximum epochs | 6 | 4 |
| Optimizer / learning rate / batch | AdamW / 2e-5 / 16 | AdamW / 2e-5 / 16 |
| Ensemble weight & cutoff | Tuned separately for each fold | 20% DistilBERT, 80% LightGBM; cutoff 0.41244150318515155 |
| Test coverage | One held-out prediction per cleaned ad | 2,338 held-out ads, including 100 frauds |

In each CV fold, 20% is held out for testing and 15% of the remaining 80% becomes validation. The splits are stratified. Each model is trained independently in each fold. The model blend weight is selected by validation Average Precision, and the decision threshold is selected by validation fraud-class F1. Test data is reserved for evaluation. CV provides an estimate of performance across splits; the saved application uses the separate single-split models, not the best CV fold.

The deployed score is `sigmoid(0.2 * logit(p_distilbert) + 0.8 * logit(p_lightgbm))`. The input scores are clipped before calculating logits. Scores at or above the saved cutoff are flagged for review. This is not a simple average of probabilities, and scores are not calibrated fraud probabilities.

## Results

### Five-fold cross-validation: mean ± standard deviation where shown (%)

| Model | Accuracy | Precision | Recall | F1 | Average Precision | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 96.9 | 66.8 | 58.5 | 61.9 ± 3.7 | 66.2 ± 5.4 | 92.9 |
| DistilBERT | 98.4 | 85.6 | 75.9 | 80.1 ± 4.4 | 85.5 ± 3.6 | 97.7 |
| LightGBM | 98.2 | 82.7 | 73.9 | 77.8 ± 2.3 | 86.0 ± 2.7 | 98.2 |
| **Ensemble** | **98.4** | **87.3** | 75.4 | **80.1 ± 5.7** | **88.9 ± 2.0** | **98.5** |

Source: [`cv_summary_mean_std.csv`](results/cross_validation/cv_summary_mean_std.csv). The ensemble improves mean AP by 22.7 percentage points over Logistic Regression and achieves the highest mean precision, although its mean F1 ties DistilBERT at the displayed precision. AP summarizes the precision–recall curve over thresholds; F1 balances precision and recall at a particular threshold.

Pooled held-out ensemble counts: 503 true positives, 164 false negatives, 81 false positives and 14,836 true negatives. See [`cv_pooled_confusion.csv`](results/cross_validation/cv_pooled_confusion.csv). These pooled counts are not the same calculation as the unweighted mean of fold metrics.

![Cross-validation results](results/cross_validation/cv_results.png)

### Saved single-split ensemble

| Metric | Logistic Regression | Ensemble |
|---|---:|---:|
| Accuracy | 96.75% | 98.80% |
| Precision | 63.04% | 91.86% |
| Recall | 58.00% | 79.00% |
| F1 | 60.42% | 84.95% |
| Average Precision | 64.32% | 88.18% |
| ROC-AUC | 91.12% | 98.15% |

The saved ensemble detects 79 of 100 frauds, misses 21, flags 7 legitimate ads, and correctly leaves 2,231 legitimate ads unflagged. See [`test_results.csv`](results/single_split_v3/test_results.csv) and [`detection_summary.csv`](results/single_split_v3/detection_summary.csv).

## Five documented failures (cross-validation)

These are actual held-out mistakes from [`cv_five_failures.csv`](results/cross_validation/cv_five_failures.csv). Job IDs refer to the original EMSCAD dataset. The scores and fold-specific thresholds are from the archived result files and fold metadata. The explanations are plausible interpretations of the inputs, not verified causal feature-attribution analyses. Fold indices below are zero-based, as in the CSV files.

### 1. Front-End/JavaScript Engineer — False negative

- **Input (job ID 9139, fold 1):** The posting describes SaaS application development, Rails, Java, REST APIs and detailed engineering requirements.
- **Model output:** Not flagged; DistilBERT 0.000152, LightGBM 0.000742, ensemble 0.000500, fold cutoff 0.074529.
- **Correct answer:** Fraudulent (dataset label).
- **Possible reason:** The detailed and professional technical language resembles a genuine engineering position. Both models gave very low scores, despite the dataset fraud label.

### 2. Intern Project Developer — False negative

- **Input (job ID 17742, fold 4):** The role describes project development for a label and network, organizing projects, constructing pitches and communicating with others.
- **Model output:** Not flagged; DistilBERT 0.002758, LightGBM 0.187745, ensemble 0.046807, fold cutoff 0.337847.
- **Correct answer:** Fraudulent (dataset label).
- **Possible reason:** The description and ordinary education/communication requirements resemble a plausible internship; a company logo is also marked present. Both scores were below the fold cutoff.

### 3. Oil and Gas Operations Manager — False negative

- **Input (job ID 6387, fold 2):** The posting describes an experienced oil-and-gas operations manager, safety, production targets and executive reporting.
- **Model output:** Not flagged; DistilBERT 0.958069, LightGBM 0.787717, ensemble 0.893707, fold cutoff 0.902402.
- **Correct answer:** Fraudulent (dataset label).
- **Possible reason:** The combined score was high but fell just below the validation-selected fold threshold. The threshold directly explains this classification; the professional wording may also influence the individual scores.

### 4. PT Administrative Assistant/Receptionist — False positive

- **Input (job ID 3813, fold 1):** The posting describes an administrative assistant/receptionist, data entry, travel arrangements and flexible part-time hours.
- **Model output:** Flagged for review; DistilBERT 0.001156, LightGBM 0.256284, ensemble 0.076600, fold cutoff 0.074529.
- **Correct answer:** Legitimate (dataset label).
- **Possible reason:** The LightGBM score exceeded the combined score. Generic recruitment and flexible scheduling may overlap with scam language. The relatively low fold-specific cutoff caused the combined score to be flagged, despite the legitimate label.

### 5. Data Entry — False positive

- **Input (job ID 6295, fold 1):** The posting offers remote data entry, flexible working hours, $35/hour pay and communication through Yahoo Messenger.
- **Model output:** Flagged for review; DistilBERT 0.998960, LightGBM 0.980521, ensemble 0.990584, fold cutoff 0.074529.
- **Correct answer:** Legitimate (dataset label).
- **Possible reason:** These features resemble known scam-like recruitment patterns; both models assigned high scores despite the legitimate dataset label.

**Common pattern:** genuine and fraudulent advertisements can use very similar language and listing features. Fold-specific decision thresholds can also turn ambiguous scores into false positives or false negatives.

## Real example from the presentation

Job ID 17791, **Weekend Cash Jobs Part time & Full time.**, is labelled fraudulent. The posting advertises easy extra income of $400–$500 per day and no required experience. In CV fold 0, the ensemble scored **0.997677** (0.9977 rounded), and flagged the ad. In the separate saved single-split test, its score was **0.998386**. Both predictions are archived; the CV score is the one shown on the presentation's first slide. The full single-split input and expected outputs are provided in `tests/reference_example.json` for the smoke test.

## Repository structure

```text
app.py                       Streamlit entry point
predict.py                   Original inference logic, with safer missing-flag defaults
fetch_model.py               Loads local weights or a verified release download
model_source.json            Model asset URL, expected size and SHA-256
requirements.txt             Python inference dependencies
packages.txt                 Linux dependency for LightGBM
smoke_test.py                Reference-example regression test
tests/                       Reference example and expected archived scores
distilbert/                  Tokenizer and model configuration (weights supplied separately)
lightgbm_ensemble/           Saved model, preprocessing pipeline and ensemble configuration
notebooks/                   Original clean training notebooks
executed_notebooks/          Recorded notebook runs and outputs
results/                     CV and single-split CSVs, plots and training metadata
data/README.md                Dataset acquisition instructions
```

The original notebooks and result tables also contain an MLP research comparison from the handoff. These historical outputs are preserved for reproducibility; the MLP is **not** part of the final application. Notebook download/setup cells were adjusted to avoid depending on the team's shared Google Drive link; original recorded outputs were retained except for redaction of that link if present. No models have been retrained in this packaging step.

## Run the application locally

Use Python 3.12. Download the original `model.safetensors` from the project handoff (`3_models_for_streamlit/distilbert/`) or the GitHub release described below, and place it in `distilbert/model.safetensors`. If `model_source.json` has a valid public download URL, the app downloads the file automatically when needed, verifies its size and SHA-256, and caches it locally.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python smoke_test.py
python -m streamlit run app.py
```

The scikit-learn version 1.6.1 was recovered from the saved joblib artifacts; Transformers 5.24.0 is recorded in the saved DistilBERT config. The package uses LightGBM 4.6.0 and CPU PyTorch 2.10.0 as chosen inference versions; the exact original LightGBM/PyTorch versions were not recorded. Verify in the original Colab environment if necessary. Only load trusted joblib files; loading them can execute code.

## GitHub and Streamlit Community Cloud

The 267,829,484-byte DistilBERT weight file is too large for ordinary GitHub commits. The browser-only upload method is:

1. Upload the contents of the repository package (not the ZIP itself) to a public GitHub repository, keeping the folder structure.
2. Create a GitHub Release with tag `model-v1` and attach the original `model.safetensors` from the handoff ZIP. Publish it. Do not upload that file through Add file → Upload files in the Code tab.
3. Copy the download link of the release asset. Edit `model_source.json` in the repository: set `download_url` to that link and leave the SHA-256 and size unchanged. No token is needed for a public release. A private repository would need a different authenticated download setup.
4. Open [Streamlit Community Cloud](https://share.streamlit.io/), select your GitHub repository, the `main` branch (or your actual branch), and `app.py`. Select Python 3.12 in advanced settings. Deploy and wait for the first model load. Do not replace an already-working demo before testing a separate deployment/branch.
5. Test the reference example and a new user-supplied ad. Confirm the result and cutoff display. Put the final GitHub URL and verified Streamlit URL into the presentation.

Alternatively, the original weights can be placed locally or tracked via Git LFS if you configure it explicitly. The `.gitignore` intentionally excludes the weights and raw dataset from ordinary Git commits.

## Reproduce training in Colab

The original notebooks are in `notebooks/` and use Lithuanian explanatory notes. Download the raw CSV separately as described in [`data/README.md`](data/README.md).

- Single-split: open `Fake_job_ad_DistilBERT.ipynb` on a GPU, upload the raw dataset and run it to produce `distilbert_scores.csv`. Run `Fake_job_ad_v2_all_features.ipynb` for feature selection and model comparisons; run `Fake_job_ad_v3_ensemble.ipynb` with the raw dataset and DistilBERT scores to train the saved ensemble. The archived score CSV is also available in `results/single_split_distilbert/`.
- CV: run `CV_1_DistilBERT_GPU.ipynb` first on a GPU and save the five `distilbert_fold_*.csv` outputs. Run `CV_2_models_CPU.ipynb` second, using the same dataset and output directory. In Colab, upload `fake_job_postings.csv` into the working directory before running the first cell, and either use the same mounted Drive `fake_job_cv` folder or use the notebook's `UPLOAD_PREVIOUS` option to transfer fold files. Archived fold outputs are available in `results/cross_validation/`.
- The executed notebooks preserve the original recorded outputs, including training logs. Use the clean notebooks to run new experiments. Training is not required for deployment, and reproduction may vary with hardware and library versions.

## Limitations

- Historical English-language data may not represent today's scams, other languages, websites or changing recruitment practices.
- The system learns statistical associations, not whether an employer is truly legitimate. Missing metadata can raise scores; absent optional fields in the app are encoded as empty/zero according to the provided form.
- False negatives and false positives remain; model scores are uncalibrated. A flag is for review, not proof of fraud.
- Exact deduplication reduces repeated examples but does not guarantee removal of all near-duplicates or employer-level overlap.
- Cross-validation settings and deployed model settings differ; do not claim that CV results are the exact performance of the saved app.
- The BERT-base comparison is architectural only; no full BERT model was trained in the supplied experiments.

Dataset and model redistribution should comply with applicable terms. The original raw CSV is not bundled here; check its terms before publishing it separately.
