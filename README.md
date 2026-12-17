# Moodline — Text Emotion Studio

Moodline is a small NLP project for exploring the emotional signals in short English text. Enter a sentence to see ranked scores across 27 emotion labels and neutral, adjust the display cutoff, and download all 28 scores as a CSV.

The interface and training workflow are tailored for this project. The model is a TF–IDF + One-vs-Rest Logistic Regression classifier trained on the **GoEmotions simplified dataset**. The dataset and its annotations are Google Research's work; this repository includes a trained artifact and credits the source below.

## Try it locally

Use Python 3.14 for local development and Streamlit Community Cloud. The runtime pins scikit-learn and joblib to the versions used for the bundled model.

### Windows PowerShell

```powershell
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

### macOS or Linux

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local URL when the app starts. The saved model is in `artifacts/`, so the demo does not download data or train a model at startup.

## Deploy from GitHub with Streamlit Community Cloud

1. Create a GitHub repository named `text-emotion-detection` and push this project to its `main` branch. Keep `app.py`, `requirements.txt`, and the `artifacts/` folder at the repository root.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) using GitHub and authorize access to the repository.
3. Choose **Create app**, select the repository and `main` branch, and set the app file to `app.py`.
4. Open **Advanced settings** and select **Python 3.14**, the newest version currently offered in the deployment dialog. Save the settings and deploy.
5. Wait for dependency installation and startup. Streamlit will provide the public app URL. Later pushes to the selected branch update the app automatically.

The deployment dependencies are in the root `requirements.txt`. Keep the trained model artifact in GitHub; the app loads it from `artifacts/emotion_model.joblib` and does not need secrets or environment variables.

## Model and evaluation

The deployed model uses word unigram and bigram TF–IDF features and independent Logistic Regression classifiers in a One-vs-Rest setup. Training fits the vocabulary on the training split only. At the default 0.50 cutoff, the held-out GoEmotions test split results are:

| Measure | Score |
| --- | ---: |
| Micro-F1 | 0.503 |
| Macro-F1 | 0.443 |
| Weighted-F1 | 0.527 |
| Exact-set accuracy | 0.248 |
| Hamming loss | 0.055 |

These are dataset evaluation results, not a guarantee for new text. The app's score values are **not calibrated probabilities**. Changing the sidebar cutoff only changes which labels are highlighted; it does not change the fitted model.

The full report and per-label confusion counts are in `artifacts/`. The research notebooks document the classical model workflow and separate DistilBERT/hybrid experiments. Those transformer experiments are not part of the deployed app.

## Retrain the model

Retraining downloads the simplified dataset from Hugging Face and can take several minutes. It replaces the saved model and evaluation files under `artifacts/`.

```powershell
python -m pip install -r requirements-training.txt
python train_model.py
```

Run `streamlit run app.py` afterward to use the newly generated artifact. To open the notebooks, install `notebook-requirements.txt` as well. The transformer comparison notebook was designed for Kaggle with a GPU and has separate, heavier dependencies.

## Project layout

```text
app.py                          Streamlit application
preprocessing.py                Shared text cleaning for training and inference
train_model.py                  Reproducible GoEmotions training and evaluation
requirements.txt                Streamlit runtime dependencies
requirements-training.txt       Runtime plus dataset download dependency
artifacts/                       Saved model, metrics, and evaluation reports
emotion_detection_goemotions.ipynb
transformer_comparison_goemotions_kaggle.ipynb
```

## Limits and responsible use

GoEmotions consists of English Reddit comments with subjective human labels. This model may miss context, sarcasm, slang, dialect, and cultural differences. Its independent classifiers can select related or conflicting labels, and rare labels are harder to predict. Use the output as an exploratory NLP signal, not as a psychological assessment, a judgment of an individual, or an input to high-impact decisions.

## Sources

- Demszky et al. (2020), [GoEmotions: A Dataset of Fine-Grained Emotions](https://aclanthology.org/2020.acl-main.372/).
- Google Research, [GoEmotions dataset and code](https://github.com/google-research/google-research/tree/master/goemotions).
- Hugging Face, [simplified GoEmotions dataset](https://huggingface.co/datasets/google-research-datasets/go_emotions).
