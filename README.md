# Adversarial Text Attack Lab

An interactive Streamlit application for demonstrating word-level adversarial attacks against a transformer-based sentiment classifier. Users can enter a review, select an attack recipe, and compare the classifier's predictions on the original and perturbed text.

## Overview

The application uses the Hugging Face model `distilbert-base-uncased-finetuned-sst-2-english`, a DistilBERT model fine-tuned on the Stanford Sentiment Treebank (SST-2) task. It predicts one of two sentiment classes: **Negative** or **Positive**.

Three TextAttack recipes are available:

- **PWWS** — estimates the importance of words and explores synonym substitutions.
- **TextFooler** — ranks important words, proposes substitutions, and applies semantic and other recipe constraints.
- **BAE** — uses a masked-language-model approach to generate context-sensitive replacement candidates.

### Semantic-encoder adaptation

The standard TextAttack TextFooler and BAE recipes use a Universal Sentence Encoder constraint implemented through TensorFlow Hub. To avoid the TensorFlow runtime dependency that caused DLL-loading problems in some environments, this application replaces that constraint with TextAttack's PyTorch-based **SBERT** constraint using `sentence-transformers/all-MiniLM-L6-v2`.

Consequently, TextFooler and BAE in this application are adapted versions of the corresponding TextAttack recipes; they are not bit-for-bit reproductions of the default USE-based configurations. PWWS is used without this replacement.

## Main features

1. **Interactive text input** — enter an English sentence or review (up to 1,000 characters).
2. **Built-in examples** — load positive, negative, and mixed sentiment examples.
3. **Attack selection** — choose PWWS, TextFooler, or BAE from the sidebar.
4. **Original prediction** — view the model's predicted sentiment and class probabilities before the attack.
5. **Adversarial text generation** — run the selected TextAttack recipe against the entered text.
6. **Before-and-after comparison** — inspect the original text, perturbed text, predicted labels, and probability charts.
7. **Attack-result details** — optionally expand the TextAttack result representation for closer inspection.
8. **Reset and repeat** — clear the displayed result and test another input or attack method.
9. **CPU/GPU selection** — use CUDA when available; otherwise, run on CPU.

## How the application works

1. The user enters text or selects a built-in example.
2. The tokenizer converts the text into model inputs. The DistilBERT classifier produces Negative and Positive probabilities.
3. The selected TextAttack recipe constructs an attack around the Hugging Face model wrapper.
4. The recipe searches for permitted text modifications, subject to its word-importance, candidate-generation, semantic, and other constraints.
5. The classifier evaluates the resulting perturbed text.
6. The interface displays the original and perturbed inputs, their predicted classes, and probability distributions.

A label flip is treated as a successful change in the model's predicted class. If the label does not change, the attack may have failed to find a valid adversarial example within the recipe's search and constraints.

## Installation and local execution

Python 3.10 or 3.11 is a practical environment choice for this dependency stack. Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv venv
```

Windows Command Prompt:

```bat
venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

macOS/Linux:

```bash
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The application sets Transformers environment flags before importing Transformers and loads TextAttack lazily when an attack is requested. TensorFlow is not a required dependency for this application.

## Deploying on Streamlit Community Cloud

1. Upload `app.py`, `requirements.txt`, and `README.md` to the root of a GitHub repository.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and create a new app.
3. Select the repository and branch.
4. Set the main file path to `app.py`.
5. Deploy and review the application logs if installation or startup fails.

Do not upload a local virtual environment, model cache, or downloaded model weights. The Hugging Face and Sentence-Transformers models are downloaded at runtime and cached by the hosting environment.

## Dependencies

| Package | Purpose |
|---|---|
| Streamlit | Interactive web application |
| PyTorch | Neural-network inference and PyTorch sentence encoding |
| Transformers | DistilBERT classifier and transformer model/tokenizer interfaces |
| TextAttack | Adversarial attack recipes and model wrapper |
| Sentence-Transformers | SBERT semantic-similarity constraint |
| pandas | Probability tables and comparison data |
| NLTK | Natural-language-processing dependency used by parts of the NLP stack |

## Interpreting results

- **Predicted sentiment:** the class with the largest model probability.
- **Class probabilities:** the model's estimated probabilities for Negative and Positive.
- **Adversarial example:** the modified text returned by the attack recipe.
- **Prediction changed:** indicates that the predicted class differs after perturbation.

A changed label is evidence of model sensitivity to the generated perturbation. It does not, by itself, establish that the original and perturbed texts have exactly the same meaning, that a human reader would agree with the model, or that the attack generalizes to other classifiers.

## Practical limitations and responsible use

- The classifier is a binary SST-2 sentiment model. It is not a general-purpose sentiment, moderation, or safety classifier.
- The interface is intended for short English inputs. The tokenizer truncates classifier inputs at 256 tokens.
- The text input is limited to 1,000 characters.
- Attack search can be computationally expensive. CPU execution is supported but may be slow; a GPU is helpful where available.
- The first run can take several minutes because model assets must be downloaded.
- An attack is not guaranteed to find a valid label-changing perturbation for every input.
- TextFooler and BAE use the SBERT semantic-constraint adaptation described above.
- Results can vary with package versions, model assets, hardware, and attack-search behavior.
- The application is an educational and experimental demonstration, not a security guarantee or a production evaluation benchmark.

## Troubleshooting

**The first attack takes a long time:** model downloads and attack initialization can be time-consuming. Try a short input first and allow the initial model download to finish.

**The app runs out of memory or is terminated in the cloud:** use short inputs, avoid repeated simultaneous sessions, and consider a hosting environment with more memory. TextAttack recipes can require substantial resources.

**An NLTK resource `LookupError` appears:** the error normally identifies the missing resource by name. Install/download that specific NLTK resource in the runtime or add an explicit resource setup step to the application. Installing the `nltk` Python package does not automatically download every NLTK corpus.

**A TextAttack or SBERT import/API error appears:** verify the installed package versions against `requirements.txt` and inspect the full Streamlit deployment log. The SBERT replacement depends on the TextAttack version exposing the `SBERT` sentence-encoder constraint.

**A TensorFlow DLL error appears:** confirm that the deployed code is the corrected version and that the environment flags at the very top of `app.py` precede all Transformers/TextAttack imports. The application does not require TensorFlow for its intended PyTorch/SBERT execution path.

## Suggested repository structure

```text
Adversarial_Text_Attack_Lab/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

Suggested `.gitignore`:

```text
venv/
__pycache__/
*.pyc
.streamlit/secrets.toml
.DS_Store
```

## Educational purpose

The lab is designed to help students and practitioners understand adversarial vulnerability in natural-language-processing systems by observing how constrained text perturbations can affect a model's predictions. It encourages comparison across attack strategies and critical interpretation of both successful and unsuccessful attacks.
