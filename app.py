# TextAttack uses PyTorch. Prevent Transformers from attempting to import an
# installed TensorFlow runtime (which can fail on Windows because of DLL issues).
# These environment variables must be set BEFORE importing transformers/TextAttack.
import os
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"

import streamlit as st
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
LABELS = {0: "Negative", 1: "Positive"}

st.set_page_config(
    page_title="Adversarial Text Lab",
    page_icon="🧪",
    layout="wide",
)

st.title("🧪 Adversarial Text Attack Lab")
st.markdown(
    "Explore how small, meaning-related word substitutions can fool a text classifier. "
    "Choose an attack recipe, run it, and compare the model's predictions before and after."
)

with st.sidebar:
    st.header("Experiment settings")
    recipe_name = st.selectbox(
        "Attack method",
        ["PWWS", "TextFooler", "BAE"],
        help="PWWS uses word saliency and synonym substitution; TextFooler uses importance and semantic constraints; BAE uses BERT-based substitutions.",
    )
    st.caption("Classifier: DistilBERT fine-tuned on SST-2 sentiment.")
    st.caption(
        "TextFooler and BAE use a PyTorch Sentence-BERT semantic constraint "
        "instead of the TensorFlow Hub Universal Sentence Encoder."
    )
    st.warning(
        "The first run downloads model assets and may take several minutes. "
        "CPU execution is supported but slower; a GPU is recommended."
    )
    show_details = st.checkbox("Show attack result details", value=True)

EXAMPLES = {
    "Positive review": "The film was wonderful, beautifully acted, and genuinely moving.",
    "Negative review": "The plot was dull, the acting was poor, and I regret watching it.",
    "Mixed review": "The story started well, but the ending was disappointing and predictable.",
}

@st.cache_resource(show_spinner=False)
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return tokenizer, model, device

def load_attack(recipe_key, model, tokenizer):
    # Intentionally NOT cached: model/tokenizer objects are not safe cache keys.
    # Deliberately not cached: Streamlit cannot hash PyTorch model objects.
    # This function is called only when the user clicks Run adversarial attack.
    # TextAttack imports Flair, which may probe optional TensorFlow support
    # through Transformers. TensorFlow is not used by this PyTorch application.
    # Explicitly disable Transformers' optional TensorFlow backend before the
    # TextAttack/Flair import, even if a broken TensorFlow package is installed.
    try:
        import transformers.utils.import_utils as _transformers_import_utils
        _transformers_import_utils._tf_available = False
    except Exception:
        pass

    # Import TextAttack only when an attack is requested.
    from textattack.models.wrappers import HuggingFaceModelWrapper
    from textattack.attack_recipes import (
        PWWSRen2019,
        TextFoolerJin2019,
        BAEGarg2019,
    )

    recipes = {
        "PWWS": PWWSRen2019,
        "TextFooler": TextFoolerJin2019,
        "BAE": BAEGarg2019,
    }
    wrapper = HuggingFaceModelWrapper(model, tokenizer)
    attack = recipes[recipe_key].build(wrapper)

    # TextFooler and BAE use UniversalSentenceEncoder by default. That
    # implementation depends on TensorFlow Hub. Replace that one constraint
    # with TextAttack's PyTorch Sentence-BERT constraint to avoid TensorFlow.
    if recipe_key in ("TextFooler", "BAE"):
        from textattack.constraints.semantics.sentence_encoders import SBERT

        if recipe_key == "TextFooler":
            sbert_settings = {
                "threshold": 0.840845057,
                "metric": "angular",
                "compare_against_original": False,
                "window_size": 15,
                "skip_text_shorter_than_window": True,
            }
        else:  # BAE
            sbert_settings = {
                "threshold": 0.936338023,
                "metric": "cosine",
                "compare_against_original": True,
                "window_size": 15,
                "skip_text_shorter_than_window": True,
            }

        updated_constraints = []
        replaced_use_constraint = False
        for constraint in attack.constraints:
            if constraint.__class__.__name__ == "UniversalSentenceEncoder":
                updated_constraints.append(
                    SBERT(
                        model_name="sentence-transformers/all-MiniLM-L6-v2",
                        **sbert_settings,
                    )
                )
                replaced_use_constraint = True
            else:
                updated_constraints.append(constraint)

        if not replaced_use_constraint:
            raise RuntimeError(
                f"Expected a UniversalSentenceEncoder constraint in the "
                f"{recipe_key} recipe, but none was found. Check the installed "
                f"TextAttack version."
            )

        attack.constraints = updated_constraints

    return attack

def predict(text, tokenizer, model, device):
    inputs = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=256
    ).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].detach().cpu().tolist()
    pred = int(max(range(len(probs)), key=lambda i: probs[i]))
    return pred, probs

def probability_table(probs):
    return pd.DataFrame({
        "Class": [LABELS.get(i, str(i)) for i in range(len(probs))],
        "Probability": probs,
    })


def set_example_text(example):
    """Update the text-area value in a callback, before widgets are instantiated."""
    st.session_state.input_text = example

if "attack_result" not in st.session_state:
    st.session_state.attack_result = None
if "last_input" not in st.session_state:
    st.session_state.last_input = ""

col_a, col_b = st.columns([3, 1])
with col_a:
    if "input_text" not in st.session_state:
        st.session_state.input_text = EXAMPLES["Positive review"]
    text = st.text_area(
        "Input text",
        key="input_text",
        height=130,
        max_chars=1000,
        help="Enter a short English sentence or review. Short inputs make the live demonstration easier to follow.",
    )
with col_b:
    st.markdown("**Try an example**")
    for label, example in EXAMPLES.items():
        st.button(
            label,
            use_container_width=True,
            on_click=set_example_text,
            args=(example,),
        )

run_col, clear_col = st.columns([1, 1])
with run_col:
    run_attack = st.button("🚀 Run adversarial attack", type="primary", use_container_width=True)
with clear_col:
    if st.button("Reset result", use_container_width=True):
        st.session_state.attack_result = None
        st.session_state.last_input = ""
        st.rerun()

if run_attack:
    if not text.strip():
        st.error("Please enter some text before running an attack.")
    else:
        try:
            with st.spinner("Loading the sentiment model and attack recipe..."):
                tokenizer, model, device = load_model()
                attack = load_attack(recipe_name, model, tokenizer)

            original_label, original_probs = predict(text, tokenizer, model, device)
            st.subheader("1. Original classifier prediction")
            p1, p2 = st.columns([1, 2])
            with p1:
                st.metric("Predicted sentiment", LABELS[original_label])
                st.caption(f"Model device: {device}")
            with p2:
                st.bar_chart(probability_table(original_probs).set_index("Class"))

            progress = st.progress(0, text="Preparing attack...")
            status = st.empty()
            status.info(
                f"Running **{recipe_name}**. TextAttack evaluates candidate perturbations "
                "and checks its recipe-specific constraints. This can take a while."
            )
            progress.progress(15, text="Attack initialized")

            # TextAttack's recipe performs the actual search and constraint checks.
            result = attack.attack(text.strip(), original_label)
            progress.progress(100, text="Attack finished")
            status.empty()

            perturbed_text = result.perturbed_text()
            if not isinstance(perturbed_text, str):
                perturbed_text = str(perturbed_text)

            new_label, new_probs = predict(perturbed_text, tokenizer, model, device)
            changed = new_label != original_label
            st.session_state.attack_result = {
                "method": recipe_name,
                "original": text.strip(),
                "perturbed": perturbed_text,
                "original_label": LABELS[original_label],
                "new_label": LABELS[new_label],
                "original_probs": original_probs,
                "new_probs": new_probs,
                "result_text": str(result),
                "changed": changed,
            }
            st.session_state.last_input = text.strip()

        except Exception as exc:
            st.error(f"The attack could not be completed: {exc}")
            error_text = str(exc).lower()
            if "tensorflow" in error_text or "pywrap_tensorflow" in error_text:
                st.info(
                    "This application uses the PyTorch backend; TensorFlow is not "
                    "required. The app now disables TensorFlow imports through "
                    "Transformers. Restart Streamlit after updating this file. "
                    "If the same error persists, check that the environment variables "
                    "USE_TF=0 and USE_FLAX=0 are set before any Transformers import."
                )
            st.exception(exc)

result = st.session_state.attack_result
if result:
    st.divider()
    st.subheader("2. Adversarial example")
    if result["changed"]:
        st.success(
            f"Prediction changed: {result['original_label']} → {result['new_label']}. "
            "The attack successfully changed the classifier's predicted class."
        )
    else:
        st.warning(
            "The predicted class did not change. The recipe may have found no valid "
            "successful perturbation, or its search may have stopped without flipping the label."
        )

    left, right = st.columns(2)
    with left:
        st.markdown("**Original text**")
        st.info(result["original"])
        st.metric("Original prediction", result["original_label"])
    with right:
        st.markdown("**Adversarial text**")
        st.warning(result["perturbed"])
        st.metric("Prediction after attack", result["new_label"])

    st.subheader("3. Prediction comparison")
    comparison = pd.DataFrame({
        "Class": ["Negative", "Positive"],
        "Original": result["original_probs"],
        "After attack": result["new_probs"],
    }).set_index("Class")
    st.bar_chart(comparison)

    if show_details:
        with st.expander("TextAttack result details"):
            st.code(result["result_text"], language="text")

    st.caption(
        f"Method: {result['method']} · Model: {MODEL_NAME}. "
        "A successful label flip demonstrates model sensitivity; it does not by itself "
        "prove that the perturbed sentence preserves exactly the same meaning."
    )

with st.expander("What do the attack methods do?"):
    st.markdown("""
    - **PWWS (Ren et al., 2019):** estimates word importance and uses synonym substitutions,
      prioritizing changes likely to affect the classifier.
    - **TextFooler (Jin et al., 2020):** ranks important words, proposes substitutes, and
      applies semantic-similarity and linguistic constraints. This app uses a PyTorch
      Sentence-BERT encoder instead of the recipe's TensorFlow Hub USE encoder.
    - **BAE (Garg & Ramakrishnan, 2020):** uses a masked-language-model approach to propose
      context-sensitive word replacements. Its semantic constraint also uses PyTorch
      Sentence-BERT instead of TensorFlow Hub USE.

    These are the published TextAttack recipe implementations, not hand-written
    approximations. Their search may be slow, and some inputs may not admit a successful
    attack under the recipe's constraints.
    """)

st.markdown("---")
st.caption(
    "Educational demonstration only. The app uses a general-purpose SST-2 sentiment model; "
    "results can vary by input, model version, hardware, and attack search behavior."
)
