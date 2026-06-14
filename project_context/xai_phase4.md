# Phase 4 — The Interactive Dashboard

> In this phase, you turn the entire analysis into a usable tool. So far, your explanations live in isolated scripts and plots—useful for you, but not for anyone else. Now, you will build the interface where a user enters a patient's data and receives, on-screen, the model's prediction along with its explanation. There is a guiding principle that must direct every decision in this phase, to the point of being its core concept: **the dashboard is not for you, it is for a clinician**. You are not designing it for a data scientist who understands a beeswarm plot, but for a healthcare professional who needs clarity, understandable language, and zero unnecessary technical jargon. This is where all the translation work from Phase 3 pays off: what you are building is the place where the technical explanation finally becomes a decision-support tool.

**Objective of the phase:** to convert everything into a tool usable by a clinician.  
**Duration:** weeks 4-5.  
**Upon completion, you will have:** an interactive dashboard where patient data is entered to obtain the model's prediction (with its probability), its local explanation in accessible language, and a global view to understand the model, all presented clearly and responsibly.

---

## The Overall Concept

The dashboard brings together the model and explanations from previous phases in a single interface:

```
   ┌─────────────────────────────────────────────────────┐
   │  Clinical Risk Assistant (XAI)       ⚠️ demo, non-clinical │
   ├──────────────────┬──────────────────────────────────┤
   │  PATIENT DATA    │  "Patient Prediction" Tab        │
   │  (form)          │   ├── Prediction + probability   │
   │   age: [  ]      │   └── Why? (local explanation)   │
   │   cholesterol:[ ]│        · clinical phrasing       │
   │   pressure: [  ] │        · waterfall plot (SHAP)   │
   │   ...            │                                  │
   │                  │  "About the Model" Tab           │
   │                  │   └── Global explanations        │
   └──────────────────┴──────────────────────────────────┘
```

An architectural decision worth noting, as it demonstrates sound judgment: unlike the RAG project (where you separated an API from the interface), **here you do not need a separate API**. The model and explanations are calculated locally, within the same process, and are fast, making a single Streamlit application the simplest and most appropriate solution. Knowing when to separate components and when not to is part of good design. Add Streamlit to your dependencies:

```bash
uv add streamlit
```

---

## Step 1 — Loading the Model Once

Begin by setting up the skeleton of the application and loading the model. As in the RAG project, the resource-intensive tasks (loading the model, preparing background data for SHAP) are done **only once**, not on every interaction. In Streamlit, this is achieved with `@st.cache_resource`. Create `dashboard/app.py`:

```python
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

from src.config import MODEL_PATH, TARGET, THRESHOLD
from src.data.load import load_data
from src.explain.local_shap import explain_in_words

st.set_page_config(
    page_title="Clinical Risk Assistant (XAI)", page_icon="🩺", layout="wide"
)


@st.cache_resource
def load_model_and_background():
    model = joblib.load(MODEL_PATH)
    X = load_data().drop(columns=[TARGET])
    return model, X, shap.TreeExplainer(model)


model, X_background, explainer = load_model_and_background()
features = X_background.columns.tolist()
```

The `@st.cache_resource` decorator is Streamlit's counterpart to the same performance lesson you learned with the lifecycle management in the RAG project: the model and the SHAP explainer are loaded once at startup and reused in every interaction, rather than being reloaded every time the user changes an input value.

---

## Step 2 — The Input: The Patient Form

Now, design the form where patient data is entered. You can generate it automatically from the dataset features, using the appropriate widget for each type: a dropdown select box for categorical variables (few options) and a numeric input field for continuous variables, using sensible default values and ranges:

```python
st.sidebar.header("Patient Data")
patient = {}
for f in features:
    col = X_background[f]
    if col.nunique() <= 5:  # categorical
        patient[f] = st.sidebar.selectbox(f, sorted(col.unique()))
    else:                   # continuous
        patient[f] = st.sidebar.number_input(
            f,
            value=float(col.median()),
            min_value=float(col.min()),
            max_value=float(col.max()),
        )

patient_df = pd.DataFrame([patient])
```

This automatically generates a sidebar form consistent with your dataset, using reasonable default values (the median of each variable) and realistic limits. An important piece of advice regarding the clinical user: in a polished version, it is highly recommended to **label each field with its clinical name and units** ("Resting blood pressure (mmHg)" instead of "trestbps"), because clarity is the core objective of this phase. This is where the feature glossary from Phase 0 comes in handy: it provides you with the readable labels to display.

---

## Step 3 — The Prediction: Displaying the Result Responsibly

Using the patient data, obtain the model's prediction and display it. There are two decisions here that demonstrate project maturity. First, you use the **clinical threshold** selected in Phase 1 (reflecting the principle that a false negative is more critical), rather than the default 0.5. Second, you present the output for what it is: a *model-estimated risk*, not a definitive clinical diagnosis.

```python
tab_patient, tab_model = st.tabs(["Patient Prediction", "About the Model"])

with tab_patient:
    proba = model.predict_proba(patient_df)[0, 1]
    classification = "Elevated risk" if proba >= THRESHOLD else "Low risk"

    c1, c2 = st.columns(2)
    c1.metric("Estimated Risk Probability", f"{proba:.0%}")
    c2.metric("Model Classification", classification)
```

Showing the probability alongside the classification is essential in medicine. A 51% risk level is not the same as a 95% risk level, even though both cross the threshold; clinicians require this nuance. (In Phase 5, you will address whether this probability is also *reliable* using calibration; for now, display it as provided by the model.)

---

## Step 4 — Local Explanation: The Heart of the Dashboard

This is the core of this phase and the implementation of the project's thesis: **never show a prediction without its explanation**. In medicine, a prediction without a "why" is useless or dangerous. Therefore, in your dashboard, every prediction is always accompanied by its reasoning, provided in two complementary ways.

First, the explanation in **plain clinical language**, using the translation function you wrote in Phase 3. Second, the SHAP **waterfall plot** for those who wish to examine the visual details:

```python
    st.subheader("Why this prediction?")

    shap_patient = explainer(patient_df)

    # 1. Plain-language explanation
    st.write(explain_in_words(shap_patient, 0, patient_df, features))

    # 2. Waterfall plot (visual details)
    fig = plt.figure()
    shap.plots.waterfall(shap_patient[0], show=False)
    st.pyplot(fig)
    plt.close(fig)
```

Notice how all the built components fit together: the cached SHAP explainer instantly calculates values for the entered patient, the `explain_in_words` function from Phase 3 translates them into an understandable sentence, and the waterfall plot (rendered in Streamlit using `st.pyplot`) provides the visual breakdown. The sentence addresses the clinician's immediate question ("the risk is elevated primarily due to this patient's age and cholesterol level"), while the plot visually supports this statement. Every time the user updates a patient parameter, both the prediction and explanation update instantly, inviting the user to explore ("what if their cholesterol were lower?") and understand the model's case-by-case reasoning.

---

## Step 5 — The Global View: Understanding the Model

In addition to explaining individual predictions, the dashboard should allow users to understand the model as a whole, as this builds trust and supports the human oversight required by regulations. In the second tab, display the global explanations from Phase 2:

```python
with tab_model:
    st.subheader("What does the model look at, in general?")
    st.caption("Most influential factors in the model's predictions across all patients.")

    shap_global = explainer(X_background)
    fig_global = plt.figure()
    shap.plots.bar(shap_global, show=False)
    st.pyplot(fig_global)
    plt.close(fig_global)
```

This view serves a different purpose than the local explanation: while the local view answers "why *this* patient?", the global view answers "is *this model* reliable?". A clinician intending to rely on the tool will want to see that the model is based on clinically sensible factors before trusting its individual predictions. Providing both views (the patient-specific view and the macro model view) gives the user exactly what they need: immediate decision support and a foundation for trusting the tool.

---

## Step 6 — Designing with the Clinician in Mind

It is worth taking a moment to recap the design principles that must guide the entire dashboard, as they are crucial to achieving the goal of this phase. **Understandable language** above all: label fields with clinical terms and units, write explanations in prose, and minimize technical jargon. **Always show the explanation alongside the prediction**, never one without the other. **Present findings responsibly**: frame the output as a model-derived risk estimate rather than a medical diagnosis.

And, highly visible, the **disclaimer**, which now moves from the documentation directly into the user interface, as this is where a user might otherwise misinterpret the tool:

```python
st.warning(
    "⚠️ Demonstration tool with public data. Not a validated medical device "
    "and should not be used to make real clinical decisions."
)
```

Placing this notice on the screen is not a mere formality: it aligns with the project's commitment to responsible AI. A tool showing medical predictions has an obligation to clarify its limitations directly where the user interacts with it. This care for the user and for responsible use is, in itself, one of the distinguishing characteristics of this project.

---

## Step 7 — Testing the Dashboard

Start the application (`uv run streamlit run dashboard/app.py`) and test it from a clinician's perspective. Enter a patient's data and observe the prediction, its probability, and the explanation of "why" appear in plain language alongside its plot. Change a value (e.g., increase cholesterol, lower the age) and see how the prediction and explanation update dynamically; this interactivity is what makes the tool engaging and understandable. Visit the model tab to observe its global behavior, and confirm that the disclaimer is clearly visible.

The question that should guide your testing—and serves as the evaluation criterion for this phase—is straightforward: **would someone without technical knowledge understand what the tool is telling them and why?** If the answer is yes, you have met the objective. This interface also provides the perfect backdrop for your Phase 6 demo video, as it is visual and self-explanatory.

---

## Verification: Definition of "Done"

The phase is complete when the following criteria are met:

- [ ] The dashboard includes a form to enter patient data.
- [ ] It displays the model's prediction and its probability, using the clinical threshold.
- [ ] It displays the local explanation for each prediction in understandable language alongside its plot.
- [ ] It includes a global explanations view to understand the overall model.
- [ ] It is designed with a clinical user in mind (clear language, no unnecessary jargon) and displays the disclaimer prominently.
- [ ] **The key test:** entering a patient's data yields a prediction along with a clear, clinical-friendly explanation of why.

The key test is one of real-world usability: if inputting patient data returns a prediction with an explanation a doctor can understand, you have achieved the goal of turning your technical analysis into a genuine tool. This step—moving from "I have an explainability analysis" to "anyone can use this to understand the model's predictions"—is what gives the project its final shape and impact, because it is what users interact with directly.

---

## Deliverables and What's Next

By closing Phase 4, your project takes on its most recognizable form: an interactive dashboard that predicts and, crucially, explains, tailored for a clinical user. You have brought together all your previous work (the Phase 1 model, the Phase 2 global explanations, and the Phase 3 local explanations and translation) into a usable tool, ensuring it remains understandable and responsible with a visible disclaimer. It is the component that gives the project its visual impact and best demonstrates its value.

The next step, **Phase 5**, is what brings maturity to the project: **trust and responsibility**. Up to this point, you display predictions and explain them, but a serious medical project must go further and ask difficult questions: are the probabilities shown on the dashboard reliable (calibration)? Is the model fair across different patient groups (bias)? What are the limits of the explanations themselves? You will address all of this and document it in a model card. You will transition from "I have a tool that predicts and explains" to "I thoroughly understand and honestly communicate when to trust it and when not to," which is what truly elevates this project beyond a purely technical exercise.
