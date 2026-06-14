# Phase 3 — Local Explanations: Why This Prediction

> This phase represents **the essence of the clinical value** of the project, and it is worth keeping this in mind. In the previous phase, you addressed the global question ("how does the model work overall?"), which is useful for auditing the model. However, a clinician does not treat "the model in general": they treat a specific patient right in front of them. That is why the question that truly matters at the point of care is the **local** one: "why did the model predict *this* for *this* patient?". What factors, in their individual case, pushed the prediction toward risk and which ones pushed against it. Answering this is what transforms a model into a clinical decision support tool, because it accompanies every prediction with its underlying reasoning. And, as you will see, the same SHAP values you calculated in Phase 2 serve as the raw material: local explanation was, in fact, their natural state; global was simply the aggregate.

**Objective of this phase:** Explain the prediction for a specific patient.  
**Duration:** Weeks 3-4.  
**Upon completion, you will have:** Local explanations per patient using SHAP (waterfall/force) and LIME, a comparison between both methods, and, most importantly, the ability to translate these explanations into language that a clinician can understand.

---

## The Big Picture

The workflow of this phase takes an individual prediction and explains it using two methods:

```
   A prediction for a specific patient
        │
        ├──────────────────────┬──────────────────────┐
        ▼                      ▼                       │
   [ Local SHAP ]         [ LIME ]              (same prediction,
    waterfall / force      linear surrogate       two approaches)
        │                      │
        └──────────┬───────────┘
                   ▼
        [ Compare both methods ]  ──►  Do they agree? Why do they differ?
                   │
                   ▼
        [ Translate to clinical language ]  ──►  a comprehensible explanation
                                                 (as required by Article 13)
```

Add LIME to the dependencies (you already have SHAP):

```bash
uv add lime
```

---

## Step 1 — From Global to Local

It is helpful to start by clearly understanding the shift in perspective, as this is what gives meaning to this phase. The global explanations in Phase 2 told you what matters to the model *on average* across all patients. They are well-suited for auditing the model, but they do not answer a physician's question when facing a specific case: "why did this particular patient turn out to be high-risk?". For *this* patient, the decisive factor might not be the one with the highest average weight, but rather one specific to their unique situation.

Local explanations address exactly this: they break down *an* individual prediction into the contributions of the features *for that patient*. And here we can appreciate the elegance of SHAP that we saw earlier: since Shapley values are calculated per patient, a local explanation is simply a matter of looking at the SHAP values of a single row. The additive property you saw in Phase 2 (base value + sum of SHAP values = prediction) holds true for each patient, and this is exactly what you are going to visualize. Therefore, global and local are two views of the same information: the previous phase aggregated it; this one examines it case by case.

---

## Step 2 — Local Explanation with SHAP: The Waterfall

The best way to explain an individual prediction with SHAP is the **waterfall plot**, as it makes visible, step by step, how that patient's prediction is constructed. Complete `src/explain/local_shap.py`:

```python
import matplotlib.pyplot as plt
import shap


def plot_waterfall(shap_values, index, path=None):
    """Waterfall plot: explains the prediction for a specific patient."""
    shap.plots.waterfall(shap_values[index], show=False)
    plt.tight_layout()
    plt.savefig(path or f"docs/figures/waterfall_{index}.png",
                dpi=150, bbox_inches="tight")
    plt.close()


def shap_contributions(shap_values, index, feature_names):
    """Contributions (feature, SHAP value) of a patient, sorted by magnitude."""
    values = shap_values.values[index]
    return sorted(zip(feature_names, values), key=lambda p: abs(p[1]), reverse=True)
```

It is worth understanding how to read the waterfall plot, as it is the clearest local visualization. It starts from the **base value** (the model's average prediction, at the bottom) and stacks the contribution of each feature for this patient: those pushing toward risk add on one side, while those pushing against it subtract on the other, until reaching the **final value** of the prediction for this patient, at the top. Each bar is, literally, the SHAP value of that feature for this case. It is the additive property turned into an image: you see how, starting from the average, the specific characteristics of this patient shift the prediction to its final value.

As an alternative, the **force plot** (`shap.plots.force`) displays the same information in a more compact and horizontal manner, making it ideal for integration into the Phase 4 dashboard (it can be rendered with matplotlib by passing `matplotlib=True`). The waterfall plot is clearer for a detailed explanation; the force plot is more compact for a quick overview. Additionally, the `shap_contributions` function returns the sorted contributions as data, which you will use for the translation to clinical language in Step 5.

---

## Step 3 — Local Explanation with LIME

Now you will explain the *same* prediction with LIME, the other major explainability method, to obtain a second perspective and compare them. It is helpful to recall how LIME works, as it differs from SHAP: to explain a prediction, LIME slightly perturbs the patient's data (generating many close variations), observes how the model's prediction changes in response, and fits a simple linear model that approximates the complex model *locally around that patient*. The coefficients of this local linear model serve as the explanation. Complete `src/explain/lime_explain.py`:

```python
from lime.lime_tabular import LimeTabularExplainer


def build_lime_explainer(X_train, class_names=("healthy", "sick")):
    """Builds the LIME explainer from the training data."""
    return LimeTabularExplainer(
        training_data=X_train.values,
        feature_names=X_train.columns.tolist(),
        class_names=list(class_names),
        mode="classification",
    )


def explain_patient_lime(explainer, model, x_row, num_features=10):
    """Explains a patient's prediction with LIME."""
    return explainer.explain_instance(
        data_row=x_row.values,
        predict_fn=model.predict_proba,
        num_features=num_features,
    )
```

LIME requires two things that are worth noting. First, the **training data**, which it uses to understand the distributions of the features when generating perturbations. Second, a **function that returns probabilities** (`model.predict_proba`), which is what it perturbs and observes. The result, an explanation object, provides you with a list of pairs (condition on a feature, weight) via `exp.as_list()`, and a plot via `exp.as_pyplot_figure()`. It is an intuitive explanation: it tells you, for this patient, which features had an influence and in what direction, based on the local linear approximation.

---

## Step 4 — Comparing SHAP and LIME

This step is the one that best demonstrates you have a strong grasp of the explainability landscape, rather than blindly applying a tool. Explain the prediction for the same patient using both methods and compare them. Most likely, they will broadly agree (the most influential features tend to be similar), but they may also differ in the details, and understanding *why* is where the real value lies.

The differences stem from their distinct approaches. **SHAP** is based on game theory, offers an exact and consistent additive decomposition, and accounts for feature interactions; it is the gold standard for tabular data. **LIME** fits a local linear model via sampling, which makes it intuitive and fast, but it carries three limitations that are important to know: it treats features as **independent** (which fails when features are correlated—a common occurrence in clinical data, where, for instance, weight and body mass index go hand-in-hand); its linear approximation might not adequately capture local non-linear relationships; and, because it relies on random sampling, its explanations are somewhat **unstable** (if you run it twice, they may vary slightly).

The practical takeaway, which you should be able to articulate, is that for tabular data, SHAP is typically more reliable and consistent, while LIME is simpler and faster. When both methods agree, you gain confidence in the explanation. When they differ, it is generally safer to trust SHAP, but the discrepancy itself is informative (it often highlights correlated features that LIME handles less effectively). Showing this comparison, and knowing how to explain which method to prefer and why, is precisely what distinguishes someone who understands XAI from someone who merely calls a library function.

---

## Step 5 — Translating to Clinical Language

And here is the step that truly locks in the clinical value of this phase, connecting directly with the regulatory framework. A SHAP waterfall plot or a list of LIME weights are useful to you, but **a clinician does not need a technical chart: they need an explanation in language they can understand**. Recall that Article 13 of the European AI Act specifically requires explanations to be accessible, in clear and understandable language. Translating the technical explanation into a clear sentence is what makes the tool truly usable.

Using the sorted contributions you already obtain from SHAP, you can generate a verbal explanation:

```python
def explain_in_words(shap_values, index, X, feature_names, top_k=3):
    """Translates a patient's SHAP explanation into an understandable sentence."""
    contributions = shap_contributions(shap_values, index, feature_names)[:top_k]
    parts = []
    for feature, value in contributions:
        direction = "increases" if value > 0 else "decreases"
        data = X.iloc[index][feature]
        parts.append(f"{feature} ({data}) {direction} the risk")
    return "The model predicts this outcome mainly because: " + \
           "; ".join(parts) + "."
```

The result is something like: *"The model predicts this outcome mainly because: age (67) increases the risk; cholesterol (290) increases the risk; blood pressure (120) decreases the risk."* A doctor can readily understand that sentence, and it is the one you will display alongside the prediction on the dashboard in the next phase. Converting SHAP values into natural language builds the bridge between technical analysis and real clinical utility, demonstrating that you are keeping the end user in mind, rather than focusing solely on the correctness of the methodology.

It is important, however, to maintain a responsible nuance even when drafting this sentence: the explanation states why *the model* predicts this, without claiming a causal relationship regarding the patient. The phrasing ("the model predicts... because it looks at...") should make this clear, without suggesting that those factors *cause* the disease.

---

## Step 6 — Tests

Verify that the local explanation is correct and consistent. The most elegant check is once again additivity, but now at the individual patient level: for a single prediction, the base value plus the sum of its SHAP contributions must reconstruct the model's output for that patient. Add to `tests/test_explain.py`:

```python
import joblib
import numpy as np

from src.config import MODEL_PATH, TARGET
from src.data.load import load_data
from src.explain.global_shap import compute_shap_values
from src.explain.local_shap import shap_contributions


def test_local_explanation_is_additive():
    model = joblib.load(MODEL_PATH)
    X = load_data().drop(columns=[TARGET])
    shap_values = compute_shap_values(model, X)

    i = 0  # a specific patient
    base = shap_values.base_values[i]
    total_sum = shap_values.values[i].sum()
    margin = model.predict(X.iloc[[i]], output_margin=True)[0]
    assert np.isclose(base + total_sum, margin, atol=1e-3)


def test_contributions_sorted_by_magnitude():
    model = joblib.load(MODEL_PATH)
    X = load_data().drop(columns=[TARGET])
    shap_values = compute_shap_values(model, X)

    pairs = shap_contributions(shap_values, 0, X.columns.tolist())
    magnitudes = [abs(v) for _, v in pairs]
    # They must be sorted from highest to lowest influence
    assert magnitudes == sorted(magnitudes, reverse=True)
```

The first test confirms that a patient's explanation is faithful to the model's prediction for that patient (local-level additivity). The second test confirms that the contributions you will use for the translation are properly sorted by influence. Run them with `make test`.

---

## Verification: The "Definition of Done"

The phase is complete when the following conditions are met:

- [ ] `local_shap.py` generates local explanations per patient using SHAP (waterfall/force).
- [ ] `lime_explain.py` explains the same prediction with LIME.
- [ ] You have compared SHAP and LIME on the same case and understand why they may differ.
- [ ] You can translate the explanation into a sentence understandable to a clinician.
- [ ] **The key test:** For a given patient, you can clearly show why the model predicted what it predicted, which factors had weight, and in what direction.

The key test represents direct clinical value: if, when presented with a specific patient, you can show and explain why the model classified them as it did—which factors in *their* case carried weight and in what direction—you have built what a clinician truly needs for each decision. Furthermore, if you can deliver this in language a doctor understands, rather than just through a technical visualization, you have fulfilled both the clinical objective and the spirit of the regulatory requirement for accessible explanations.

---

## Deliverables and Next Steps

With Phase 3 concluded, you have fully built the project's explainability capability across both levels: the global level from Phase 2 (how the model works overall) and the local level from this phase (why each individual prediction is made). You have learned to explain a prediction using both SHAP and LIME, to compare both methods with sound judgment, and, above all, to translate those explanations into a comprehensible clinical language, which is what makes them truly useful. You now have all the raw materials for explainability ready.

The next step, **Phase 4**, transforms all of this analysis into a usable tool: the **interactive dashboard**. Up to this point, the explanations reside in standalone scripts and charts; in the next phase, you will build an interface where a user can input a patient's data and obtain, on screen, the model's prediction along with its global and local explanation, presented in understandable language. You have progressed from "I can explain each prediction" to being on the verge of "anyone can use my tool to understand the model's predictions," which will give the project its final form and visual impact.
