# Phase 2 — Global Explanations with SHAP

> This is where the core of the project begins and gets its name: explainability. In this phase, you answer the first of the two major questions in XAI, the global question: *"how does the model work as a whole?"*. That is, which factors are the most influential overall and in which direction they push. It is worth keeping one idea clear from the very beginning, because it is what gives value to this phase: global explanations are not just pretty charts, they are an **auditing** tool. They allow you to check whether your model has learned patterns that make clinical sense, or if it is relying on something absurd. This is where the feature glossary you created in Phase 0 stops being just a note and becomes your yardstick.

**Phase Objective:** Understand and show which factors drive the model as a whole.  
**Duration:** Weeks 2–3.  
**By the end, you will have:** The global explanations of the model, complete with clear visualizations (beeswarm, bar, dependency), and a clinical interpretation of which factors influence predictions the most and in what direction, having verified that the model behaves in a sensible way.

---

## The Big Picture

The workflow for this phase takes the model from Phase 1 and analyzes it globally with SHAP:

```
   Trained model (Phase 1)
        │
        ▼
   [ 1. Compute SHAP values ]  ──►  TreeExplainer → Explanation object
        │
        ▼
   [ 2. Visualize globally ]
        ├── Beeswarm    → the richest global view (magnitude + direction + value)
        ├── Bar         → importance ranking (magnitude only)
        └── Dependency  → how impact changes according to the value of a feature
        │
        ▼
   [ 3. Interpret clinically ]  ──►  do the influential features make sense?
                                      (the sanity check: auditing the model)
```

Add SHAP to the dependencies:

```bash
uv add shap
```

---

## Step 1 — Understanding Shapley Values

Before calculating anything, it is best to solidify the conceptual idea, as understanding it is what will allow you to interpret the results critically (and explain them in an interview). SHAP is based on **Shapley values**, a concept from cooperative game theory that we touched on in the fundamentals and can now internalize more deeply.

The idea: imagine the model's prediction as a "game" where the features are "players" cooperating to produce an outcome. The Shapley value *fairly* distributes the "credit" of that prediction among all features—that is, how much each feature contributes to shifting the prediction away from the base value (the model's average prediction). To do this fairly, it considers all possible combinations of features and averages each feature's marginal contribution across all of them; this is the source of its theoretical soundness.

There is a property worth highlighting because it is key to everything: **additivity**. For any patient, the base value plus the sum of the SHAP values of all their features is *exactly* equal to the model's prediction for that patient. In other words, SHAP decomposes each prediction, without any residual, into the sum of the contributions of each feature. This exact decomposition is what makes SHAP so powerful and reliable: it is not a vague approximation like "this feature seems important," but rather a mathematically grounded distribution of the prediction among its causes (within the model).

And a detail that links this phase to the next: SHAP computes values **per patient** (they are, by nature, local). The global explanations in this phase are constructed by *aggregating* those local values across many patients. That is why the same SHAP values you calculate now will also serve you in Phase 3 for individual explanations: here you look at them as a whole, there you look at them one by one.

---

## Step 2 — Computing SHAP Values

Now, the calculation. Since your primary model is XGBoost (a tree-based model), SHAP can explain it very quickly and accurately using its `TreeExplainer`. Complete `src/explain/global_shap.py`:

```python
import joblib
import shap

from src.config import MODEL_PATH


def compute_shap_values(model, X):
    """Calculates the model's SHAP values for a dataset."""
    explainer = shap.TreeExplainer(model)
    return explainer(X)   # returns an Explanation object


if __name__ == "__main__":
    from src.config import TARGET
    from src.data.load import load_data

    model = joblib.load(MODEL_PATH)
    df = load_data()
    X = df.drop(columns=[TARGET])

    shap_values = compute_shap_values(model, X)
    print(f"SHAP values computed: {shap_values.values.shape}")
```

Two important notes about what you get. First, SHAP's modern API: you call the explainer like a function (`explainer(X)`) and it returns an **`Explanation`** object, which packages the SHAP values (`.values`), the base value (`.base_values`), and the data (`.data`), including the feature names (which is why it is best to pass `X` as a DataFrame). This is the current standard; the old way (`explainer.shap_values(X)` with `shap.summary_plot`) is deprecated. Second, a nuance that proves you understand what you are looking at: for a classifier like XGBoost, the SHAP values are on the *log-odds* scale (the model margin), not probability. A positive value pushes the prediction toward the positive class (sick) and a negative one against it. For relative importance and direction, which is what we care about, this is perfect.

(A practical note: if you run into an "Additivity check failed" error when computing with XGBoost, this is a known numerical precision issue. It can be resolved by passing `check_additivity=False` to the explainer or by providing background data.)

---

## Step 3 — The Beeswarm: The Ultimate Global View

The first chart, and the richest, is the **beeswarm** plot. It is the best way to summarize, at a glance, how features influence the model:

```python
import matplotlib.pyplot as plt


def plot_beeswarm(shap_values, path="docs/figures/beeswarm.png"):
    shap.plots.beeswarm(shap_values, show=False)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
```

It is worth learning how to read it properly because it condenses three pieces of information at once. Each dot represents the SHAP value of a feature for *a single patient*. The horizontal position indicates the impact: to the right, the feature pushed that patient's prediction toward risk; to the left, against it. The color indicates the *value* of the feature for that patient (for example, red for high cholesterol, blue for low). And the features are sorted from top to bottom by global importance.

This allows you to identify highly informative patterns. If, for example, you see that the red dots (high values) for the "cholesterol" feature accumulate on the right, it tells you that high cholesterol tends to increase the risk predicted by the model, while low cholesterol (blue, on the left) reduces it. From a single plot, you extract what matters, how much it matters, in which direction, and how it depends on the variable's value. It is the most comprehensive global view.

---

## Step 4 — The Bar Chart: Feature Importance

The second chart is simpler and more direct: the **bar chart**, which shows the global importance of each feature as the average of the absolute values of its SHAP values:

```python
def plot_importance_bar(shap_values, path="docs/figures/importance.png"):
    shap.plots.bar(shap_values, show=False)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
```

The difference between this and the beeswarm is deliberate and useful to understand: the bar chart summarizes only the *magnitude* of the influence (which features matter most, in a clean ranking), but loses the *direction* and the patient-level detail. In fact, the bars are merely a statistical summary of what the beeswarm shows. Which one to use depends on your purpose: the bar chart is ideal for quickly and unambiguously communicating which factors carry the most weight (useful, for instance, for an audience that just wants the headline); the beeswarm is for those who want to understand the nuances. Having both in your dashboard and your README provides a complete picture.

---

## Step 5 — Dependency Plots

The third type of visualization, **dependency plots** (scatter plots), dives deep into a specific feature, showing how its impact (its SHAP value) changes according to its value:

```python
def plot_dependence(shap_values, feature, path=None):
    shap.plots.scatter(shap_values[:, feature], show=False)
    plt.tight_layout()
    plt.savefig(path or f"docs/figures/dependence_{feature}.png",
                dpi=150, bbox_inches="tight")
    plt.close()
```

While the beeswarm gives you an overview of all features, the dependency plot focuses on a single one (for example, age) and reveals the *shape* of its relationship with risk according to the model. This answers more granular questions: does risk increase steadily with age, or does it only spike after a certain threshold? Is there an inflection point? This kind of detail is clinically highly valuable because real-world relationships in medicine are often non-linear (a factor might be harmless up to a certain level and then become dangerous), and the dependency plot makes this visible. Generate one for the most influential features you identified in the previous steps.

---

## Step 6 — Clinical Interpretation: The Sanity Check

This is the most important step of the phase, and the one that truly brings value, so give it your full attention. Having SHAP charts is not the goal; the goal is to *interpret* them to audit the model. The key question is: **do the most influential features and their directions make clinical sense?**

This is where the three sources of knowledge you have gathered come together. First, the clinical glossary from Phase 0 (what each feature means and what relationship you would expect with risk). Second, the coefficients from the logistic regression in Phase 1 (what an inherently interpretable model says). And now, what SHAP reveals about the XGBoost model. If all three broadly align (for example, if age, cholesterol, and blood pressure emerge as influential and in the clinically expected directions), you have a strong signal that your model has learned sensible patterns and is trustworthy.

And if they *do not* align, that is just as valuable, because that is exactly what explanations allow you to detect—and what a black box would hide. If a clinically irrelevant feature dominates predictions, or if a relationship goes in the opposite direction of what is expected, it is a red flag: there might be a spurious correlation in the data, a subtle data leak, or a bias. Uncovering this is exactly what global explanations are for: they turn the model from a black box into something auditable.

It is worth closing this step by recalling the fundamental nuance we covered in the fundamentals, as it is the foundation of responsible use: **explanations explain the model, not reality**. Just because cholesterol is highly influential *in the model* does not prove that cholesterol *causes* the disease; it only tells you what the model is looking at. Maintaining that distinction is what separates a mature interpretation from a naive one, and it is something you should make clear when presenting your results.

---

## Step 7 — Tests

Verify that the SHAP computation works and produces coherent values. A good check, beyond shape, is the additivity property: the base value plus the sum of the SHAP values must reconstruct the model's output. Complete `tests/test_explain.py`:

```python
import joblib
import numpy as np

from src.config import MODEL_PATH, TARGET
from src.data.load import load_data
from src.explain.global_shap import compute_shap_values


def test_shap_values_have_correct_shape():
    model = joblib.load(MODEL_PATH)
    X = load_data().drop(columns=[TARGET])
    shap_values = compute_shap_values(model, X)
    # One row per patient, one column per feature
    assert shap_values.values.shape == X.shape


def test_additivity_property():
    model = joblib.load(MODEL_PATH)
    X = load_data().drop(columns=[TARGET]).head(20)
    shap_values = compute_shap_values(model, X)
    # base value + sum of SHAP values ≈ model margin (log-odds)
    margin = model.predict(X, output_margin=True)
    reconstructed = shap_values.base_values + shap_values.values.sum(axis=1)
    assert np.allclose(reconstructed, margin, atol=1e-3)
```

The first test checks the shape (one SHAP value per feature and per patient). The second verifies the additivity property we saw in Step 1: that the SHAP values actually decompose the model's prediction. This is an elegant check because it validates that the explanations are faithful to the model, rather than arbitrary numbers. Run them with `make test`.

---

## Verification: "Definition of Done"

This phase is complete when the following conditions are met:

- [ ] You conceptually understand Shapley values (the fair distribution of contribution and the additivity property).
- [ ] `global_shap.py` computes the model's SHAP values using `TreeExplainer`.
- [ ] You have generated the global visualizations: beeswarm, importance bars, and dependency plots for key features.
- [ ] You have interpreted the results in clinical terms, contrasting them with your glossary and the logistic regression.
- [ ] **The key proof:** You can show, at a glance, which factors most influence the model's predictions and in which direction, and interpret this clinically.

The key proof has two parts reflecting the dual value of this phase: the ability to *show* (having clear visualizations that communicate the model's overall behavior) and to *interpret* (knowing how to read whether that behavior makes clinical sense). If you can present the beeswarm plot to someone and explain which factors move the model, in what direction, and why that is (or isn't) clinically reasonable, you have successfully transformed your black box into an audited, globally understandable model.

---

## Deliverables and Next Steps

Upon wrapping up Phase 2, you have the first half of explainability: global explanations. You know (and can show) which factors drive your model as a whole and in what direction. You have learned how to read SHAP visualizations, and, most importantly, you have used them to audit the model, confirming that it behaves in a clinically sensible manner. You have begun to see the payoff of your work from previous phases: the glossary from Phase 0 and the regression from Phase 1 have now become your yardstick.

The next step, **Phase 3**, addresses the second major question of XAI, which has the most direct clinical value: **local explanations**. You will move from "how does the model work in general?" to "why did the model predict *this* for *this* specific patient?". You will use the exact same SHAP values you already computed, but you will inspect them patient by patient (using waterfall and force plots) and compare them with LIME, the other major explainability method. You have progressed from "I understand how my model reasons overall" to being on the verge of "I can explain each of its individual decisions," which is exactly what a clinician would need for each patient.
