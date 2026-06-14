# Phase 1 — The Model

> In this phase, you build the foundation of the project: the model that you will later make transparent. It is helpful to keep a hierarchy in mind from the very beginning—one we already anticipated in the fundamentals, because it sets the tone for the entire phase: here, the model matters, but it is not the star. The goal is not to squeeze out every last bit of performance, but to train a *good and reasonable* model that is worth explaining. That being said, "reasonable" does not mean careless: you will apply the same rigor you learned in the MLOps project (preprocessing without data leakage, appropriate metrics), with a nuance specific to medicine that runs through the entire phase: here, errors are not symmetrical, and making a mistake with a sick patient is much more serious than with a healthy one. This nuance changes how you evaluate and how you make decisions.

**Phase goal:** Train a solid model that you will explain later.
**Duration:** Weeks 1-2.
**Upon completion, you will have:** A medical model trained with rigor (no data leakage), evaluated with appropriate metrics for a clinical context, with a decision threshold chosen with the consequences of each type of error in mind, and saved as an artifact ready for the explainability phases.

---

## The Big Picture

The workflow for this phase produces the model from the data you prepared in Phase 0:

```
   Clinical data (Phase 0)
        │
        ▼
   [ 1. Preprocess without data leakage ]  ──►  split first, transform after
        │
        ▼
   [ 2. Train two models ]
        ├── Logistic regression  → interpretable baseline (and sanity check)
        └── XGBoost              → powerful model (the one you will explain)
        │
        ▼
   [ 3. Evaluate like a clinician ]  ──►  PR-AUC, sensitivity, specificity...
        │
        ▼
   [ 4. Choose the threshold ]  ──►  a clinical decision, not a technical one
        │
        ▼
   [ 5. Save the model ]  ──►  the artifact that upcoming phases will explain
```

---

## Step 1 — Preprocessing without Data Leakage

You start by preparing the data for the model, and here you apply the first lesson of rigor you bring from MLOps: avoiding **data leakage**. The golden rule is to first split the data into training and test sets, and only then fit any transformation (such as scaling) using *only* the training set. If you fit the scaling on all the data before splitting, you would be leaking information from the test set into the training set, which artificially inflates performance and gives you a false picture of how good the model actually is.

```python
from sklearn.model_selection import train_test_split

from src.config import TARGET
from src.data.load import load_data

df = load_data()
X = df.drop(columns=[TARGET])
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
```

Two important details. `stratify=y` ensures that the proportion of positive cases (sick patients) is the same in both training and test sets, which is especially important when there is a class imbalance. And `random_state=42` makes the split reproducible, another practice you already master. If your dataset has specific characteristics (for example, the Pima diabetes dataset encodes some missing values as zeros, and the heart disease dataset is small), keep them in mind here: document how you handle missing values, without letting the treatment look at the test set.

The clean way to guarantee that preprocessing does not leak is to encapsulate it along with the model in a scikit-learn **Pipeline**, so that the scaling is fitted only on the training data at any given time. You will see this in the next step.

---

## Step 2 — Train Two Models: Interpretable Baseline and Powerful Model

You are going to train two models, and the reason for training two (instead of one) is elegant and connects directly to the core idea of the project that we saw in the fundamentals: the trade-off between interpretability and explainability.

The first is a **logistic regression**, an **interpretable-by-design** model: you can directly read its coefficients to understand how much weight each variable carries. It serves two roles. It is a good performance **baseline** to compare against. And, more subtly but very valuably, it will serve as a **sanity check** for your explanations: later on, when SHAP tells you what the XGBoost model is looking at, you will be able to cross-reference it with what the logistic regression directly reveals and with what is clinically expected. Having three sources (SHAP on XGBoost, the regression coefficients, and clinical knowledge) broadly agree is a strong sign that you are on the right track.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logreg = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])
logreg.fit(X_train, y_train)
```

The second is **XGBoost**, a powerful tree-based model, and it is the one you will truly explain in detail in the coming phases. Here, a detail appears that proves you understand the models: tree-based models **do not require you to scale features** (they are invariant to monotonic transformations of each variable, because they only care about split thresholds, not the scale). That is why XGBoost is trained directly, without the scaler:

```python
from xgboost import XGBClassifier

xgb = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    random_state=42,
    eval_metric="logloss",
)
xgb.fit(X_train, y_train)
```

Notice that you have not obsessed over fine-tuning hyperparameters to the extreme: a few sensible values are enough. Remember the hierarchy: you want a good model to explain, not to win a competition. (If you want more robustness in estimating performance, you can use cross-validation, as you did in MLOps, but without making it the focus of the project.)

---

## Step 3 — Evaluate Like a Clinician

This is where the medical context changes things, so it deserves attention. The first temptation, looking at **accuracy**, is precisely the trap to avoid, and for the same reason as in the fraud detection project: with imbalanced classes, accuracy is misleading. If only 15% of patients are sick, a model that says "healthy" for everyone is correct 85% of the time, and it is completely useless. You need metrics that focus on what matters: detecting sick patients.

That is why, as in MLOps, you use **PR-AUC** (which focuses on the positive class, the minority and the one that matters) along with ROC-AUC, and above all, the **confusion matrix**, which shows you exactly what kind of errors the model makes:

```python
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)


def evaluar(model, X_test, y_test) -> None:
    proba = model.predict_proba(X_test)[:, 1]
    preds = model.predict(X_test)
    print(f"PR-AUC:  {average_precision_score(y_test, proba):.3f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, proba):.3f}")
    print(classification_report(y_test, preds))
    print(confusion_matrix(y_test, preds))


evaluar(xgb, X_test, y_test)
```

And here comes the translation into clinical language, which is what truly matters in this domain. Two metrics from the confusion matrix have their own names in medicine. **Sensitivity** (which is the *recall* of the sick class) measures what percentage of truly sick patients the model detects. **Specificity** measures what percentage of truly healthy patients it correctly classifies. Thinking in these terms, and not just in abstract metrics, demonstrates that you understand the problem from the perspective of the person who would use the model.

```python
def sensibilidad_especificidad(y_true, proba, umbral=0.5):
    preds = (proba >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    sensibilidad = tp / (tp + fn)   # % of sick patients detected
    especificidad = tn / (tn + fp)  # % of healthy patients correctly identified
    return sensibilidad, especificidad
```

---

## Step 4 — Choosing the Threshold: A Clinical Decision, Not a Technical One

This step is the one that shows the most maturity, and it is the medical version of something you already saw in the fraud project: the decision threshold is not a technical detail, but a choice with consequences. By default, a classifier decides "sick" if the probability exceeds 0.5. But that 0.5 is arbitrary, and in medicine, it is rarely the best choice, because **the two types of errors do not carry the same cost**.

Think about it: a **false negative** (telling a sick patient they are healthy) can mean a disease is not treated in time, with severe consequences. A **false positive** (a false alarm) usually leads, in the worst-case scenario, to additional tests. In most clinical contexts, a false negative is far more serious. This means you typically prefer a model with **high sensitivity** (letting very few sick patients slip through), even at the cost of more false positives.

Lowering the threshold achieves exactly that, and the tool to decide this is observing how the balance between sensitivity and specificity changes:

```python
proba = xgb.predict_proba(X_test)[:, 1]
for umbral in [0.5, 0.4, 0.3, 0.2]:
    sens, espec = sensibilidad_especificidad(y_test, proba, umbral)
    print(f"Threshold {umbral}: sensitivity={sens:.2f}, specificity={espec:.2f}")
```

You will see the trade-off clearly: as you lower the threshold, sensitivity goes up (you detect more sick patients) and specificity goes down (more false alarms). Choosing the threshold is, therefore, a decision that depends on the clinical cost of each error, not a value handed to you by the algorithm. Documenting that you have thought about this, and why you choose the threshold you choose, proves that you understand a medical model operates within a context of real-world consequences. (Later, in Phase 5, you will delve deeper into whether the *probabilities* provided by the model are also reliable, using calibration.)

---

## Step 5 — Save the Model as an Artifact

The trained model is the foundation that all explainability phases will load and explain, so you save it as an artifact. Complete `src/model/train.py` so that it trains and persists the model, and also save the test set or the data needed for explanations:

```python
import joblib

from src.config import MODEL_PATH

joblib.dump(xgb, MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")
```

With the corresponding configuration in `src/config.py`:

```python
from pathlib import Path

MODEL_PATH = Path("models/model.joblib")
RANDOM_STATE = 42
```

From here on, the explainability phases will load this model (and a reference dataset) to analyze it. The XGBoost model, in particular, is great news for what is to come: since it is a tree model, SHAP will be able to explain it very quickly and accurately using its `TreeExplainer`, as you will see in the next phase.

---

## Step 6 — Tests

Verify that training works and produces a reasonable model. An integration test that trains on the data and checks for a minimum performance level, as well as confirming the artifact is created, is sufficient. Complete `tests/test_model.py`:

```python
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.config import TARGET
from src.data.load import load_data


def test_modelo_rinde_por_encima_del_azar():
    df = load_data()
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    modelo = XGBClassifier(n_estimators=100, max_depth=3, random_state=42)
    modelo.fit(X_train, y_train)

    proba = modelo.predict_proba(X_test)[:, 1]
    # A useful model must clearly outperform random chance (ROC-AUC of 0.5)
    assert roc_auc_score(y_test, proba) > 0.7
```

This test checks that the model learns something useful (its ROC-AUC clearly outperforms random chance). It is a simple but valuable verification: it ensures that the foundation you are going to explain is a model that has actually learned patterns, rather than noise. Run it with `make test`.

---

## Verification: The "Definition of Done"

The phase is complete when the following is met:

- [ ] The data is preprocessed without data leakage (split first, transformations fitted only on training, encapsulated in a Pipeline).
- [ ] There is a logistic regression (interpretable baseline) and an XGBoost (the model to be explained), both trained.
- [ ] Evaluation uses appropriate metrics (PR-AUC, confusion matrix) and is interpreted in clinical terms (sensitivity, specificity).
- [ ] The decision threshold has been chosen with the asymmetry of errors in mind, rather than using the default.
- [ ] The model is saved as an artifact.
- [ ] **The key test:** You have a model with reasonable performance and understand its basic behavior.

The key test is deliberately modest, and it is helpful not to lose sight of this: a *reasonable* model that you understand is enough. You do not need an excellent model, because that is not what this project is about; it is about making a good model transparent. If you have a model that performs decently, you know what kind of errors it makes, and you have thought about the clinical consequences of its threshold, you have exactly what you need to begin what truly sets this project apart: explaining it.

---

## Deliverables and What Comes Next

By closing Phase 1, you have the foundation of the project: a clinical model trained with rigor (no data leakage), evaluated with metrics that make sense in a clinical context, with a threshold chosen with the understanding that a false negative is more serious than a false positive, and saved as an artifact. You have applied MLOps-level rigor alongside the sensitivity required of the medical domain, and you have maintained the correct hierarchy: a good model, without obsessing over it, because the star of the show is what comes next.

The next step, **Phase 2**, begins what gives this project its name: **explainability**, starting with **global explanations with SHAP**. You will take the XGBoost model you just trained and use SHAP to answer the question, "what factors drive the model as a whole?": which variables are the most influential and in what direction they push. This is where the work from Phase 0 will begin to bear fruit, as you will be able to contrast what SHAP reveals with what you understood about the features and what is clinically expected. You have gone from "having a model to explain" to being on the verge of "understanding, and being able to show, how my model reasons."
