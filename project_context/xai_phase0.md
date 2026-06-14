# Phase 0 — Setup, Data, and the Regulatory Framework

> This is the first phase and, as in your previous projects, you will spend it building foundations before touching the logic. However, there is a distinct nuance here that is worth keeping in mind from the beginning: in an explainability project, **understanding the data is not a preliminary chore, but a first-order task**. The goal of the entire project is to explain predictions *in terms of the features*, so if you do not understand what each clinical variable represents, your explanations will just be noise. That is why this phase has three parts: the standard setup (which you already master and reuse), the selection and deep understanding of a clinical dataset, and establishing the "why" of the project within its real regulatory context.

**Phase objective:** Environment ready, dataset selected and understood, and the "why" of the project clearly established.  
**Duration:** First few days of week 1.  
**By the end, you will have:** A structured and reproducible repository, a loaded and understood clinical dataset (knowing what each feature represents), and the regulatory framework and disclaimer fully documented.

---

## Before starting: Tools

The baseline tools are the same as in your previous projects: **Git, uv, and an editor** (VS Code recommended), along with **Docker Desktop** for containerization in Phase 6. If you are coming from MLOps or RAG projects, you already have all of them. The novelty in this project lies in the Python libraries (SHAP, LIME, etc.) that you will install in Step 1.

---

## Step 1 — The Repository and the Environment

This part directly reuses what you already know, so we will go through it quickly. Create the repository on GitHub and initialize it using uv and the specified Python version:

```bash
git clone https://github.com/YOUR_USERNAME/medical-xai-dashboard.git
cd medical-xai-dashboard
uv init
uv python pin 3.11
```

Set up the folder structure designed in the fundamentals, which follows the project layers:

```bash
mkdir -p src/data src/model src/explain src/fairness
mkdir -p dashboard models docs tests notebooks data
touch src/__init__.py src/config.py
touch src/data/__init__.py src/data/load.py
touch src/model/__init__.py src/model/train.py src/model/evaluate.py
touch src/explain/__init__.py src/explain/global_shap.py src/explain/local_shap.py src/explain/lime_explain.py
touch src/fairness/__init__.py src/fairness/bias.py
touch dashboard/app.py docs/model_card.md docs/context.md
```

For this phase, the minimum dependencies are those for data and modeling; the ones for explainability (SHAP, LIME), the dashboard (Streamlit), and bias analysis (fairlearn) will be added in their respective phases, just as you did in your other projects:

```bash
uv add scikit-learn xgboost pandas numpy matplotlib
uv add --dev pytest ruff pre-commit
```

Configure `ruff` and `pre-commit` just like in your previous projects, and create a `Makefile` with common commands. Also, make sure that `.gitignore` excludes data and models (artifacts that should not be tracked in Git):

```gitignore
data/
models/
.venv/
__pycache__/
```

Reusing this entire baseline is one of the benefits of doing the projects in sequence: you set up the foundations in a fraction of the time and maintain consistency across your projects.

---

## Step 2 — Choosing the Clinical Dataset

Now comes the first major decision of the project, and it is more important than it might seem. You need a tabular clinical dataset, but not just any dataset: you need one with **interpretable features**—meaning variables that a human (ideally a clinician) can readily understand. This is *specifically* crucial in an explainability project because you will explain predictions in terms of these features. If the variables were abstract or lacked clinical meaning, the explanations, no matter how accurately calculated, would be meaningless to anyone. Feature interpretability is, therefore, a key design decision, not just a detail.

The best options are **clinical risk or diagnostic** datasets whose variables are instantly recognizable to a physician:

The **Heart Disease dataset** (from UCI/Cleveland) is an excellent choice: its features include age, sex, chest pain type, resting blood pressure, cholesterol, maximum heart rate, etc., and the target is the presence of heart disease. These are all recognizable clinical variables, which will make the explanations genuinely understandable.

The **Diabetes dataset** (Pima Indians Diabetes) is equally good: glucose, body mass index, blood pressure, age, insulin, etc., with the target being whether or not the patient has diabetes. Highly interpretable variables.

As a zero-friction alternative, the **Wisconsin Breast Cancer dataset** is included in scikit-learn (`load_breast_cancer`) and requires no download. However, keep in mind that its features are cellular nuclei measurements (radius, texture, perimeter, etc.), which are more technical and less intuitive for a clinician, making them slightly less ideal for showcasing clear, relatable explanations.

The recommendation is to use either **heart disease or diabetes** due to their recognizable clinical features. Download it from its public source (UCI or Kaggle), place it in `data/`, and write a simple loader in `src/data/load.py`:

```python
import pandas as pd

from src.config import DATA_PATH


def load_data() -> pd.DataFrame:
    """Loads the clinical dataset from the local CSV file."""
    return pd.read_csv(DATA_PATH)
```

With the corresponding configuration in `src/config.py`:

```python
from pathlib import Path

DATA_PATH = Path("data/heart.csv")
TARGET = "target"   # adjust this to the actual target column name
```

---

## Step 3 — Understanding the Clinical Problem and Features

This is the step that sets an explainability project apart from any standard ML project, so pay close attention to it. In a typical ML project, you might treat features as opaque inputs: the model learns from them, and that is it. You cannot do that here, because **you are going to explain the model in terms of those features**. For the explanation to make sense, you first need to understand what each feature means and its plausible clinical relationship to the target. If you do not understand that high cholesterol is associated with cardiac risk, you will not be able to judge whether your model's explanations make sense.

Therefore, do two things. First, conduct a **data exploration** to get to know your dataset: its size, variable distributions, target distribution (is it balanced? how many positive cases are there?), and whether there are missing values:

```python
from src.data.load import load_data
from src.config import TARGET

df = load_data()
print(f"Rows: {len(df)}, columns: {len(df.columns)}")
print(df.describe())                  # variable distributions
print(df[TARGET].value_counts())      # target balance
print(df.isna().sum())                # missing values
```

Second, and more importantly, **document what each feature represents** clinically. For each variable, note what it is, its units, and what relationship you would expect with the target (for example: "resting blood pressure, in mmHg; high values are associated with increased cardiac risk"). This small clinical glossary will be your benchmark during the explainability phases. When SHAP shows that a certain feature is highly influential, you can cross-reference whether that aligns with clinical expectations and detect if the model is relying on something nonsensical. This understanding is quite literally what will make your explanations meaningful instead of just a pile of numbers.

You can perform this exploration in a notebook (inside the `notebooks/` folder, reserved for exploration, as in your other projects), but make sure to document the feature glossary in a permanent way, as you will refer to it throughout the entire project.

---

## Step 4 — Documenting the Regulatory Framework and Disclaimer

Next, you will establish the "why" of the project, which is exceptionally strong here and is one of its most defining aspects. Create `docs/context.md` and document two things.

First, the **regulatory framework** driving this project, which you learned about in the fundamentals. Explain that the **European Union Artificial Intelligence Act** (Regulation (EU) 2024/1689) classifies AI systems used as medical devices as **high-risk**, and that **Article 13** mandates transparency and explainability: clinical users must be able to understand the system's decision-making logic in accessible language. Also mention **Article 14** (human oversight, which is impossible without explainability), the implementation timeline (2026–2027), and that the US **FDA** is moving in the same direction. The core idea to make clear: in medical AI, explainability has shifted from being a nice-to-have to a legal requirement, and your project addresses this exact need.

Second, the **disclaimer**, which reflects the maturity of the project. Make it explicit that this is a portfolio project based on public data, **not a validated clinical tool**, and must not be used for actual patient decisions. What you are demonstrating is the explainability methodology, not a deployable medical device.

Properly documenting these two elements serves a dual purpose: it prepares you to articulate the project's value in an interview (being able to explain the underlying regulatory framework is highly impressive), and it demonstrates from day one that you understand the responsible and legal dimensions of medical AI, not just the technical ones.

---

## Step 5 — Documenting Decisions

As in your previous projects, record your decisions in writing (you can do this directly in `docs/context.md` or in a dedicated `docs/decisions.md`). Note down, along with your reasoning: the **chosen dataset** and why (its interpretable clinical features); the **clinical problem** it addresses; the **feature glossary** (what each variable means); the **regulatory framework** and **disclaimer**; and a summary of your **tech stack choices** (why SHAP as the primary method, why LIME is also included, and why calibration and bias analysis are needed). This will feed into the design decisions section of your README later and ensures you have a clear rationale for your choices from the start.

---

## Verification: Definition of "Done"

This phase is complete when the following conditions are met:

- [ ] The repository is created, structured according to the project layers, and configured with a reproducible environment (uv, ruff, pre-commit, Makefile), reusing your previous best practices.
- [ ] You have selected a clinical dataset with interpretable features and have it loaded.
- [ ] You have explored the data and documented what each feature represents clinically.
- [ ] The regulatory framework (the European AI Act and its Article 13, along with FDA guidelines) and the disclaimer are fully documented.
- [ ] Your decisions are documented in writing.
- [ ] **The key test:** You have the data loaded, you understand what each feature represents, and you can articulate why explainability is critical in this domain.

The key test has two halves that reflect the dual nature of this project. The technical side: understanding your data thoroughly, knowing what each feature represents, because without this you cannot explain anything meaningfully. The contextual side: being able to articulate why explainability matters in medicine (trust, oversight, and now legal compliance). If you have both, you have laid a foundation that is not just technical, but rooted in problem comprehension—which is exactly what this project requires.

---

## Deliverables and Next Steps

By wrapping up Phase 0, you have established the project's foundation: a structured and reproducible repository, a loaded and, above all, *understood* clinical dataset (knowing what each feature means, which will serve as your explainability benchmark), and the documented regulatory framework and disclaimer. Additionally, you have addressed the specific challenges of an explainability project (understanding the data deeply) and justified the "why" within its real-world context, which is one of the project's key differentiators.

The next step, **Phase 1**, focuses on the **model**: you will train a solid model on this clinical data, which will serve as the base for your subsequent explanations. You will apply the rigor learned in the MLOps project (preprocessing without data leakage, selecting appropriate metrics), with a crucial medical nuance: errors are not symmetrical, and a false negative (failing to identify a patient at risk) is typically much more severe than a false positive. You have moved from "understanding the problem and the data" to being on the verge of "having a model to explain." Remember the hierarchy: the objective is not to build the absolute best model possible, but a good model that can be made transparent.
