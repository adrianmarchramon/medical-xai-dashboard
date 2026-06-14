# Explainability Dashboard for Medical Models — Foundations and Design

> This document represents the conceptual work prior to writing code. It covers what explainability (XAI) is and why it matters so much, especially in medicine; the regulatory framework that makes it a requirement rather than a whim; exactly what the system does and how; the use case and who it impresses; the technology stack justified piece by piece; and the repository architecture. A solid understanding of these foundations is what separates a project that simply piles up SHAP plots from one that demonstrates a genuine understanding of responsible AI.

> **Important and responsible disclaimer from the outset:** this is a portfolio project based on public data. **It is not a real clinical tool**, it is not validated for medical use, and it should not be used to make decisions about patients. What it demonstrates is mastery of explainability *methodology* and responsible AI, not a deployable medical device. Stating this clearly within the project itself is not a mere formality: it is part of the maturity that the project seeks to convey, as it shows you understand the gap between a demonstration and an actual medical device.

---

## Introduction: What This Project Really Is

To understand this project, we must begin with a fundamental problem of modern AI. Today's most powerful models (deep neural networks, gradient boosting models) are extraordinarily accurate, but they are **black boxes**: they make correct predictions, but you cannot see *why* they decide what they decide. The factors driving a prediction are spread across millions of parameters and interactions in a way that does not translate to human reasoning. You know what the model predicts, but not why.

In most applications, this is tolerated. But in **high-risk** domains, such as medicine, a black box is a serious problem. If a model tells a physician, "this patient has an 85% risk of a cardiac event," the physician cannot (and should not) act blindly: they need to know what that prediction is based on to judge if it makes clinical sense, to detect potential errors, and to maintain control over a decision that affects a human being. **Explainable AI (XAI)** exists precisely to solve this: it is the set of techniques that turn the black box into something a human can understand.

### Interpretability and Explainability: Two Sides of the Same Goal

It is useful to distinguish between these two related concepts, as doing so demonstrates sound judgment. **Interpretability** is the degree to which a human can understand, on their own, the mechanics of a model. Some models, like logistic regression, are interpretable by design because you can directly read how each variable is weighted. **Explainability** is the use of techniques (often applied *after* training, "post-hoc") to make even opaque models understandable.

This presents a central trade-off that runs throughout the project: you can use a **model that is interpretable by design** (simple, transparent, but sometimes less accurate, with a performance penalty that in some medical cases is around 5-7%), or a **powerful, opaque model to which you apply post-hoc explainability** (maintaining accuracy, but the explanation is an *approximation* of how the model reasons, not its literal reasoning). There is no single correct answer; the value lies in understanding this trade-off and making a reasoned choice. This project focuses primarily on the post-hoc approach (explaining powerful models with SHAP and LIME), which is the most widely used in practice, without losing sight of its limitations.

### The Most Important Idea: The Explanation is as Important as the Prediction

There is an idea worth internalizing from the beginning, as it is the soul of this project and its equivalent to "the model is the small part" in an MLOps project or "retrieval is king" in a RAG project: **in a high-risk domain, a prediction without an explanation is useless, or even dangerous.** A number alone cannot be used responsibly. What makes a medical model truly usable is not just that it gets it right, but that it can explain *why*, that a human can supervise it, and that we honestly know when to trust it and when not to. Therefore, in this project, the explanation and trust analysis are not an add-on to the model: they are the product.

And a crucial nuance that accompanies this, which forms the basis of the responsible use of XAI: **explanations explain the model, not reality.** SHAP and LIME tell you what the model is looking at, not what the clinical truth is or what causes what. Confusing "the model focuses on this variable" with "this variable causes the disease" is a serious error. Having this clear is what distinguishes a mature use of XAI from a naive one.

### Who It Impresses and Why

As in your other projects, it is worth being explicit about the target audience. The **engineer** interviewing you will be impressed to see that you master XAI techniques *and their limitations* (that you don't just call `shap.summary_plot` but actually understand Shapley values, compare SHAP with LIME, and know their weak points). The **technical recruiter** will pick up on three powerful signals: the regulatory hook (which we will see shortly), a visual and impactful dashboard, and a high-impact domain like healthcare. And, increasingly, **serious teams and companies** highly value your understanding of **responsible AI**: calibration, bias, model limits, and the legal framework. That is exactly what is scarce and what the industry needs most.

With all this in mind, every decision in this document pursues one conclusion: that whoever reviews the project thinks, *"this person truly understands responsible AI, they don't just know how to train models."*

---

## 1. What Exactly You Are Going to Build

The system takes a medical AI model and makes it transparent and trustworthy across four layers built on top of each other:

```
   Tabular clinical data (e.g., cardiac risk)
        │
        ▼
   [ 1. The Model ]  ──►  a solid predictive model (the substrate to explain)
        │
        ▼
   [ 2. The Explanations ]
        ├── Global (SHAP)  → which factors drive the model as a whole?
        └── Local (SHAP/LIME)  → why THIS prediction for THIS patient?
        │
        ▼
   [ 3. The Dashboard ]  ──►  a clinician inputs a patient and sees the prediction
                              and its explanation in an understandable way
        │
        ▼
   [ 4. Trust and Responsibility ]
        calibration + bias analysis + limits of XAI + model card
```

The **first layer is the model**: a predictive model trained on clinical data. It is the substrate—what you are going to explain. It is important to keep a clear hierarchy in mind: the model matters, but it is not the center of the project; a good, well-explained model is worth far more here than an excellent but opaque one. You won't be obsessing over squeezing out an extra percentage point of performance, but rather on making a reasonable model transparent.

The **second layer is the explanations**, and they are divided into two types that answer different questions. **Global explanations** answer: "how does the model work as a whole?"—which factors are the most influential overall, and in which direction do they push? They are used to understand and audit the model. **Local explanations** answer: "why did the model predict this for this specific patient?"—which factors in this individual case pushed the prediction toward risk and which pushed against it? These hold direct clinical value, as they accompany every decision made about a patient.

The **third layer is the dashboard**: the interface that puts all of this into the hands of a clinical user. You input a patient's data and get the model's prediction along with its explanation, presented in an easy-to-understand way. This is what turns a technical analysis into a usable tool.

And the **fourth layer, trust and responsibility**, is what gives the project maturity and sets it apart. It addresses questions that a serious medical project cannot ignore: Are the model's probabilities reliable (calibration)? Is it fair across different patient groups (bias)? What are the limitations of the explanations themselves? And it documents all of this honestly (in a "model card"). This layer is what transforms "some SHAP plots" into "an exercise in responsible AI."

---

## 2. The Use Case: Making Medical AI Transparent

It is worth pausing to consider exactly what problem the project solves, because its motivation is exceptionally strong and current, and articulating it well is what impresses the most.

The problem it addresses is making medical AI models transparent and trustworthy so they can be used responsibly in an environment where decisions affect lives. What makes this use case so powerful for your portfolio is the confluence of several arguments.

### The Regulatory Framework: Explainability is Now Law

This is the strongest hook, and it is worth expanding on because it is highly topical and shows you understand the real world beyond the technical details. Explainability in medical AI has gone from being an optional best practice to a **legal requirement**.

The **European Union Artificial Intelligence Act** (Regulation (EU) 2024/1689), the world's first comprehensive AI law, classifies AI systems used as medical devices (AI medical software) as **high-risk** systems. This classification triggers a series of obligations, and among the most important is **Article 13, on transparency and provision of information to users**: high-risk systems must be designed and documented so that users (here, healthcare professionals) can understand the system's decision-making logic, its capabilities, and its limitations, and must be able to interpret its outputs in an accessible language. To this is added **Article 14, on human oversight**: there must be a trained human capable of understanding, supervising, and, if necessary, overriding the system's decisions—something impossible if the system is a black box. The obligations for these high-risk systems start taking effect in 2026-2027.

It is not just Europe. The US **FDA** guidance on AI-based medical devices emphasizes interpretability where patient safety is at stake, and similar frameworks are emerging in other countries. The direction is clear and global: in high-risk applications, explainability is a requirement.

What this means for your project is massive: you are not building a technical curiosity, but rather something that addresses a real, urgent, and legally mandated need. Being able to explain this framework in an interview ("I built this because the EU AI Act classifies medical AI as high-risk and mandates explainability under Article 13") demonstrates maturity and context awareness that very few junior candidates possess.

### Trust, Oversight, and High Impact

Beyond the law, there are fundamental reasons. In medicine, **trust** is critical: a clinician needs to understand a recommendation to rely on it. **Human oversight** (which the law demands and ethics require) is only possible if the human understands what they are supervising. And **error detection**: if the explanation reveals that the model relies on something clinically absurd or a spurious correlation, that is an alarm a black box would hide. Explainability does not just comply with the law; it makes medical AI safer.

And it is a **high-impact** domain, where AI can do a great deal of good and a great deal of harm. Working in it with the care it demands communicates seriousness.

### The Disclaimer, Once Again

For all these reasons, and to remain consistent with the responsibility this project preaches, it is worth repeating the disclaimer: your project demonstrates explainability *methodology* on public data, but it is not a validated clinical tool nor should it be used for real-life decisions. Stating this clearly does not diminish the project's value; on the contrary, it proves you understand what separates a demonstration from an actual medical device, which is precisely the kind of judgment this domain demands.

---

## 3. The Technology Stack, Justified Piece by Piece

As in your other projects, choosing tools wisely and knowing why demonstrates sound judgment. The **philosophy** organizing this stack is twofold: using standard explainability tools and surrounding them with the components that make the project *responsible* (calibration, bias, documentation), because in medicine, the latter is just as important as the former.

### The Model: scikit-learn and Tree-Based Models

The substrate is a model trained on tabular clinical data. For tabular data, tree-based models (**XGBoost**, **LightGBM**, Random Forest) offer excellent performance and have a key advantage for this project: SHAP features a very fast and exact algorithm (`TreeExplainer`) to explain them. It is also a good idea to train a **logistic regression** as a baseline, as it is interpretable by design and serves as a point of comparison (you can contrast what SHAP says about the tree model with what the logistic regression itself directly reveals). Having model selection and explainability go hand-in-hand demonstrates that you think about both simultaneously.

### SHAP: The Primary Method

**SHAP** (SHapley Additive exPlanations) is the gold standard XAI method for tabular data, and it will be the heart of your project. Its mathematical foundation is elegant and well worth understanding, as explaining it demonstrates expertise. SHAP is based on **Shapley values**, a concept from cooperative game theory. The core idea: imagine the prediction is a "game" where features are "players" cooperating to produce an outcome (the prediction), and the Shapley value fairly distributes the "credit" of that prediction among the features. Specifically, it measures how much each feature contributes to shifting the prediction away from the average baseline. A positive contribution pushes toward risk; a negative one, against it.

The main strength of SHAP, and the reason it is the center of the project, is that it offers **both types of explanation** under a unified framework: if you aggregate Shapley values across many patients, you get a **global** explanation (what matters to the model overall); if you look at a single patient's values, you get a **local** explanation (why that specific prediction). You will use the modern SHAP API (`shap.Explainer` and `shap.plots.*` visualizations). However, it is important to know its limitations: SHAP can produce confusing attributions when features are highly correlated and, like all of XAI, it does not infer causality.

### LIME: The Comparison Method

**LIME** (Local Interpretable Model-agnostic Explanations) is another popular method, and you will include it for comparison. Its approach is different: to explain a prediction, LIME slightly perturbs the input, observes how the model's prediction changes, and fits a simple, interpretable (linear) model that approximates the complex model *locally in the neighborhood of that specific case*. The coefficients of this simple model serve as the explanation. It is intuitive, but it has known weaknesses: it treats features as independent (which fails with correlated features), and because it is local and linear, it may not capture non-linear structures well. Including LIME alongside SHAP—and knowing how to explain why they sometimes differ and which method is preferable in each scenario—shows that you grasp the broader XAI landscape and are not just blindly applying a single tool. As a third perspective, **permutation importance** (from scikit-learn) is a simple, robust technique that complements these nicely.

### The Dashboard: Streamlit

To turn the analysis into a usable tool, **Streamlit** allows you to build an interactive dashboard with minimal code, making it ideal for this case. **Dash** (built on Plotly) is a more customizable alternative if you want fine-grained control over layout. We will use Streamlit for its development speed. Visualizations will combine SHAP's native plots with Plotly or matplotlib. The design objective is important: the dashboard must be designed for a *clinical* user, not a technical one, so clarity and translation into understandable language take precedence over technical sophistication.

### Calibration and Bias: The Pieces of Responsibility

Here are the tools that make the project responsible, specific to a medical context. **Calibration** is addressed using scikit-learn (`CalibratedClassifierCV`, `calibration_curve`) and answers a critical question: Are the model's probabilities reliable? A model can rank patients well (good AUC) but output misleading probabilities (such as an "80% risk" that does not actually correspond to 80% of similar cases). In medicine, where probability guides clinical decisions, poor calibration is dangerous. **Bias analysis** is handled with **fairlearn** or through subgroup analysis, verifying if the model performs equitably across different groups (by sex, age, etc.)—an ethical and, once again, regulatory concern. Finally, a **model card** (a documentation template) honestly outlines the model, its data, performance, known biases, and limitations, following the standard for responsible model documentation.

### Stack Summary

| Layer | Tool | What It Solves |
|---|---|---|
| Model | scikit-learn + XGBoost/LightGBM | The model to explain (tabular) |
| Primary Explainability | SHAP | Global and local explanations |
| Comparative Explainability | LIME + permutation importance | Alternative perspectives, criteria |
| Dashboard | Streamlit (or Dash) | The usable tool |
| Calibration | scikit-learn | Are the probabilities reliable? |
| Bias | fairlearn / subgroups | Is it fair across groups? |
| Documentation | Model card | Responsibility and transparency |
| Quality | uv, pytest, ruff, Docker | Reused from your other projects |

---

## 4. Repository Architecture

As in your other projects, a clean structure communicates professionalism and is organized to match the system's workflow:

```
medical-xai-dashboard/
├── src/
│   ├── data/load.py            # load and prepare clinical data
│   ├── model/
│   │   ├── train.py            # train and save the model
│   │   └── evaluate.py         # metrics + calibration
│   ├── explain/
│   │   ├── global_shap.py      # global explanations (SHAP)
│   │   ├── local_shap.py       # local explanations (SHAP)
│   │   └── lime_explain.py     # explanations with LIME (comparison)
│   ├── fairness/bias.py        # subgroup bias analysis
│   └── config.py               # centralized configuration
├── dashboard/app.py            # interactive dashboard (Streamlit)
├── models/                     # trained model (artifact)
├── docs/model_card.md          # responsible model documentation
├── tests/                      # tests
├── notebooks/                  # exploration (strictly exploration)
├── pyproject.toml
├── Makefile
└── README.md
```

The organizing principle of this structure is the **separation of the project's layers**. The subfolders within `src/` correspond directly to the layers we reviewed: `data` (loading and preparation), `model` (training and evaluation, including calibration), `explain` (explanations, split into global, local, and LIME so each responsibility is isolated), and `fairness` (bias analysis). The `dashboard` lives in its own directory, separated from the core logic, because it is the interface, not the engine. There are also two key pieces that carry significant responsibility: the `model_card.md` under `docs/`, which honestly documents the model, and the `notebooks/` folder, strictly reserved for exploration (and not production code—a distinction you have mastered from previous projects). This organization ensures that anyone opening the repository instantly understands not only what each piece does, but also that the project takes responsible AI seriously. As with your other projects, you reuse your best-practice foundation (centralized configuration, testing, Docker, Makefile), which speeds up development and lends consistency to your portfolio.

---

## In Summary

Before writing any code, the essentials are clear: you are building a **dashboard that brings transparency to a medical AI model**, explaining its predictions with SHAP and LIME at both global and patient-specific levels, supported by robust trust and responsibility analysis (calibration, bias, limitations, documentation). You have grasped the underlying problem (black boxes are unacceptable in high-risk scenarios), the distinction between interpretability and explainability, and the most critical concept: in medicine, the explanation is just as important as the prediction, and explanations explain the model, not reality. You are familiar with the motivating regulatory framework (the EU AI Act and its Article 13, and the FDA), which serves as a highly compelling and current hook. Your stack pairs industry-standard XAI tools with key responsible AI components, and your architecture reflects the system layers while leveraging your established best practices.

All of this shares a common thread: every decision is designed so that when someone reviews your work, they conclude that you truly understand responsible AI—both its technical dimension (explainability methods and their limitations) and its human and regulatory dimensions (trust, oversight, regulation)—rather than just knowing how to train a model. With these solid foundations in place, you can begin Phase 0 knowing not only what you are going to do, but why it matters.
