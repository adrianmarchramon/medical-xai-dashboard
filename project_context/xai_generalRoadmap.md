# Roadmap: Explainability Dashboard for Medical Models

> An interactive dashboard that does not just predict, but **explains**: given a medical AI model (e.g., for clinical risk), it shows why it makes each decision, both overall and for a specific patient, in terms that a healthcare professional can understand and trust. It addresses one of the most pressing and high-impact issues in current AI: **Explainable AI (XAI)** in a very high-risk domain—healthcare—where a black box is not enough and where explainability is also starting to become a legal requirement.

**Estimated duration:** 5-7 weeks (part-time)
**Level:** Intermediate
**Final result:** An interactive dashboard that explains the predictions of a medical model you trained using SHAP and LIME (at both a global and patient level), addresses trust and responsibility (calibration, bias, limits of explainability), and is framed within the real regulatory context (the European AI Act).

> **Important and responsible note:** This is a portfolio project using public data, not a real clinical tool. It is not validated for medical use, and this should be clearly stated in the project itself. What it demonstrates is mastery of explainability *methodology*, not a deployable medical device. This honesty is, in itself, part of the maturity this project aims to convey.

---

## 1. What exactly you are going to build

A system that takes a medical AI model and makes it transparent, using this workflow:

```
   Tabular clinical data (e.g., cardiac or diabetes risk)
        │
        ▼
   [ Model ]  ──►  train a robust model (scikit-learn / XGBoost)
        │
        ▼
   [ Explainability ]
        ├── Global (SHAP)  → which factors drive the model as a whole?
        └── Local (SHAP/LIME)  → why this prediction for THIS patient?
        │
        ▼
   [ Interactive Dashboard ]  ──►  a clinician inputs a patient's data,
                                    sees the prediction and its understandable explanation
        │
        ▼
   + Trust and responsibility:
     calibration (are probabilities reliable?), bias analysis,
     limits of XAI, and a "model card" documenting it
```

The core idea is that a predictive model, no matter how accurate, is insufficient in medicine if it is a black box. A healthcare professional cannot (and should not) blindly trust "the model says this patient is at high risk"; they need to know *why*, in order to judge whether it makes clinical sense, detect errors, and maintain control over the decision. Your dashboard turns "what the model predicts" into "why it predicts it," which is what makes AI usable and trustworthy in a high-risk environment.

---

## 2. The use case and why it impresses

The project addresses a real and urgent problem: making medical AI models transparent and trustworthy. Here is what makes it especially powerful for your portfolio, combining several strong arguments.

**Explainability in medical AI is no longer optional: it is a legal requirement.** The **European Union Artificial Intelligence Act** (Regulation (EU) 2024/1689), the world's first comprehensive AI law, classifies AI medical devices as **high-risk** systems, and its **Article 13** demands transparency and explainability: users (clinicians) must be able to understand the decision-making logic of the system, its capabilities, and its limits in accessible language. The obligations for these systems begin to apply in 2026-2027. Along the same lines, the US FDA guidelines on AI-based medical devices emphasize interpretability where patient safety is at stake. Building a project that addresses this exact need, and being able to explain the regulatory framework that motivates it, demonstrates a maturity that goes far beyond technical skills: it shows you understand why explainability matters in the real world.

**It is a high-impact domain.** Healthcare is one of the fields where AI can do the most good (and the most harm), and where trust is critical. Working in this domain, with the care it demands, communicates seriousness.

**XAI is one of the most in-demand topics in AI today.** As models become more powerful and opaque, the ability to explain them is increasingly valued. Mastering SHAP, LIME, and the rest of the explainability toolkit is a highly sought-after skill.

**And it is visually impressive.** An interactive dashboard where you can see, patient by patient, which factors push a prediction up or down, with clear charts, makes for a very engaging and understandable demo, even for non-technical viewers.

Moreover, this project naturally connects with your MLOps project: where we previously mentioned explainability with SHAP as an enhancement, here you turn it into the centerpiece of its own project, demonstrating that you know not only how to put models into production, but also how to make them transparent and accountable.

---

## 3. Tech stack (updated to 2026)

| Layer | Tool | Why this one |
|------|-------------|--------------|
| Language | Python 3.11+ | Standard in AI and data science |
| Environment | uv | Fast and reproducible dependencies (as in your other projects) |
| Model | **scikit-learn** + **XGBoost/LightGBM** | Standard for tabular data; tree models are powerful and fast to explain |
| Explainability (primary) | **SHAP** | The gold standard XAI method: global and local explanations, solid theoretical foundation (Shapley values) |
| Explainability (comparison) | **LIME** | The other popular method; useful for comparison and showing critical judgment |
| Feature importance | **Permutation importance** (sklearn) | A third perspective, simple and robust |
| Dashboard | **Streamlit** (or **Dash**) | Build an interactive dashboard with minimal code |
| Visualization | SHAP plots + **Plotly**/matplotlib | Clear visualizations of the explanations |
| Calibration | scikit-learn (`CalibratedClassifierCV`, `calibration_curve`) | Are the probabilities reliable? Critical in medicine |
| Bias analysis | **fairlearn** (or subgroup analysis) | Is the model fair across groups? Also required by regulation |
| Documentation | Model card (template) | Document the model responsibly |
| Quality | pytest, ruff, Docker | Reuse practices from your previous projects |

Some notes on these choices, as the "why" demonstrates judgment:

**The model.** For tabular clinical data, tree-based models (**XGBoost**, **LightGBM**, Random Forest) offer excellent performance and have a key advantage for this project: SHAP has a very fast and exact `TreeExplainer` for them. A logistic regression (inherently interpretable) serves as a good baseline for comparison. The choice of model and its explainability go hand in hand.

**SHAP as the primary method.** SHAP is based on Shapley values from game theory: it treats each feature as a "player" and fairly distributes the "contribution" to the prediction among them. Its greatest strength is that it provides both **global** explanations (what matters to the model overall) and **local** explanations (why a specific prediction), backed by a solid theoretical foundation. Use the modern API (`shap.Explainer`, `shap.plots.*`).

**LIME as a comparison.** LIME explains a prediction by locally fitting a simple linear model. It is popular and useful, but has known limitations (it treats features as independent, which fails with correlated features). Including it to compare with SHAP, and knowing how to explain their differences, shows that you master the XAI landscape and do not just apply tools blindly.

**The dashboard.** **Streamlit** allows you to build an interactive dashboard with very little code, making it ideal for this case. **Dash** (based on Plotly) offers more customization if you want fine-grained layout control. We will use Streamlit for simplicity.

**Calibration and bias.** These are specific pieces of a responsible medical project. **Calibration** answers whether the model's probabilities are reliable (e.g., whether an "80% risk" truly means an 80% probability), which is critical in medicine. **Bias analysis** checks whether the model performs equitably across subgroups (age, sex), which is an ethical and, again, regulatory issue.

---

## 4. Repository architecture

```
medical-xai-dashboard/
├── src/
│   ├── data/
│   │   └── load.py             # load and prepare clinical data
│   ├── model/
│   │   ├── train.py            # train and save the model
│   │   └── evaluate.py         # metrics + calibration
│   ├── explain/
│   │   ├── global_shap.py      # global explanations (SHAP)
│   │   ├── local_shap.py       # local explanations (SHAP)
│   │   └── lime_explain.py     # explanations with LIME (comparison)
│   ├── fairness/
│   │   └── bias.py             # subgroup bias analysis
│   └── config.py
├── dashboard/
│   └── app.py                  # interactive dashboard (Streamlit)
├── models/                     # trained model (artifact)
├── docs/
│   └── model_card.md           # responsible model documentation
├── tests/
├── notebooks/                  # exploration (exploration only)
├── pyproject.toml
├── Makefile
└── README.md
```

The structure follows the project flow: `data` (loading and preparing), `model` (training and evaluating, including calibration), `explain` (explanations, separated into global, local, and LIME), and `fairness` (bias analysis), plus the `dashboard` in its own folder and a `model_card.md` that responsibly documents the model. Each folder has a clear responsibility.

---

## 5. Roadmap by phases

Each phase has an objective, tasks, deliverable, and a definition of done.

---

### 🔹 Phase 0 — Setup, data, and regulatory framework (Week 1, first days)

**Objective:** Environment ready, dataset selected and understood, and the "why" of the project clarified.

**Tasks:**
- [ ] Create the repository with the structure, environment with `uv`, code quality tools, and Makefile (reusing your previous projects).
- [ ] Choose a tabular clinical dataset with interpretable features (cardiac risk, diabetes, stroke...) from a public source (UCI, Kaggle).
- [ ] Understand the clinical problem and the features (what each variable represents).
- [ ] Document the regulatory framework (the European AI Act and its Article 13, FDA guidelines) and the clinical disclaimer (not a real clinical tool).

**Deliverable:** Reproducible environment + chosen and understood dataset + documented "why".
**Definition of done:** You have loaded the data, you understand what each feature represents, and you can explain why explainability matters in this domain.

---

### 🔹 Phase 1 — The model (Week 1-2)

**Objective:** Train a robust model that you will later explain.

**Tasks:**
- [ ] Preprocess data rigorously (avoiding data leakage, as you learned in MLOps).
- [ ] Train one or several models (an interpretable logistic regression as a baseline, and a tree-based model like XGBoost for higher performance).
- [ ] Evaluate with appropriate metrics, keeping in mind that in medicine errors are not symmetric (a false negative—failing to detect a high-risk patient—is usually much more severe than a false positive).
- [ ] Save the trained model as an artifact.

**Deliverable:** A trained and evaluated medical model, ready to be explained.
**Definition of done:** You have a model with reasonable performance and understand its basic behavior. (Remember: the goal is not the absolute best model possible, but a good model to explain.)

---

### 🔹 Phase 2 — Global explanations with SHAP (Week 2-3)

**Objective:** Understand and display what factors drive the model as a whole.

**Tasks:**
- [ ] Conceptually understand Shapley values (fairly distributing contributions among features).
- [ ] Write `global_shap.py`: calculate the model's SHAP values (using `TreeExplainer` if it is a tree model).
- [ ] Generate global visualizations: summary plot (beeswarm), feature importance (bar), and dependence plots for key features.
- [ ] Interpret the results in clinical terms (do the most influential features make sense?).

**Deliverable:** Global explanations of the model with clear visualizations.
**Definition of done:** You can show at a glance which factors most influence the model's predictions and in which direction, and interpret them clinically.

---

### 🔹 Phase 3 — Local explanations: why this prediction (Week 3-4)

**Objective:** Explain the prediction for a specific patient. **This is the core of clinical value.**

**Tasks:**
- [ ] Write `local_shap.py`: for an individual prediction, calculate and visualize which features pushed towards risk and which pushed against it (using SHAP waterfall/force plots).
- [ ] Write `lime_explain.py`: explain the same prediction using LIME.
- [ ] Compare SHAP and LIME on the same case, and understand why they may differ (their different approaches and limitations).
- [ ] Translate the explanation into language that is easy for a clinician to understand.

**Deliverable:** Local explanations per patient using SHAP and LIME, compared side-by-side.
**Definition of done:** For a given patient, you can clearly show why the model predicted what it did, which factors had the most weight, and in which direction.

---

### 🔹 Phase 4 — The interactive dashboard (Week 4-5)

**Objective:** Turn everything into a usable tool for a clinician.

**Tasks:**
- [ ] Build the dashboard using Streamlit: a form where a user can enter a patient's data.
- [ ] Display the model's prediction (with its probability) and its local explanation (what factors drive it).
- [ ] Include a view for global explanations (to understand the model as a whole).
- [ ] Design the interface with a clinical user in mind: clear, understandable, and free of unnecessary technical jargon.

**Deliverable:** An interactive dashboard that predicts and explains.
**Definition of done:** You input a patient's data and get the prediction alongside a clear, understandable explanation of why.

---

### 🔹 Phase 5 — Trust and responsibility (Week 5-6)

**Objective:** Honestly address the reliability and limits of the system. **This is what gives the project its maturity.**

**Tasks:**
- [ ] **Calibration:** Check if the model's probabilities are reliable (calibration curve) and calibrate them if necessary. In medicine, poorly calibrated probability is dangerous.
- [ ] **Bias analysis:** Check if the model performs equitably across subgroups (e.g., sex or age) using fairlearn or subgroup analysis.
- [ ] **Limits of XAI:** Document the limitations of SHAP and LIME (they do not infer causality, they have issues with correlated features, explanations can be unstable).
- [ ] **Model card:** Write a `model_card.md` documenting the model, its data, its performance, its known biases, and its limitations.

**Deliverable:** Calibration and bias analysis + honest documentation of limitations + model card.
**Definition of done:** You can confidently speak about when to trust (and when not to trust) the model and its explanations, and you have it fully documented.

---

### 🔹 Phase 6 — Packaging and presentation (Week 6-7)

**Objective:** Highlight the value of your project.

**Tasks:**
- [ ] Containerize with Docker (reusing your previous patterns).
- [ ] Write the final README: the regulatory framework (the why), the dashboard, design decisions, the responsibility section, and the clinical use disclaimer.
- [ ] Record a video showcasing the dashboard explaining a patient's prediction.
- [ ] Write a post discussing the project, highlighting explainable and responsible AI in healthcare.

**Deliverable:** Containerized system + excellent README + video + post.
**Definition of done:** Someone can understand the project in two minutes through the README and video, grasping both its technical value and its responsible approach.

---

## 6. The README checklist (brief checklist)

As with your other projects, the README has the most impact. It should include: an engaging title and description; the problem and why it matters (highlighting the **regulatory framework**, which is a powerful hook here); a GIF or video of the dashboard explaining a patient; the tech stack with badges; working setup instructions; the **design decisions** section (why SHAP, why LIME too, why calibration and bias); the **responsibility** section (limits of XAI, model card, clinical use disclaimer); and what you learned. (This section can be developed in detail later on.)

---

## 7. Common mistakes to avoid

| Error | Why it is bad | What to do |
|-------|-----------------|-----------|
| Treating explanations as absolute truth | SHAP/LIME explain the model, not reality or causality | Document their limits; do not claim causality |
| Dumping SHAP plots without interpreting them | A clinician cannot understand a raw beeswarm plot | Translate the explanations into clinical language |
| Ignoring calibration | A poorly calibrated probability is misleading in medicine | Check and calibrate the probabilities |
| Not checking for bias | An unfair model across subgroups is dangerous and illegal | Subgroup bias analysis |
| Presenting it as a real clinical tool | It is dishonest and unprofessional (it is not validated) | Clear disclaimer: it demonstrates methodology, it is not a medical product |
| Obsessing over model accuracy | The project is about explaining, not gaining an extra point of AUC | A good, well-explained model is worth more than an excellent but opaque one |

---

## 8. Stretch goals (if you want to go further)

- **Counterfactual explanations:** Show "what would need to change for the prediction to be different" (e.g., "if blood pressure dropped to X, the risk would become moderate"), which is highly intuitive in clinical practice.
- **Explainability in medical imaging (Grad-CAM):** If you are comfortable with deep learning, apply Grad-CAM to a medical imaging model (such as X-rays) to highlight the regions influencing the prediction.
- **Stability analysis of explanations:** Measure how robust the explanations are to small perturbations (a known weakness of post-hoc XAI).
- **Rigorous comparison of XAI methods:** Evaluate SHAP, LIME, and others using fidelity and stability metrics, and document which one works best for your case.
- **Integration with the MLOps pipeline:** Connect this explainability dashboard to the model served in your MLOps project, bridging both projects.
- **Uncertainty:** In addition to the prediction, show the model's confidence (intervals or uncertainty quantification methods), which is key in medical decision-making.

---

## 9. Learning resources

- **SHAP documentation:** The reference for the modern API, explainer types, and plots.
- **LIME documentation:** To understand and apply the method.
- **"Interpretable Machine Learning" by Christoph Molnar:** The go-to book (available free online) on model interpretability, covering SHAP, LIME, counterfactuals, and more, with great conceptual clarity.
- **fairlearn documentation:** For bias analysis and mitigation.
- **The European AI Act (Regulation (EU) 2024/1689) and FDA guidelines on medical AI:** To understand the regulatory framework motivating the project.
- **Concepts to master:** The difference between interpretability and explainability; global vs. local explanations; post-hoc vs. inherently interpretable models; Shapley values; the limitations of XAI (causality, correlation, stability); and why calibration matters.

---

## 10. Milestone summary

| Week | Milestone | Status |
|--------|------|--------|
| 1 | Environment + dataset + regulatory framework | ⬜ |
| 1-2 | Trained and evaluated model | ⬜ |
| 2-3 | Global explanations (SHAP) | ⬜ |
| 3-4 | Local explanations (SHAP + LIME) | ⬜ |
| 4-5 | Interactive dashboard | ⬜ |
| 5-6 | Calibration, bias, limits, model card | ⬜ |
| 6-7 | Packaging, README, video | ⬜ |

---

**The ultimate goal:** When someone looks at this project, they think, *"this person truly understands responsible AI."* It is not just a model, nor just some SHAP plots: it is a system that brings transparency to a high-risk model, addressing it rigorously (calibration, bias, limits) and framing it within its actual regulatory context. Combined with your MLOps (production) and RAG (modern applied AI) projects, this project adds a highly valued third dimension: explainable and responsible AI. Together, they profile you as someone who not only builds AI, but builds it well and reliably, which is exactly what the industry needs most.

