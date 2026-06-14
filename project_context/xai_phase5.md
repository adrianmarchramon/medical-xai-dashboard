# Phase 5 — Trust and Accountability

> **This is the phase that brings maturity to the project, and the one that most distinguishes it from a generic technical exercise.** Up to this point, you have a tool that predicts and explains, which is already a great start. But a serious project in a domain like medicine cannot stop there: it must ask itself, and answer honestly, the uncomfortable questions. Are the probabilities shown on the dashboard reliable? Does the model treat all patient groups equally? To what extent can the explanations themselves be trusted? Addressing this is neither optional nor a mere embellishment: it is what separates those who build AI from those who build it *well*. The core idea running through this entire phase is that **maturity does not consist in claiming your system is perfect, but rather in knowing precisely when to trust it and when not to, and documenting this with transparency.**

**Phase objective:** honestly address the reliability and limits of the system.
**Duration:** weeks 5-6.
**Upon completion, you will have:** an analysis of probability calibration, a subgroup bias analysis, honest documentation of the limits of explainability, and a model card that responsibly summarizes all of the above.

---

## The Big Picture

The phase is built on four pillars, which together comprise a responsible evaluation of the system:

```
   [ 1. Calibration ]      → Are the probabilities shown reliable?
   [ 2. Bias ]             → Is the model fair across patient subgroups?
   [ 3. Limits of XAI ]    → To what extent can the explanations be trusted?
   [ 4. Model card ]       → Document all the above with honesty
```

Add `fairlearn` to the dependencies:

```bash
uv add fairlearn
```

---

## Step 1 — Calibration: Are the Probabilities Reliable?

Start with a question that seems technical but has massive clinical consequences. Your dashboard shows a risk probability, but is that number trustworthy? Here, we must distinguish between two things that are often conflated. One is **discrimination**: the model's ability to rank patients (separating high-risk from low-risk), which is what AUC measures. The other, distinct concept is **calibration**: whether the predicted probability actually means what it says. A model can discriminate very well and still be poorly calibrated: for instance, out of the patients assigned an "80% risk", the risk might only be confirmed in 60% of them, rather than 80%.

In most applications, this matters little, but **in medicine, it is dangerous** because the probability guides clinical decisions: a clinician does not act the same way when faced with a 60% risk as they would with an 80% risk, so a misleading number can lead to incorrect decisions. Therefore, you must check the calibration. The tool for this is the **calibration curve** (or reliability curve): predictions are grouped by predicted probability, and in each group, the mean predicted probability is compared with the actual observed frequency. A well-calibrated model falls along the diagonal. The **Brier score** summarizes this in a single number.

```python
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss


def evaluate_calibration(model, X_test, y_test, n_bins=10):
    """Reliability curve and Brier score."""
    proba = model.predict_proba(X_test)[:, 1]
    frac_positives, mean_predicted = calibration_curve(
        y_test, proba, n_bins=n_bins
    )
    brier = brier_score_loss(y_test, proba)
    return frac_positives, mean_predicted, brier
```

If the model is poorly calibrated (which is common in tree-based models like XGBoost, which tend to be overconfident), you can **recalibrate** it. And here is a detail regarding the current API that is worth knowing: in recent versions of scikit-learn, the way to calibrate an already trained model is to wrap it in a `FrozenEstimator` (the old `cv="prefit"` option is deprecated since version 1.6):

```python
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator


def calibrate(model, X_cal, y_cal, method="sigmoid"):
    """Recalibrates an already trained model. Note: X_cal/y_cal must be
    disjoint from the data used to train the model."""
    calibrated = CalibratedClassifierCV(FrozenEstimator(model), method=method)
    calibrated.fit(X_cal, y_cal)
    return calibrated
```

Two methodological notes. First, the calibration set must be **disjoint** from the training set (calibrating on data the model has already seen is useless), which in practice means setting aside a separate partition for this. Second, regarding the method: for a small clinical dataset, `"sigmoid"` (Platt scaling) is recommended, as it is more robust with limited data; the isotonic method is more flexible but requires more samples. Checking and, if necessary, correcting the calibration demonstrates that you understand that in medicine, it is not enough to simply get the classification right: the exact number matters.

---

## Step 2 — Bias Analysis: Is the Model Fair?

The second uncomfortable question concerns fairness, which is both an ethical concern and, under the European AI Act, a legal requirement. Does the model perform equally well for all patient groups, or is it worse for some? A model that performs worse for women, or for a specific age group, perpetuates or worsens healthcare disparities, causing tangible harm.

And here lies a nuance that demonstrates your understanding of the clinical problem, rather than just the mechanics of "fairness": in medicine, the most crucial fairness metric is not simply parity in selection rate, but fairness in **error rates**, and most particularly in the **false negative rate**. Why? Because, as we have seen, a false negative (failing to identify a sick patient) is the most severe error. Thus, if the model fails to detect more sick patients in one group than in another, that group is receiving worse care. Use fairlearn to measure metrics by subgroup:

```python
from fairlearn.metrics import MetricFrame, false_negative_rate, selection_rate
from sklearn.metrics import recall_score


def analyze_bias(y_true, y_pred, sensitive_attribute):
    """Compares model performance across subgroups."""
    mf = MetricFrame(
        metrics={
            "sensitivity": recall_score,
            "false_negative_rate": false_negative_rate,
            "selection_rate": selection_rate,
        },
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_attribute,
    )
    return mf
```

With `mf.by_group`, you can see the metrics broken down by group (for example, the false negative rate for men and women), and with `mf.difference()`, you get the largest difference between groups. If the false negative rate is significantly higher in one subgroup, you have identified a clinically relevant bias that you must document and, in a real-world system, mitigate.

It is wise to close this step with an honest note that, far from detracting from your work, demonstrates rigor: with small datasets, subgroups contain few patients, making these subgroup metrics **noisy** and requiring cautious interpretation. Acknowledging this limitation, rather than presenting the figures as definitive, is a key part of the maturity this phase aims to achieve.

---

## Step 3 — The Limits of Explainability

The third pillar is to honestly document the limits of your explanations, as knowing the boundaries of your own tools is a hallmark of technical maturity. There are three key limitations you must clarify.

The most important one, which we have repeated since the fundamentals and now formalize: **explanations describe the model, not reality, and they do not infer causality**. Just because SHAP identifies cholesterol as highly influential means that the model is relying on it, not that cholesterol *causes* the disease, nor that lowering it will change the patient's outcome. Confusing model feature importance with clinical causality is the most dangerous pitfall in XAI, and making this explicit is essential.

The second: **correlated features confound attributions**. When two variables are highly correlated (which is common in clinical data), both SHAP and LIME can split the importance between them in ways that do not accurately reflect their individual roles.

The third: **explanations can be unstable and not entirely faithful**. Due to its random sampling, LIME can yield slightly different explanations across different runs; more generally, post-hoc explanations are approximations of how the model reasons, not its literal reasoning process, and their fidelity is not always perfect. (An alternative is to use inherently interpretable-by-design models, which avoid this issue, though often at the cost of some performance.)

Documenting these limits does not weaken your project; it strengthens it, because it proves you are using XAI critically—knowing what it measures and what it does not—rather than selling it as an unquestionable truth. This is precisely what distinguishes a mature approach from a naive one.

---

## Step 4 — The Model Card: Documenting Everything Honestly

Finally, you gather everything in a **model card**, the standard for responsible model documentation: a structured, honest document that describes what the model is, what data it was trained on, how it performs (including across subgroups), its known biases and limitations, and its intended and unintended uses. This is the documentation piece that responsible AI demands, aligning perfectly with the traceability expectations of the European AI Act. Complete `docs/model_card.md` using a structure like this:

```markdown
# Model Card — Clinical Risk Model (Demo Project)

## Intended Use
- Demonstration project of explainability using public data.
- NOT a validated medical device; must not be used for real-world clinical decisions.

## Data
- Dataset: [Name and public source].
- Features: [Summary, including clinical meaning].
- Data size and limitations (e.g., small size, potential source biases).

## Performance
- Global metrics: PR-AUC, ROC-AUC, sensitivity, specificity.
- Chosen decision threshold and its clinical justification.
- Calibration: reliability curve results and Brier score.

## Fairness
- Performance by subgroup (e.g., false negative rate by sex).
- Identified biases and their relevance. Cautious note regarding subgroup sample sizes.

## Limitations
- Model and data limitations.
- Explainability limits (no causality, correlated features, stability).

## Ethical Considerations
- Disclaimer for clinical use; importance of human supervision.
```

Writing a model card demonstrates your understanding that a responsible model is not just code that works, but something documented with full transparency regarding its capabilities and boundaries. Furthermore, it serves as direct material for the Phase 6 README.

---

## Verification: The "Definition of Done"

The phase is complete when the following criteria are met:

- [ ] You have evaluated model calibration (reliability curve and Brier score) and recalibrated it if necessary.
- [ ] You have analyzed bias among subgroups, paying close attention to error rates (especially false negatives).
- [ ] You have documented the limits of explainability (causality, correlated features, stability).
- [ ] You have written a model card detailing data, performance, fairness, and limitations.
- [ ] **The key test:** you can confidently discuss when to trust (and when not to trust) the model and its explanations, and you have documented this.

The key test is that of **grounded honesty**: if you can accurately explain where your system is reliable and where it is not (its probabilities, its fairness across groups, the scope of its explanations), and you have documented this in a model card, you have demonstrated the most valued quality in AI applied to high-stakes domains. This is not the quality of having a perfect system (none are), but of understanding it with honesty, which is the very foundation of trust.

---

## Deliverables and What Comes Next

By closing Phase 5, you have added what truly elevates the project: the dimension of trust and accountability. You have verified whether the probabilities are reliable (calibration), whether the model is fair across groups (bias, focusing primarily on false negatives), honestly documented the boundaries of your explanations, and summarized it all in a model card. You have demonstrated a full understanding of responsible AI across all dimensions: technical (calibration, fairness), epistemological (the limits of explainability), and communicative (documenting it transparently).

The next and final step, **Phase 6**, showcases the value of the project: **packaging and presentation**. You will containerize the system using Docker, write the final README (detailing the regulatory framework, the dashboard, the design decisions, and especially this accountability section and model card as proof of maturity), record a video of the dashboard in action, and write a post. All the work from the six phases now needs a showcase. You have transitioned from "honestly understanding my system and its limits" to being on the verge of "presenting it to prove that I truly understand responsible AI."
