### **Project Title:** Neuro-Symbolic Association Rule Mining for Interpretable Heart Disease Prediction

---

### **1. Problem Statement**

Deep learning models can be accurate for medical diagnostics but often lack transparent logic that clinicians can trust. Post-hoc rule mining may explain predictions after training, yet it does not guarantee alignment between learned behavior and medically valid rules.

### **2. Contribution**

This project is a comparative study of two established neuro-symbolic ARM pipelines on a tabular heart-disease dataset: post-hoc rule mining and integrated rule-guided learning. We implement a Teacher-Student setup where a decision tree provides rule guidance and the neural network is trained with a differentiable `TreeGuidedLoss` to encourage rule alignment during training. The goal is to quantify how integrated learning affects model accuracy and rule agreement relative to post-hoc mining.

---

### **3. Experimental Results & Analysis**

The following metrics compare the baseline approach (Post-Hoc Mining) against the integrated learning approach.

#### **A. Post-Hoc Analysis (The Baseline)**

*In this phase, rules were mined from the model's latent space after training was complete.*

* **Model Accuracy:** 87.85%
* **Rule Agreement:** 85.48%
* **Observation:** While the model was accurate, the rules extracted were inconsistent. The "Teacher" and "Student" were not synchronized, leading to a "Logic Collapse" where the explanation did not reliably predict the model's behavior.

#### **B. Integrated Learning (Rule-Guided Training)**

*In this phase, the `TreeGuidedLoss` forced the model to learn the Teacher's logic during training.*

* **Model Accuracy:** **88.32%** (+4.2% over the Rule-Based Teacher)
* **ROC-AUC:** **0.9516** (vs. 0.8335 for the Teacher)
* **Model-Rule Agreement:** **90.15%** (Significant improvement in consistency)

#### **C. The "Smart Student" Phenomenon**

The most significant finding lies in the **9.8% of cases** where the Neural Network disagreed with the Rule-Based Teacher:

* **Disagreement Count:** 12,406 samples.
* **Student Win Rate:** **71.3%** (The Neural Net was correct).
* **Teacher Win Rate:** 28.7% (The Rule was correct).

### **4. Conclusion**

The integrated approach showed higher rule agreement while maintaining strong predictive performance, consistent with the idea of "justified disobedience." It achieved about **90% alignment** with the rule-based teacher, and in the remaining cases the neural model often captured non-linear patterns that improved accuracy. Overall, the integrated pipeline was more rule-consistent than post-hoc mining and more accurate than a pure rule system in this dataset.
