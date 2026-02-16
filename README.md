### **Project Title:** Neuro-Symbolic Association Rule Mining for Interpretable Heart Disease Prediction

---

### **1. Problem Statement**

Deep learning models can be accurate for medical diagnostics but often lack transparent logic that clinicians can trust. Post-hoc rule mining may explain predictions after training, yet it does not guarantee alignment between learned behavior and medically valid rules.

### **2. Contribution**

This project is a comparative study of two established neuro-symbolic ARM pipelines on a tabular heart-disease dataset: post-hoc rule mining and integrated rule-guided learning. We implement a Teacher-Student setup where a decision tree provides rule guidance and the neural network is trained with a differentiable `TreeGuidedLoss` to encourage rule alignment during training. The goal is to quantify how integrated learning affects model accuracy and rule agreement relative to post-hoc mining.

---

### **Model and Loss**

**Student network (baseline MLP with residual block):**

Let $x \in \mathbb{R}^{13}$. The student computes:

$$
h = \mathrm{ReLU}(W_{in} x + b_{in})
$$

$$
r = W_2 \, \mathrm{ReLU}(W_1 h + b_1) + b_2
$$

$$
z = W_{out} (h + r) + b_{out}
$$

$$
p = \sigma(z)
$$

**Tree-guided loss:**

The total loss combines binary cross-entropy with rule penalties derived from soft gates around the teacher's thresholds:

$$
\mathcal{L} = \mathcal{L}_{\mathrm{BCE}}(z, y) + \lambda_{\mathrm{rule}} \cdot \mathcal{L}_{\mathrm{rule}}
$$

For a threshold $t$ on feature $x_j$, a soft gate is:

$$
g(x_j; t) = \sigma(\tau (x_j - t))
$$

Each rule defines a mask $m_k$ (product or max of gates) and a penalty that discourages violating the rule:

$$
\mathcal{L}_{\mathrm{rule}} = \frac{1}{N} \sum_{i=1}^{N} \sum_{k} \ell_k^{(i)}
$$

where $\ell_k^{(i)}$ is $p_i$ or $(1 - p_i)$ depending on whether rule $k$ expects class 0 or 1 for sample $i$.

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

---

### **5. Future Work: Weighted Rule-Agreement (Risk-Aware Alignment)**

I propose a weighted rule-agreement metric that emphasizes clinically high-risk rules more than low-risk ones. Instead of treating all rules equally, we assign higher weights to rules linked to severe risk indicators, critical feature combinations, or high mortality relevance. This allows us to measure not just how often the model agrees with rules, but how often it agrees with the most important medical rules.

$$
	ext{Weighted Agreement} = \frac{\sum_i w_i \cdot \mathbf{1}(\text{model agrees with rule } i)}{\sum_i w_i}
$$

This shifts evaluation from generic interpretability to risk-sensitive interpretability.
