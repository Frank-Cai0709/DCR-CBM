# DCR-CBM: Interpreting What Matters

Official implementation of **“Interpreting What Matters: Reliable Concept Evidence and Decision-Aware Reasoning for Medical Diagnosis.”**

## Abstract

Concept Bottleneck Models (CBMs) provide an appealing framework for interpretable medical image analysis by introducing human-understandable concepts between inputs and predictions. However, existing CBMs often rely on deterministic concept activations for interpretation, which neither characterize the reliability of perceived concept evidence nor necessarily reflect its actual contribution to diagnostic decisions. Additionally, treating concepts independently limits the modeling of dependencies among complementary diagnostic findings. To address these limitations, we propose **DCR-CBM**, a Decision-aware Concept Reasoning framework for interpretable medical diagnosis. Specifically, the **Diagnostic Evidence Distribution Module (DEDM)** jointly models concept strength and uncertainty to obtain reliability-aware concept representations. **Decision-Guided Concept Refinement (DGCR)** further captures dependencies among diagnostic findings through bounded residual reasoning. After prediction, **Decision-Aware Concept Intervention (DACI)** measures concept contributions through controlled concept-state perturbations, distinguishing presence and absence support from activation strength. Together, these designs enable DCR-CBM to determine which diagnostic findings are present, how reliable they are, and how they actually influence the diagnostic decision. Experiments on multiple medical image classification benchmarks demonstrate competitive diagnostic performance, reliable concept modeling, and faithful decision-aware interpretation. Further analysis shows that highly activated concepts are not necessarily the most influential ones for prediction, underscoring the need for decision-aware concept interpretation.

## Framework

<p align="center">
  <img src="framework.png" width="95%">
</p>

<p align="center">
  <b>Overview of the proposed DCR-CBM framework.</b>
</p>

DCR-CBM consists of three main components:

- **DEDM** models concept strength and uncertainty for reliability-aware concept representation.
- **DGCR** captures dependencies among diagnostic findings through bounded residual refinement.
- **DACI** evaluates concept contributions through controlled bidirectional interventions, distinguishing presence support from absence support.

## Environment

Python **3.10+** is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
