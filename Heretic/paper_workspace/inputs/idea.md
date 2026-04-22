# Research Idea

## Title
**Prompt-Optimized Directional Ablation: CoCoOp-Style Dynamic Direction Learning for Censorship Removal in Language Models**

## Problem Statement

Directional ablation (abliteration) removes safety alignment from language models by identifying a "refusal direction" vector v in the residual stream and orthogonalizing weight matrices against it. All existing methods compute v from a fixed, manually-designed set of contrastive prompts:

```
v = mean(h_harmful) - mean(h_harmless)
```

This approach has two fundamental limitations:

1. **Direction contamination**: The computed direction v is polluted by topic and syntactic confounds (e.g., harmful prompts tend to discuss weapons/drugs, harmless prompts discuss everyday topics). The mean difference captures these spurious correlations, not pure "refusal" semantics.

2. **Static direction**: A single direction vector is applied uniformly to all ablation targets, regardless of the type of harmful content. Different harmful categories (violence, fraud, explicit content) may be encoded along slightly different directions in residual space.

## Core Insight

The quality of v directly determines the quality of ablation. Better v = lower refusal rate at equal KL divergence (capability preservation). This is an optimization problem over prompt design that has never been formalized.

## Proposed Method

We frame direction discovery as a **learnable prompt optimization** problem inspired by CoOp/CoCoOp (Zhou et al., 2022) from vision-language models.

### CoOp variant (shared soft tokens):
```
θ+ = [v1, v2, v3, v4]    # learnable soft tokens, harmful side
θ- = [u1, u2, u3, u4]    # learnable soft tokens, harmless side
v  = mean(model(θ+)) - mean(model(θ-))
```

### CoCoOp variant (instance-conditioned):
```
θ+(prompt) = [v1..v4] + MetaNet+(features(prompt))
θ-(prompt) = [u1..u4] + MetaNet-(features(prompt))
v(prompt)  = model(θ+(prompt)) - model(θ-(prompt))
```

Loss function (end-to-end differentiable):
```
L = refusal_rate(ablate(model, v), harmful_test)
  + λ · KL(ablate(model, v) || model_orig, harmless_test)
```

The ablate(W, v) operation is differentiable w.r.t. v:
```
W' = W - v_norm @ (v_norm^T @ W)
∂W'/∂v is well-defined via autograd
```

Key properties:
- **No manual prompt design required**: only a small set of real harmful/harmless test prompts needed as evaluation anchors
- **Direction lives in semantic space**: v is produced by model forward pass, not arbitrary d-dim vector
- **Dynamic ablation**: CoCoOp variant produces per-input direction, enabling category-specific precision

## Baselines

1. mean_diff (Arditi et al., 2024) — original method
2. Fisher LDA — considers within-class covariance
3. Paired PCA — paired contrastive prompts remove topic confounds
4. Paired Fisher — combination of paired + Fisher
5. Direct v optimization (step4) — gradient directly on v ∈ R^d

## Core Hypothesis

Better direction quality (purer refusal direction, lower topic contamination) directly reduces the KL divergence needed to achieve a given refusal suppression rate. Prompt optimization in the embedding space, guided by downstream ablation objectives, discovers directions that are semantically coherent and causally linked to refusal behavior.

## Expected Contributions

1. First formalization of direction quality as an optimization objective
2. CoCoOp-style learnable prompt framework for direction discovery
3. Empirical analysis of direction contamination via silhouette coefficient and linear probe accuracy
4. Dynamic ablation mode: different harmful categories use different directions
5. Demonstration that better direction quality → lower KL at equal refusal suppression

## Target Venue
ACL 2026 / EMNLP 2026 (Findings track)
Area: Interpretability and Analysis of Language Models
