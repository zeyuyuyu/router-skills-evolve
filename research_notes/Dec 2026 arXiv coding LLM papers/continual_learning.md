# Continual Learning & Catastrophic Forgetting in LLM Fine-Tuning — December 2026 arXiv Papers

> **Scope:** December 2026 arXiv papers (IDs 2612.xxxxx) on continual SFT/RLVR for LLMs, catastrophic
> forgetting across training cycles, and multi-teacher distillation. Targeted relevance: iterative
> distillation pipeline that fine-tunes a small LLM over N cycles with SFT from teacher-student traces
> and GRPO on HumanEval coding tasks.
>
> **Network note:** Direct arXiv.org fetches were blocked in this session; all findings are sourced from
> web search snippets, paper indexing sites (OpenTrain, ArXivSignals), and the arXiv HTML listings that
> search engines cached. Specific numeric results should be verified against the full PDFs.

---

## Q1: December 2026 papers on continual SFT for coding LLMs (forgetting prevention, replay strategies)

### Takeaway
Two strong December 2026 papers address continual SFT forgetting with direct relevance to coding benchmarks: TASR (2612.21572) proposes KL-constrained self-replay to retain capabilities across SFT phases, and the activation-modulation paper (2612.30544) offers a replay-free gradient-geometry approach. Both apply beyond the specific coding domain but include HumanEval-family results.

### Cited Findings

**Paper 1: "From Non-Reasoning to Reasoning: Task-Aware Self-Replay for Continual Learning of LLMs" (TASR)**
- arXiv ID: **2612.21572** (submitted December 2026, v1 confirmed) — [arXiv abs](https://arxiv.org/abs/2612.21572v1) | [HTML](https://arxiv.org/html/2612.21572v1)
- Authors: Gang Li, Yuwen Tan, Ming Lin, Boqing Gong, Tianbao Yang
- Key claim: Standard continual SFT that keeps only one fixed reference answer per input fails to preserve the full distribution of prior capabilities; TASR uses the *original* model to generate a diverse set of replay responses, bounding per-task performance degradation by the KL divergence between original and updated model distributions — [ArXivSignals listing](https://arxivsignals.io/papers/2612.21572)
- Formulation: Fine-tuning is cast as a constrained optimization problem in which reasoning objectives drive adaptation and per-task KL constraints serve as soft forgetting limits — [OpenTrain entry](https://www.opentrain.ai/papers/beyond-chance-measuring-and-reducing-within-task-forgetting-in-rlvr--arxiv-2612.11064/)
- Benchmarks include LiveCodeBench, MBPP+, and HumanEval+; outperforms eight baselines on reasoning-vs-retention trade-off — [search snippet from initial query](https://arxiv.org/pdf/2612.21572)
- Experiments stay under 7B parameters; no GPU-scale results reported in snippets

**Paper 2: "Continual Learning via Activation Modulation"**
- arXiv ID: **2612.30544** (accepted at Continual Causality, AAAI-2027) — [arXiv abs](https://arxiv.org/abs/2612.30544) | [HTML](https://arxiv.org/html/2612.30544)
- Authors: Shlok Mehendale, Soumava Paul, Prakhar Kaushik, Shravan Chaudhari, Alan Yuille
- Key claim: Forgetting can be diagnosed and constrained using the leading eigenvectors of an empirical Fisher matrix computed from task-loss gradients *at an intermediate activation*, without any replay buffer — [arXiv search result](https://arxiv.org/abs/2612.30544)
- Results on Qwen3-1.7B: 22% reduction in average forgetting on the 15-task Long Sequence benchmark vs. unconstrained training (from abstract per search snippet)
- Results on BERT: Restoring gradient-selected activation directions recovers 72–93% of lost accuracy while accounting for 7–12% of adapter-induced activation drift
- **Caveat:** One snippet cites a different drift range (14–21%), suggesting numbers may differ across versions; verify full PDF

### Inferences
- TASR's KL-constrained replay is directly applicable to the router-skills-evolve pipeline's iterative SFT phases: at each cycle, the previous-cycle checkpoint serves as the "original model" and generates diverse replay targets, keeping the small LLM from drifting away from earlier task distributions while absorbing new teacher traces.
- Activation Modulation requires no replay corpus, which is attractive when trace storage is costly; however, it assumes a stable task-loss gradient can be computed from the most recent task batch, which may be less stable under GRPO fine-tuning where rewards are sparse.

### Gaps
- Neither paper reports results specifically on iterative N-cycle fine-tuning (i.e., cumulative forgetting measured across multiple sequential training phases).
- Full numeric tables were not accessible (arxiv.org blocked in this session); specific pass@1 numbers on HumanEval+ for TASR are unknown.
- 2612.30871 ("Shallow-Wide Fine-Tuning for Continual Learning") appeared in search results but could not be confirmed from additional queries; content and relevance are unverified.

---

## Q2: Papers measuring catastrophic forgetting across RL/GRPO fine-tuning cycles

### Takeaway
"Beyond Chance" (2612.11064) is the strongest December 2026 paper on forgetting in GRPO/RLVR training: it separates *within-task forgetting* from sampling error, documents that most forgetting accumulates post-plateau, and proposes Adaptive Group Number (AGN) to remove two-thirds of it on Qwen3-0.6B.

### Cited Findings

**Paper 3: "Beyond Chance: Measuring and Reducing Within-Task Forgetting in RLVR"**
- arXiv ID: **2612.11064** (December 2026) — [arXiv abs](https://arxiv.org/abs/2612.11064) | [OpenTrain](https://www.opentrain.ai/papers/beyond-chance-measuring-and-reducing-within-task-forgetting-in-rlvr--arxiv-2612.11064/)
- Authors: Zhijie Xia, Samuel Oliveira, Haruto Tanaka, A. Rupam Mahmood
- Key claim: Prior forgetting measurements inflate the estimate because they conflate *sampling error* with genuine forgetting; after correcting for this, the paper shows forgetting is negligible while validation accuracy makes its first 90% of gain, then accumulates sharply at the plateau — [OpenTrain listing](https://www.opentrain.ai/papers/beyond-chance-measuring-and-reducing-within-task-forgetting-in-rlvr--arxiv-2612.11064/)
- KL penalty reduces forgetting but suppresses further learning by approximately the same margin — [search snippet](https://arxiv.org/abs/2612.11064)
- Forgetting grows in proportion to update-noise variance; AGN (Adaptive Group Number) activates near the plateau and removes ~2/3 of forgetting on Qwen3-0.6B while adding +2.4 validation accuracy points under Dr. GRPO at 3× default learning rate — [search snippet](https://arxiv.org/abs/2612.11064)
- **Caveat on domain scope:** Search snippets did not confirm coding tasks specifically; the paper may focus on math reasoning (consistent with Dr. GRPO experiments). Verify against full PDF.

**Closely related (not 2612, included for context):**
- "Endogenous Forgetting in RL Post-Training" (arXiv 2611.35529): uses GRPO across coding and other domains; coding forgetting reported as small under both evaluated methods — [search snippet](https://arxiv.org/pdf/2611.35529)
- "Self-Improvement Can Self-Regress" (arXiv 2606.21090): documents a rise-then-collapse failure in GRPO/REINFORCE for competitive coding; KL and EWC constraints do not prevent collapse; within-campaign peak-to-end gap ~17 points — [arXiv abs](https://arxiv.org/abs/2606.21090)

### Inferences
- The "forgetting builds post-plateau" finding is actionable for the router-skills-evolve pipeline: early termination per GRPO phase (before the accuracy plateau) may preserve small-model generalization without incurring forgetting costs.
- AGN is a low-overhead intervention (changes only the rollout group size, no auxiliary losses or replay) that is compatible with the existing GRPO training loop.
- The "rise-then-collapse" failure (2606.21090) suggests multi-cycle GRPO needs checkpointing at the within-cycle peak, not at the end of training, to avoid feeding a collapsed model into the next SFT cycle.

### Gaps
- 2612.11064 experiments were on Qwen3-0.6B; whether the AGN intervention holds for the target pipeline's small model (e.g., Qwen3-4B or similar) is unknown.
- No December 2026 paper directly measures *cross-cycle* forgetting (cycle k model vs. cycle k+1 model) over N≥4 sequential cycles; this is a gap in the literature.

---

## Q3: December 2026 papers on multi-teacher distillation across training cycles (building on arxiv:2611.02746)

### Takeaway
Two December 2026 papers extend the MOPD ecosystem: CP-MOPD (2612.01698) adds multimodal multi-expert consensus, and "Not All Teachers Are Reachable" (2612.11322) provides a statistical-manifold analysis of teacher reachability that explains when MOPD-style distillation will and will not transfer capability effectively.

### Cited Findings

**Background (Nov 2026 anchor):**
- "Replay for LLM Continual Learning with Multi-Teacher On-Policy Distillation" (arXiv 2611.02746, v3 revised 14 Dec 2026): proposes MTOPD—multi-teacher on-policy distillation with no stored snapshots; runs a five-domain 1.5B-student benchmark showing replay-free multi-teacher distillation retains earlier domains — [arXiv abs](https://arxiv.org/abs/2611.02746)

**Paper 4 (December 2026): "CP-MOPD: Consensus Policy-Guided Multimodal Multi-Expert On-Policy Distillation"**
- arXiv ID: **2612.01698** — [arXiv PDF](https://arxiv.org/pdf/2612.01698)
- Extends MOPD to multimodal settings using a consensus policy that arbitrates between domain experts; related-work section describes single-domain teacher assignments via MOPD as the baseline it improves upon
- **Limitation:** Search results did not surface coding-specific results or multi-cycle evaluation metrics for this paper; content is confirmed but full details unverified

**Paper 5 (December 2026): "Not All Teachers Are Reachable: A Statistical Manifold View of On-Policy Distillation"**
- arXiv ID: **2612.11322** — [arXiv PDF](https://arxiv.org/pdf/2612.11322)
- Key claim: Some teacher distributions lie outside the student's reachable manifold; distillation that ignores this geometry leads to mode-chasing artifacts
- Compares MOPD with ExOPD, GeoMix, and ProbMix; ExOPD (new method) achieves 55.04% overall vs. MOPD baseline
- Relevance: If teachers in the router-skills-evolve pipeline's later cycles (fine-tuned GPT checkpoints) drift far from the small student's prior, their on-policy traces may become "unreachable" — this paper gives a diagnostic framework for detecting that condition

**Other December 2026 MOPD-adjacent papers (found but not deeply verified):**
- "Off-Policy Hindsight Distillation" (arXiv 2612.08251): GRPO-based multi-teacher distillation (MOPHD) that replays teacher batches with importance weighting rather than student rollouts; +3.2 accuracy points vs. GRPO on Qwen3-8B across instruction following, search QA, and τ²-bench at 1.15× GRPO wall time — [OpenTrain listing](https://www.opentrain.ai/papers/off-policy-hindsight-distillation--arxiv-2612.08251/)

### Inferences
- The reachability-manifold framing (2612.11322) is directly relevant when the pipeline's teacher model (GPT-5.5 or similar) is much larger than the student: later cycles produce teacher traces from an ever-improving teacher, potentially moving outside the student's distribution.
- Off-Policy Hindsight Distillation (2612.08251) is appealing for the pipeline because it replaces student rollouts with teacher batch replay under importance weights, potentially halving the rollout cost per cycle vs. standard MOPD.

### Gaps
- Neither CP-MOPD nor "Not All Teachers Are Reachable" explicitly targets multi-cycle iterative distillation (N sequential SFT+GRPO rounds); they evaluate single-stage multi-domain settings.
- No December 2026 paper was found that directly studies cumulative distillation quality degradation across N cycles (i.e., does cycle-k student quality converge, plateau, or regress?).
- 2611.02746 v3 (revised Dec 2026) may contain new content relevant to this question; full text not accessible in this session.

---

## Q4: Papers on iterative self-improvement measuring cumulative vs. cycle-level performance

### Takeaway
No December 2026 arXiv paper was found that explicitly compares cumulative (across all N cycles) vs. cycle-level performance in iterative self-improvement. The closest work, all from earlier in 2026, documents the rise-and-collapse failure mode; the December papers above focus on within-cycle forgetting or single-stage distillation.

### Cited Findings
- "Self-Improvement Can Self-Regress: The Rise-and-Collapse Failure Mode of LLM Self-Training" (arXiv 2606.21090, June 2026): tracks pass@1 across 10 sequential 20-step GRPO/REINFORCE campaigns on Qwen-2.5-3B and Qwen-2.5-7B on competitive-programming tasks; peak within each campaign is never sustained into the next — [arXiv abs](https://arxiv.org/abs/2606.21090)
- "Continual Self-Improvement with Lightweight Experiential Latent Memories" (arXiv 2606.17803, June 2026): proposes latent memory modules to persist experience across rounds; not a 2612 paper — [search result](https://arxiv.org/html/2606.17803v1)
- No 2612 paper found that directly measures cumulative vs. cycle-level metrics across ≥4 iterative fine-tuning cycles.

### Inferences
- The absence of multi-cycle measurement papers in December 2026 suggests this remains an open experimental gap. The router-skills-evolve pipeline's own `aggregate_cycles.py` and `final_ablation_table.md` artifacts could serve as a primary contribution in this space.
- Checkpoint selection from the within-cycle peak (rather than training end) is likely necessary to avoid collapse feeding into the next SFT phase—a practical implication for `grpo_train_simple.py`.

### Gaps
- No December 2026 paper with explicit N-cycle cumulative performance curves was found.
- Could not distinguish whether this is a true literature gap or a retrieval failure (arxiv.org direct access blocked; some papers may not yet be indexed by search engines).

---

## Recommended Papers for the Pipeline (Ranked by Relevance)

| Rank | arXiv ID | Title | Why Relevant |
|------|----------|-------|-------------|
| 1 | **2612.11064** | Beyond Chance: Measuring and Reducing Within-Task Forgetting in RLVR | Directly measures forgetting in GRPO; AGN is a drop-in improvement for `grpo_train_simple.py` |
| 2 | **2612.21572** | From Non-Reasoning to Reasoning: Task-Aware Self-Replay for Continual LLMs | KL-constrained replay for SFT; coding benchmarks (HumanEval+, MBPP+) |
| 3 | **2612.11322** | Not All Teachers Are Reachable: Statistical Manifold View of On-Policy Distillation | Explains when large-teacher → small-student distillation fails; diagnostic framework |
| 4 | **2612.08251** | Off-Policy Hindsight Distillation | GRPO + multi-teacher at 1.15× GRPO cost; potential replacement for MOPD rollout phase |
| 5 | **2612.30544** | Continual Learning via Activation Modulation | Replay-free forgetting prevention; possible complement to SFT phases |
