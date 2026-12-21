# GRPO/RLHF for Code Generation & Curriculum Learning — December 2026 arXiv Survey

> **Research scope:** December 2026 arXiv papers (IDs 2612.xxxxx) on GRPO/RLHF reinforcement learning for code generation with small LLMs (~4B–7B params), and curriculum learning for GRPO/RL training. Where December 2026 papers are sparse, the most relevant prior-month papers (through Nov 2026) are included as context, clearly dated.
>
> **Network limitation:** Direct fetches to arxiv.org were blocked (host not in allowed network domains). All findings come from Google/Bing-indexed search snippets; paper content details rely on what search engines cache. For full abstracts, the reader should open arxiv.org directly.

---

## Key Question 1: Are there Dec 2026 papers advancing GRPO for code (beyond DAPO, VAPO, DRGRPO)?

### Takeaway
Very few confirmed December 2026 (2612.xxxxx) papers on GRPO specifically for code generation surfaced in search. The search index likely has incomplete coverage of Dec 2026, but two 2612 papers are relevant. The strongest immediately prior work is from Oct–Nov 2026.

### Cited Findings

**Confirmed December 2026 (2612.xxxxx) papers:**

- **2612.25872** — "Can Weight-Space Programming Replace GRPO for LLM Post-Training?" (submitted ~16 Dec 2026). Compares weight-space programming (WSP) against GRPO on reasoning benchmarks. Conclusion: WSP functions as a format and termination repair tool, not a substitute for GRPO. Does NOT benchmark on code/HumanEval specifically. — [Source](https://arxiv.org/abs/2612.25872)

- **2612.05203** — "DECoR: Boosting Coding LLMs Through Disciplined and Scalable Code Pre-Training Data Comment Rewriting." Uses a 1.5B-parameter RL-trained rewriter (reward = LLM judge + edit penalty) to enrich comments in ~52B tokens of code pre-training data. This is a data-pipeline approach, not GRPO fine-tuning of the target model, but directly relevant to code LLM quality. — [Source](https://arxiv.org/abs/2612.05203)

**Closest near-December papers (Nov 2026 / 2611.xxxxx):**

- **2611.23633** — "Option-GRPO: Hierarchical RL Against AI Slop in Code Generation for Unseen SDKs." Uses a 32B-parameter base model with hierarchical GRPO (option-level + step-level policies) to generate correct code for unseen SDK APIs. Reports 61.4% pass@1 on 12 unseen SDK benchmarks. The paper shows GRPO can be extended to hierarchical option policies but requires a large base model; not directly about small models. — [Source](https://arxiv.org/abs/2611.23633)

**Strong prior work (for context, not Dec 2026):**

- **2609.39321** — "GRPO Training Dynamics for Small Language Models." Studies GRPO on 1.5B–7B models across math, MCQ, and code tasks. GRPO improves code performance in only 17 of 36 model–benchmark–metric configurations; instability is common at smaller scales. — [Source](https://arxiv.org/html/2609.39321)

- **2605.30478** — "Improving Small Language Models for Code Generation with Reinforcement Learning from Verification Feedback." Trains LoRA adapters on Qwen3-0.6B and Llama3.2-1B with GRPO and GSPO under unit-test, linter, and combined rewards. Best config improves pass@1 on MBPP by ~13 percentage points. No universal winner between GRPO and GSPO. — [Source](https://arxiv.org/html/2605.30478v1)

### Inferences
- The relative silence on Dec 2026 GRPO-code papers may reflect incomplete search indexing rather than a true gap. Papers submitted in the last week of December 2026 would not yet be fully indexed at time of research.
- The trend from Q3–Q4 2026 is toward GRPO variants that add hierarchical structure or reshape reward signals, rather than a single dominant successor to DAPO/VAPO/DRGRPO.

### Gaps
- Could not fetch arxiv.org directly (network restriction) to run a date-filtered listing for 2612 papers in cs.LG/cs.CL.
- No confirmed December 2026 paper specifically advances GRPO for small models on HumanEval/MBPP. This may be a true gap or a search-coverage artifact.

---

## Key Question 2: Curriculum scheduling for GRPO rollouts (difficulty ordering, temperature annealing)?

### Takeaway
No December 2026 paper on curriculum GRPO for code was found. The best available work is from Oct 2026 (closed-loop curriculum GRPO) and March 2026 (scaling RL for code with curricula). Temperature annealing schedules exist in the literature but are mostly studied for math, not code.

### Cited Findings

**Curriculum + GRPO (closest available):**

- **2610.39056** — "When Does Closed-Loop Curriculum Adaptation Help GRPO? An Analysis on Countdown." Adds a closed-loop adaptive sampler to GRPO; probes model mastery per problem difficulty bin and adjusts sampling rates. Reports higher mean exact-match accuracy than fixed Easy-to-Hard-Gaussian and vanilla GRPO across 4 seeds, though seed variance is substantial. Tested on Countdown (arithmetic), not code. — [Source](https://arxiv.org/abs/2610.39056)

- **2603.24202** — "A Deep Dive into Scaling RL for Code Generation with Synthetic Data and Curricula." Directly studies task difficulty, curriculum scheduling, and environment diversity for RL on code (March 2026). Key finding: medium-difficulty curricula offer the best balance between convergence speed and generalization; easy tasks lead to overfitting, hard tasks suffer from sparse rewards; excessive mixing weakens curriculum gains. Uses a multi-turn teacher model to generate easy/medium/hard variants. — [Source](https://arxiv.org/abs/2603.24202)

- **2605.00433** — "Improving LLM Code Generation via Requirement-Aware Curriculum Reinforcement Learning (RECRL)." Argues that fixed difficulty labels don't match per-model perceived difficulty. Scores difficulty by execution correctness, rewrites overly hard requirements, and uses adaptive sampling with smoothing. — [Source](https://arxiv.org/html/2605.00433v1)

- **2608.17941** — "Efficient RLVR Scheduling via Graph-Structured Online Difficulty Estimation." Studies online difficulty estimation for RLVR scheduling; transferability to code is tested but gains are unclear. — [Source](https://arxiv.org/html/2608.17941v1)

**Temperature annealing for GRPO rollouts:**

- **2510.05251** — "Let it Calm: Exploratory Annealed Decoding for Verifiable Reinforcement Learning." Anneals temperature within each generated sequence (high start → cooling over tokens). Drop-in change to RLVR pipelines including GRPO. Primarily tested on math. — [Source](https://arxiv.org/html/2510.05251v1)

- **2504.21233** — "Phi-4-Mini-Reasoning." Lowers rollout temperature linearly from 1.0 → 0.6 over the first half of training, targeting math and coding tasks. — [Source](https://arxiv.org/pdf/2504.21233)

- **2606.10321** — "GRPO/GPPO for Neural Combinatorial Optimization." Anneals sampling temperature 2.0 → 1.0 to maintain rollout diversity; ablation found constant T=1 performs nearly as well. — [Source](https://arxiv.org/html/2606.10321v1)

### Inferences
- The existing literature converges on **medium-difficulty tasks** as the sweet spot for curriculum RL on code — directly relevant to this project's task sampling strategy.
- **Online difficulty estimation** (adaptive curriculum) is more reliable than static difficulty labels because model-perceived difficulty shifts across training cycles — especially important for iterative SFT+GRPO cycles.
- Temperature annealing (1.0 → ~0.6–0.7) during GRPO rollout training is an established, low-risk practice that aligns with this project's `GRPO_TEMPERATURE=1.0` default; the CLAUDE.md guidance to lower toward 0.7 for destabilizing trajectories is consistent with Phi-4-Mini findings.

### Gaps
- No December 2026 paper on curriculum scheduling for GRPO specifically on code benchmarks.
- No confirmed paper testing closed-loop difficulty-adaptive GRPO on HumanEval or MBPP specifically.

---

## Key Question 3: GRPO instability with long coding trajectories or multi-turn repair?

### Takeaway
A May 2026 paper directly addresses GRPO instability in multi-turn compile-fix trajectories with weak feedback, proposing layered outcome rewards and step-level process scores. This is the most practically relevant paper for this project's multi-turn repair concern.

### Cited Findings

- **2605.07276** — "Signal Reshaping for GRPO in Weak-Feedback Agentic Code Repair." Studies GRPO on long, multi-turn C/C++ compile-fix trajectories with surface-condition feedback only. Problem: GRPO's within-group rankings stop reflecting real repair progress, so advantage updates reward noise or shortcuts. Solution: layered outcome rewards + step-level process scores + rollout governance keeping same-prompt rollouts comparable. Results: process-score weighting raised accuracy 0.48 → 0.53, reduced average steps 23.5 → 17.0. Token-level distillation variants (π-Distill, OPSD) underperformed. — [Source](https://arxiv.org/html/2605.07276v1)

- **2511.07833** — "MURPHY: Feedback-Aware GRPO with Retrospective." Extends GRPO to multi-turn self-correcting code generation with feedback-conditioned rollout trees on 1.7B–7B models. Reports up to 6 points absolute pass@1 gain. — [Source](https://arxiv.org/pdf/2511.07833)

- **2511.20718** — "Stabilizing Off-Policy Training for Long-Horizon LLM Agent via Turn-Level Importance Sampling and Clipping-Triggered Normalization." Attributes off-policy instability in long-horizon training to token-level optimization mismatching turn-structured interactions. Proposes turn-level importance sampling. — [Source](https://arxiv.org/pdf/2511.20718)

- **2512.17008** — "Turn-PPO: Turn-Level Advantage Estimation with PPO for Improved Multi-Turn RL in Agentic LLMs." Analyzes instability in sampling-based GRPO advantage estimates in multi-turn settings; proposes turn-level advantage with PPO. — [Source](https://arxiv.org/pdf/2512.17008)

- **2511.14846** — "Empowering Multi-Turn Tool-Integrated Agentic Reasoning with Group Turn Policy Optimization." Multi-turn GRPO variant for tool-use agents; not code-specific but applicable to multi-step coding agents. — [Source](https://arxiv.org/html/2511.14846v2)

### Inferences
- The pattern across these papers: **per-turn or per-step credit assignment** is the core fix for instability in long trajectories. GRPO's group-relative advantage is defined at rollout level, so long sequences dilute signal.
- **For this project's GRPO Phase 3b**: the OOM issues at `GRPO_BATCH_SIZE=4` with up to `GRPO_MAX_LEN=4096` tokens are consistent with the trajectory-length instability described in 2605.07276. The process-score weighting approach (intermediate rewards at compile/test checkpoints within the trajectory) could help without requiring turn-level IS.
- The `GRPO_TEMPERATURE=1.0` with multi-turn trajectories is validated by MURPHY (2511.07833) which uses temperature in a similar range.

### Gaps
- No December 2026 (2612) paper specifically on GRPO instability with multi-turn code repair.
- None of the papers tested on tasks matching this project's repair loop (HumanEval with iterative fix passes).

---

## Key Question 4: On-policy RL with binary pass/fail rewards for code?

### Takeaway
Multiple May 2026 papers directly compare binary pass/fail vs. partial-credit (pass-rate) rewards for GRPO on code, with mixed conclusions: binary rewards remain competitive or better at convergence, but partial-credit rewards can accelerate early training. A January 2026 paper (VeRPO) specifically addresses the collapse of group-relative advantages under all-pass/all-fail rollouts.

### Cited Findings

- **2605.02944** — "Exploring Pass-Rate Reward in Reinforcement Learning for Code Generation." Strictly on-policy comparison of binary vs. pass-rate rewards under GRPO and RLOO on Qwen3-4B. Binary pass/fail: 46.4% pass@1 at convergence; pass-rate: 44.2%. Pass-rate shows early advantage that fades. Neither dominates consistently. — [Source](https://arxiv.org/abs/2605.02944)

- **2601.03525** — "VeRPO: Verifiable Dense Reward Policy Optimization for Code Generation." Argues binary rewards are sparse: when all rollouts in a GRPO group have the same pass/fail outcome, relative advantage collapses → no learning signal. Proposes dense rewards from partial test success + global pass/fail anchor. — [Source](https://arxiv.org/html/2601.03525)

- **2605.17174** — "A Study of Reinforcement Learning Reward for Code Generation." Compares 5 reward functions on Qwen2.5-Coder models. Execution-based rewards give largest gains (HumanEval 0.884 → 0.915). Note: results are for 7B+ models; small-model generalization uncertain. — [Source](https://arxiv.org/pdf/2605.17174)

- **2608.01804** — "LEAP: Multi-turn GRPO with Iterative Debugging for CUDA Kernels." Uses rank-based rewards (not hand-tuned scalars) in GRPO; gates which groups enter debugging based on rollout pass rate. Directly tests iterative pass/fail reward shaping in a multi-turn code loop. — [Source](https://arxiv.org/html/2608.01804v1)

- **2602.19362** — "LLMs Can Learn to Reason Via Off-Policy RL (OAPL)." Reports that OAPL outperforms GRPO on code tasks with better training stability. Relevant as an alternative to on-policy GRPO for this project. — [Source](https://arxiv.org/pdf/2602.19362)

### Inferences
- **VeRPO's group-collapse concern is directly relevant here**: with `GRPO_BATCH_SIZE=1` and `K` rollouts from the same prompt, if all rollouts fail (or all pass) a HumanEval test, the GRPO group advantage is zero. This is especially likely on hard HumanEval problems early in training. Mitigation: either (a) add partial-credit dense rewards as VeRPO does, or (b) ensure rollout group diversity via temperature ≥ 0.7 (already enforced by CLAUDE.md rule #8).
- Binary reward at convergence is competitive with or better than pass-rate reward (2605.02944), so the current binary HumanEval pass/fail reward is not a bottleneck per se — the primary risk is the degenerate-group scenario, not reward shaping.
- **For this project:** the `SCALING_FORCE_BOTH=1` flag (run-both oracle) increases the fraction of solved tasks in SFT data, which should reduce early-training reward sparsity.

### Gaps
- No December 2026 (2612) paper specifically on binary reward GRPO for code.
- 2605.02944 uses Qwen3-4B; direct evidence for the 1B–4B range (Qwen3-4B is on the edge) is thinner.

---

## Summary Table: Most Relevant Papers

| arXiv ID | Month | Title (abbreviated) | Relevance |
|---|---|---|---|
| 2612.25872 | Dec 2026 | WSP vs GRPO post-training | GRPO comparison; not code-specific |
| 2612.05203 | Dec 2026 | DECoR: code pre-training data comment rewriting | Coding LLM quality via RL-trained rewriter |
| 2611.23633 | Nov 2026 | Option-GRPO for unseen SDK code | Hierarchical GRPO for code; large model |
| 2610.39056 | Oct 2026 | Closed-loop curriculum GRPO | Adaptive difficulty curriculum for GRPO |
| 2609.39321 | Sep 2026 | GRPO training dynamics for small LMs | Small model GRPO instability; mixed code results |
| 2608.01804 | Aug 2026 | LEAP: iterative GRPO for CUDA kernels | Multi-turn GRPO with rank-based binary reward |
| 2605.07276 | May 2026 | Signal reshaping GRPO for agentic code repair | **Most relevant**: multi-turn instability fix |
| 2605.30478 | May 2026 | Small LM code RL from verification feedback | Small LM (0.6B–1B) GRPO/GSPO comparison |
| 2605.02944 | May 2026 | Pass-rate vs binary reward for code RL | Binary vs partial-credit reward comparison |
| 2603.24202 | Mar 2026 | Scaling RL for code with curricula | **Most relevant**: curriculum scheduling for code |
| 2601.03525 | Jan 2026 | VeRPO: dense rewards for code GRPO | Group-collapse fix for binary reward GRPO |

---

## Overall Assessment

**Strong December 2026 papers on GRPO for code: not found.** Two confirmed 2612 papers (2612.25872 and 2612.05203) touch adjacent areas but don't directly advance GRPO fine-tuning of small code models. This may reflect search-index lag for the last weeks of December 2026. The productive search frontier is Oct–Nov 2026 for GRPO/code, and March–May 2026 for curriculum RL on code.

**Most actionable findings for this project:**
1. **Curriculum**: Use medium-difficulty problems as the core training distribution (2603.24202). Online difficulty estimation adapts better than static labels across cycles (2608.17941, 2605.00433).
2. **Multi-turn instability**: Add process-score weighting (intermediate rewards at test checkpoints) to GRPO Phase 3b if multi-turn repair trajectories destabilize (2605.07276). Turn-level credit assignment is a known fix.
3. **Binary reward collapse**: The all-pass/all-fail group degeneracy (VeRPO, 2601.03525) is mitigated by temperature ≥ 0.7 (enforced) and by `SCALING_FORCE_BOTH=1` which increases diversity of solved problems in SFT data.
4. **Temperature schedule**: Annealing from 1.0 → ~0.6–0.7 over training is empirically validated by multiple papers and aligns with CLAUDE.md guidance.
