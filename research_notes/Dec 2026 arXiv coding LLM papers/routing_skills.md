# December 2026 arXiv Papers: LLM Routing & Skill/Procedure Distillation

> Scope: cs.LG / cs.CL / cs.AI papers submitted December 2026 (arxiv IDs 2612.xxxxx)
> targeting cost-efficient routing between small/large models and skill/procedure
> distillation from large-model traces.

---

## Key Question 1: Dec 2026 papers on cost-efficient routing between LLMs of different sizes

### Takeaway
Multiple December 2026 papers tackle small-to-large routing with new angles: a
value-of-information "probe" action (GLANCE, 2612.21516), a formal taxonomy of
cost-aware objectives (2612.07500), and a critique showing that text-based learned
routers fail to generalise to held-out tasks (2612.26120).

### Cited Findings
- **GLANCE (2612.21516)** extends the binary escalate/keep decision with a third action:
  probe the large model at a cost and decide afterwards. With Qwen2.5-3B + 14B at half
  the total cost of always escalating, it reports accuracy 77.3 vs 75.9 for a gain-only
  router across four benchmarks. — [arxiv.org/abs/2612.21516](https://arxiv.org/abs/2612.21516)
- GLANCE also cuts AlpacaEval 2 post-escalation regressions (cases where the large model
  *hurts* quality) from 13.8 % to 10.4 %. — [arxiv.org/abs/2612.21516](https://arxiv.org/abs/2612.21516)
- An oracle value-of-information version reaches 78.4, so the learned estimator captures
  roughly half of the theoretically available gain. — [arxiv.org/abs/2612.21516](https://arxiv.org/abs/2612.21516)
- **"Why LLM Routing Is Hard" (2612.26120)** shows that *none* of four text-based
  TF-IDF routers outperforms static model selection on 58 held-out tasks, despite
  positive gains on the same tasks they were trained on. — [arxiv.org/abs/2612.26120](https://arxiv.org/abs/2612.26120)
- The same paper exposes a measurement artefact: two *identical* models with 50 %
  per-task success, evaluated independently 10 times each, generate 8.81 percentage
  points of *apparent* routing gain from variance alone. — [arxiv.org/abs/2612.26120](https://arxiv.org/abs/2612.26120)
- Failure modes are unresolved: the authors cannot determine whether generalisation
  failures reflect insufficient training data, missing context, or inadequate
  representations. — [arxiv.org/abs/2612.26120](https://arxiv.org/abs/2612.26120)
- **"Three Types of Cost-Aware LLM Routing" (2612.07500)** taxonomises routing into
  three economic types (including marginal-cost routing MCR and individual-cost routing
  ICR), derives their mathematical relationships and equivalence conditions, and
  benchmarks eight learned routers; the SaveRouter method achieves both the lowest PIR
  (0.1015) and highest nAUC (0.6037). — [arxiv.org/pdf/2612.07500](https://arxiv.org/pdf/2612.07500)
- **"Trajectory-Cost Optimization for Multi-Stage LLM Routing" (2612.02027)** introduces
  BABR, a framework that minimises expected trajectory cost over acyclic model graphs
  under joint coverage and selective-risk constraints; it claims to be the first to
  combine trajectory-cost optimisation with finite-sample deployment guarantees. —
  [arxiv.org/abs/2612.02027](https://arxiv.org/abs/2612.02027)
- **"From Intervention to Skill" (2612.05100)** achieves routing as a side-effect of
  skill accumulation: as the small model's reusable skill library grows, the large model
  is called less often; task-quality gains over SkillGen reach 27.1 score points and
  weighted token usage drops by up to 63.2 % on ALFWorld/WebShop/ScienceWorld. —
  [arxiv.org/abs/2612.05100](https://arxiv.org/abs/2612.05100)

### Inferences
- The generalisation failure documented in 2612.26120 is a direct risk for the system's
  TF-IDF router: gains measured on the training cycle's tasks may not persist when new
  task types appear in later cycles.
- GLANCE's probe action (2612.21516) requires a cost model for the large model's probe
  output — feasible in a closed-loop system where both models are served locally, but
  less so for API-only large models.
- 2612.26120's measurement artefact warning (8.81 pp phantom gain) means router
  evaluations should use multiple independent runs per task; the current run-both oracle
  baseline (single attempt) may overestimate apparent routing gains.

### Gaps
- No December 2026 paper specifically compares TF-IDF + logistic regression routers to
  neural/embedding routers on a *coding* benchmark; 2612.26120 uses SWE-bench-style
  issue descriptions and SuperGPQA, not HumanEval.
- Full experimental tables for 2612.07500 and 2612.02027 were not accessible (arxiv.org
  blocked in this session); claims rely on abstract and search-result snippets.

---

## Key Question 2: Papers on training routers with RL/online signals vs. offline oracle labels

### Takeaway
No December 2026 paper focuses specifically on RL-based routing with online signals vs.
offline oracle labels. The closest December 2026 paper is 2612.05100 (I2S), which
updates routing implicitly by accumulating skills from online interactions. The RL
routing literature (EntroRouter 2606.29424, RLCascadeRouter 2608.15817, ReCal
2606.12479) is concentrated in mid-2026 and not December 2026.

### Cited Findings
- **EntroRouter (2606.29424, June 2026)** trains a Qwen3-4B router backbone with SFT
  then GRPO, using entropy-based reward to regularise routing confidence — directly
  analogous to the system's SFT→GRPO pipeline applied to the router itself. —
  [arxiv.org/html/2606.29424v1](https://arxiv.org/html/2606.29424v1)
- **RLCascadeRouter (2608.15817, August 2026)** learns stop/model-selection decisions
  from trajectory-level performance-cost feedback without a separate quality estimator,
  removing the need for offline oracle labels entirely. —
  [arxiv.org/html/2608.15817](https://arxiv.org/html/2608.15817)
- **ReCal (2606.12479, June 2026)** proposes reward calibration for RL-based routing,
  reporting improvements in training stability. —
  [arxiv.org/html/2606.12479v1](https://arxiv.org/html/2606.12479v1)
- **Reward-Based Online LLM Routing via NeuralUCB (2603.30035, March 2026)** implements
  a bandit (NeuralUCB) routing policy that uses per-request reward signals in a simulated
  online setting, reporting lower cost than max-quality routing with competitive reward on
  RouterBench. — [arxiv.org/abs/2603.30035](https://arxiv.org/abs/2603.30035)
- In I2S (2612.05100), the large model is called only on confidence failure or execution
  error; there is no explicit RL loop on the routing signal — the routing policy is
  hardcoded (threshold) and the online benefit comes from the skill library growing. —
  [arxiv.org/abs/2612.05100](https://arxiv.org/abs/2612.05100)

### Inferences
- The RL routing work (EnrtoRouter, RLCascadeRouter) suggests the system could replace
  its offline oracle-label TF-IDF router with an online RL router at the cost of
  needing trajectory-level rewards; the current GRPO phase already produces per-task
  rewards that could be repurposed.
- Given 2612.26120's finding that text-based routers fail to generalise, an RL
  signal rooted in actual execution outcome (pass@1) may be more robust than TF-IDF
  features trained on static oracle labels.

### Gaps
- No December 2026 paper specifically compares offline oracle-label SFT routing vs.
  online RL routing on the same coding benchmark; this remains an open question for
  the system's router design.

---

## Key Question 3: Papers on prompt-based procedure/skill injection for smaller models (SkillBook-style)

### Takeaway
Two December 2026 papers (2612.05100 and 2612.09352) directly address building reusable
skills from traces and injecting them into small models. 2612.05100 (I2S) is the
closest match to the system's SkillBook design; 2612.09352 (B-Skill) adds a Bayesian
RL training stage so the skill generator is aware of which model will consume the skill.

### Cited Findings
- **I2S (2612.05100)**: The key mechanism is converting each large-model intervention
  into a procedural skill (a reusable action template) that the small model carries
  into future tasks; the small model runs the skill as a prompt prefix. Skills accumulate
  across tasks, and the system measures both quality and large-model involvement per
  task. — [arxiv.org/abs/2612.05100](https://arxiv.org/abs/2612.05100); code:
  [github.com/ModalityDance/I2S](https://github.com/ModalityDance/I2S)
- I2S reports: compared with SkillGen baseline, +27.1 task-quality score points and up
  to -63.2 % weighted token usage across three benchmarks (ALFWorld, WebShop,
  ScienceWorld) with Qwen3-8B + Qwen3-32B. — [arxiv.org/abs/2612.05100](https://arxiv.org/abs/2612.05100)
- **B-Skill (2612.09352, accepted AAAI-27)**: A model is SFT-trained then RL-tuned to
  write or revise agent skills using a Bayesian posterior preference signal that rewards
  skills which improve a *specific agent's* downstream behavior. The skill-generating
  model is 7B; the agent that consumes skills is frozen. — [arxiv.org/abs/2612.09352](https://arxiv.org/abs/2612.09352);
  code: [github.com/ViviqwerAsd/B-Skill](https://github.com/ViviqwerAsd/B-Skill)
- B-Skill's core motivation: "a skill's usefulness depends on which model follows it,"
  justifying model-specific skill generation rather than model-agnostic procedure
  distillation. — [arxiv.org/abs/2612.09352](https://arxiv.org/abs/2612.09352)
- **CompactSkills (2612.07134)** compresses natural-language skill text into fixed-length
  steering vectors, so the skill does not occupy the context window at inference time;
  this is an alternative to the prompt-prefix approach used in SkillBook. —
  [arxiv.org/html/2612.07134](https://arxiv.org/html/2612.07134)
- **"Reason Wide, Not Deep" (2608.07885, August 2026)** shows that a markdown skill
  appended to a frozen non-reasoning model's system prompt can recover much of a
  reasoning model's advantage while cutting output tokens; the skill prefix is fully
  cacheable. — [arxiv.org/html/2608.07885](https://arxiv.org/html/2608.07885)
- **SKILL-DISCO (2606.26669, June 2026)** turns successful agent trajectories into an
  executable intermediate program and groups shared control-flow fragments; a small model
  reaches 98.5 % on ALFWorld when given a GPT-4o-induced skill library. —
  [arxiv.org/pdf/2606.26669v1](https://arxiv.org/pdf/2606.26669v1)

### Inferences
- I2S (2612.05100) is the closest analogue to the system: it uses a confidence-based
  trigger (not a learned router), accumulates skills from interventions, and measures
  the trade-off between quality and large-model cost — the same co-evolution goal as
  the router-skills-evolve pipeline.
- The system's current design distils a single global "coding" skill per cycle; both
  I2S and B-Skill suggest fine-grained per-task-type or model-aware skill variants
  could improve the small model's performance without breaking the single-skill routing
  invariant (see CLAUDE.md §Design decision 1).
- B-Skill's finding that skills must be tailored to the consuming model aligns with the
  SkillBook's canonical roles ("small"/"large") and supports retaining model-specific
  skill stats.

### Gaps
- Neither I2S nor B-Skill is evaluated on HumanEval or coding-specific benchmarks;
  their skills are task-action templates for environment-interaction agents, not
  procedure-prefix prompts for code generation tasks.
- Full benchmark numbers for B-Skill (AAAI-27 paper, 2612.09352) were not accessible
  in this session.

---

## Key Question 4: Dec 2026 papers on speculative decoding, cascading, or adaptive compute allocation

### Takeaway
No December 2026 paper focuses specifically on speculative decoding for cost-efficient
LLM serving. The November 2026 timeout-cascade paper (2611.24324) is the nearest
coding-domain result. The December routing papers (above) treat cascading as a
sequential-call strategy rather than draft-verify parallelism.

### Cited Findings
- **Timeout Cascades for Coding Agents (2611.24324, November 2026)**: a simple
  timeout-based cascade cuts GPU-hour cost by 16.4 %, close to an oracle router's
  17.9 %, on a code-generation benchmark. — [arxiv.org/html/2611.24324v1](https://arxiv.org/html/2611.24324v1)
- **RLM-Cascade (2606.22840, June 2026)**: response-level speculative decoding applied
  to a Claude Code workload achieves 88.8 % draft-use rate and 45.8 % cost reduction
  vs. always-Opus. — [arxiv.org/abs/2606.22840](https://arxiv.org/abs/2606.22840)
- The 2026 routing/cascading survey (2603.04445) explicitly distinguishes routing
  (single-model selection) from cascading (sequential escalation) from speculative
  decoding (parallel draft-verify); it notes current cascades focus on cost reduction,
  and speculative decoding still calls the large model on every input. —
  [arxiv.org/html/2603.04445v2](https://arxiv.org/html/2603.04445v2)

### Inferences
- Speculative decoding is architecturally incompatible with the system's current setup
  where the large model is a remote API (gpt-5.5), since speculative decoding requires
  shared vocabulary and in-process verification.
- Cascading (sequential small→large escalation) is the system's actual strategy; the
  timeout-cascade result (2611.24324) is a useful reference point showing even a
  time-based proxy for quality nearly matches oracle routing cost savings.

### Gaps
- No December 2026 paper specifically on speculative decoding for heterogeneous
  (API + local) model pairs was found.
- The closest December 2026 work on adaptive compute is I2S (2612.05100), but it
  measures token usage rather than GPU-hours or API cost.

---

## Summary: Strongest 3 December 2026 Papers for This System

| # | arXiv ID | Title | Relevance |
|---|---|---|---|
| 1 | **2612.05100** | From Intervention to Skill: Evolving Small–large Language Model Collaboration | Directly replicates the system's core loop (routing trigger → large model → skill distillation → small model reuse); quantifies the routing/quality trade-off |
| 2 | **2612.21516** | When Is It Worth Asking the Large Model? Value-of-Information Routing for LLM Cascades | Extends binary oracle-label routing with a principled VoI probe action; shows current routing misses 50 % of gain ceiling |
| 3 | **2612.26120** | Why LLM Routing Is Hard | Critical finding: TF-IDF text routers fail on held-out tasks; directly challenges the system's TF-IDF router generalisation assumption |
