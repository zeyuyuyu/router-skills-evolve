"""
Pending queue update — 2026-12-25
Run on A800 when connectivity is restored:
  python /data0/home/zeyuwang/auto_research/pending_queue_update_2026_12_25.py
Appends EXP-228 and EXP-229 to state["queue"] and saves atomically.

A800 offline since 2026-05-14 (day ~225). SSH port 50507 unreachable from remote
execution environment (TCP/connection refused; proxy is HTTPS-only, cannot tunnel SSH).
Queue ~217+ pending (>20 cap → 2 experiments today).
Next target: ICML 2027 (deadline likely late Jan/early Feb 2027, ~3-4 weeks out).
Both experiments are OFFLINE / 0h GPU (paper positioning audits).

Context (2026-12-25):
  AAAI 2027: submitted 2026-08-29 (camera-ready final, v12).
  ICLR 2027: submitted 2026-10-01 (v13, composite ~7.0); decision ~Feb 2027.
  Last queued: EXP-226, EXP-227 on 2026-12-24 (1 day ago).
  Next milestone: ICML 2027 submission (~late Jan/early Feb 2027) — 3-4 weeks out.
  A800 still offline day ~225; all GPU experiments remain blocked.

Hotspot source: WebSearch fallback (A800 hotspot file unavailable — offline).
Top new papers found (Dec 2026 / late 2026):
  arxiv:2601.05110 "GlimpRouter: Efficient Collaborative Inference by Glimpsing One Token"
    — step-level routing: routes each reasoning step to small or large model based on
    per-step difficulty, combined with speculative decoding. Distinct from MERA's task-level
    upfront routing. Must differentiate in §2 for ICML 2027 reviewers familiar with
    step-level and token-level cascading approaches.
  arxiv:2505.21600 "R2R: Efficiently Navigating Divergent Reasoning Paths with
    Small-Large Model Token Routing"
    — token-level routing via confidence gap; similar step/token-level paradigm as
    GlimpRouter. Together with GlimpRouter, defines the "step/token-level routing"
    cluster that MERA's §2 must distinguish from clearly.
  arxiv:2602.00166 "Joint Continual Learning of Local Language Models and Cloud Offloading
    Decisions with Budget Constraints"
    — DA-GRPO: dual-advantage GRPO folding cloud-usage budget into the advantage
    signal itself, training routing and LM jointly without a separate router module.
    Closest published method to MERA's joint SFT+GRPO+router co-training, but uses
    advantage-shaping instead of a learned routing classifier + oracle labels.

NEW EXPERIMENTS TODAY:
  EXP-228 (Priority 8): Step-Level vs Task-Level Routing §2 Differentiation
           §2 Related Work paragraph positioning MERA's task-level routing (single
           upfront decision before generation) against step-level methods (GlimpRouter
           arxiv:2601.05110; R2R arxiv:2505.21600). Key distinction for ICML 2027: MERA's
           router operates on the raw task prompt before any generation begins (latency-free
           routing), while step-level methods interleave routing decisions inside the
           decoding loop, requiring synchronous small-model calls. 0h GPU.

  EXP-229 (Priority 6): DA-GRPO vs MERA Co-Training §2/§3 Positioning
           §2 paragraph + §3 note distinguishing MERA from DA-GRPO (arxiv:2602.00166),
           which embeds budget constraints directly into the GRPO advantage rather than
           training a separate routing module on oracle labels. 0h GPU.

Apply chain before this patch:
    python3 auto_research/pending_queue_update_2026_09_11.py  # EXP-210, EXP-211
    python3 auto_research/pending_queue_update_2026_09_12.py  # EXP-212, EXP-213
    python3 auto_research/pending_queue_update_2026_09_16.py  # EXP-214, EXP-215
    python3 auto_research/pending_queue_update_2026_09_21.py  # EXP-216, EXP-217
    python3 auto_research/pending_queue_update_2026_09_26.py  # EXP-218, EXP-219
    python3 auto_research/pending_queue_update_2026_09_28.py  # EXP-220, EXP-221
    python3 auto_research/pending_queue_update_2026_12_20.py  # EXP-222, EXP-223
    python3 auto_research/pending_queue_update_2026_12_21.py  # EXP-224, EXP-225
    python3 auto_research/pending_queue_update_2026_12_24.py  # EXP-226, EXP-227
    python3 auto_research/pending_queue_update_2026_12_25.py  # EXP-228, EXP-229  <- this file
"""

import json
import os
import shutil
import tempfile

STATE_PATH = "/data0/home/zeyuwang/auto_research/state.json"

NEW_EXPERIMENTS = [
    {
        "id": "EXP-228",
        "priority": 8,
        "title": (
            "Step-Level vs Task-Level Routing §2 Differentiation: GlimpRouter + R2R "
            "vs MERA Upfront Task Routing — ICML 2027 §2 Related Work "
            "(arxiv:2601.05110 + arxiv:2505.21600)"
        ),
        "papers": ["arxiv:2601.05110", "arxiv:2505.21600"],
        "paper_titles": [
            "GlimpRouter: Efficient Collaborative Inference by Glimpsing One Token of Thoughts",
            "R2R: Efficiently Navigating Divergent Reasoning Paths with Small-Large Model Token Routing",
        ],
        "kind": "forgetting_eval",
        "gpu": False,
        "spec": {
            "type": "offline_analysis",
            "data_source": (
                "src/pipeline/train_router_simple.py (task-level TF-IDF routing on raw prompt); "
                "src/pipeline/collect_traces.py (_policy_decision: single route call per task); "
                "results/e2e_4cyc_gpt55/final_ablation_table.md (93.04% routing accuracy); "
                "auto_research/paper/paper.md §2 Related Work (routing section); "
                "arxiv:2601.05110 (GlimpRouter: per-step difficulty routing + speculative decoding); "
                "arxiv:2505.21600 (R2R: confidence-gap token routing between small/large models)"
            ),
            "metric": (
                "Three deliverables for ICML 2027:\n"
                "(A) §2 Related Work paragraph (4-5 sentences) on step/token-level routing:\n"
                "    'GlimpRouter [2601.05110] and R2R [2505.21600] represent a step/token-level "
                "routing paradigm that routes individual generation steps or tokens to small or "
                "large models based on per-step difficulty signals. While step-level methods "
                "achieve strong latency-accuracy tradeoffs within a single generation, they "
                "require synchronous routing decisions interleaved with the decoding loop, "
                "coupling routing latency to inference throughput. MERA adopts a task-level "
                "routing paradigm: a single routing decision is made from the raw task prompt "
                "before any generation begins, so routing adds zero tokens of generation latency "
                "and the router can be trained on oracle solve/fail labels from an external "
                "evaluator (pytest) rather than on within-sequence confidence signals. This "
                "distinction makes MERA complementary to step-level methods: MERA handles the "
                "task-assignment decision, while step-level cascades could be applied within "
                "MERA's small-model generation to further reduce cost.'\n"
                "(B) §4 note (1 sentence) clarifying that MERA's routing accuracy metric is "
                "measured at task granularity (one routing decision per problem), not at "
                "token/step granularity, and comparing to GlimpRouter's reported 97%/12.6% "
                "step-level numbers would require a different evaluation protocol.\n"
                "(C) Bib entries: glimprouter2026 (2601.05110), r2r2025 (2505.21600).\n"
                "(D) Abstract check: replace any 'learned router' or 'adaptive router' "
                "phrasing that could be confused with step-level decoding methods; prefer "
                "'task-level oracle-labeled router' or 'prompt-level routing classifier'."
            ),
        },
        "rationale": (
            "arxiv:2601.05110 (GlimpRouter, Jan 2026) and arxiv:2505.21600 (R2R, May 2025) "
            "define a 'step/token-level routing' cluster that MERA's §2 currently does not "
            "distinguish from. ICML 2027 reviewers familiar with these methods may conflate "
            "MERA's task-level routing with the step-level paradigm, misidentifying AdaptRouter "
            "or GlimpRouter as the natural baseline rather than appreciating the complementary "
            "formulation. The key differentiator is latency profile: step-level routing runs "
            "inside the decoding loop (increases per-token latency); MERA's routing runs once "
            "before generation (adds a TF-IDF lookup, ~0ms vs generation time). Making this "
            "explicit in §2 also opens the §5 future-work direction of combining MERA's "
            "task-level decision with GlimpRouter-style step-level fallback within the small "
            "model. Priority 8 — ICML 2027 deadline ~3-4 weeks away. "
            "Cite: arxiv:2601.05110, arxiv:2505.21600."
        ),
        "venue": "ICML 2027",
        "gpu_hours": 0,
        "created": "2026-12-25",
    },
    {
        "id": "EXP-229",
        "priority": 6,
        "title": (
            "DA-GRPO vs MERA Co-Training §2/§3 Positioning: Budget-Advantage GRPO vs "
            "Oracle-Label Router — ICML 2027 (arxiv:2602.00166)"
        ),
        "papers": ["arxiv:2602.00166"],
        "paper_titles": [
            "Joint Continual Learning of Local Language Models and Cloud Offloading Decisions "
            "with Budget Constraints",
        ],
        "kind": "forgetting_eval",
        "gpu": False,
        "spec": {
            "type": "offline_analysis",
            "data_source": (
                "src/pipeline/grpo_train_simple.py (GRPO with pytest reward, separate from router); "
                "src/pipeline/train_router_simple.py (oracle-label TF-IDF router, trained after GRPO); "
                "CLAUDE.md design decision #2 (Router owns routing; Skills only distill procedure); "
                "CLAUDE.md design decision #8 (rollout temp > 0); "
                "results/e2e_4cyc_gpt55/final_ablation_table.md (four-arm ablation); "
                "auto_research/paper/paper.md §2 Related Work + §3 Method; "
                "arxiv:2602.00166 (DA-GRPO: dual-advantage folding cloud-budget into GRPO advantage)"
            ),
            "metric": (
                "Two deliverables for ICML 2027:\n"
                "(A) §2 Related Work paragraph (3-4 sentences) on DA-GRPO:\n"
                "    '[2602.00166] proposes DA-GRPO, a dual-advantage variant of GRPO that "
                "incorporates cloud API budget constraints directly into the advantage "
                "calculation, training a local LM and an implicit routing policy jointly "
                "without a separate routing module. MERA differs in three key ways: "
                "(1) MERA trains an explicit routing classifier on oracle solve/fail labels "
                "from a pytest evaluator, decoupling routing accuracy measurement from the "
                "RL training signal; (2) MERA additionally evolves a skill distillation "
                "step (SkillBook) that provides procedural context to the small model, "
                "which DA-GRPO omits; and (3) MERA's four-arm ablation (large/skills/router/full) "
                "cleanly isolates the contribution of each component, while DA-GRPO's unified "
                "advantage makes component attribution harder.'\n"
                "(B) §3 design note (1-2 sentences) explaining why MERA separates routing "
                "from the RL training signal:\n"
                "    'Unlike advantage-shaping approaches [2602.00166] that fold cost constraints "
                "into the RL objective, MERA trains its router on oracle correctness labels "
                "obtained from a pytest evaluator after generation. This separation ensures "
                "routing accuracy is measurable as a standalone metric and prevents the "
                "RL gradient from collapsing routing to a degenerate always-large or "
                "always-small policy.'\n"
                "(C) Bib entry: dagrpo2026 (2602.00166)."
            ),
        },
        "rationale": (
            "arxiv:2602.00166 (DA-GRPO, Feb 2026) is the closest published competitor to "
            "MERA's joint co-training paradigm: it trains local LM improvement and routing "
            "jointly using GRPO, targeting cloud API cost reduction — the same high-level goal "
            "as MERA. However, it embeds cost into the advantage signal rather than training "
            "a separate routing module on oracle labels, and it has no skill distillation step. "
            "This distinction matters for ICML 2027 positioning because MERA's four-arm ablation "
            "cleanly measures skill, router, and LM contributions independently — a key "
            "differentiator from unified-objective methods like DA-GRPO. The §2 paragraph and "
            "§3 design note also anticipate the reviewer question 'why not just use DA-GRPO?' "
            "with a substantive answer (oracle labels vs. advantage shaping; measurable routing "
            "accuracy; skill distillation component). Priority 6 — complementary to EXP-228, "
            "lower urgency since the distinction is less likely to confuse reviewers. "
            "Cite: arxiv:2602.00166."
        ),
        "venue": "ICML 2027",
        "gpu_hours": 0,
        "created": "2026-12-25",
    },
]


def main():
    if not os.path.exists(STATE_PATH):
        raise FileNotFoundError(f"state.json not found at {STATE_PATH}")

    with open(STATE_PATH) as f:
        state = json.load(f)

    existing_ids = {e["id"] for e in state.get("queue", [])}
    existing_ids |= {e["id"] for e in state.get("history", [])}

    added = []
    for exp in NEW_EXPERIMENTS:
        if exp["id"] in existing_ids:
            print(f"  SKIP {exp['id']} — already in queue or history")
            continue
        state["queue"].append(exp)
        added.append(exp["id"])
        print(f"  ADDED {exp['id']} (priority {exp['priority']}): {exp['title'][:70]}...")

    # Atomic save
    dir_ = os.path.dirname(STATE_PATH)
    fd, tmp = tempfile.mkstemp(dir=dir_, suffix=".json.tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(state, f, indent=2)
        shutil.move(tmp, STATE_PATH)
    except Exception:
        os.unlink(tmp)
        raise

    print(f"\nDone. Added {len(added)} experiments: {added}")


if __name__ == "__main__":
    main()
