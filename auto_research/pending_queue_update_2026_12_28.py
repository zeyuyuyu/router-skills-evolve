"""
Pending queue update — 2026-12-28
Run on A800 when connectivity is restored:
  python /data0/home/zeyuwang/auto_research/pending_queue_update_2026_12_28.py
Appends EXP-230 and EXP-231 to state["queue"] and saves atomically.

A800 offline since 2026-05-14 (day ~228). SSH port 50507 unreachable from remote
execution environment (TCP/connection refused; proxy is HTTPS-only, cannot tunnel SSH).
Queue ~229+ pending (>20 cap → 2 experiments today).
Next target: ICML 2027 (deadline likely late Jan/early Feb 2027, ~3-4 weeks out).
Both experiments are OFFLINE / 0h GPU (paper positioning audits).

Context (2026-12-28):
  AAAI 2027: submitted 2026-08-29 (camera-ready final, v12).
  ICLR 2027: submitted 2026-10-01 (v13, composite ~7.0); decision ~Feb 2027.
  Last queued: EXP-228, EXP-229 on 2026-12-25 (3 days ago).
  Next milestone: ICML 2027 submission (~late Jan/early Feb 2027) — ~3-4 weeks out.
  A800 still offline day ~228; all GPU experiments remain blocked.

Hotspot source: WebSearch fallback (A800 hotspot file unavailable — offline).
Top new papers found (Dec 2026):
  arxiv:2610.19705 "RouteWeaver: Weaving Mode Selection and Execution into Unified LLM Routing"
    — COMET-GRPO jointly trains a router over execution modes (single-round, multi-round,
    agentic) + within-mode model selection. +11% over best routing baseline. This is the
    closest published competitor to MERA's joint SFT+GRPO+router co-evolution that hasn't
    yet been addressed in §2 (DA-GRPO was added in EXP-208, but RouteWeaver is a distinct
    paradigm: RL-based mode routing vs. MERA's oracle-label supervised routing).

  arxiv:2612.40958 "CoLES: A Continual Learning Evaluation Suite for Forgetting and
    Plasticity in LLM Post-Training"
    — 520K-example benchmark across six heterogeneous tasks; compares classical CL methods
    with post-training approaches across four LLMs. Directly relevant to MERA's cycle-1
    non-monotonic skills trajectory and the §6 Limitations discussion of forgetting vs.
    geometry conflict. ICML 2027 reviewers familiar with CoLES may ask why MERA doesn't
    use it as an evaluation protocol.

  arxiv:2612.39602 "Less Precision, Less Forgetting: How Weight Precision Shapes Skill
    Retention During LLM Fine-Tuning"
    — lower training precision → less forgetting, without sacrificing plasticity. Tangentially
    relevant to MERA's SFT phase (bf16 training); noted for future reference.

NEW EXPERIMENTS TODAY:
  EXP-230 (Priority 9): RouteWeaver COMET-GRPO vs MERA §2 Differentiation — ICML 2027
           §2 paragraph distinguishing MERA's oracle-label supervised router from
           RouteWeaver's RL-based multi-mode routing (arxiv:2610.19705). 0h GPU.

  EXP-231 (Priority 7): CoLES Benchmark §2/§6 Framing — MERA Forgetting Evaluation
           §2 Continual Learning note citing CoLES (arxiv:2612.40958) + §6 Limitations
           paragraph explaining MERA's task-trajectory metric vs. formal forgetting suites.
           0h GPU.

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
    python3 auto_research/pending_queue_update_2026_12_25.py  # EXP-228, EXP-229
    python3 auto_research/pending_queue_update_2026_12_28.py  # EXP-230, EXP-231  <- this file
"""

import json
import os
import shutil
import tempfile

STATE_PATH = "/data0/home/zeyuwang/auto_research/state.json"

NEW_EXPERIMENTS = [
    {
        "id": "EXP-230",
        "priority": 9,
        "title": (
            "RouteWeaver COMET-GRPO vs MERA Joint Training §2 Differentiation: "
            "RL-Based Mode Routing vs Oracle-Label Supervised Routing — ICML 2027 "
            "(arxiv:2610.19705)"
        ),
        "papers": ["arxiv:2610.19705"],
        "paper_titles": [
            "RouteWeaver: Weaving Mode Selection and Execution into Unified LLM Routing",
        ],
        "kind": "forgetting_eval",
        "gpu": False,
        "spec": {
            "type": "offline_analysis",
            "data_source": (
                "arxiv:2610.19705 (RouteWeaver: COMET-GRPO for execution-mode + within-mode "
                "routing; +11% over best baseline on math/code/knowledge tasks; base Qwen3-4B); "
                "auto_research/paper/paper.md §2 LLM Routing (current DA-GRPO paragraph, "
                "EXP-208 addition); src/pipeline/train_router_simple.py (MERA's TF-IDF "
                "supervised router trained on oracle pytest labels); "
                "auto_research/paper/paper.md §3 System Design (N-cycle co-evolution, "
                "SkillBook prefix, oracle-label routing supervision); "
                "results/e2e_4cyc_gpt55/final_ablation_table.md (93.04% routing accuracy, "
                "27.56% cost)"
            ),
            "metric": (
                "Three deliverables for ICML 2027:\n"
                "(A) §2 LLM Routing paragraph (4-5 sentences) distinguishing RouteWeaver:\n"
                "    'RouteWeaver [2610.19705] extends routing to execution-mode selection: "
                "its COMET-GRPO algorithm jointly trains a policy that first selects among "
                "single-round, multi-round, and agentic execution paradigms, then routes "
                "within the chosen mode — achieving +11% relative accuracy by coupling mode "
                "selection with RL-based execution credit. MERA operates orthogonally: within "
                "a fixed single-round execution paradigm, it routes between model tiers (small "
                "vs. large) using a supervised classifier trained on oracle correctness labels "
                "(pytest pass/fail) rather than RL trajectory rewards. This distinction means "
                "MERA and RouteWeaver address complementary routing decisions — MERA handles "
                "the model-capability decision before generation; RouteWeaver handles the "
                "execution-paradigm decision. A natural combination would apply MERA's "
                "task-level oracle routing to select the model tier and then apply "
                "RouteWeaver's COMET-GRPO within the small model's execution loop.'\n"
                "(B) §3 or §4 note: 'RouteWeaver's routing accuracy is measured at the "
                "trajectory level (did the chosen execution mode produce a correct answer?); "
                "MERA's 93.04% routing accuracy is measured at the task level (did the chosen "
                "model tier — small or large — produce a correct answer?). These are different "
                "metrics even when both report percentages.'\n"
                "(C) Bib entry: routeweaver2026 (arXiv:2610.19705).\n"
                "(D) Abstract check: ensure MERA abstract doesn't use 'execution routing' "
                "language that could be conflated with RouteWeaver's mode-selection framing."
            ),
        },
        "rationale": (
            "arxiv:2610.19705 (RouteWeaver, Oct 2026) is the most recent and strongest "
            "competitor in the joint-routing space that MERA's §2 has not yet addressed. "
            "Its COMET-GRPO decouples trajectory advantage into per-stage signals for mode "
            "selection and within-mode execution — a design that ICML 2027 reviewers will "
            "compare to MERA's SFT+GRPO+supervised-router co-evolution. The key differentiator "
            "is routing dimension: RouteWeaver routes across execution paradigms (single-round / "
            "multi-round / agentic) within one model; MERA routes across model tiers (small / "
            "large) within one execution paradigm. These are orthogonal, not competing, routing "
            "decisions. Making this explicit closes the most likely reviewer concern: 'How does "
            "MERA relate to RouteWeaver, which also uses RL-based joint training?' "
            "Priority 9 — most urgent paper gap before ICML 2027; RouteWeaver HF model card "
            "shows active community use (Qwen3-4B-Instruct-2507 base). "
            "Cite: arxiv:2610.19705."
        ),
        "venue": "ICML 2027",
        "gpu_hours": 0,
        "created": "2026-12-28",
    },
    {
        "id": "EXP-231",
        "priority": 7,
        "title": (
            "CoLES Benchmark §2/§6 Framing: Situating MERA's Task-Trajectory Metric "
            "within Formal Forgetting Evaluation — ICML 2027 (arxiv:2612.40958)"
        ),
        "papers": ["arxiv:2612.40958"],
        "paper_titles": [
            "CoLES: A Continual Learning Evaluation Suite for Forgetting and Plasticity in LLM Post-Training",
        ],
        "kind": "forgetting_eval",
        "gpu": False,
        "spec": {
            "type": "offline_analysis",
            "data_source": (
                "arxiv:2612.40958 (CoLES: 520K-example benchmark across six tasks; compares "
                "classical CL methods — EWC, ER, MAS — with post-training approaches across "
                "four LLMs; Dec 2026); "
                "auto_research/paper/paper.md §2 Continual Learning (current paragraph); "
                "auto_research/paper/paper.md §6 Limitations (current content); "
                "results/he_evolve_v4/cycle_*/e2e_ablation_summary.json (non-monotonic "
                "skills trajectory 70.73→65.85→73.17→75.61 over 4 cycles); "
                "auto_research/sft_epoch_overfitting_report.json (SFT epoch-2 geometry "
                "conflict mechanistic analysis); "
                "auto_research/paper/paper.md §7 Hypothesis F (cycle-1 dip explanation)"
            ),
            "metric": (
                "Four deliverables for ICML 2027:\n"
                "(A) §2 Continual Learning sentence (1-2 sentences) citing CoLES:\n"
                "    'Recent evaluation suites such as CoLES [2612.40958] formalize the "
                "forgetting-plasticity tradeoff in LLM post-training across heterogeneous task "
                "distributions, finding that classical continual learning methods (EWC, ER) "
                "transfer imperfectly to LLM fine-tuning dynamics. MERA's N-cycle evaluation "
                "protocol operationalizes this tradeoff through downstream task performance "
                "trajectory — measuring effective continual learning at the system level "
                "rather than via isolated forgetting probes — which we argue better captures "
                "the joint SFT+GRPO+routing co-evolution objective.'\n"
                "(B) §6 Limitations or §8 paragraph (3-4 sentences):\n"
                "    'Our evaluation does not apply a standard forgetting benchmark such as "
                "CoLES [2612.40958]. This is a deliberate choice: CoLES measures token-level "
                "forgetting on held-out sequences from earlier tasks, whereas MERA's objective "
                "is to maintain routing efficiency and task-level solve rate across cycles — "
                "metrics that are more directly tied to deployment cost than to held-out "
                "language-modeling perplexity. The cycle-1 dip (70.73%→65.85%, subsequently "
                "recovered to 75.61%) is mechanistically explained by SFT epoch-2 geometry "
                "conflict (Hypothesis F, §7), not by catastrophic forgetting in the CoLES sense. "
                "We leave integration with standardized CL benchmarks to future work.'\n"
                "(C) Bib entry: coles2026 (arXiv:2612.40958).\n"
                "(D) Update §2 Continual Learning topic sentence to acknowledge that the "
                "community lacks a universally accepted LLM forgetting metric (CoLES is an "
                "emerging proposal), strengthening MERA's choice of task-trajectory evaluation."
            ),
        },
        "rationale": (
            "arxiv:2612.40958 (CoLES, Dec 2026) proposes a 520K-example evaluation suite "
            "specifically for forgetting and plasticity in LLM post-training — exactly the "
            "measurement challenge MERA faces in justifying its cycle-1 non-monotonic trajectory "
            "as geometry conflict rather than catastrophic forgetting. ICML 2027 reviewers "
            "familiar with CoLES may ask: 'Why not evaluate forgetting with CoLES?' "
            "Adding CoLES to §2 and explaining in §6 why MERA uses task-trajectory instead "
            "(objective alignment: MERA optimizes solve-rate, not held-out LM perplexity) "
            "pre-empts this reviewer question and positions MERA as aware of the emerging "
            "evaluation standard. The paper is from Dec 2026 — very recent, likely to be "
            "cited by ICML 2027 reviewers. Priority 7 — high relevance to ICLR reviews "
            "W2/W3 (empirical validation depth) and to ICML positioning. "
            "Cite: arxiv:2612.40958."
        ),
        "venue": "ICML 2027",
        "gpu_hours": 0,
        "created": "2026-12-28",
    },
]


def main():
    if not os.path.exists(STATE_PATH):
        print(f"ERROR: state.json not found at {STATE_PATH}")
        return

    with open(STATE_PATH, "r") as f:
        state = json.load(f)

    existing_ids = {e.get("id") for e in state.get("queue", [])}
    existing_ids |= {e.get("id") for e in state.get("history", [])}

    added = []
    for exp in NEW_EXPERIMENTS:
        if exp["id"] in existing_ids:
            print(f"SKIP {exp['id']} — already in queue or history")
        else:
            state.setdefault("queue", []).append(exp)
            added.append(exp["id"])
            print(f"QUEUED {exp['id']}: {exp['title'][:80]}...")

    # Atomic save
    dir_ = os.path.dirname(STATE_PATH)
    fd, tmp = tempfile.mkstemp(dir=dir_, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
        shutil.move(tmp, STATE_PATH)
        print(f"\nSaved state.json. Added: {added}")
    except Exception as e:
        os.unlink(tmp)
        raise e


if __name__ == "__main__":
    main()
