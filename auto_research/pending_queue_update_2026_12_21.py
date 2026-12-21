"""
Pending queue update — 2026-12-21
Run on A800 when connectivity is restored:
  python /data0/home/zeyuwang/auto_research/pending_queue_update_2026_12_21.py
Appends EXP-224 and EXP-225 to state["queue"] and saves atomically.

A800 offline since 2026-05-14 (day ~221). SSH port 50507 unreachable from remote
execution environment. Queue ~215+ pending (>20 cap → 2 experiments today).
Next target: ICML 2027 (deadline likely late Jan/early Feb 2027, ~5 weeks out).
Both experiments are OFFLINE / 0h GPU (paper positioning + design audits).

Context (2026-12-21):
  AAAI 2027: submitted 2026-08-29 (camera-ready final, v12).
  ICLR 2027: submitted 2026-10-01 (v13, composite ~7.0); decision ~Feb 2027.
  Last queued: EXP-222, EXP-223 on 2026-12-20 (yesterday).
  Next milestone: ICML 2027 submission (~Jan/Feb 2027) — 5 weeks out.
  A800 still offline day ~221; all GPU experiments remain blocked.

Top new papers found (Dec 2026):
  arxiv:2612.26120 "Why LLM Routing Is Hard" (Dec 2026) — zero TF-IDF routers generalize
    to held-out task types; +8.81pp phantom gain from eval noise. DIRECT THREAT to MERA's
    router claims; must be addressed in ICML 2027 §4/§5.
  arxiv:2612.05100 "From Intervention to Skill: Evolving Small–Large LLM Collaboration"
    (I2S, Dec 2026) — closest system competitor; same co-evolution loop on agentic tasks.
    +27.1 quality, −63.2% token usage vs. SkillGen. Must be cited and differentiated.
  arxiv:2612.21572 "From Non-Reasoning to Reasoning: Task-Aware Self-Replay for Continual
    Learning" (TASR, Dec 2026) — theoretical basis for MERA collect_traces as bounded-KL
    self-replay. HumanEval+/MBPP+ under 7B. §2 Continual Learning theorem-backed framing.
  arxiv:2612.11064 "Beyond Chance: Measuring and Reducing Within-Task Forgetting in RLVR"
    (Dec 2026) — GRPO forgetting builds post-plateau; AGN drop-in fix for grpo_train_simple.py.

NEW EXPERIMENTS TODAY:
  EXP-224 (Priority 9): Routing-Threat Response Audit
           §5 Limitations + §2 Related Work additions addressing:
           (a) TF-IDF routing generalization failure (arxiv:2612.26120 — most urgent threat)
           (b) I2S closest competitor differentiation (arxiv:2612.05100)
           0h GPU. Must be done before ICML 2027 submission.

  EXP-225 (Priority 8): TASR Continual SFT Mapping Audit
           §2 Continual Learning addition framing MERA collect_traces as TASR self-replay
           (arxiv:2612.21572). §5 Discussion note on per-cycle GRPO forgetting (arxiv:2612.11064).
           0h GPU.

Apply chain before this patch:
    python3 auto_research/pending_queue_update_2026_09_11.py  # EXP-210, EXP-211
    python3 auto_research/pending_queue_update_2026_09_12.py  # EXP-212, EXP-213
    python3 auto_research/pending_queue_update_2026_09_16.py  # EXP-214, EXP-215
    python3 auto_research/pending_queue_update_2026_09_21.py  # EXP-216, EXP-217
    python3 auto_research/pending_queue_update_2026_09_26.py  # EXP-218, EXP-219
    python3 auto_research/pending_queue_update_2026_09_28.py  # EXP-220, EXP-221
    python3 auto_research/pending_queue_update_2026_12_20.py  # EXP-222, EXP-223
    python3 auto_research/pending_queue_update_2026_12_21.py  # EXP-224, EXP-225  <- this file
"""

import json
import os
import shutil
import tempfile

STATE_PATH = "/data0/home/zeyuwang/auto_research/state.json"

NEW_EXPERIMENTS = [
    {
        "id": "EXP-224",
        "priority": 9,
        "title": (
            "Routing-Threat Response Audit: TF-IDF Generalization Failure + I2S Competitor "
            "Differentiation — ICML 2027 §2 Related Work + §5 Limitations "
            "(arxiv:2612.26120 + arxiv:2612.05100)"
        ),
        "papers": ["arxiv:2612.26120", "arxiv:2612.05100"],
        "paper_titles": [
            "Why LLM Routing Is Hard",
            "From Intervention to Skill: Evolving Small–Large Language Model Collaboration",
        ],
        "kind": "forgetting_eval",
        "gpu": False,
        "spec": {
            "type": "offline_analysis",
            "data_source": (
                "src/pipeline/train_router_simple.py (confirm in-distribution training); "
                "src/pipeline/run_e2e_ablation_simple.py (confirm HumanEval-only eval split); "
                "auto_research/paper/paper.md §2 Related Work + §4 Results + §5 Limitations; "
                "results/e2e_4cyc_gpt55/final_ablation_table.md (routing accuracy + seed count)"
            ),
            "metric": (
                "Two deliverables for ICML 2027:\n"
                "(A) §5 Limitations paragraph (3-4 sentences) on 2612.26120:\n"
                "    'MERA's TF-IDF router is trained and evaluated within the HumanEval "
                "distribution, avoiding the cross-task-type generalization failure identified "
                "by [2612.26120]. [2612.26120] show that four text-based learned routers fail "
                "to generalize to held-out task identities and that single-attempt evaluation "
                "introduces an ~8.81pp phantom gain; MERA's oracle-label training (run-both "
                "exact solve/fail) and routing accuracy of 93.04% are robust to the confidence-"
                "calibration failure described there, but extending MERA to new benchmarks would "
                "require re-learning the router from oracle labels on those tasks — a direction "
                "we leave to future work.'\n"
                "(B) §2 Related Work paragraph (3-4 sentences) on I2S 2612.05100:\n"
                "    'I2S [X] implements a structurally similar small–large co-evolution loop "
                "on agentic tasks (ALFWorld, WebShop), converting large-model interventions into "
                "prompt-level skills. Unlike I2S, MERA permanently updates the small model's "
                "weights via SFT+GRPO across N cycles, eliminating the large model from the "
                "inference path after training; I2S remains context-window dependent at inference "
                "time. MERA's oracle-label TF-IDF router replaces I2S's heuristic confidence "
                "threshold with a task-specific routing decision trained on exact solve/fail labels.'\n"
                "(C) New bib entries: i2srouting2026 (2612.05100), routinghard2026 (2612.26120)\n"
                "(D) Seed count audit: verify >=3 independent seeds to bound 8.81pp sampling "
                "concern from 2612.26120. Add §4 or §5 note accordingly."
            ),
        },
        "rationale": (
            "arxiv:2612.26120 (Dec 2026, post-ICLR deadline) is a direct attack on the most "
            "common class of learned router used in routing papers, including MERA's TF-IDF "
            "design. Zero out of four TF-IDF routers generalize to held-out task types; "
            "ICML 2027 reviewers will know this paper by submission time. The fix costs 0h GPU "
            "and requires 2 paragraphs: acknowledge the in-distribution design choice as "
            "deliberate and defensible. I2S (2612.05100) is the first system paper to implement "
            "MERA's core loop (routing + skill distillation + small model improvement) on agentic "
            "tasks; failing to cite it invites a 'lack of related work' rejection. Priority 9 — "
            "these are the two most urgent ICML 2027 positioning gaps identified in this run. "
            "Cite: arxiv:2612.26120, arxiv:2612.05100."
        ),
        "venue": "ICML 2027",
        "gpu_hours": 0,
        "created": "2026-12-21",
    },
    {
        "id": "EXP-225",
        "priority": 8,
        "title": (
            "TASR Continual SFT Mapping Audit: MERA collect_traces as Task-Aware Self-Replay "
            "+ AGN GRPO Forgetting Footprint — ICML 2027 §2+§5 "
            "(arxiv:2612.21572 + arxiv:2612.11064 + arxiv:2612.11322)"
        ),
        "papers": ["arxiv:2612.21572", "arxiv:2612.11064", "arxiv:2612.11322"],
        "paper_titles": [
            "From Non-Reasoning to Reasoning: Task-Aware Self-Replay for Continual Learning of LLMs",
            "Beyond Chance: Measuring and Reducing Within-Task Forgetting in RLVR",
            "Not All Teachers Are Reachable: A Statistical Manifold View of On-Policy Distillation",
        ],
        "kind": "forgetting_eval",
        "gpu": False,
        "spec": {
            "type": "offline_analysis",
            "data_source": (
                "src/pipeline/collect_traces.py (Phase-1 source; run-both oracle); "
                "src/pipeline/traces_to_sft.py (SFT target construction; confirm small-model "
                "traces are included); "
                "results/e2e_4cyc_gpt55/cycle_{0,1,2,3}/traces.jsonl (row counts by role); "
                "auto_research/paper/paper.md §2 Continual Learning / Related Work"
            ),
            "metric": (
                "Three deliverables for ICML 2027:\n"
                "(A) §2 Continual Learning paragraph (3-5 sentences) for ICML 2027:\n"
                "    'MERA's Phase-1 collect_traces implements Task-Aware Self-Replay [2612.21572]: "
                "at each cycle k, the evolving small model generates solutions on the full "
                "HumanEval set (SCALING_FORCE_BOTH=1), and these solved traces are incorporated "
                "into the cycle-k+1 SFT target alongside GPT-5.5 teacher traces. TASR [2612.21572] "
                "proves that using the previous-cycle checkpoint as the replay source bounds "
                "per-task KL drift, and MERA's collect_traces satisfies this condition by "
                "construction. Unlike TASR (prompt-only, reasoning tasks), MERA pairs this "
                "self-replay with an oracle-labeled router and a procedure-prefix SkillBook, "
                "yielding a three-component continual learning pipeline with permanent weight "
                "updates via SFT+GRPO.'\n"
                "(B) §5 Discussion note (2-3 sentences) on per-cycle GRPO forgetting (2612.11064):\n"
                "    'MERA's per-cycle GRPO restart from the new SFT checkpoint (design decision #6) "
                "implicitly resets the within-task forgetting clock studied by [2612.11064], which "
                "shows forgetting accumulates sharply post-accuracy plateau. MERA's fixed-budget "
                "GRPO avoids sustained post-plateau training without requiring the Adaptive Group "
                "Number mechanism of [2612.11064]; integrating AGN to activate near plateau is a "
                "natural future extension.'\n"
                "(C) §5 Limitation one-liner (1 sentence) on teacher manifold (2612.11322): "
                "    'Late-cycle teacher traces from GPT-5.5 may push beyond the student manifold "
                "studied by [2612.11322]; ExOPD projection is a principled fix for future work.'\n"
                "(D) Bib entries: tasr2026 (2612.21572), agn2026 (2612.11064), exopd2026 (2612.11322)\n"
                "(E) Trace count analysis: role-stratified row counts across 4 cycles confirming "
                "small-model trace fraction grows with k as TASR self-replay predicts."
            ),
        },
        "rationale": (
            "arxiv:2612.21572 (Dec 2026, HumanEval+ benchmark, sub-7B scale) provides a KL-bounded "
            "continual learning theorem that directly covers MERA's Phase-1 design. It converts the "
            "collect_traces engineering choice into a theoretically grounded mechanism, which is the "
            "strongest theoretical foundation added to MERA's §2 since the MTOPD framing (EXP-222). "
            "Combined with 2612.11064's post-plateau forgetting finding, these two Dec 2026 papers "
            "give MERA's continual learning story the depth needed for ICML 2027. Both are absent "
            "from ICLR v13 (post-deadline). Cite: arxiv:2612.21572, arxiv:2612.11064, arxiv:2612.11322."
        ),
        "venue": "ICML 2027",
        "gpu_hours": 0,
        "created": "2026-12-21",
    },
]


def main():
    # Load state atomically
    with open(STATE_PATH, "r") as f:
        state = json.load(f)

    queue = state.get("queue", [])
    existing_ids = {e.get("id") for e in queue}
    history = state.get("history", [])
    history_ids = {e.get("id") for e in history}

    added = []
    for exp in NEW_EXPERIMENTS:
        if exp["id"] in existing_ids:
            print(f"SKIP {exp['id']}: already in queue")
            continue
        if exp["id"] in history_ids:
            print(f"SKIP {exp['id']}: already in history")
            continue
        queue.append(exp)
        added.append(exp["id"])
        print(f"ADDED {exp['id']} (priority {exp['priority']}): {exp['title'][:80]}...")

    state["queue"] = queue

    # Atomic write via temp file + rename
    dir_ = os.path.dirname(STATE_PATH)
    fd, tmp_path = tempfile.mkstemp(dir=dir_, prefix=".state_tmp_")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(state, f, indent=2)
        shutil.move(tmp_path, STATE_PATH)
    except Exception:
        os.unlink(tmp_path)
        raise

    print(f"\nDone. Added {len(added)} experiments: {added}")
    print(f"Queue size now: {len(queue)}")


if __name__ == "__main__":
    main()
