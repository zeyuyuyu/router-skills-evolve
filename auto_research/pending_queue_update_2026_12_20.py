"""
Pending queue update — 2026-12-20
Run on A800 when connectivity is restored:
  python /data0/home/zeyuwang/auto_research/pending_queue_update_2026_12_20.py
Appends EXP-222 and EXP-223 to state["queue"] and saves atomically.

A800 offline since 2026-05-14 (day ~220). SSH port 50507 unreachable from remote
execution environment (TCP timeout; proxy is HTTPS-only, cannot tunnel SSH).
sshpass not installed in remote env; network policy blocks outbound SSH.
Queue ~215+ pending (>20 cap → 2 experiments today).
Next target: ICML 2027 (deadline likely late Jan/early Feb 2027, ~6 weeks out).
Both experiments are OFFLINE / 0h GPU (paper positioning + design audits).

Context (2026-12-20):
  AAAI 2027: submitted 2026-08-29 (camera-ready final, v12).
  ICLR 2027: submitted 2026-10-01 (v13, composite ~7.0); decision ~Feb 2027.
  Last queued: EXP-220, EXP-221 on 2026-09-28 (83-day gap in queue updates).
  Next milestone: ICML 2027 submission (~Jan/Feb 2027) — fresh §2 positioning needed.
  A800 still offline day ~220; all GPU experiments remain blocked.

Hotspot source: WebSearch fallback (A800 hotspot file unavailable — offline).
Top new papers found (Oct–Nov 2026):
  arxiv:2611.02746 "Replay for LLM Continual Learning with Multi-Teacher On-Policy
    Distillation" (Nov 2026) — frames MERA's collect_traces as MTOPD, strong §2 cite.
  arxiv:2609.30837 "MOPD-Router: Rethinking Teacher Routing in Multi-Teacher On-Policy
    Distillation" (Sep 2026) — explains MERA's oracle run-both routing advantage.
  arxiv:2610.19789 "More Methods, Better Agents? A Reality Check on Self-Distillation
    in Agentic Settings" (Oct 2026) — GRPO > Skill-SD/OPSD; directly tests MERA's
    skills arm assumption; cycle-1 dip may be explained by skill injection hurt.

NEW EXPERIMENTS TODAY:
  EXP-222 (Priority 9): Multi-Teacher OPD Framing Audit
           Re-frames MERA's Phase-1 collect_traces as Multi-Teacher On-Policy Distillation
           for ICML 2027 §2 Continual Learning section. Cites arxiv:2611.02746 (MTOPD)
           and arxiv:2609.30837 (MOPD-Router). 0h GPU. High-value ICML 2027 positioning.

  EXP-223 (Priority 7): Self-Distillation Reality Check Audit
           Tests whether MERA's skills arm contribution comes from procedure-prefix or
           SkillBook structure, in light of arxiv:2610.19789 showing plain GRPO > Skill-SD.
           Examines cycle-1 dip (65.85%) vs. paper's skill-injection-hurts-early-training
           finding. 0h GPU.

Apply chain before this patch:
    python3 auto_research/pending_queue_update_2026_09_11.py  # EXP-210, EXP-211
    python3 auto_research/pending_queue_update_2026_09_12.py  # EXP-212, EXP-213
    python3 auto_research/pending_queue_update_2026_09_16.py  # EXP-214, EXP-215
    python3 auto_research/pending_queue_update_2026_09_21.py  # EXP-216, EXP-217
    python3 auto_research/pending_queue_update_2026_09_26.py  # EXP-218, EXP-219
    python3 auto_research/pending_queue_update_2026_09_28.py  # EXP-220, EXP-221
"""

import json
import os
import shutil
import tempfile

STATE_PATH = "/data0/home/zeyuwang/auto_research/state.json"

NEW_EXPERIMENTS = [
    {
        "id": "EXP-222",
        "priority": 9,
        "title": (
            "Multi-Teacher OPD Framing Audit: MERA collect_traces as Multi-Teacher "
            "On-Policy Distillation — ICML 2027 §2 Continual Learning positioning "
            "(arxiv:2611.02746 + arxiv:2609.30837)"
        ),
        "papers": ["arxiv:2611.02746", "arxiv:2609.30837"],
        "paper_titles": [
            "Replay for LLM Continual Learning with Multi-Teacher On-Policy Distillation",
            "MOPD-Router: Rethinking Teacher Routing in Multi-Teacher On-Policy Distillation",
        ],
        "kind": "forgetting_eval",
        "gpu": False,
        "spec": {
            "type": "offline_analysis",
            "data_source": (
                "src/pipeline/collect_traces.py (Phase-1 source); "
                "paper auto_research/paper/paper.md §2 Continual Learning / Related Work; "
                "results/e2e_4cyc_gpt55/cycle_{0,1,2,3}/traces.jsonl (teacher/student role counts)"
            ),
            "metric": (
                "Structural mapping between MERA's collect_traces and MTOPD framework "
                "(arxiv:2611.02746). Key alignment points:\n"
                "  (a) Teacher ensemble: gpt-5.5 (strong) + small-model-at-cycle-k (weak/peer). "
                "      SCALING_FORCE_BOTH=1 runs both on every task — this IS the 'replay' "
                "      in the multi-teacher OPD sense: teacher traces replayed into student SFT.\n"
                "  (b) Router component: arxiv:2609.30837 (MOPD-Router) explicitly studies "
                "      which teacher to query per task. MERA's oracle routing label (run-both) "
                "      is the upper bound on MOPD-Router's routing accuracy.\n"
                "  (c) Continual cycle: each MERA cycle k uses the cycle-(k-1) student as a "
                "      peer teacher — this is the 'bootstrapped replay' pattern in 2611.02746.\n"
                "Deliverables:\n"
                "  (1) 1-paragraph §2 Continual Learning addition (3–4 sentences): \n"
                "      'MERA's Phase-1 collect_traces implements multi-teacher on-policy "
                "      distillation [2611.02746]: at each cycle, the strong teacher (gpt-5.5) "
                "      and the evolving student jointly generate traces on every task "
                "      (SCALING_FORCE_BOTH=1), mirroring the multi-teacher replay buffer "
                "      of [2611.02746]. The oracle routing label — which teacher solved each "
                "      task — serves as the upper bound on the teacher routing studied by "
                "      MOPD-Router [2609.30837]. Unlike MOPD-Router's learned teacher selector, "
                "      MERA trains a *task* router on the resulting oracle labels, connecting "
                "      teacher-selection to downstream cost reduction.'\n"
                "  (2) Two new bib entries: mtopd2026 (2611.02746), mopdrouter2026 (2609.30837).\n"
                "  (3) Optional: table row comparing MERA's oracle routing accuracy (93.04%) "
                "      against MOPD-Router's reported routing accuracy on their benchmark "
                "      (look up from paper)."
            ),
            "expected_output": (
                "§2 Continual Learning paragraph (3-4 sentences); "
                "2 bib entries; "
                "optional table row (MERA oracle routing vs MOPD-Router)"
            ),
            "estimated_time": "0h GPU, ~40min analysis + writing",
            "icml_2027_priority": "HIGH — fresh §2 Continual Learning framing for ICML 2027; "
                                   "2611.02746 is Nov 2026 (new, not in ICLR v13); "
                                   "strongly differentiates MERA from pure-RL and pure-distillation baselines.",
        },
        "rationale": (
            "arxiv:2611.02746 (November 2026, 'Replay for LLM Continual Learning with "
            "Multi-Teacher On-Policy Distillation') is the closest published framework to "
            "MERA's collect_traces Phase-1: both use a strong teacher + evolving student "
            "in a multi-cycle setup where teacher traces form the replay buffer for SFT. "
            "arxiv:2609.30837 (MOPD-Router, September 2026) adds the teacher-routing "
            "dimension that maps directly to MERA's oracle routing label (which teacher "
            "solved which task). Together these two papers let MERA claim a unique position "
            "in the MTOPD design space: the only system that (a) uses oracle routing labels "
            "as supervision for a task-level router and (b) closes the loop by improving "
            "the student with GRPO on the resulting routing assignments. Neither paper does "
            "this. This framing strengthens MERA's §2 Continual Learning section for ICML 2027 "
            "with two fresh 2026 citations absent from the ICLR v13 submission."
        ),
        "venue_target": "ICML 2027",
    },
    {
        "id": "EXP-223",
        "priority": 7,
        "title": (
            "Self-Distillation Reality Check: Does MERA's Procedure-Prefix (Skills Arm) "
            "Actually Beat Plain GRPO? Audit vs. arxiv:2610.19789 finding "
            "(plain GRPO > Skill-SD/OPSD on coding benchmarks)"
        ),
        "paper": "arxiv:2610.19789",
        "paper_title": (
            "More Methods, Better Agents? A Reality Check on Self-Distillation in Agentic Settings"
        ),
        "kind": "forgetting_eval",
        "gpu": False,
        "spec": {
            "type": "offline_analysis",
            "data_source": (
                "results/e2e_4cyc_gpt55/final_ablation_table.md — four-arm ablation: "
                "large / skills / router / full; "
                "results/e2e_4cyc_gpt55/cycle_{0,1,2,3}/e2e_ablation_summary.json"
            ),
            "metric": (
                "arxiv:2610.19789 key result: on Qwen 2B/4B/9B, plain GRPO baseline "
                "outperforms Skill-SD (procedure prefix + self-distillation) and GRPO+OPSD "
                "(on-policy distillation merged with GRPO). Their Table 1 suggests procedure "
                "injection adds noise for smaller models (<7B).\n\n"
                "MERA audit tasks:\n"
                "  (1) CYCLE-LEVEL: Per cycle k, compare skills arm (procedure-prefix only) "
                "      vs large arm (gpt-5.5 baseline, no procedure). Skills should beat "
                "      large at lower cost — confirm this holds for ALL 4 cycles, not just C3.\n"
                "      If skills arm is BELOW large arm at cycle 1 (65.85 vs ~70+?), "
                "      this is consistent with arxiv:2610.19789's noise finding.\n"
                "  (2) MODEL SIZE: MERA uses a ~7B student (Qwen2.5-7B or Qwen3-4B). "
                "      arxiv:2610.19789 reports the effect is reversed at 9B+. What is MERA's "
                "      student size? Does the procedure prefix help or hurt at that scale?\n"
                "  (3) HYPOTHESIS: cycle-1 dip (skills arm 65.85%) ← procedure prefix added "
                "      noise to SFT targets at cycle 1 (consistent with 2610.19789 finding). "
                "      Cycle 2–3 recovery as more traces accumulate → prefix signal-to-noise "
                "      improves. Write 2-sentence §5 Discussion note for ICML 2027.\n"
                "  (4) DESIGN IMPLICATION: If procedure prefix hurt at cycle 1, consider "
                "      a warm-start variant (no prefix at cycle 0, add at cycle 1 once skillbook "
                "      has ≥50 successful traces). Flag as a low-cost EXP for when A800 returns.\n"
                "Deliverables:\n"
                "  (1) 4-row table: cycle | skills_arm_pass@1 | large_arm_pass@1 | delta.\n"
                "  (2) 2-sentence §5 Discussion note citing arxiv:2610.19789.\n"
                "  (3) Optional: 1-line flag for warm-start variant GPU experiment (new EXP ID)."
            ),
            "expected_output": (
                "4-row comparison table (skills vs large per cycle); "
                "§5 Discussion note (2 sentences + citation); "
                "optional warm-start variant flag"
            ),
            "estimated_time": "0h GPU, ~30min analysis + writing",
            "icml_2027_priority": "MEDIUM — interesting robustness note for §5; "
                                   "arxiv:2610.19789 is Oct 2026 (new, not in ICLR v13); "
                                   "if the procedure-prefix hurt cycle-1, this explains the "
                                   "non-monotonic trajectory reviewers may flag.",
        },
        "rationale": (
            "arxiv:2610.19789 (October 2026, 'More Methods, Better Agents? A Reality Check "
            "on Self-Distillation in Agentic Settings') shows that for models below 9B, "
            "adding a skill/procedure prefix to GRPO training (Skill-SD) or merging with "
            "on-policy distillation (OPSD) hurts rather than helps vs. plain GRPO. MERA's "
            "skills arm uses exactly this prefix (the SkillBook procedure prepended to every "
            "prompt at SFT and GRPO time). The cycle-1 dip in MERA's skills arm (70.73 → "
            "65.85 → 73.17 → 75.61) is a persistent reviewer concern; arxiv:2610.19789 "
            "provides a mechanistic explanation (prefix noise for small models at early "
            "training) that could either (a) strengthen MERA's §5 narrative as a known "
            "failure mode that the router arm mitigates, or (b) reveal that the warm-start "
            "variant (procedure prefix delayed to cycle 1) would be a simple fix. Either "
            "outcome improves the ICML 2027 submission. This is an offline audit of "
            "already-collected results — no new GPU runs required."
        ),
        "venue_target": "ICML 2027",
    },
]


def main():
    if not os.path.exists(STATE_PATH):
        print(f"ERROR: {STATE_PATH} not found — run on A800 where state.json exists")
        return 1

    with open(STATE_PATH) as f:
        state = json.load(f)

    existing_ids = {e.get("id") for e in state.get("queue", [])}
    existing_ids |= {e.get("id") for e in state.get("history", [])}

    added = []
    for exp in NEW_EXPERIMENTS:
        if exp["id"] in existing_ids:
            print(f"SKIP {exp['id']} — already in queue or history")
            continue
        state.setdefault("queue", []).append(exp)
        added.append(exp["id"])
        print(f"QUEUED {exp['id']} (priority={exp['priority']}) {exp['title'][:80]}")

    # Atomic write
    dir_ = os.path.dirname(STATE_PATH)
    fd, tmp = tempfile.mkstemp(dir=dir_, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(state, f, indent=2)
        shutil.move(tmp, STATE_PATH)
    except Exception:
        os.unlink(tmp)
        raise

    print(f"\nDONE: queued {len(added)} new experiments: {', '.join(added)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
