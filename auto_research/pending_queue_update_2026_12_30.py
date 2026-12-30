"""
Pending queue update — 2026-12-30
Run on A800 when connectivity is restored:
  python /data0/home/zeyuwang/auto_research/pending_queue_update_2026_12_30.py
Appends EXP-230 and EXP-231 to state["queue"] and saves atomically.

A800 offline since 2026-05-14 (day ~230). SSH port 50507 unreachable from remote
execution environment (TCP/connection refused; proxy is HTTPS-only, cannot tunnel SSH).
Queue ~219+ pending (>20 cap → 2 experiments today, both offline/0h GPU).
Next milestone: ICML 2027 abstract deadline January 14, 2027 (15 days); full paper
January 22, 2027. Both experiments are ICML 2027 positioning audits, 0h GPU.

Context (2026-12-30):
  AAAI 2027: submitted 2026-08-29 (camera-ready final, v12).
  ICLR 2027: submitted 2026-10-01 (v13, composite ~7.0); decision ~Feb 2027.
  ICML 2027: abstract due Jan 14 (15 days!), full paper Jan 22 — submission sprint.
  Last queued: EXP-228, EXP-229 on 2026-12-25 (5 days ago).
  A800 still offline day ~230; all GPU experiments remain blocked.

Hotspot source: WebSearch fallback (A800 hotspot file unavailable — offline).
Top new papers found (Dec 2026):
  arxiv:2612.09311 "RouteMatrix: Do Routers Adapt to Different Model Pools in Agentic Coding?"
    — Dec 6, 2026. Evaluates 28 routers on 19 model pools (SWE-bench Verified,
    Terminal-Bench 2). Key finding: routers mostly learn usage frequency, not
    task-specific matching; pool changes break router rankings; almost none of the 28
    routers beat their own shuffled picks. Direct threat to MERA's routing claim if
    not explicitly addressed in §2/§4. MERA's per-cycle retrain on oracle labels
    is the natural defense.
  arxiv:2612.10245 "CodeRouteBench: A Quality-Constrained Benchmark for Cost-Optimal
    Model Routing in Coding Assistants"
    — Dec 2026. 2,000 enterprise coding requests, quality-constrained routing benchmark
    (substitutability criterion, 10% violation budget). Best learned router: 46% cost
    savings at AIQ 0.878 vs oracle AIQ 0.967. First domain-specific benchmark for
    code routing. MERA must contextualize its routing accuracy metric (oracle-label,
    correctness-based) against CodeRouteBench's AIQ metric (quality-substitutability)
    for ICML 2027 reviewers who will know this benchmark.
  arxiv:2610.23239 "Response-Informed Value Estimation for Cost-Aware Multi-Turn
    LLM Routing"
    — Oct 2026. Cost-aware multi-turn routing with response-conditioned value estimation.
    Relevant to MERA's tau2 (agentic, multi-turn) setting; potential §2 citation.

NEW EXPERIMENTS TODAY:
  EXP-230 (Priority 9): RouteMatrix §2/§4 Defense — Pool-Adaptive Per-Cycle Router
           Positioning against RouteMatrix's finding that routers learn usage frequency
           rather than task-specific matching. MERA's key counter: router retrains from
           scratch every cycle on fresh oracle (pytest) labels tied to that cycle's model
           pool → no staleness, no frequency bias. Must be in §2 and §4 before ICML
           Jan 14 abstract deadline. 0h GPU.

  EXP-231 (Priority 8): CodeRouteBench §4 Benchmarking Contextualization
           §4 note situating MERA's routing accuracy / cost metrics relative to
           CodeRouteBench's AIQ / quality-substitutability paradigm. Explains why
           direct numerical comparison is inappropriate (MERA uses correctness-oracle
           labels; CodeRouteBench uses human-quality substitutability on enterprise
           queries) while acknowledging complementarity. 0h GPU.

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
    python3 auto_research/pending_queue_update_2026_12_30.py  # EXP-230, EXP-231  <- this file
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
            "RouteMatrix §2/§4 Defense: MERA Per-Cycle Pool-Adaptive Retraining vs. "
            "Usage-Frequency Router Failure Mode — ICML 2027 (arxiv:2612.09311)"
        ),
        "papers": ["arxiv:2612.09311"],
        "paper_titles": [
            "RouteMatrix: Do Routers Adapt to Different Model Pools in Agentic Coding?",
        ],
        "kind": "forgetting_eval",
        "gpu": False,
        "spec": {
            "type": "offline_analysis",
            "data_source": (
                "src/pipeline/train_router_simple.py (per-cycle TF-IDF router retrain on oracle labels); "
                "src/pipeline/collect_traces.py (_policy_decision: oracle = pytest correctness, not usage frequency); "
                "results/e2e_4cyc_gpt55/final_ablation_table.md (93.04% routing accuracy, 27.56% cost); "
                "auto_research/paper/paper.md §2 Related Work (routing section) + §4 Results; "
                "arxiv:2612.09311 (RouteMatrix: 28 routers × 19 model pools; routers learn usage frequency, "
                "not task-matching; pool changes break rankings; almost no router beats its own shuffled picks)."
            ),
            "metric": (
                "Three deliverables for ICML 2027 (abstract due Jan 14, 2027):\n"
                "(A) §2 Related Work paragraph (4-6 sentences) distinguishing MERA from "
                "RouteMatrix's failure modes:\n"
                "    'RouteMatrix [2612.09311] evaluates 28 routing strategies on 19 model pools "
                "(SWE-bench Verified, Terminal-Bench 2) and finds that most routers primarily "
                "learn aggregate model-usage frequency rather than task-specific matching, causing "
                "router rankings to break down whenever the candidate model pool changes. "
                "MERA's router addresses both failure modes directly: (1) the router is retrained "
                "from scratch at each cycle on oracle correctness labels (pytest pass/fail) generated "
                "by the current cycle's model pool — pool changes trigger a fresh training signal, "
                "not stale frequency statistics; (2) the oracle labels directly capture task-solving "
                "ability rather than a proxy (confidence, similarity, or usage count), so the "
                "router tracks task-specific difficulty, not model familiarity. MERA achieves "
                "93.04% routing accuracy at 27.56% cost on HumanEval, with the router remaining "
                "discriminative across all four co-evolution cycles.'\n"
                "(B) §4 Results note (2-3 sentences) clarifying that MERA's cycle-wise retraining "
                "is an explicit design decision (Decision-3 in CLAUDE.md) that differentiates it "
                "from static routing systems; include the cycle-0 through cycle-3 routing accuracy "
                "trend to show that per-cycle retraining maintains discrimination.\n"
                "(C) Bib entry: routematrix2026 (2612.09311).\n"
                "(D) Threat check: scan §5/§7 for any claim that 'the router generalizes across "
                "model pools' and either remove or qualify it with the RouteMatrix caveat."
            ),
        },
        "rationale": (
            "arxiv:2612.09311 (RouteMatrix, Dec 6, 2026) is the most dangerous new paper for "
            "MERA's ICML 2027 submission. Its central finding — that routers learn usage frequency "
            "rather than task-specific matching, and that pool changes break rankings — is a "
            "direct rebuttal risk for MERA's §4 routing accuracy claim (93.04%). If an ICML 2027 "
            "reviewer cites RouteMatrix and asks 'does MERA's router actually learn task-specific "
            "matching, or just usage frequency?', the answer must already be in the paper. MERA's "
            "defense is structural: (1) oracle labels are task-specific (pytest correctness, "
            "not frequency), (2) the router retrains every cycle (pool changes are explicitly "
            "handled). This defense is implicit in the design but not stated in the current §2. "
            "With the ICML 2027 abstract due Jan 14 (15 days), this is the single highest-priority "
            "offline writing task. Priority 9. Cite: arxiv:2612.09311."
        ),
        "venue": "ICML 2027",
        "gpu_hours": 0,
        "created": "2026-12-30",
    },
    {
        "id": "EXP-231",
        "priority": 8,
        "title": (
            "CodeRouteBench §4 Benchmarking Contextualization: MERA Oracle-Correctness Routing "
            "vs. Quality-Substitutability AIQ Paradigm — ICML 2027 (arxiv:2612.10245)"
        ),
        "papers": ["arxiv:2612.10245"],
        "paper_titles": [
            "CodeRouteBench: A Quality-Constrained Benchmark for Cost-Optimal Model Routing "
            "in Coding Assistants",
        ],
        "kind": "forgetting_eval",
        "gpu": False,
        "spec": {
            "type": "offline_analysis",
            "data_source": (
                "results/e2e_4cyc_gpt55/final_ablation_table.md (27.56% cost, 93.04% routing accuracy); "
                "auto_research/paper/paper.md §4 Results (routing evaluation design); "
                "arxiv:2612.10245 (CodeRouteBench: 2,000 enterprise coding requests, quality-substitutability "
                "criterion, 10% violation budget, AIQ metric, 46% cost savings, oracle AIQ 0.967, "
                "best learned router AIQ 0.878)."
            ),
            "metric": (
                "Two deliverables for ICML 2027:\n"
                "(A) §4 Results note (3-5 sentences) contextualizing MERA's metric against CodeRouteBench:\n"
                "    'We evaluate routing via oracle-correctness accuracy (fraction of tasks routed to the "
                "model that actually solves them, measured by pytest pass/fail), which captures task-level "
                "routing precision under a binary solve/fail reward. CodeRouteBench [2612.10245] introduces "
                "a complementary paradigm: quality-substitutability (AIQ), which asks whether a cheaper "
                "model's response is an acceptable substitute for a reference model's response under a "
                "k% violation budget, evaluated on enterprise coding requests where full correctness is "
                "not always verifiable. MERA's oracle-correctness metric is appropriate for the "
                "code-generation setting (HumanEval/tau2) where automated unit tests provide an objective "
                "solve signal; AIQ is appropriate for the enterprise-completion setting where human-quality "
                "judgments are necessary. The two paradigms are complementary rather than competing "
                "evaluation frameworks for the broader cost-aware routing problem.'\n"
                "(B) Bib entry: coderoutebench2026 (2612.10245).\n"
                "(C) Abstract check: add 'oracle-correctness' or 'unit-test-grounded' qualifier to any "
                "abstract phrase like 'cost-optimal routing' to distinguish from AIQ-style routing."
            ),
        },
        "rationale": (
            "arxiv:2612.10245 (CodeRouteBench, Dec 2026) is the first domain-specific benchmark for "
            "cost-optimal routing in coding assistants, published the same month as MERA's ICML 2027 "
            "submission sprint. Its AIQ metric (quality-substitutability, 10% violation budget) is "
            "semantically different from MERA's routing accuracy metric (oracle correctness from pytest). "
            "An ICML 2027 reviewer familiar with CodeRouteBench may (a) expect MERA to report AIQ, or "
            "(b) interpret MERA's 27.56% cost figure as directly comparable to CodeRouteBench's 46% "
            "savings. A §4 contextualization note pre-empts both misreadings by explicitly naming the "
            "evaluation paradigm difference. The note also frames CodeRouteBench as evidence that the "
            "cost-optimal routing for code problem is an active research area (supporting MERA's "
            "significance claim). Priority 8 — secondary to EXP-230 but still ICML-deadline-relevant. "
            "Cite: arxiv:2612.10245."
        ),
        "venue": "ICML 2027",
        "gpu_hours": 0,
        "created": "2026-12-30",
    },
]


def main():
    if not os.path.exists(STATE_PATH):
        raise FileNotFoundError(f"state.json not found at {STATE_PATH}")

    with open(STATE_PATH, "r") as f:
        state = json.load(f)

    existing_ids = set()
    for item in state.get("queue", []):
        existing_ids.add(item.get("id", ""))
    for item in state.get("history", []):
        existing_ids.add(item.get("id", ""))

    added = []
    for exp in NEW_EXPERIMENTS:
        if exp["id"] in existing_ids:
            print(f"SKIP {exp['id']} — already in state")
            continue
        state.setdefault("queue", []).append(exp)
        added.append(exp["id"])
        print(f"QUEUED {exp['id']}: {exp['title'][:80]}...")

    # Atomic write
    dir_ = os.path.dirname(STATE_PATH)
    fd, tmp = tempfile.mkstemp(dir=dir_, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
        shutil.move(tmp, STATE_PATH)
    except Exception:
        os.unlink(tmp)
        raise

    print(f"\nDone. Added {len(added)} experiments: {added}")
    print(f"Queue size now: {len(state.get('queue', []))}")


if __name__ == "__main__":
    main()
