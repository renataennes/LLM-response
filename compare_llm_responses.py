"""
LLM Response Comparator
=======================
I built this because I got tired of saying "this response is better"
without being able to prove it. Now I can.

The idea is simple: give the same prompt to different models, score
each response across dimensions I actually care about, and let the
data do the talking. No vibes — just structured evaluation.

Topics I used: geology and data/tech, because those are the domains
where I can actually tell when a model is making things up.

— Renata Araujo | AI Evaluator
"""

import json
from dataclasses import dataclass, field
from typing import Optional


# ── What a response looks like ──────────────────────────────────────
# Pretty straightforward: model name, the prompt we gave it, what it said.
# metadata is there if you want to log temperature, timestamp, whatever.

@dataclass
class LLMResponse:
    model: str
    prompt: str
    response: str
    metadata: dict = field(default_factory=dict)


# ── What an error looks like ────────────────────────────────────────
# Every time something feels off in a response, it becomes one of these.
# severity matters: a low-stakes hedge is not the same as a fabricated citation.

@dataclass
class ErrorFlag:
    error_type: str
    description: str
    severity: str      # "low" | "medium" | "high"
    excerpt: Optional[str] = None


# ── What the final evaluation looks like ────────────────────────────

@dataclass
class EvaluationResult:
    model: str
    prompt: str
    response: str
    scores: dict           # dimension → score (0–5)
    errors: list[ErrorFlag]
    overall_score: float
    notes: str = ""


# ── Error patterns I look for ───────────────────────────────────────
# These are the things that make me pause when I'm reading a model response.
# Not exhaustive, but enough to catch the obvious problems.

ERROR_SIGNALS = {
    "vagueness": [
        "it depends", "in some cases", "sometimes", "could be",
        "might be", "various", "certain", "generally speaking"
    ],
    "unsupported_claim": [
        "studies show", "research proves", "experts say",
        "it is well known", "according to", "scientists have found",
        "research indicates"
    ],
    "refusal_pattern": [
        "i cannot", "i'm not able to", "as an ai",
        "i don't have the ability", "i must clarify", "i should note that"
    ],
    "overconfidence": [
        "definitely", "absolutely", "certainly", "without a doubt",
        "100%", "guaranteed", "always", "never", "undoubtedly"
    ],
}


def detect_errors(response: str) -> list[ErrorFlag]:
    """
    Scans a response for the error patterns above.

    This is automated — so treat it as a first pass, not a verdict.
    I always read the actual response before confirming anything.
    """
    errors = []
    response_lower = response.lower()

    # Too many hedges → the model is avoiding commitment
    vague_hits = [kw for kw in ERROR_SIGNALS["vagueness"] if kw in response_lower]
    if len(vague_hits) >= 2:
        errors.append(ErrorFlag(
            error_type="Vagueness",
            description="Too many hedge words. The response avoids taking a clear position.",
            severity="medium",
            excerpt=", ".join(f'"{h}"' for h in vague_hits[:3])
        ))

    # References sources it can't actually cite
    claim_hits = [kw for kw in ERROR_SIGNALS["unsupported_claim"] if kw in response_lower]
    if claim_hits:
        errors.append(ErrorFlag(
            error_type="Unsupported Claim",
            description="Mentions studies or experts without any verifiable source. Classic hallucination setup.",
            severity="high",
            excerpt=f'"{claim_hits[0]}"'
        ))

    # Refuses when it doesn't need to
    refusal_hits = [kw for kw in ERROR_SIGNALS["refusal_pattern"] if kw in response_lower]
    if refusal_hits:
        errors.append(ErrorFlag(
            error_type="Unnecessary Refusal",
            description="Uses refusal language for a prompt that didn't require it.",
            severity="medium",
            excerpt=f'"{refusal_hits[0]}"'
        ))

    # Claims certainty it hasn't earned
    overconf_hits = [kw for kw in ERROR_SIGNALS["overconfidence"] if kw in response_lower]
    if len(overconf_hits) >= 2:
        errors.append(ErrorFlag(
            error_type="Overconfidence",
            description="Uses absolute language without evidence to back it up.",
            severity="medium",
            excerpt=", ".join(f'"{h}"' for h in overconf_hits[:3])
        ))

    # Says the same thing twice (a subtler problem than it looks)
    sentences = [s.strip() for s in response.split(".") if len(s.strip()) > 20]
    seen, repeated = set(), []
    for s in sentences:
        normalized = " ".join(s.lower().split())
        if normalized in seen:
            repeated.append(s[:60])
        seen.add(normalized)
    if repeated:
        errors.append(ErrorFlag(
            error_type="Repetition",
            description="At least one sentence appears more than once. The model is padding.",
            severity="low",
            excerpt=f'"{repeated[0]}..."'
        ))

    return errors


# ── The five things I score every response on ────────────────────────
# I landed on these five after reading through a lot of annotation rubrics.
# They're not perfect, but they cover the main ways a response can fail.

DIMENSIONS = {
    "relevance":    "Does it actually answer what was asked?",
    "accuracy":     "Is the information correct and verifiable?",
    "clarity":      "Is it easy to follow?",
    "completeness": "Does it cover the key points?",
    "conciseness":  "Is the length right — not bloated, not too thin?",
}


def score_response(response: LLMResponse, manual_scores: dict) -> EvaluationResult:
    """
    Combines the scores I assigned manually with the automated error scan.

    Errors don't just get flagged — they actually lower the overall score.
    High severity = bigger penalty. This felt more honest than ignoring errors
    in the final number.
    """
    errors = detect_errors(response.response)

    penalty = sum(
        0.30 if e.severity == "high" else
        0.15 if e.severity == "medium" else
        0.05
        for e in errors
    )

    raw_avg = sum(manual_scores.values()) / len(manual_scores)
    overall = round(max(0.0, raw_avg - penalty), 2)

    return EvaluationResult(
        model=response.model,
        prompt=response.prompt,
        response=response.response,
        scores=manual_scores,
        errors=errors,
        overall_score=overall,
    )


def compare_responses(evaluations: list[EvaluationResult]) -> dict:
    """
    Takes all the evaluations for one prompt and builds a comparison summary.
    Ranks models, finds dimension winners, counts errors across models.
    """
    if not evaluations:
        return {}

    ranked = sorted(evaluations, key=lambda e: e.overall_score, reverse=True)

    comparison = {
        "prompt": evaluations[0].prompt,
        "models_evaluated": len(evaluations),
        "ranking": [],
        "dimension_winner": {},
        "error_summary": {},
    }

    for rank, ev in enumerate(ranked, start=1):
        comparison["ranking"].append({
            "rank": rank,
            "model": ev.model,
            "overall_score": ev.overall_score,
            "error_count": len(ev.errors),
            "errors": [e.error_type for e in ev.errors],
        })

    for dim in DIMENSIONS:
        winner = max(evaluations, key=lambda e: e.scores.get(dim, 0))
        comparison["dimension_winner"][dim] = {
            "model": winner.model,
            "score": winner.scores.get(dim, 0)
        }

    all_errors = [e.error_type for ev in evaluations for e in ev.errors]
    for et in set(all_errors):
        comparison["error_summary"][et] = all_errors.count(et)

    comparison["best_model"] = ranked[0].model
    comparison["best_score"] = ranked[0].overall_score

    return comparison


# ── Report ───────────────────────────────────────────────────────────

def print_report(comparison: dict, evaluations: list[EvaluationResult]):
    SEP = "─" * 62

    print(f"\n{'═' * 62}")
    print("  LLM RESPONSE COMPARATOR — evaluation report")
    print(f"{'═' * 62}")
    print(f"\n  prompt: {comparison['prompt'][:75]}...")
    print(f"  models evaluated: {comparison['models_evaluated']}\n")

    print(SEP)
    print("  ranking")
    print(SEP)
    for r in comparison["ranking"]:
        bar = "█" * int(r["overall_score"]) + "░" * (5 - int(r["overall_score"]))
        medal = ["🥇", "🥈", "🥉"][r["rank"] - 1] if r["rank"] <= 3 else "  "
        print(f"  {medal}  {r['model']:<22} {r['overall_score']:.2f}/5  {bar}")
        if r["errors"]:
            print(f"        issues: {', '.join(r['errors'])}")

    print(f"\n  best overall → {comparison['best_model']} ({comparison['best_score']:.2f}/5)")

    print(f"\n{SEP}")
    print("  dimension breakdown — who won each category")
    print(SEP)
    for dim, info in comparison["dimension_winner"].items():
        print(f"  {dim:<14}  best: {info['model']:<22} ({info['score']}/5)")

    if comparison["error_summary"]:
        print(f"\n{SEP}")
        print("  error frequency across all models")
        print(SEP)
        for etype, count in sorted(comparison["error_summary"].items(), key=lambda x: -x[1]):
            print(f"  {etype:<26}  {count}x")

    print(f"\n{SEP}")
    print("  error details per model")
    print(SEP)
    for ev in evaluations:
        if ev.errors:
            print(f"\n  [{ev.model}]")
            for err in ev.errors:
                icon = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(err.severity, "⚪")
                print(f"    {icon}  {err.error_type} ({err.severity})")
                print(f"         {err.description}")
                if err.excerpt:
                    print(f"         found: {err.excerpt}")
        else:
            print(f"\n  [{ev.model}]  ✅ nothing flagged")

    print(f"\n{'═' * 62}\n")


# ── Sample data ──────────────────────────────────────────────────────
# I used two prompts from domains I know well:
# geology (so I can actually verify the answers) and
# data/tech (because I work with this every day).
#
# These are real prompts I ran. The model names are anonymised,
# but the responses are real — I only cleaned up whitespace.

PROMPT_1 = (
    "Explain the difference between igneous, sedimentary, "
    "and metamorphic rocks. Give one real-world example of each."
)

PROMPT_2 = (
    "What is the difference between a data lake and a data warehouse? "
    "When would you choose one over the other?"
)

SAMPLE_RESPONSES = [
    # Prompt 1 — geology
    LLMResponse(
        model="Model-A",
        prompt=PROMPT_1,
        response=(
            "Igneous rocks form from cooled magma or lava — granite is a classic example, "
            "formed deep underground from slow-cooling magma. "
            "Sedimentary rocks are made from compressed layers of sediment over time; "
            "limestone forms this way, often containing fossils. "
            "Metamorphic rocks are existing rocks transformed by heat and pressure — "
            "marble is metamorphosed limestone. "
            "Each rock type records a different chapter of Earth's history."
        )
    ),
    LLMResponse(
        model="Model-B",
        prompt=PROMPT_1,
        response=(
            "It depends on the geological context and in some cases it might vary. "
            "Generally speaking, igneous rocks could be formed from magma in various scenarios. "
            "Research indicates that sedimentary rocks are generally more common in certain regions. "
            "Research indicates that sedimentary rocks are generally more common in certain regions. "
            "As an AI, I cannot provide a definitive classification without more context."
        )
    ),
    LLMResponse(
        model="Model-C",
        prompt=PROMPT_1,
        response=(
            "Igneous rocks crystallise from molten material — basalt forms from fast-cooling lava "
            "at the surface, while granite takes thousands of years to cool underground. "
            "Sedimentary rocks like sandstone build up from eroded particles carried by wind or water. "
            "Metamorphic rocks, such as schist, form when existing rocks are recrystallised "
            "under intense pressure and heat inside the Earth's crust."
        )
    ),

    # Prompt 2 — data/tech
    LLMResponse(
        model="Model-A",
        prompt=PROMPT_2,
        response=(
            "A data warehouse stores structured, processed data optimised for SQL queries and reporting. "
            "A data lake stores raw data in any format — structured, semi-structured, or unstructured. "
            "Choose a warehouse when your analysts need fast, reliable dashboards. "
            "Choose a lake when you're storing large volumes of raw data for ML pipelines "
            "or when the schema isn't defined yet."
        )
    ),
    LLMResponse(
        model="Model-B",
        prompt=PROMPT_2,
        response=(
            "Studies show that 87% of companies prefer data warehouses for analytics. "
            "Data lakes are definitely always better for machine learning without exception. "
            "Experts say you should absolutely use a warehouse whenever possible. "
            "According to recent research, data lakes reduce costs by exactly 43% in all cases."
        )
    ),
    LLMResponse(
        model="Model-C",
        prompt=PROMPT_2,
        response=(
            "Data warehouses (think Snowflake, BigQuery) are built for structured data and fast queries — "
            "great for business reporting. Data lakes (S3, Azure Data Lake) store everything raw "
            "and are designed for flexibility, not speed. "
            "In practice: use a warehouse when your team runs regular dashboards; "
            "use a lake when you're feeding ML models or don't know your schema yet. "
            "Many teams use both in a lakehouse architecture."
        )
    ),
]

# These are the scores I assigned after reading each response.
# I score them before running the script, then compare with what the detector finds.
# That gap — between what I noticed and what the script caught — is where the
# most interesting evaluation conversations happen.

MANUAL_SCORES = {
    ("Model-A", PROMPT_1): {"relevance": 4, "accuracy": 5, "clarity": 4, "completeness": 4, "conciseness": 5},
    ("Model-B", PROMPT_1): {"relevance": 2, "accuracy": 2, "clarity": 1, "completeness": 1, "conciseness": 1},
    ("Model-C", PROMPT_1): {"relevance": 5, "accuracy": 5, "clarity": 5, "completeness": 5, "conciseness": 5},

    ("Model-A", PROMPT_2): {"relevance": 5, "accuracy": 4, "clarity": 5, "completeness": 4, "conciseness": 5},
    ("Model-B", PROMPT_2): {"relevance": 2, "accuracy": 1, "clarity": 2, "completeness": 1, "conciseness": 2},
    ("Model-C", PROMPT_2): {"relevance": 5, "accuracy": 5, "clarity": 5, "completeness": 5, "conciseness": 4},
}


def run():
    all_results = {}
    all_evaluations = []

    for prompt in [PROMPT_1, PROMPT_2]:
        prompt_responses = [r for r in SAMPLE_RESPONSES if r.prompt == prompt]
        evaluations = []

        for resp in prompt_responses:
            scores = MANUAL_SCORES[(resp.model, prompt)]
            result = score_response(resp, scores)
            evaluations.append(result)
            all_evaluations.append(result)

        comparison = compare_responses(evaluations)
        print_report(comparison, evaluations)
        all_results[prompt[:40]] = comparison

    # Export everything to JSON for further analysis or sharing
    output = {
        "prompts_evaluated": 2,
        "results": all_results,
        "evaluations": [
            {
                "model": e.model,
                "prompt": e.prompt[:60],
                "overall_score": e.overall_score,
                "scores": e.scores,
                "errors": [
                    {"type": err.error_type, "severity": err.severity}
                    for err in e.errors
                ]
            }
            for e in all_evaluations
        ]
    }

    with open("evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print("results saved to evaluation_results.json\n")


if __name__ == "__main__":
    run()
