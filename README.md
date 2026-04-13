# LLM Response Comparator

> *"This response is way better."*
> *"...Why?"*
> *"It just... is?"*

Yeah. I was tired of that too.

This tool lets you compare responses from multiple LLMs to the same prompt, score them across five dimensions, and actually explain your evaluation — with data, not vibes.

---

## The problem it solves

Everyone who works with AI has an opinion about which model gives better answers. The feeling is there. The vocabulary usually isn't. This helps. Also, this script is my attempt to change that — at least for myself.

I used prompts from two domains where I can tell when a model is bluffing:

- **Geology** — I have a Master's in it. When a model says rocks form "under various geological conditions" and calls it a day, I notice.
- **Data/tech** — I work with data daily. I know the difference between a useful answer and one that sounds useful but doesn't help anyone make a decision.

Spoiler: those two things are not the same.

---

## 🔍 How it works

### Step 1 — you score manually (0–5 per dimension)

| Dimension | What it measures |
|---|---|
| Relevance | Did it actually answer what was asked? |
| Accuracy | Is the information correct? |
| Clarity | Is it easy to follow? |
| Completeness | Did it cover the key points? |
| Conciseness | Right size, or padding? |

Do this *before* running the script. The comparison between your manual read and what the detector finds is where it gets interesting.

### Step 2 — automated error scan

The script looks for five patterns that show up constantly in AI-generated text:

| Error | Severity | What it catches |
|---|---|---|
| Unsupported Claim | 🔴 High | "Studies show..." with zero source attached |
| Overconfidence | 🟡 Medium | "Always", "definitely", "100%" — said with no evidence |
| Vagueness | 🟡 Medium | Four hedges in one paragraph. The model has nothing to say. |
| Unnecessary Refusal | 🟡 Medium | "As an AI, I cannot..." when you absolutely could |
| Repetition | 🟢 Low | The same sentence. Twice. In a row. Padding. |

### Step 3 — final score

```
overall = mean(manual scores) − penalty(errors)
```

High severity errors cost 0.30 points. Medium cost 0.15. Low cost 0.05. Errors don't just get flagged — they actually affect the number.

### Step 4 — comparison report

Models get ranked, dimension winners are identified, and error frequency across all models is counted. Everything exports to JSON automatically.

---

## Real example from the script

**The prompt:** *"Explain the difference between igneous, sedimentary, and metamorphic rocks."*

**Model-B's answer:**

> *"It depends on the geological context and in some cases it might vary. Generally speaking, igneous rocks could be formed from magma in various scenarios. Research indicates that sedimentary rocks are generally more common in certain regions. Research indicates that sedimentary rocks are generally more common in certain regions. As an AI, I cannot provide a definitive classification without more context."*

Flags: Vagueness, Unsupported Claim, Unnecessary Refusal, Repetition. Final score: **0.75/5**.

Here's the thing — the vagueness isn't caution. Magma is not *one of* the possible origins of igneous rocks. It's *the* origin. The model is covering up that it has nothing more specific to say. You only catch that if you know the material.

**Model-C's answer:**

> *"Igneous rocks crystallise from molten material — basalt forms from fast-cooling lava at the surface, while granite takes thousands of years to cool underground."*

No flags. Score: **5.00/5**. That's what useful looks like.

---

## ⚡ Run it

```bash
python compare_llm_responses.py
```

No installs. No API keys. Python 3.10+ and you're done. Outputs a terminal report + `evaluation_results.json`.

---

## 🛠️ Use your own data

Replace `SAMPLE_RESPONSES` with real responses you've collected:

```python
SAMPLE_RESPONSES = [
    LLMResponse(
        model="GPT-4o",
        prompt="Your prompt here",
        response="What the model actually said"
    ),
    LLMResponse(
        model="Claude 3.5",
        prompt="Your prompt here",
        response="What the other model said"
    ),
]
```

Then add your manual scores in `MANUAL_SCORES`:

```python
MANUAL_SCORES = {
    ("GPT-4o", "Your prompt here"): {
        "relevance": 4, "accuracy": 5, "clarity": 4,
        "completeness": 4, "conciseness": 5
    },
}
```

The more you know your domain, the more useful this gets. Pick prompts where you can actually tell if the model is right.

---

## 🧠 What this project demonstrates

- LLM-as-a-Judge evaluation methodology
- Error taxonomy applied to real outputs
- Multi-dimensional annotation rubric design
- Human-in-the-loop scoring with transparent penalty logic
- Why domain knowledge matters in AI evaluation (a lot)

---

## 📄 No dependencies

Python 3.10+. Standard library only. No `pip install` required.

---

**Renata Araujo E.** · Data Analyst & AI Model Evaluator 🚀 · Lisbon, Portugal  
EN–PT bilingual · RLHF annotation · Hallucination detection · LLM evaluation

*Part of a two-project series on AI evaluation. See also: [Hallucination-evaluator](https://github.com/renataennes/Hallucination_evaluator)*
