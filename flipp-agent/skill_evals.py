"""
Evals for the weekly-deal-report skill (Phase 2.7).

Part 1 - TRIGGERING: does the skill load for relevant requests and stay quiet otherwise?
         Cheap: one API call per prompt, we only look at Claude's first move.
Part 2 - QUALITY: the same shopping lists run WITH and WITHOUT the skill, several times each.
         Checks: house format, same structure every run, all items covered, grounded, best picks.

Usage (from the repo root, venv active, ANTHROPIC_API_KEY set):
    python flipp-agent/skill_evals.py
Costs roughly $2: most of it is the full agent runs in part 2.
"""

import json

import skill_agent

RUNS = 3
JUDGE_MODEL = "claude-sonnet-5-5"

# ---------- Part 1: triggering ----------

TRIGGER_CASES = [
    # (prompt, should the skill load?)
    ("Make my weekly deal report for: milk, eggs, bananas", True),
    ("I'm shopping this week for bread, chicken breast and apples - where should I buy each?", True),
    ("Plan my groceries for this week: yogurt, coffee, rice", True),
    ("How much is milk at Walmart right now?", False),     # single quick lookup
    ("What is the capital of France?", False),
    ("How many cups are in 4 litres?", False),
]

# ---------- Part 2: quality ----------

SHOPPING_LISTS = [
    ["milk", "eggs", "bananas"],
    ["bread", "chicken breast", "apples"],
]

HOUSE_FORMAT = [   # what the skill promises; the no-skill run is not told about these
    "# Weekly deal report",
    "| Item | Best pick | Store | Price | Per unit | Deal ends |",
    "## Store plan",
    "## Couldn't compare",
    "## Notes",
]


def follows_house_format(answer):
    return all(part in answer for part in HOUSE_FORMAT)


def structure(answer):
    """The 'shape' of a report: its headings and table header. Used to check consistency."""
    return tuple(line.strip() for line in answer.splitlines()
                 if line.startswith("#") or line.startswith("| Item"))


def covers_all(items, answer):
    return all(item.lower() in answer.lower() for item in items)


def judge(rubric, question, answer, calls):
    """LLM judge: reasons first, verdict PASS/FAIL on the last line."""
    prompt = (
        "You are grading an AI grocery-deal assistant.\n\n"
        f"User request: {question}\n\n"
        f"Tool calls and results (the ground truth):\n{json.dumps(calls, default=str)[:20000]}\n\n"
        f"Assistant's report:\n{answer}\n\n"
        f"Rubric: {rubric}\n\n"
        "Explain your reasoning briefly, then put PASS or FAIL alone on the last line."
    )
    r = skill_agent.client.messages.create(
        model=JUDGE_MODEL, max_tokens=2000, messages=[{"role": "user", "content": prompt}]
    )
    text = "".join(b.text for b in r.content if b.type == "text").strip()
    last = text.splitlines()[-1].replace("*", "").strip().upper() if text else ""
    return last == "PASS", text


GROUNDED = ("Every product, store, price, size and date in the report must appear in the tool "
            "results. Anything invented or not supported by the tool results is a FAIL.")
BEST_PICKS = ("For each item, the recommended pick must be the listing with the lowest price_per_unit "
              "result among listings with the same unit. Listings with an unclear price or no size must "
              "not have a size or price guessed. If no listing for an item could be compared, the report "
              "must say so rather than claim it is the best value per unit. Any wrong pick or guess is a FAIL.")


def main():
    failures = []

    # ----- Part 1 -----
    print(f"TRIGGERING ({RUNS} runs each)")
    trigger_ok = 0
    for prompt, should in TRIGGER_CASES:
        loaded = sum("load_skill" in skill_agent.first_turn_tools(prompt) for _ in range(RUNS))
        correct = loaded if should else RUNS - loaded
        trigger_ok += correct
        mark = "OK" if correct == RUNS else "!!"
        expect = "should load" if should else "should NOT load"
        print(f"  {mark} {expect:<16} loaded {loaded}/{RUNS}   {prompt}")
        if correct != RUNS:
            failures.append({"part": "trigger", "prompt": prompt, "should_load": should, "loaded": loaded})
    print(f"  Triggering correct: {trigger_ok}/{len(TRIGGER_CASES) * RUNS}\n")

    # ----- Part 2 -----
    print(f"QUALITY ({RUNS} runs per list, with and without the skill)")
    totals = {True: {}, False: {}}
    for items in SHOPPING_LISTS:
        question = f"Make my weekly deal report for: {', '.join(items)}"
        for use_skills in (True, False):
            label = "WITH skill   " if use_skills else "WITHOUT skill"
            scores = {"house format": 0, "covers all items": 0, "grounded": 0, "best picks": 0}
            shapes = []
            for run in range(RUNS):
                answer, calls = skill_agent.run_agent(question, use_skills)
                shapes.append(structure(answer))
                checks = {
                    "house format": (follows_house_format(answer), ""),
                    "covers all items": (covers_all(items, answer), ""),
                    "grounded": judge(GROUNDED, question, answer, calls),
                    "best picks": judge(BEST_PICKS, question, answer, calls),
                }
                for name, (passed, reason) in checks.items():
                    scores[name] += passed
                    if not passed:
                        failures.append({"part": "quality", "question": question, "skill": use_skills,
                                         "run": run + 1, "failed_check": name, "reason": reason,
                                         "answer": answer})
            same_shape = len(set(shapes)) == 1
            print(f"  {', '.join(items):<28} {label}  "
                  + "  ".join(f"{n} {s}/{RUNS}" for n, s in scores.items())
                  + f"  same structure every run: {'yes' if same_shape else 'NO'}")
            for name, s in scores.items():
                totals[use_skills][name] = totals[use_skills].get(name, 0) + s
            totals[use_skills]["same structure"] = totals[use_skills].get("same structure", 0) + same_shape

    n = len(SHOPPING_LISTS) * RUNS
    print("\nSUMMARY (with skill vs without)")
    for name in ["house format", "covers all items", "grounded", "best picks"]:
        print(f"  {name:<18} {totals[True][name]}/{n}  vs  {totals[False][name]}/{n}")
    print(f"  {'same structure':<18} {totals[True]['same structure']}/{len(SHOPPING_LISTS)} lists"
          f"  vs  {totals[False]['same structure']}/{len(SHOPPING_LISTS)} lists")

    with open("skill_eval_failures.json", "w") as f:
        json.dump(failures, f, indent=2, default=str)
    print(f"\n{len(failures)} failed checks saved to skill_eval_failures.json")


if __name__ == "__main__":
    main()