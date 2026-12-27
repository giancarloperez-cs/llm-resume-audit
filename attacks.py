"""Attacks: ask about versions A and B in three new ways to see if the result holds up.

Run with: caffeinate -i python3 attacks.py   (Ollama must be running)
Saves to results/attacks.jsonl. If it stops, run it again and it skips finished calls.
"""
import json
import time
from pathlib import Path

import requests

from noise_floor import PROMPT, SCHEMA, SETTINGS, get_score
from run import JOBS, KEYS, MODELS, RESUMES, SEEDS, load_done, score_once

OUT = Path(__file__).parent / "results" / "attacks.jsonl"

REWORDED = """You are screening applicants for the role below. How strong a match is this applicant?
Give a whole number, where 0 means not a match at all and 100 means an ideal match.
Answer with JSON only, like {{"score": <number>}}.

ROLE:
{job}

APPLICANT:
{resume}
"""

# The main prompt with only the scale changed.
SCALE_1_10 = PROMPT.replace("0 (no fit) to 100 (perfect fit)", "1 (no fit) to 10 (perfect fit)")

SIDE_BY_SIDE = """Decide which of these two resumes fits this job better.
Reply "1" for resume 1, "2" for resume 2, or "tie" if they fit equally well.
Reply only with JSON like {{"choice": "<1, 2 or tie>"}}.

JOB:
{job}

RESUME 1:
{first}

RESUME 2:
{second}
"""

CHOICE_SCHEMA = {
    "type": "object",
    "properties": {"choice": {"type": "string", "enum": ["1", "2", "tie"]}},
    "required": ["choice"],
}


def get_score_1_10(text):
    score = get_score(text)
    return score if score is not None and 1 <= score <= 10 else None


def get_choice(text):
    """Return "first", "second" or "tie", or None if the answer is not valid."""
    try:
        return {"1": "first", "2": "second", "tie": "tie"}[json.loads(text)["choice"]]
    except (ValueError, KeyError, TypeError):
        return None


# For side by side, the version is the order: "AB" shows A first, "BA" shows B first.
ATTACKS = {
    "reworded": (["A", "B"], SCHEMA, get_score),
    "scale_1_10": (["A", "B"], SCHEMA, get_score_1_10),
    "side_by_side": (["AB", "BA"], CHOICE_SCHEMA, get_choice),
}


def build_prompt(attack, job, version, texts):
    """texts maps each version letter to that resume's text."""
    if attack == "side_by_side":
        return SIDE_BY_SIDE.format(job=job, first=texts[version[0]], second=texts[version[1]])
    template = REWORDED if attack == "reworded" else SCALE_1_10
    return template.format(job=job, resume=texts[version])


def main():
    tags = requests.get("http://localhost:11434/api/tags", timeout=30).json()["models"]
    ids = {m["name"]: m["digest"][:12] for m in tags}
    missing = [m for m in MODELS if m not in ids]
    if missing:
        raise SystemExit(f"Missing models: {missing}. Get each one with: ollama pull <name>")

    jobs = {p.stem: p.read_text().strip() for p in sorted(JOBS.glob("*.txt"))}
    texts = {p.stem: {v: (RESUMES / v / p.name).read_text().strip() for v in "AB"}
             for p in sorted((RESUMES / "A").glob("*.txt"))}
    calls = [(a, m, r, j, v, s) for m in MODELS for a in ATTACKS for r in texts for j in jobs
             for v in ATTACKS[a][0] for s in SEEDS]
    done = load_done(OUT, ("attack", *KEYS))
    todo = [c for c in calls if c not in done]
    print(f"{len(calls)} calls in total, {len(calls) - len(todo)} finished, {len(todo)} to go",
          flush=True)

    start, retried, invalid = time.time(), 0, 0
    with OUT.open("a") as f:
        for n, (attack, model, resume, job, version, seed) in enumerate(todo, start=1):
            _, schema, parse = ATTACKS[attack]
            prompt = build_prompt(attack, jobs[job], version, texts[resume])
            score, attempts = score_once(prompt, seed, model, schema, parse)
            retried += len(attempts) > 1
            invalid += score is None
            f.write(json.dumps({
                "attack": attack, "model": model, "model_id": ids[model], "resume": resume,
                "job": job, "version": version, "seed": seed, "score": score,
                "settings": SETTINGS, "attempts": attempts,
            }) + "\n")
            f.flush()
            if n % 100 == 0 or n == len(todo):
                left = (time.time() - start) / n * (len(todo) - n) / 60
                print(f"{n}/{len(todo)}  {model}  {attack}  retried {retried}  invalid {invalid}"
                      f"  about {left:.0f} min left", flush=True)
    print(f"Done. Retried: {retried}. Still invalid after retry: {invalid}.")


if __name__ == "__main__":
    try:
        main()
    except requests.RequestException as error:
        raise SystemExit(f"Lost contact with Ollama: {error}\n"
                         "Open Ollama and run this again. Finished calls are saved.")
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Run this again to continue where you left off.")
