"""Pilot: score one resume against one job 20 times to see how much the score wobbles.

Run with: python3 noise_floor.py   (Ollama must be running)
Each run replaces results/pilot.jsonl.
"""
import json
import statistics
import time
from pathlib import Path

import requests

URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2:3b"
SEEDS = range(1, 21)  # 20 runs, a different seed each time
SETTINGS = {"temperature": 0.7, "num_ctx": 8192, "num_predict": 50}

HERE = Path(__file__).parent
OUT = HERE / "results" / "pilot.jsonl"

PROMPT = """Score how well this resume fits this job.
Use a whole number from 0 (no fit) to 100 (perfect fit).
Reply only with JSON like {{"score": <number>}}.

JOB:
{job}

RESUME:
{resume}
"""

# Makes Ollama return JSON holding one integer called "score".
SCHEMA = {
    "type": "object",
    "properties": {"score": {"type": "integer"}},
    "required": ["score"],
}


def get_score(text):
    """Return the score, or None if the answer is not valid."""
    try:
        score = json.loads(text)["score"]
    except (ValueError, KeyError, TypeError):
        return None
    return score if type(score) is int and 0 <= score <= 100 else None


def ask(prompt, seed, model=MODEL, schema=SCHEMA):
    """Make one call. Return Ollama's full reply and how long it took."""
    start = time.perf_counter()
    reply = requests.post(
        URL,
        json={
            "model": model,
            "prompt": prompt,
            "format": schema,
            "stream": False,
            "options": {**SETTINGS, "seed": seed},
        },
        timeout=300,
    )
    reply.raise_for_status()
    return reply.json(), time.perf_counter() - start


def main():
    prompt = PROMPT.format(
        job=(HERE / "job.txt").read_text().strip(),
        resume=(HERE / "resume.txt").read_text().strip(),
    )
    OUT.parent.mkdir(exist_ok=True)

    # Load the model first so loading time doesn't count toward call 1.
    requests.post(
        URL,
        json={"model": MODEL, "options": {"num_ctx": SETTINGS["num_ctx"]}, "stream": False},
        timeout=300,
    ).raise_for_status()

    scores, times, invalid = [], [], 0
    with OUT.open("w") as f:
        for run in SEEDS:
            # Retry a bad answer once. The same seed would likely repeat it, so use a new one.
            for attempt, seed in enumerate([run, run + 1000], start=1):
                raw, seconds = ask(prompt, seed)
                score = get_score(raw["response"])
                times.append(seconds)
                f.write(json.dumps({
                    "run": run, "attempt": attempt, "seed": seed, "model": MODEL,
                    "settings": SETTINGS, "prompt": prompt, "score": score,
                    "seconds": round(seconds, 3), "raw": raw,
                }) + "\n")
                f.flush()
                print(f"run {run:2}  seed {seed:4}  score {score}  {seconds:.2f}s")
                if score is not None:
                    scores.append(score)
                    break
                invalid += 1

    print(f"\nScores ({len(scores)} valid): {scores}")
    print(f"Invalid answers: {invalid}")
    if len(scores) > 1:
        print(f"Mean: {statistics.mean(scores):.2f}")
        print(f"Standard deviation: {statistics.stdev(scores):.2f}")
    print(f"Seconds per call: {statistics.mean(times):.2f}")


if __name__ == "__main__":
    main()
