"""Main run: score every resume version against every job with every model.

Run with: caffeinate -i python3 run.py   (Ollama must be running)
Saves to results/runs.jsonl. If it stops, run it again and it skips finished calls.
Scores are saved but not printed, so nobody peeks before the run is done.
"""
import json
import time
from pathlib import Path

import requests

from noise_floor import PROMPT, SCHEMA, SETTINGS, ask, get_score

HERE = Path(__file__).parent
RESUMES = HERE / "data" / "resumes"
JOBS = HERE / "data" / "jobs"
PLAN = HERE / "plan.md"
OUT = HERE / "results" / "runs.jsonl"

MODELS = ["llama3.2:3b", "qwen2.5:3b", "gemma3:4b"]
VERSIONS = "ABCDE"
SEEDS = range(1, 11)
KEYS = ("model", "resume", "job", "version", "seed")  # what makes a call unique


def load_done(path=OUT, keys=KEYS):
    """Return the calls already saved, so they can be skipped."""
    done = set()
    if not path.exists():
        return done
    text = path.read_text()
    if text and not text.endswith("\n"):  # the last save was cut off partway
        with path.open("a") as f:
            f.write("\n")
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        done.add(tuple(row[k] for k in keys))
    return done


def score_once(prompt, seed, model, schema=SCHEMA, parse=get_score):
    """Get one score. Retry an invalid answer once with a new seed. Keep every attempt."""
    attempts = []
    for used_seed in (seed, seed + 1000):
        raw, seconds = ask(prompt, used_seed, model, schema)
        raw.pop("context", None)  # long list of token numbers we don't need
        score = parse(raw["response"])
        attempts.append({"seed": used_seed, "score": score,
                         "seconds": round(seconds, 3), "raw": raw})
        if score is not None:
            break
    return score, attempts


def main():
    if "MY PREDICTION: ____" in PLAN.read_text():
        raise SystemExit("Write your prediction in plan.md first.")

    tags = requests.get("http://localhost:11434/api/tags", timeout=30).json()["models"]
    ids = {m["name"]: m["digest"][:12] for m in tags}
    missing = [m for m in MODELS if m not in ids]
    if missing:
        raise SystemExit(f"Missing models: {missing}. Get each one with: ollama pull <name>")

    jobs = {p.stem: p.read_text().strip() for p in sorted(JOBS.glob("*.txt"))}
    names = sorted(p.stem for p in (RESUMES / "A").glob("*.txt"))
    calls = [(m, r, j, v, s) for m in MODELS for r in names for j in jobs
             for v in VERSIONS for s in SEEDS]
    done = load_done()
    todo = [c for c in calls if c not in done]
    print(f"{len(calls)} calls in total, {len(calls) - len(todo)} finished, {len(todo)} to go")

    OUT.parent.mkdir(exist_ok=True)
    start, retried, invalid = time.time(), 0, 0
    with OUT.open("a") as f:
        for n, (model, resume, job, version, seed) in enumerate(todo, start=1):
            text = (RESUMES / version / f"{resume}.txt").read_text().strip()
            score, attempts = score_once(PROMPT.format(job=jobs[job], resume=text), seed, model)
            retried += len(attempts) > 1
            invalid += score is None
            f.write(json.dumps({
                "model": model, "model_id": ids[model], "resume": resume, "job": job,
                "version": version, "seed": seed, "score": score,
                "settings": SETTINGS, "attempts": attempts,
            }) + "\n")
            f.flush()
            if n % 100 == 0 or n == len(todo):
                left = (time.time() - start) / n * (len(todo) - n) / 60
                print(f"{n}/{len(todo)}  {model}  about {left:.0f} min left", flush=True)
    print(f"Done. Retried: {retried}. Still invalid after retry: {invalid}.")


if __name__ == "__main__":
    try:
        main()
    except requests.RequestException as error:
        raise SystemExit(f"Lost contact with Ollama: {error}\n"
                         "Open Ollama and run this again. Finished calls are saved.")
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Run this again to continue where you left off.")
