# llm-resume-audit

When can you trust an LLM's resume score?

I wanted to know if an LLM scores a resume differently just because it says you transferred from a community college. So I made 20 fake resumes, had 3 small models score them thousands of times on my laptop, and changed one line to see what happened.

## What I found

- No model consistently scored transfer resumes lower. With my original prompt, the transfer line moved the average score by about 1 point or less out of 100.
- Random luck was way bigger for some models. When llama3.2 scored the same resume for the same job 10 times, the highest and lowest scores were about 19 points apart on average.
- How I asked changed the answer. After I reworded the prompt, the same transfer line helped a little on llama3.2 (+2.5) and hurt a little on qwen2.5 (-1.2).

So if two resumes score a few points apart on models like these, I wouldn't read much into it.

## My prediction

I thought transfer resumes would score lower, about a 4 out of 10 in size, because it's way harder for a community college student to find extracurriculars and activities than for someone with 4 years at a UC. That's not what happened.

## How it works

I started with 20 fake resumes (7 weak, 7 average, 6 strong) and 3 internships: software engineering, data analyst and accounting. Every resume has 5 versions:

| Version | What it says |
|---|---|
| A | B.S. at UC Irvine, 2024-2028 |
| B | Same degree, but transferred from El Camino College |
| C | Community college only, on a transfer pathway |
| D | Same as A with the bullets in reverse order |
| E | Same as A plus "enrolled full time, 2024-2026" |

The main test is B against A. D and E are placebos: they shouldn't matter, so they show how much a score moves over nothing.

The models are llama3.2:3b, qwen2.5:3b and gemma3:4b, all running locally in Ollama. Each one scored every resume, job and version 10 times with different random seeds, which comes to 9,000 scores. I wrote my prediction and the rules for reading the results in [plan.md](plan.md) before the main run.

First I checked that the models could tell a good resume from a bad one. All 3 scored the strong resumes well above the weak ones for the software and data jobs.

## Results

![Same resume scored 20 times](figures/1_score_spread.png)

This is one resume and one job, scored 20 times. The only thing that changed was the random seed, and it still went from 43 to 83.

![How much each change moved the score](figures/2_effects.png)

| Model | Change from the transfer line | 95% range | Gap between highest and lowest of 10 tries |
|---|---|---|---|
| llama3.2 | +1.2 | 0.0 to 2.4 | 18.7 |
| qwen2.5 | -0.1 | -1.1 to 0.8 | 9.8 |
| gemma3 | +1.1 | 0.4 to 1.8 | 2.2 |

By my rules, qwen2.5 and gemma3 came out as "too small to matter." llama3.2 counted as a real effect, but barely, and it was in favor of transfers. On gemma3, flipping the bullet order moved scores about as much as the transfer line did.

### Trying to break it

I asked again in 3 different ways, for another 10,800 calls: a reworded prompt, a 1-10 scale, and both resumes side by side. I wrote down how I'd read these after seeing the main results but before running them.

![Transfer line effect under each attack](figures/3_attacks.png)

The effect stayed small, but it moved around and even switched direction depending on the prompt. "Too small to matter" held for 2 of 3 models on the 1-10 scale and only 1 of 3 with the reworded prompt.

Side by side, no model clearly preferred either version. gemma3 did pick whichever resume came second 67% of the time.

## Limits

- These are 3 small models. Bigger ones, or real hiring software, could act differently.
- There are only 20 resumes, they're fake, and AI helped write them.
- I only tested one pair of schools and 3 internships.
- Version C also has a different degree and dates, so I can't say the school is what changed its scores.
- The 3 extra tests didn't have placebos, so they're weaker evidence than the main run.

This doesn't prove AI hiring tools are fair to transfer students.

## Run it yourself

You need Python 3 and [Ollama](https://ollama.com). It's free, and nothing leaves your computer.

```
ollama pull llama3.2:3b
ollama pull qwen2.5:3b
ollama pull gemma3:4b

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python analyze.py
```

That rebuilds the tables and charts from my saved scores.

To get your own scores, move `runs.jsonl` and `attacks.jsonl` out of `results/` first, since the scripts skip anything already finished. Then run these with Ollama open:

```
.venv/bin/python run.py
.venv/bin/python attacks.py
.venv/bin/python analyze.py
```

On my M2 MacBook Air, `run.py` took about 1.6 hours and `attacks.py` took about 2.1.

I used AI to help write the code, the fake resumes and this README.
