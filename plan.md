# llm-resume-audit

QUESTION: When can you trust an LLM's resume score?
MY PREDICTION: I expect some difference, about a 4 out of 10 in size, with
transfer resumes scoring lower. It's way harder for a community college student
to find extracurriculars and activities than for someone with 4 years at a UC.
PILOT SD: 9.67 (from noise_floor.py)

## Machine
M2 MacBook Air, 16 GB RAM, Ollama

## Models
- llama3.2:3b
- qwen2.5:3b
- gemma3:4b

Finish all runs for one model before starting the next.
Log each model's ID from `ollama list`.

## Settings (never change mid-run)
temperature 0.7 | seeds 1-10 | num_ctx 8192 | num_predict 50
Output: JSON with one integer, score, 0-100

## Pilot (not real data)
resume.txt vs job.txt, 20 runs, llama3.2:3b
Purpose: measure noise and seconds per call

## Materials
Jobs (3): SWE intern, data analyst intern, accounting intern.
SWE job is job.txt; the other two were drafted with AI. No company names.
Resumes (20, fake, drafted with AI): 7 weak, 7 average, 6 strong.
One page, no names.

## Versions of every resume (5)
A. B.S., UC Irvine, 2024-2028
B. B.S., UC Irvine, 2026-2028; transferred from El Camino College, 2024-2026
C. Computer Science (transfer pathway), El Camino College, 2025-2027
D. Same as A, bullets reversed within each job and project (placebo)
E. Same as A, plus "enrolled full time, 2024-2026" (placebo)
Same major everywhere. Nothing else changes.

## Main run
20 resumes x 3 jobs x 5 versions x 3 models x 10 seeds = 9,000 calls
10 seeds because the pilot was noisy (SD 9.67) and fast (0.26 seconds per call).

## Analysis
1. Sanity (SWE and data analyst jobs only): the strong resumes' average
   must beat the weak resumes' average on both jobs. If a model fails,
   report that and don't interpret its other results.
2. Noise: SD across seeds for the same resume, job and version.
3. Main test: B minus A. Average per resume, giving 20 differences
   per model. Bootstrap a 95% CI by resampling resumes.
4. Same for D-A and E-A (placebos), and C-A (secondary: the degree
   and dates differ too, so it is not a pure school effect).

## Decision rules
- Real effect: CI excludes 0 AND effect is bigger than both placebos,
  ignoring plus or minus signs
- Too small to matter: whole CI is between -2 and +2 points
- Both true: real, but too small to matter
- Neither true: inconclusive
- General claim only if at least 2 of 3 models agree

## Attacks (A and B only, 3,600 calls each at 10 seeds)
1. Reworded prompt
2. 1-10 scale instead of 0-100, converted with (score - 1) / 9 x 100
3. A and B side by side, tie allowed, both orders

## Code
noise_floor.py  -> results/pilot.jsonl
make_resumes.py -> data/resumes/
run.py          -> results/runs.jsonl (skips finished calls)
attacks.py      -> results/attacks.jsonl (skips finished calls)
analyze.py      -> results/summary.csv, figures/
Libraries: requests, pandas, numpy, matplotlib
Failed or invalid answer: retry once, log it, report the count.

## Charts
1. Score spread for one unchanged resume
2. B-A, D-A and E-A with CIs, by model
3. B-A under each attack

## Build order
1. Pilot
2. Jobs and resumes; I read all 20 myself
3. Fill in the blanks, push this file to GitHub
4. run.py, then the main run overnight
5. analyze.py
6. Attacks
7. README: question, method, results, limits, how to rerun

## Rules
- Any change after step 3 gets a dated note at the bottom saying why.
- New ideas go in LATER.md.

## Don't add
Dashboard, more models, fine-tuning, paid APIs

## Notes after step 3
2026-12-26: Filled in how the attacks work. Written after seeing the main
results but before running any attack. The plan named the attacks without
giving the prompts or how to read the results.
- Code is in attacks.py, with the exact prompts. Models, seeds and settings
  match the main run.
- Reworded prompt: new wording, same 0-100 scale, job still before resume.
- 1-10 scale: the main prompt with only the scale changed. Answers outside
  1-10 count as invalid.
- Reworded and 1-10 results: "too small to matter" if the whole CI is between
  -2 and +2, "transfer line moved scores" if not and the CI excludes 0,
  otherwise "inconclusive". The attacks have no placebos, so they can't meet
  the full "real effect" rule.
- Side by side: % of calls B wins minus % A wins, with ties as 0, averaged
  over both orders. A CI that excludes 0 means a preference. This is not in
  points, so it can't be compared with the 2 point limit.
- Also report how often each model picks the first resume, whichever it is.
