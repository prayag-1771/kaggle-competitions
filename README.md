# Kaggle Competitions

Solutions, experiments and shared tooling for the Kaggle competitions I enter. Each competition has its own folder with notes, every experiment and its score, and the training code.

## Competitions

| Competition | Task | Metric | Closes | Status | Best CV | Public LB |
|---|---|---|---|---|---|---|
| [Name That LLM](name-that-llm/) | Identify which of 18 language models wrote a short passage | Balanced accuracy | 14 Jan 2027 | Validation and baseline done, training encoders | 0.352 | – |

## How I work

1. Understand the problem, the data and the exact metric.
2. Study the best existing solutions.
3. Build validation that can be trusted, and a simple baseline.
4. Compare different methods on the same folds.
5. Improve the best two or three, one change at a time.
6. Tune parameters.
7. Scale up to larger models near the end.
8. Blend, remove what does not help, and submit.

Models are chosen by cross-validation, not by the public leaderboard.

## Layout

```
pipeline/             shared tools
  resumable.py        checkpointing: a stopped job continues from where it was
  runner.py           runs a job on Kaggle, then Colab, then a local GPU
<competition>/
  NOTES.md            problem, rules, findings, decisions
  PLAN.md             what I intend to try, and in what order
  experiments.csv     every experiment and its score
  validate.py         folds and scoring shared by every experiment
  jobs/               one folder per training job (job.json, train.py)
KAGGLE_NOTES.md       general notes on competing
```

## Running a job

```bash
python pipeline/runner.py quota                                 # Kaggle GPU hours left
python pipeline/runner.py step name-that-llm/jobs/<job>         # start, check, resume or collect
python pipeline/runner.py watch name-that-llm/jobs/<job> 10     # repeat every 10 minutes until done
```

`runner.py` is set up for Windows with WSL. It needs the Kaggle CLI signed in, and the Google Colab CLI signed in inside WSL if Colab is used. It never submits to a competition.

Kaggle rules require publicly shared competition code to be posted on Kaggle as well, so code published here for a running competition also gets a public Kaggle notebook.

Competition data is not included. Download it from Kaggle after accepting each competition's rules.
