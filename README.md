# Kaggle Competitions

The things I use in every Kaggle competition: my workflow, general notes, and a training pipeline that can stop and continue on another machine. Each competition has its own repository.

## Competition repositories

| Repository | Task | Closes |
|---|---|---|
| [novartis-breastcancer](https://github.com/prayag-1771/novartis-breastcancer) | Rank breast cancer patients by how early the disease progresses | 18 Mar 2027 |
| [name-that-llm](https://github.com/prayag-1771/name-that-llm) | Identify which of 18 language models wrote a short passage | 14 Jan 2027 |

## How I work

1. Understand the problem, the data and the exact metric.
2. Study the best existing solutions.
3. Build validation that can be trusted, and a simple baseline.
4. Compare different methods on the same folds.
5. Improve the best two or three, one change at a time.
6. Tune parameters.
7. Scale up to larger models near the end.
8. Blend, remove what does not help, and submit.

Models are chosen by cross-validation, not by the public leaderboard. More general lessons are in [KAGGLE_NOTES.md](KAGGLE_NOTES.md).

## Pipeline

| File | What it does |
|---|---|
| [pipeline/resumable.py](pipeline/resumable.py) | Checkpoints. A stopped job continues from where it was |
| [pipeline/pacing.py](pipeline/pacing.py) | Decides how long to train: stops when a held-out score stops improving, or when the time limit is near |
| [pipeline/runner.py](pipeline/runner.py) | Runs a job on Kaggle, then Colab, then a local GPU, from the newest checkpoint. It can also work through a list of jobs |
| [pipeline/jobs/tputest](pipeline/jobs/tputest) | Shows what a Kaggle TPU session offers and how fast it trains |
| [pipeline/jobs/selftest](pipeline/jobs/selftest) | A small job that tests stopping and continuing |

Clone a competition repository inside this folder and run its jobs from here:

```bash
git clone https://github.com/prayag-1771/name-that-llm
python pipeline/runner.py quota                              # Kaggle GPU hours left
python pipeline/runner.py step name-that-llm/jobs/<job>      # start, check, resume or collect
python pipeline/runner.py watch name-that-llm/jobs/<job> 10  # repeat every 10 minutes until done
python pipeline/runner.py queue name-that-llm/queue.json 10  # work through a list of jobs, in order
```

A job is a folder with `job.json` (settings) and `train.py` (code). A queue is a list of jobs. Each one starts as soon as a machine is free, and it can wait for a date, a file, or other jobs. `runner.py` is set up for Windows with WSL. It needs the Kaggle CLI signed in, and the Google Colab CLI signed in inside WSL if Colab is used. It never submits to a competition.
