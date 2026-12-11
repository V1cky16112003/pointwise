# Pointwise

**Pointwise answers up to 32 multiple-choice questions about a piece of text in one forward pass of a small model, and
returns a probability for every option instead of generated text.**

**[Try the live demo](https://v1cky16112003--pointwise-demo-web.us-east.modal.run)** (the first run after a quiet
minute is slow while the GPU wakes) · [Results](#results) · [Run it](#run-it) · [Operator's guide](docs/production.md)

| | |
|---|---|
| **+29.8 points** | accuracy on Banking77, which it never trained on, over the same base model without training (0.626 vs 0.328) |
| **About 7x faster** | than generating and parsing an answer per question, for 8 questions on one text (261 ms vs 1,890 ms on a T4) |
| **10,032 answers** | given under load and checked against one-at-a-time runs: largest probability difference 0.0036 |

**Main weakness:** it is not the most accurate small model overall. Qwen2.5-1.5B-Instruct, with no training at all,
scores higher on the pooled out-of-domain test (0.698 vs 0.678). Pointwise's probabilities are also only roughly
calibrated, so do not use them to automate decisions. What it offers is many structured answers in one fast pass.

<img src="docs/demo.gif" width="520" alt="The live demo answering three examples: routing a customer message, checking whether a passage answers a question, and reading the sentiment of a short text">

*The three examples on the live demo, with the GPU already awake. Pauses are shortened.*

## How it works

```mermaid
flowchart LR
    REQ["Request<br/>one state + up to 32 questions<br/>each with its own options"]
    subgraph SERVER["FastAPI server, one GPU"]
        GATE["Checks<br/>API key, size limits,<br/>bounded queue (503 when full)"]
        CACHE["State cache<br/>a repeated state<br/>is not read again"]
        subgraph MODEL["One forward pass"]
            BACKBONE["Qwen3-1.7B + LoRA<br/>questions share the state<br/>but cannot see each other"]
            HEAD["Pointer head<br/>scores each option<br/>against the question"]
            SOFTMAX["Softmax / T<br/>one distribution<br/>per question"]
        end
    end
    RESP["Response<br/>a probability for every option,<br/>no generated text"]
    GRAFANA["Grafana Cloud<br/>metrics, if configured"]

    REQ --> GATE --> CACHE --> BACKBONE --> HEAD --> SOFTMAX --> RESP
    SERVER -.-> GRAFANA
```

You send a *state* (a support chat, a ticket, a message) and a set of questions, each with its own fixed options.
Every answer is one of the options you declared, so it can never fall outside your schema.

- **Backbone:** Qwen3-1.7B-Base with a LoRA adapter (a small set of trained weights added to a frozen model), merged
  into the model when the server starts.
- **Pointer head:** instead of generating words, a small head compares the question with the end of each option and
  scores the match. A softmax turns one question's scores into probabilities.
- **Parallel questions:** the state is read once. A block attention mask keeps the questions from seeing each other
  (`src/pointwise/packing.py`).
- **Temperature:** one number, T = 1.516, fitted on development data, softens over-confident scores. It never changes
  which option wins.

The API follows TypeSafe's public `POST /v1/systemone` contract. The design is reconstructed from public clues about
TypeSafe's Jev and from Kev, an open Jev-like model by Jared Palmer; TypeSafe has not published Jev's internals. See
[the architecture](docs/designs/pointwise-architecture.md) and [the plan with every run log](docs/designs/pointwise-plan.md).

## What I learned

- **The right baseline changes the story.** Against its own base, fine-tuning looked like a clear win. Adding an
  untrained instruct model as a baseline showed a small model that was already better overall.
- **One temperature cannot fix every task.** Scaling cut the calibration error on TweetEval (0.092 to 0.038) but raised
  it on QNLI (0.019 to 0.082). The pooled number hides errors that cancel.
- **Random traffic is much harder than steady traffic.** At about 2 requests a second, a third of capacity, p95 latency
  was 317 ms, against 141 ms for one client sending requests back to back.
- **Profile first.** Most of the time was real GPU work, so merging the adapter helped (p95 233 to 160 ms) and
  tidying Python would not have.

## Results

Measured on 2,500 held-out questions, 500 from each of five sources that were never trained on. "Pooled" is the four
out-of-domain sources without Banking77 (2,000 questions). Gaps have paired bootstrap 95% intervals. Full report:
[`reports/pointwise-results.md`](reports/pointwise-results.md).

**Accuracy** (best in bold):

| Source | Pointwise | Qwen3-1.7B-Base (its own base, no training) | Qwen2.5-1.5B-Instruct (no training) |
|---|---|---|---|
| Banking77 (77 options) | **0.626** | 0.328 | 0.436 |
| TweetEval sentiment | **0.652** | 0.446 | 0.594 |
| QNLI | 0.818 | 0.790 | **0.854** |
| PAWS | 0.750 | 0.754 | **0.808** |
| Emotion | 0.492 | **0.572** | 0.536 |
| **Pooled out-of-domain** | 0.678 | 0.640 | **0.698** |
| Pooled calibration error (ECE) after T, lower is better | 0.056 | 0.109 | **0.052** |

**Where it wins:**
- **Against its own base:** +3.8 points pooled (CI [+1.8, +5.8]), driven by +20.6 on TweetEval. Banking77, outside
  the pool, gained +29.8.
- **Against Qwen2.5-1.5B-Instruct:** +19.0 on Banking77 (CI [+14.0, +24.2]) and +5.8 on TweetEval (CI [+0.8, +10.6],
  borderline).
- **Option order:** shuffling the options changes 21% of its Banking77 answers, against 61.5% for its own base.

**Where it loses:**
- **Against Qwen2.5-1.5B-Instruct overall:** -2.0 points pooled (0.678 vs 0.698, CI [-4.0, -0.1], borderline), with
  PAWS -5.8 (CI [-9.6, -2.0]) and Emotion -4.4 (CI [-8.0, -1.0]).
- **Emotion, against its own base:** -8.0 points (CI [-11.8, -4.2]).
- **Picking out safe answers:** to stay within 5% errors it could answer only 0.4% of the pooled questions, against
  17.1% for Qwen2.5-1.5B-Instruct.

**Calibration is mixed.** *ECE* (expected calibration error) is the average gap between stated probability and actual
accuracy. After temperature scaling, Pointwise's pooled ECE of 0.056 is lower than its own base's (0.109), slightly
higher than Qwen2.5-1.5B-Instruct's (0.052), and over the 0.05 target set before training. ECE values have no
confidence intervals.

**What was measured is the top probability, not the API's `confidence` field.** ECE uses the largest value in
`probabilities`. `confidence` is a separate 0-1 certainty score: 0 means all options look equal and 1 means all the
weight is on one. It is not the chance of being right.

### Speed, on one T4 GPU

| Questions on one ~512-token text | Pointwise, one pass | Generate and parse, one question at a time |
|---|---|---|
| 1 | 196 ms | 223 ms |
| 8 | 261 ms | 1,890 ms |

Medians, with the adapter unmerged; generation uses the same base model, capped at 8 new tokens. For 8 questions
Pointwise reads 680 input tokens against 4,365, or 6.4x fewer ([`reports/pointwise-tokens.md`](reports/pointwise-tokens.md)).

The server as shipped, with the adapter merged and 8 questions per request on a ~525-token text:

- **One request:** p95 160 ms for a new text (the target was 150 ms) and 58 ms for a repeated one
  ([`reports/pointwise-serving.md`](reports/pointwise-serving.md)).
- **Random arrivals:** p95 511 ms at 4 requests a second. The GPU is full at about 6, and extra requests get a quick 503
  instead of a growing wait ([`reports/pointwise-load.md`](reports/pointwise-load.md)).
- **Correct under load:** of 10,032 answers, 4 changed their top option, all on near ties.
- **Clean shutdown:** stopped under load, it finished all 32 requests already sent and exited in 2.9 s. In a second run
  it finished 30 of 31 and answered the other with a 503.

## Known limitations

The full table, with sources, is in [`docs/production.md`](docs/production.md#7-known-limitations). In short:

- **Not for automated decisions.** Keep a person or a later check in the loop.
- **Weak tasks:** emotion and paraphrase questions.
- **Long texts are untested.** The server accepts texts far longer than any it was trained on; accuracy on them was
  never measured.
- **One seed.** The shipped model is a single training run, so some gaps could shift in a rerun.
- **Not tested:** the Docker image on a GPU, and load or shutdown on Modal. The load tests ran the same server on Kaggle.
- **The demo is not evidence.** Its examples come from the stronger tasks and were not scored; use the tables above.

## Run it

You need one NVIDIA GPU (a T4 or better), or a Modal account.

- **Docker or bare Python:** [`docs/production.md`, section 2](docs/production.md#2-run-it)
- **Modal, scaling to zero:** [`docs/modal.md`](docs/modal.md), and [`docs/modal-demo.md`](docs/modal-demo.md) for the demo page
- **Monitoring with Grafana Cloud:** [`docs/monitoring.md`](docs/monitoring.md)

Set `POINTWISE_API_KEY` anywhere but your laptop: without it the server accepts every request. Then call
it, with `KEY` set to that key. On Modal, use your `.modal.run` URL in place of `localhost:8000`.

```bash
curl -s localhost:8000/v1/systemone -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' -d '{
  "state": "Shoes arrived two weeks late and in the wrong size. Also two charges on my card.",
  "questions": {
    "department": {"type": "choice", "instructions": "Which team should handle this?",
                   "criteria": {"returns": "Refunds, wrong items", "shipping": null, "billing": "Charges"}},
    "escalate":   {"type": "noul", "instructions": "Does this need urgent human attention?"}
  }}'
```

```json
{"model": "pointwise-latest",
 "answers": {
   "department": {"type": "choice", "choice": "returns", "confidence": 0.322,
                  "probabilities": {"returns": 0.548, "shipping": 0.102, "billing": 0.350}},
   "escalate":   {"type": "noul", "noul": 0.588}},
 "usage": {"input_tokens": 60, "output_tokens": 0}}
```

These probabilities are a real answer, rounded, from [`reports/pointwise-mac-smoke.md`](reports/pointwise-mac-smoke.md).
`confidence` is worked out from them with the API's formula, and shows the difference described above: the top
probability is 0.548, but `confidence` is 0.322. There are three question types:

- `choice`: pick one of the named options.
- `noul`: return the probability of yes.
- `score`: return the expected level on an ordered scale.

## Repo layout

```
src/pointwise/          the model: API schema, encoding, packing, pointer head, training, metrics
src/pointwise/data/     training-data converters (public sources, policy generator, rule records)
src/serve.py            the FastAPI server; src/serve_ops.py (auth, request ids, drain), src/serve_main.py (runner)
src/telemetry.py        OpenTelemetry metrics, off unless configured
deploy/, Dockerfile     Modal apps (service and demo page) and the CUDA image
demo/pointwise_app.py   the Gradio demo page (demo/app.py is the older classifier demo)
space/                  a static Hugging Face page that embeds the demo
weights/                the shipped state.pt (Git LFS) and metrics.json
reports/                evaluation, latency, load and token reports, with raw JSON
docs/                   operator's guide, Modal, monitoring (with a Grafana dashboard) and demo guides
docs/designs/           architecture, plans and run logs for every phase; docs/superpowers/specs/ holds design specs
diagrams/               architecture.mmd is the diagram above; phase0-classifier.* is the original project
scripts/, notebooks/    Kaggle jobs, evaluation, latency profiling, load tests, token counts
tests/                  CPU tests on tiny random models, no GPU needed
TODOS.md, LOGBOOK.md    open items, and the original project's log
```

The repo also holds the project it grew from, a LoRA vs QLoRA Banking77 classifier (`src/train.py`, `src/evaluate.py`,
`configs/task.yaml`; [design](docs/designs/lora-finetuning-banking-intent-classifier.md)). The code from before
Pointwise is on the `legacy-main` branch.

## Development

Install torch from the index that matches your machine (see the header of `requirements-serve.txt`), then:

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-serve.txt
pytest tests -q -rs
```

The serving tests need `peft`, `httpx` and the `Qwen/Qwen2.5-1.5B-Instruct` tokenizer in the Hugging Face cache, and
skip without them; `-rs` lists what was skipped. CI fails if they skip. `tests/test_production_doc.py` checks that the
settings table in `docs/production.md` matches the code.

GPU jobs run on Kaggle (T4 x2): `notebooks/kaggle_pointwise_job.ipynb` clones the repo and runs `scripts/kaggle_job.py`,
which decides the job, so a new job needs no notebook edit. Use Save Version, then Save & Run All.

## License

[MIT](LICENSE)
