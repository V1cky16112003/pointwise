# TODOS

Open work on Pointwise. The shipped model, its results and its limits are in `README.md` and `docs/production.md`.

## P1 — Redeploy the demo page
**What:** `modal deploy deploy/modal_demo.py`, so the live page picks up the corrected tagline and limitations.

## P2 — Publish the Hugging Face page
**What:** Create a free static Space from `space/`, which embeds the Modal demo. Steps: `docs/modal-demo.md`.
**Depends on:** The redeploy above.

## P2 — Return 422 for deeply nested JSON
**What:** A `state` with hundreds of nested arrays raises `RecursionError` and returns a 500. Add a depth limit and a test.

## P2 — Make the queue-full 503 reachable on Modal
**What:** `max_inputs=16` in `deploy/modal_app.py` equals the server's queue limit, so Modal probably holds extra requests
back before the server can answer 503. Raise it above 17 and redeploy. Never load-tested on Modal.

## P3 — Documented limits, no fix planned
- The GPU lock does not serve waiting requests in order (`docs/production.md`, section 7).
- Accuracy on texts over 384 tokens was never measured, although the server accepts 4,096.
- The API key is optional and off by default.
- Whether the shutdown drain runs on Modal was never checked.

## Closed
- The original Banking77 classifier items (run all four training configs, `/model-info`, a cost line in the README) were
  dropped when the project became Pointwise. Their history is in `LOGBOOK.md`.
