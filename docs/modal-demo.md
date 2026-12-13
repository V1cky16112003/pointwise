# The demo page on Modal

`demo/pointwise_app.py` is a Gradio page. `deploy/modal_demo.py` runs it as a small CPU function on Modal
(`pointwise-demo`). It holds no model: each click calls the service from `docs/modal.md` with the key, which only the
page's server sees. The demo never touches the GPU function except through that call.

## Deploy (after `docs/modal.md` works)

```bash
# the service's address, the .modal.run one from `modal deploy deploy/modal_app.py`
modal secret create pointwise-demo POINTWISE_URL=https://<you>--pointwise-serve.modal.run
modal serve deploy/modal_demo.py      # a temporary URL; open it, run each example, Ctrl-C
modal deploy deploy/modal_demo.py     # the permanent URL to share
```

`pointwise-key` already exists from `docs/modal.md`; the demo reuses it. Do not paste the key anywhere.

## Check it

1. Open the URL in a private window. Run each of the three examples.
2. Wait until the GPU has gone idle (over a minute with no requests), then run once more: the page should show
   "Waking up the GPU, about 20 seconds...", then the cards.
3. View the page source and the browser's network tab: neither may contain the key.
4. Run it 7 times in a minute: the 7th must say "Rate limit".

## Limits and costs

- Each visitor IP gets 6 runs a minute (`DEMO_RATE_LIMIT`). The limit is in memory and per container, and Modal's proxy
  may hide the real IP, so treat it as a speed bump. The spend limit in the Modal dashboard is the hard stop.
- The page itself sleeps after two idle minutes, so it can take a few seconds to open, on top of the GPU's 20.
- At most 4 questions, 10 options per question and 3,000 characters of state per run.
- `max_containers=1`: Gradio keeps a visitor's session in one container. Do not raise it.
- Anyone with the URL can wake the GPU; keep sharing it to people you mean to.
- The three examples were chosen from Pointwise's strongest tasks. All three gave the expected answer on the live page on
  2026-12-11: `card_not_arrived` (1.00), yes (0.79), and `positive` (0.99) with no complaint (p(yes) 0.02). The first run
  after idle took 20.4 s, later ones about 0.5 s. If one looks poor,
  edit `PRESETS` in `demo/pointwise_app.py` and redeploy.

## Show it on Hugging Face

Hugging Face charges for Gradio Spaces (checked 2026-12-11) but static Spaces are free. `space/` is a static page that
embeds the Modal page above, so the demo must be deployed on Modal first.

1. Check that `DEMO_URL` in `space/index.html` is the address `modal deploy deploy/modal_demo.py` prints.
2. On huggingface.co: New Space, name `pointwise`, SDK **Static**, visibility **Public**.
3. In the Space's Files tab, upload `space/README.md` and `space/index.html`, replacing the files already there.
4. Open the Space in a private window and repeat the checks above.

Never add `POINTWISE_API_KEY` to the Space: a static Space exposes its secrets to the browser. The Space makes the demo
easier to find, so keep a Modal spend limit set.
