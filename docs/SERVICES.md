# gpuqueue for running services

For a service that runs without an agent (a web app, a worker, a bot) and calls the shared
models, MinerU or ComfyUI. Agents use the `gq` command instead; see `README.md`.

**Why book at all.** The models run behind one llama-swap on shared cards. A request that loads a model
can push out a model another project has booked, and that project's work then stalls. A lease tells gq,
and through it llama-swap, that the model is in use, and gives the service a place in the queue.

## Base address

    http://<broker host>:8800                   (the broker's port, GQ_PORT)

Make the address a setting of the service. With no setting the service books nothing and calls the
models directly: it must also work in a home without gpuqueue.

## A live service

The owner can list a service's repository in `resources.toml` under `[live]`. Its leases then go before
all other work, so a person waiting on a screen is served first. Limits keep development work moving:

- A live lease must say `"service"` in its holder, and its `"repo"` must be listed. Agents' jobs never
  get the live level, even from the same repository.
- Its estimate at booking is at most 15 minutes (`max_est_min`). Book a small batch. If it runs longer,
  extend it while it runs: gq shows it as late, but never ends it.
- It never takes a card from running work. It starts at once when its model is already loaded or booked
  (it shares it). Otherwise it waits for the next card that frees up.
- Per listed repository, shared by all its services: GPU cards held at once by its live leases (`cards`,
  default 1, a share counts as part) and card-minutes in the last hour (`card_min_per_hour`, default 30).
  Naming more services does not add allowance. Beyond either limit its live leases wait at the
  repository's normal level (usually low). Their `level` still shows `live`.

A service that is not listed can use everything below, at the level of its repository.

## The calls

All bodies are JSON. Errors answer 4xx with `{"error": "..."}`. Times are Unix seconds.

**1. Book.** `POST /leases`

    {"holder": {"repo": "pantry-app", "service": "receipt-worker", "note": "receipt 1234"},
     "claims": ["llm=qwen-32b"],
     "est": 600,
     "heartbeat": true,
     "max_wait": 1800}

- `claims`: a list of strings. `llm=<plain model name>`, `mineru`, `comfyui`, `comfyui.a2000`,
  `gpu.a2000:4GB`, `cpu:2`, ... (`gq claims` lists them). Use plain model names, never
  `c0.`/`c2.`: llama-swap then places the model where it delays nobody.
- `est`: seconds, or text such as `"10m"`. Must be positive.
- `heartbeat`: true for a service. The lease then ends 300 s after the last sign of life.
- `max_wait` (optional, seconds): gq cancels the lease if it has not started by then (`end_reason`
  `"max_wait"`). Delete the lease yourself if you give up sooner.

Answer `201` with the lease (below), plus `"pass"`: a secret shown only this once. Keep it in memory only.

**2. Wait.** `GET /leases/<id>/wait?timeout=60` returns when the lease is granted, or after `timeout`
seconds (at most 120) with it still queued. It also counts as a heartbeat. Call it again until `state` is
`granted`; any other state means the lease ended.

**3. Use.** Send model requests to llama-swap with the pass as the API key, and to the model in `models`:

    Authorization: Bearer <pass>
    {"model": "<models[0]>", ...}

`models` lists the plain names of the `llm` claims, in claim order. llama-swap chooses the card when the
model loads; `GET /leases/<id>` shows the card id in `resolved` once it is known.

Today the pass check only reports (llama-swap logs requests without a booking and still serves them).
A wrong or ended pass already gets `403`. Known gaps, to be fixed before the check refuses anything:
MinerU through the edge on `:8008` does not pass the pass on (send no key there for now), and ComfyUI's
own calls bypass llama-swap (keep the shared key for ComfyUI).

**4. Stay alive.** `POST /leases/<id>/heartbeat` every 60 s while the lease is queued or running
(the wait call counts too). Past its estimate, extend: `PATCH /leases/<id>` with `{"extend": "10m"}` or
`{"est_remaining": "5m"}`.

**5. Release.** `DELETE /leases/<id>` on every path, also after errors. A queued lease is cancelled.

## The lease

Fields a service may rely on:

    id            text
    state         queued | granted | released | expired | cancelled
    level         live | high | medium | low
    claims        the claims as booked
    models        plain model names of the llm claims, in claim order
    resolved      what it holds, with the card id once llama-swap has placed a model
    created, granted_at, est_end
    overdue       running past est_end
    end_reason    why it ended (e.g. "max_wait", "no heartbeat", "exit 0")
    queue_pos, predicted_start      while queued (predicted_start may be null)

## When gq cannot be reached

Today: go on without a lease, with the normal key, and log it. Run the broker so that it restarts on its
own (a cron line calling `gq-server start` every minute is enough), but expect short gaps while it is
updated.

Once passes are required (the owner decides when): llama-swap keeps the last bookings it knows for 10
minutes, then accepts only passes it already knows, and unknown passes get `503`. Treat `403` and `503`
from the gateway as busy: keep the work queued and try again later.

## Testing

`fake/gq_fake.py` is a fake broker with the same calls and field names, standard library only. Copy it into
your tests, or run it: `python3 gq_fake.py --port 8899`. Tests steer it through `/_fake/*` (grant now,
never or by hand, expire a lease, pretend to be down). `tests/test_contract.py` runs the same checks against
the real broker and the fake, so they stay in step. Unit tests must never call the real gateway.
