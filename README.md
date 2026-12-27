# gpuqueue

**Leases, a fair queue and a dashboard for one machine's GPUs, models and CPU, shared by many projects and AI
agents at once.**

On a shared workstation or homelab box, a dozen coding agents and scripts all assume "the GPU is free",
"my model is still loaded", "nobody will swap it". Then one evicts another's model, two CUDA jobs OOM each
other, and a two-GPU run waits forever behind a stream of small jobs. gpuqueue is the one place where work
**announces, reserves, queues, revises and releases** compute, and where humans can see who holds what.

![The dashboard, running `gq-server --demo`](docs/dashboard.png)

**Live demo:** [gpuqueue-demo.tuomovendelin.fi](https://gpuqueue-demo.tuomovendelin.fi/) (a static snapshot made with `gq-export`, no backend behind it)

- Standard library Python only (3.11+), one SQLite file, no daemon on the GPU host required.
- Advisory: nothing is killed or blocked. Agents follow it because it answers the questions they otherwise
  guess at: may I start, which card, which model id, when is my turn.
- Works with [llama-swap](https://github.com/mostlygeek/llama-swap): models are booked like GPUs, and with the
  booking patch llama-swap places a booked model where it delays nobody.

## Why not Slurm, Kubernetes or Ray?

| Option | Fits | Doesn't fit here |
|---|---|---|
| **Slurm** (gres=gpu, backfill) | A real queue, GPU gres, time limits, backfill | Job-centric: it wants to launch the process. Long-running model servers and agents that call HTTP APIs don't fit. Heavy for one node. No "revise my ETA". |
| **HTCondor / Nomad** | Device plugins, scheduling | Same: they want to own the process, so every stack would be re-hosted. |
| **Kubernetes + Kueue / Volcano** | Quotas, queues, GPUs | A large migration of every stack for one box. |
| **Ray** | Logical resources, actors | Only for code written for Ray. |
| **GPUStack** | GPU-aware model serving | Replaces your model server; it does not reserve anything. |
| **Consul / etcd leases** | TTL leases, heartbeats | A primitive: no pools, queue, ETA or UI. gpuqueue borrows the idea. |
| **Prometheus + DCGM exporter** | GPU telemetry and history | Observes, does not coordinate. Use it next to gpuqueue if you like. |

The contention on a shared box is mostly not "who gets the GPU for a batch job". It is **which model a
shared server has loaded, and how long a heavy user will keep it busy**. That needs leases on models and
services as well as cards, from processes gpuqueue did not start.

## Try it in 30 seconds (no GPU needed)

    pipx install git+https://github.com/TKontu/gpuqueue     # or: uv tool install git+https://github.com/TKontu/gpuqueue
    gq-server --demo

Open http://127.0.0.1:8765/: simulated GPUs, invented projects queueing for them, a week of usage
history and per-job advice, changing as jobs come and go. Then drive it with the real client:

    export GQ_URL=http://127.0.0.1:8765
    gq status
    gq run -c gpu.big:1 -e 2m -n "my first lease" -- nvidia-smi || true
    gq advice --all

From a checkout instead: `python3 -m gpuqueue.demo`.

## Set up a real machine

    git clone https://github.com/TKontu/gpuqueue && cd gpuqueue
    cp resources.example.toml resources.toml      # describe your cards, CPU, RAM and services
    bin/gq-server start                           # broker on :8800, log in var/server.log
    ln -s "$PWD/bin/gq" ~/.local/bin/gq           # the client is one file

Keep it running with a cron line (`* * * * * /path/to/gpuqueue/bin/gq-server start`, a no-op when it is up).
The dashboard is on `http://<host>:8800/`. Optional: `.env` with `LLAMASWAP_URL` and `LLAMASWAP_API_KEY`
lets the broker follow llama-swap (which model is loaded where, requests in flight, load times).
`host/` holds optional scripts for the GPU host (power limits, fan curve, VRAM temperatures).

## Using it

**Run something under a lease.** `gq run` waits for its turn, sets `CUDA_VISIBLE_DEVICES`, heartbeats,
measures what the job used, and releases on exit:

    gq run -c gpu.big:1 -c cpu:4 -e 40m -n "fine-tune seed 3" -- python train.py
    gq run -c gpu.big:6GB -e 10m -- python small_eval.py         # a share of one card's memory
    gq run -c gpu.big:2 -e 3h -- torchrun --nproc-per-node 2 big.py

**Ask for a model, not a card.** `-c llm=<model>` books a model on the shared server. The lease tells you
which id to call, in `$GQ_MODEL` (several: `$GQ_MODELS`, in claim order). With llama-swap's booking patch,
the card is chosen when the model loads, so two projects that want the same model share it and nobody's
booked model is evicted:

    gq run -c llm=qwen-32b -e 30m -- python eval.py      # eval.py sends requests to $GQ_MODEL

**Learn what to claim.** Every `gq run` reports what the job really used, and after three runs of the same
job suggests a smaller or better claim. `gq advice` lists it per project; the dashboard has the table.
When a waiting job could start sooner with a smaller claim, `gq` says so. After three good runs of the same job,
`gq run` also tightens the claim and estimate to what the job really used (peak plus a margin), and sends a job
that never used 10 GB to an A2000 while a 3090 holds a loaded model, so the model is not evicted. It prints each
change; `--exact` keeps your claim as given.

**Other commands:** `gq status`, `gq claims` (what can be claimed), `gq lease --wait` for long-lived work,
`gq revise <id> --remaining 20m` (estimates should be honest), `gq release <id>`, `gq usage` (history, CSV),
`gq maintenance on` (hold new model jobs before restarting the model server).

## The queue

- Every waiting job gets a planned slot. A later job starts first only if that delays nobody's slot
  (conservative backfill), so a two-GPU job is not starved by a stream of one-GPU jobs.
- Projects take turns by machine time used, not by number of jobs. A job's own priority only orders the
  jobs of its own project.
- Levels from `resources.toml`: `high`, `medium`, everything else `low`. A job that waits long moves up one
  level per `promote_after_h` hours. Running work is never interrupted.
- **Interactive services first, within limits.** A service where a person waits (a web app, a bot) can be
  listed under `[live]`. Its short leases go before all other work, but only within a budget per repository
  (cards at once, card-minutes per hour), so development keeps moving. See [docs/SERVICES.md](docs/SERVICES.md)
  for the HTTP contract and `fake/gq_fake.py`, a fake broker for a service's own tests.
- A card can be paused (`paused` in `resources.toml`) when it overheats or is being repaired.

## A public dashboard without exposing the broker

    gq-export --out site/      # then upload site/ to any static host

The snapshot uses invented projects and jobs, and the busiest week of your machine's real usage history,
shifted to end at export time. The export refuses to write if a project name from your `resources.toml` or
a private IP address would end up in it.

## Development

    for t in tests/test_*.py; do python3 "$t"; done

Tests use `tests/resources.test.toml`, never your own configuration. `tests/test_contract.py` checks the
fake broker against a real one.

## License

MIT
