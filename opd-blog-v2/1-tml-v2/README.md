# 1-tml-v2: 1b again, with an eval curve worth plotting

1b (`../1-tml/`) reproduced Thinking Machines' OPD result only at their sampling: its final eval took 1a from 62.0 to
69.4 on AIME 2024 at temperature 1.0 (Thinking Machines: 60 to 70). Its in-training eval could not show that rise. It
sampled at Qwen's settings (temperature 0.6), where 1b gains less, and it took 8 samples a problem, so a point moved
by about 3 points from noise alone (`plan/opd-blog/results.md` in the workspace, section 1).

1b-v2 trains exactly as 1b did and measures differently. Training writes an export every 5 steps. Other nodes score
each export with the harness of the final evals (`../0-evals/run.sh`), at Thinking Machines' sampling, with 32 samples
a problem, while training goes on.

Everything of 1b-v2 carries `v2` in its name:

| What | Name |
|---|---|
| Training job and W&B run (project `opd-blog-v2`) | `opd_1b_v2_ot3sft8b_from_qwen3_8b` |
| Eval curve, one W&B run on the training step axis (project `opd-blog-v2`) | `opd_1b_v2_eval_curve_tml_32_samples` |
| Final eval at 64 samples (project `opd-blog-v2-evals`) | `eval_opd_1b_v2_final_tml` |
| Last export on the Hub | `kyuds/opd-blog-v2/opd_1b_v2_ot3sft8b_from_qwen3_8b_step150` |
| Curve worker jobs | `eval_curve_1b_v2_b200_4`, `eval_curve_1b_v2_b200_5` |

## The runs

Stage 4 of `../config.sh`'s job table, on three B200 nodes of their own (`b200-3` to `b200-5`; the `b200-1` and `b200-2`
of the table's earlier stages are other, deleted machines):

| Node | Job | What |
|---|---|---|
| b200-3 | `opd_1b_v2_ot3sft8b_from_qwen3_8b` ([`opd.sh`](opd.sh)) | Starts the curve's hub on this node, then trains on all 8 GPUs: 1b's recipe, an export every 5 steps |
| b200-3 | `eval_opd_1b_v2_final_tml` | Then the last export at 64 samples, as `eval_opd_1b_final_tml` scored 1b |
| b200-3 | `eval_curve_1b_v2_b200_3` ([`eval.sh`](eval.sh)) | Then a curve worker on its 8 GPUs, for the points still waiting |
| b200-4 | `eval_curve_1b_v2_b200_4` ([`teacher_and_eval.sh`](teacher_and_eval.sh)) | Serves the teacher, Qwen3-8B, on 4 GPUs (4 engines of 1); a curve worker on the other 4 |
| b200-5 | `eval_curve_1b_v2_b200_5` ([`eval.sh`](eval.sh)) | A curve worker on all 8 GPUs |

The curve ([`curve.py`](curve.py)). The **hub** runs on b200-3 beside training, started detached by `opd.sh` so it
outlives the training job. It:
- hands one step at a time to whichever worker asks;
- serves that step's model files over the internal network;
- takes back the scores and logs them to W&B in step order.

Step 0 is 1a itself. Steps 5 to 150 are the exports.

A **worker** downloads a step's model (33 GB: SkyRL exports fp32), scores it with `0-evals/run.sh` on its GPUs,
posts the scores, deletes the model and asks again. It stops when every step is scored. The hub deletes a scored
export unless it is step 50, 100 or 150.

Robustness:
- A worker silent for 30 minutes loses its step to the next one that asks.
- A worker that restarts gets its own unfinished step back, and `run.sh` resumes that eval where it stopped.
- An export that a preemption cut off halfway is never rewritten (the resumed run starts after it), so it is skipped
  and listed as missing.

## The parameters

Training: 1b's, value for value, in `opd.sh`'s HYPERPARAMETERS block with their sources (and `../1-tml/README.md`'s
table). Everything that differs from 1b is about measurement:

| Setting | 1b | 1b-v2 | Where |
|---|---|---|---|
| In-training eval | every 5 steps, 8 samples, temperature 0.6, top-p 0.95, top-k 20, 32,768 tokens | off | `opd.sh` `EVAL_EVERY=0` |
| HF export | every 50 steps | every 5 | `opd.sh` `EXPORT_EVERY` |
| Curve: when | (the in-training eval) | every export, on b200-4 and b200-5 | `curve_lib.sh` `CURVE_EVERY` |
| Curve: sampling | | `0-evals/run.sh` preset `tml`: temperature 1.0, top-p 1.0, no top-k, 38,912 tokens | `CURVE_PRESET` |
| Curve: samples a problem | 8 | 32 (1,920 answers a point) | `CURVE_SAMPLES` |
| Curve: harness | SkyRL's eval in the trainer | `0-evals/run.sh`, the final evals' harness (grader, AIME files, chat template) | `curve.py` |
| Teacher's node | h100-6, 8 engines of 1 H100 | b200-4, 4 engines of 1 B200 | `../config.sh` `V2_TEACHER_SERVERS` |
| Final eval | `eval_opd_1b_final_tml`: 64 samples, `tml` | `eval_opd_1b_v2_final_tml`: the same | `../config.sh` |

**Why 32 samples:** the binomial standard error of a point is then at most 1.6 points a year (1.2 for both years
together), against 3.2 at 8. That is small next to the 7-point rise 1b's final evals saw at this sampling.

**Why Thinking Machines' sampling:** it is the one where section 1's result shows.

**The teacher's layout:** it changes the clock, not the scores. 1b waited on its teacher for 6% of a step with 8 H100
engines. 4 B200 engines are ASSUMED to keep up as well.

## How it is compared and what is measured

- The curve: `eval/aime-2024/avg_score`, `eval/aime-2025/avg_score` and `eval/all/avg_score` (fractions, the keys 1b's
  in-training eval used), plus each year's `cut_rate` and `mean_response_tokens`, on the training run's step axis.
- Its step 0 (1a) and step 150 should land within noise of the final-eval table: 1a 62.0 / 53.0
  (`eval_sft_1a_tml`), 1b 69.4 / 57.5 (`eval_opd_1b_final_tml`), at 64 samples.
- `eval_opd_1b_v2_final_tml` (64 samples) against `eval_opd_1b_final_tml`: the same recipe trained twice. The gap
  between the two runs is the run-to-run noise of section 1's result.
- The training run's own OPD metrics (reverse KL, overlap ratio, informativeness, truncation) against 1b's, on W&B.

## Time

Measured on 1b (B200):
- A training step takes 282 s.
- An export takes about 40 s.
- A 64-sample eval takes 64 to 85 minutes on 8 GPUs, so about 33 minutes at 32 samples (scaled, not measured).

From that:
- **Training:** 150 steps plus 30 exports is about 12.2 hours.
- **Curve:** exports arrive every ~26 minutes. Measured on the run: step 0 (1a) took 35 minutes on b200-5, but the
  trained model's points take longer (over 42 minutes on 8 GPUs, about 90 on b200-4's 4). So the two eval nodes fall
  behind, by about 5 minutes a point. b200-3 joins them once its final eval is done (`eval_curve_1b_v2_b200_3`), and
  the last point lands about an hour or two after training ends.
- **Total:** about 14 to 15 hours from the first job's start, plus about an hour of node setup.

## Running it

From `~/dev/skyrl` on your Mac. The monitor VM (`../monitor/README.md`) does all of this by itself and keeps it going
while nobody watches. By hand:

```bash
gcloud auth login
```

Ask for the three B200s, and only those:

```bash
GCP_H100_NODES=0 GCP_B200_NODES=3 GCP_B200_FIRST_ID=3 nohup caffeinate -i bash skyrl-test/opd-blog-v2/gcp/01_create_nodes.sh --yes > ~/opd_v2_nodes.log 2>&1 < /dev/null &
```

```bash
tail -f ~/opd_v2_nodes.log
```

Set them up (keys from your shell):

```bash
source ~/.zprofile && nohup caffeinate -i bash skyrl-test/opd-blog-v2/gcp/02_setup_nodes.sh --only b200-3,b200-4,b200-5 --yes > ~/opd_v2_setup.log 2>&1 < /dev/null &
```

Start stage 4 on all three:

```bash
bash skyrl-test/opd-blog-v2/orchestrate.sh run 4 --yes
```

Follow it:

```bash
bash skyrl-test/opd-blog-v2/orchestrate.sh status 4
```

The curve's hub, from b200-3: `~/opd-store/curve/hub.status` (one line), `~/opd-store/logs/curve_hub.log`, and its state
in `~/opd-store/curve/hub_opd_1b_v2_eval_curve_tml_32_samples/`.

### Smoke test

The smoke test runs on the three nodes, before the real run. b200-3 trains 2 tiny steps and keeps their exports, and
the two workers score steps 0 and 2 with 2 samples of 512 tokens. On b200-3, from `~/SkyRL`:

```bash
bash skyrl-test/opd-blog-v2/1-tml-v2/opd.sh --smoke
```

On b200-4, at the same time (the run above waits for this teacher):

```bash
bash skyrl-test/opd-blog-v2/1-tml-v2/teacher_and_eval.sh b200-4 --smoke
```

On b200-5:

```bash
bash skyrl-test/opd-blog-v2/1-tml-v2/eval.sh b200-5 --smoke
```

It passes when both workers end on their own and the W&B run `smoke_opd_1b_v2_eval_curve_tml_32_samples` (project
`opd-blog-v2-smoke`) has steps 0 and 2. Each worker downloads 1a and the step-2 export over the internal network, so the
test also measures that link.

## Tradeoffs and what could go wrong

- **Three spot B200s at once.** Capacity for two was hard to get before (`b200-1`'s zone ran out on 2026-11-11). Nothing
  starts until all three are held and set up (the monitor waits for that), so a missing node delays the start rather
  than spoiling a run.
- **The nodes may land in different regions.** The exports then cross regions: about 1 TB in all, slower, and billed as
  inter-region traffic. Narrowing `GCP_B200_ZONES` to one region avoids it, at the cost of capacity.
- **A preempted b200-4 stops the teacher,** and training fails once its retries run out (3 tries of 10 minutes). The
  rerun resumes from the last checkpoint (every 5 steps), as 1b's did twice.
- **A preempted b200-3 stops the hub** until its job runs again. The workers keep retrying for 3 hours, then fail, and
  their jobs, run again (by the monitor), read the hub's address anew. The hub's state is on b200-3's disk. If b200-3 is preempted after training is done, its job will not run again. Start the hub
  by itself on b200-3, from `~/SkyRL`: `V2_HUB_ONLY=1 bash skyrl-test/opd-blog-v2/1-tml-v2/opd.sh`.
- **Scores from a different harness than 1b's curve.** 1b's in-training eval used SkyRL's eval in the trainer. The two
  curves are not on one scale. The v2 curve is on the final evals' scale, which is the point.
- **The hub's port (31020) must be open between the nodes,** as the teachers' ports were between earlier nodes. The
  smoke test checks it.
- **fp32 exports** (33 GB) are what `0-evals/run.sh` loaded for every final eval, so the curve loads them the same way.
- **The final eval and the curve's step 150** score the same model, at 64 and 32 samples. They should agree within
  about 1.5 points.
