# OPD blog v2

The experiments behind the OPD blog post, as planned on 2026-11-10 with Charlie Ruan. Everything runs on GCP spot
nodes (B200 and H100, 8 GPUs each; since 2026-11-12 each OPD run has a student node and a teacher node) with SkyRL pinned at `988d977f` (PR #2679, the OPD stack up to MOPD).
W&B project `opd-blog-v2` (evals in `opd-blog-v2-evals`), Hub repo `kyuds/opd-blog-v2`.

**Every hyperparameter is in a `HYPERPARAMETERS` block at the top of its run script, each value with the source it
came from, and in a table with links in that folder's README.** Nothing in `common/` has a default for them.

## The story

0. **Reproduce published numbers first.** Qwen3-8B and Qwen3-32B (thinking) on AIME with the Qwen3 report's settings;
   M2RL-SFT, RL_Math, RL_Coding and RL_IF on AIME, LiveCodeBench and IFEval/IFBench with M2RL's.
   [`0-evals`](0-evals/README.md)
1. **We support on-policy distillation, as Thinking Machines ran it.** Qwen3-8B-Base SFT'd on 384,000 OpenThoughts-3
   rows of every domain (1a; target 60% on AIME 2024), then distilled from Qwen3-8B on DeepMath prompts (1b; target
   70%). [`1-tml`](1-tml/README.md)
2. **But OPD breaks easily: initial teacher-student alignment matters.** One student, M2RL-SFT, on M2RL's math prompts.
   2a: its own RL'd teacher, M2RL-RL_Math (aligned). 2b: Qwen3-32B (stronger, misaligned). Then fixes for 2b: 2c, an SFT
   warm-up on Qwen3-32B's answers; 2d, clipping the teacher's signal (stopped at step 56: it collapsed as 2b did); 2e,
   2c with a light warm-up at a fifth of the learning rate (stopped at OPD step 2: its student was 2c's again); 2f, 2c
   with a warm-up on only its answers of at most 8,192 tokens (stopped at OPD step 1: its student looped less than 2c's
   but was right less often); 2g, 2c with a warm-up on Qwen3-32B's answers sampled at temperature 1.0, as OPD samples
   (failed the screen at OPD step 1, its student looping half as often as 2c's; run to the end anyway).
   [`2-alignment`](2-alignment/README.md)
3. **Most people use MOPD.** M2RL-SFT distilled from M2RL's math, code and instruction-following experts at once,
   against each expert's published number. No teacher is trained. [`3-mopd`](3-mopd/README.md)

**What it trains:**

- Data: Qwen3-32B's answers to M2RL's 22,056 math prompts, at Qwen's settings (2c's warm-up data) and at temperature
  1.0 (2g's).
- 5 SFTs: 1a (8B), the warm-ups of 2c, 2e, 2f and 2g (4B).
- 1 OPD run with an 8B student and Qwen3-8B as teacher: 1b.
- 7 OPD runs with a 4B student (M2RL-SFT): 2a from M2RL-RL_Math (4B), and 2b, 2c, 2d (stopped at step 56), 2e
  (stopped at step 2), 2f (stopped at step 1), 2g from Qwen3-32B.
- 1 MOPD run, from three 4B teachers.
- Plus evals of 7 published models and of every result.

## Layout

| Folder | What |
|---|---|
| [`orchestrate.sh`](orchestrate.sh) | On your Mac: starts each stage's jobs on their nodes, and shows where every job is |
| [`config.sh`](config.sh) | Every setting shared by the kit, and the job table: stage, node, job, deps, command |
| [`check_configs.sh`](check_configs.sh) | On your Mac, before pushing: builds every job's config with SkyRL's own validators (with `check_configs.py`) |
| [`gcp/`](gcp/README.md) | Getting, setting up, and stopping the nodes |
| [`data/`](data/README.md) | RL prompts, AIME, and the pretokenized SFT data |
| [`0-evals/`](0-evals/README.md) ... [`3-mopd/`](3-mopd/README.md) | One folder per section: run scripts and a README with every setting |
| [`1-tml-v2/`](1-tml-v2/README.md) | 1b again (stage 4, on b200-3 to b200-5), with its eval taken off the trainer: every 5th step's export scored on two other nodes at Thinking Machines' sampling, 32 samples a problem |
| [`monitor/`](monitor/README.md) | A small on-demand CPU VM that keeps a stage going while nobody watches: asks for its nodes, sets them up, starts and restarts its jobs |
| `common/` | What every job shares on the node: the paths and keys (`00_env.sh`), the OPD recipe and SFT launcher (`run_lib.sh`), the job runner (`job.sh`, `chain.sh`, `job_report.sh`), the trainer entrypoint (`kit_main.py`), the model fixer (`fix_base_settings.py`), export uploads |

## The plan

Nine nodes: 2 B200 and 7 H100, 8 GPUs each. 1b and MOPD score with teachers served from a node of their own, so their
students take all 8 GPUs of theirs ([`teachers/`](teachers/README.md)): 1b on b200-2 with Qwen3-8B on h100-6 (on h100-2
until it was preempted on 2026-11-13; the RL teachers moved to h100-2 in exchange), MOPD on h100-4 with the RL teachers
on h100-2. Section 2's runs keep their teacher on 4 of their own node's 8 GPUs, so after MOPD each of the three nodes
left runs one: 2a on h100-4, 2b on b200-2 after 2c, and on h100-2 2d, then 2e and 2f (all three stopped on 2026-11-23),
then 2g, with h100-7 drawing half of 2g's answers and then serving its teacher, so 2g's student has all 8 of h100-2's
GPUs. h100-1, h100-3 and h100-5 have no jobs left. b200-1 exists only as a snapshot since its zone ran out on
2026-11-11, so its jobs moved to b200-2. Three stages, each started by hand with `orchestrate.sh run <stage>`. A stage
is not a barrier: each job waits only for its own deps (`config.sh`), and 1a's SFT keeps running through stage 2.

| Node | Stage 1: evals, data, SFT (no deps) | Stage 2: OPD, once its evals are done | Stage 3: after 1a; MOPD |
|---|---|---|---|
| b200-1 | `sft_1a`: Qwen3-8B-Base on OpenThoughts-3 (about 1 day) | (still 1a) | eval of 1a, `opd_1b`, its eval |
| b200-2 | eval: Qwen3-32B on AIME; then `traces_2c`: its answers for 2c | `sft_2c` warm-up; 1a's and 1b's evals at Thinking Machines' sampling; `opd_2c`, its eval; `opd_2b` (Qwen3-32B), its eval | |
| h100-1 | eval: M2RL-SFT on AIME | | |
| h100-2 | eval: M2RL-RL_Math on AIME | `opd_2d` (Qwen3-32B, clipped; stopped at step 56); `sft_2e`, `opd_2e` (stopped at step 2); `sft_2f`, `opd_2f` (stopped at step 1); eval of 2c's warm-up student at temperature 1.0; `traces_2g`: Qwen3-32B's answers at temperature 1.0, `sft_2g`, `opd_2g`, its eval | serves RL_Math, RL_Coding and RL_IF to MOPD |
| h100-3 | eval: Qwen3-8B on AIME | | |
| h100-4 | evals: M2RL-SFT, RL_Coding, RL_IF on LiveCodeBench, IFEval, IFBench | `opd_2a` (RL_Math), its eval | `mopd_3`, then all six benchmarks |
| h100-6 | | served Qwen3-8B to 1b (2026-11-13 to 14) | |
| h100-7 | | the back half of 2g's answers, by hand (`2-alignment/second_node.py`); then `serve_teachers_h100_7`: Qwen3-32B for 2g | |

What each OPD run waits for:

| Run | Node | Waits for |
|---|---|---|
| 2b | b200-2 | Qwen3-32B's eval (b200-2) and M2RL-SFT's (h100-1) |
| 2a | h100-4 | RL_Math's eval and M2RL-SFT's |
| 2c | b200-2 | its warm-up, which waits for Qwen3-32B's answers; and the same two evals as 2b |
| 2g | h100-2 | its warm-up, which waits for its own answers from Qwen3-32B; and the same two evals as 2b |
| MOPD | h100-4 | all five M2RL evals |

| 1b | b200-1 | 1a's SFT (and its eval, run first on the same node) and Qwen3-8B's eval (h100-3) |

1b, MOPD and 2g also wait, at launch, until their teacher's server answers.

Why this layout:

- **No OPD run starts before its teacher's and its student's published numbers are reproduced.** The SFT and the
  Qwen3-32B answers do not train against a teacher, so they start at once.
- **The runs with Qwen3-32B as teacher are probably the longest** (they score every rollout with a 32B model), so their
  nodes run only one short eval first, and Qwen3-32B's own eval runs on a B200, where it is fastest (8 engines of one
  GPU), so they can start sooner.
- **The code and IF evals queue on h100-4**, ahead of MOPD, the only run that needs them. MOPD has 4B teachers, so it
  can start a few hours later and still finish with the others.
- **1a, then its eval, then 1b on b200-1**: 1a's AIME score (target 60%) is known before 1b's compute is spent, and
  nothing has to move between nodes. The eval adds under an hour to the critical path.
- **2c's whole chain runs on b200-2**: Qwen3-32B's eval, its answers, the warm-up, then the OPD with Qwen3-32B as
  teacher. Qwen3-32B fits one B200 GPU but needs two H100s.
- **Every final eval runs on the node that trained the model**, chained after the run, so no export has to move.

**Rough timeline**: stage 1's evals take one to a few hours each, so stage 2 can start a few hours in (MOPD several
hours in); Qwen3-32B's answers take several hours on b200-2; 1a about a day (5 billion tokens, estimated at 35% GPU
use). Those are estimates. Measured on 2026-11-18 to 20, an OPD step takes about 22 minutes with its eval for 2c
(b200-2: 4 student GPUs, its own teacher on the other 4) and 23 to 24 for MOPD (8 student GPUs on h100-4, teachers
served from h100-2), so a 250-step run takes about 4 days and MOPD's 300 steps about 5. 2a and 2d ran 2c's layout on
H100s: their steps took about 34 minutes on 2026-11-21 to 22, so about 6 days for 250 steps. A warm-up SFT took an hour
on h100-2 (2e's 25 steps; 2f's 14, on shorter answers, took 18 minutes; 2c's 25 took 44 on b200-2). Qwen3-32B's answers
took 8.5 hours on b200-2 (8 engines of 1 GPU); 2g's, on h100-2 and h100-7 (4 engines of 2 GPUs each), took about 11
hours (2026-11-23/24). 2g's OPD, with 8 student GPUs and its teacher served from h100-7, took 24 minutes for step 1
(2026-11-24). The in-training AIME eval runs every 5 steps at 8 samples: about 10 to 15 minutes each on 4 H100s, roughly
10 hours over a 250-step run (estimated from vLLM's KV-cache limits, not measured). `EVAL_EVERY` and `EVAL_N` in each
run script change it.

## Running it

Every command runs on your Mac, from `~/dev/skyrl`, unless it says otherwise.

**1. Push the kit.** The nodes run what is on GitHub; `orchestrate.sh` and `02_setup_nodes.sh` refuse otherwise.

**2. Check the configs** against SkyRL's own validators (all jobs, normal and smoke; no GPU needed):

```bash
bash skyrl-test/opd-blog-v2/check_configs.sh
```

**3. Get and set up the nodes**, as [`gcp/README.md`](gcp/README.md) says: `01_create_nodes.sh`, then
`02_setup_nodes.sh`. The six nodes from the earlier smoke tests (2 B200, 4 H100) are stopped with their disks;
`02_setup_nodes.sh` starts them again.

**4. Smoke-test the new parts** (recommended; none of them has run on a GPU yet). On a B200 and an H100, from
`~/SkyRL` (log in with `bash skyrl-test/opd-blog-v2/gcp/ssh.sh <node>`):

```bash
bash skyrl-test/opd-blog-v2/1-tml/sft.sh --smoke
```

```bash
bash skyrl-test/opd-blog-v2/0-evals/run.sh eval_qwen3_32b_math Qwen/Qwen3-32B qwen all --smoke
```

```bash
bash skyrl-test/opd-blog-v2/2-alignment/traces.sh --smoke
```

```bash
bash skyrl-test/opd-blog-v2/2-alignment/sft_2c.sh 2c --smoke
```

```bash
bash skyrl-test/opd-blog-v2/2-alignment/opd.sh 2b --smoke
```

```bash
bash skyrl-test/opd-blog-v2/1-tml/opd.sh --smoke
```

On an H100, the Qwen3-32B ones also test two GPUs per engine.

**5. Start stage 1.** The plan first, then start it:

```bash
bash skyrl-test/opd-blog-v2/orchestrate.sh run 1
```

```bash
bash skyrl-test/opd-blog-v2/orchestrate.sh run 1 --yes
```

**6. Follow it.** Every job's state and progress, every node's GPU use and free disk, and what can start next:

```bash
bash skyrl-test/opd-blog-v2/orchestrate.sh
```

The end of one job's log:

```bash
bash skyrl-test/opd-blog-v2/orchestrate.sh log eval_qwen3_8b_math
```

**7. Stage 2, as the evals come in.** Before starting a run, check its teacher's and student's evals landed within
about 3 points of their targets ([`0-evals/README.md`](0-evals/README.md)). Nodes get there at different times:
h100-1 to h100-3 an hour or two in, h100-4 after its three evals, b200-2 after Qwen3-32B's answers. Each time,
`orchestrate.sh` with no arguments lists what can start now, and this starts it (a node still busy is skipped):

```bash
bash skyrl-test/opd-blog-v2/orchestrate.sh run 2 --yes
```

**8. Stage 3** once 1a is done: 1a's eval, then 1b and its eval, on b200-1.

```bash
bash skyrl-test/opd-blog-v2/orchestrate.sh run 3 --yes
```

`run <stage>` never starts a job that is done, skips a busy or broken node with a reason, and stops a node's list at
the first job whose deps are not done yet. Running a stage again later starts the rest. To stop a node's jobs
(checkpoints and outputs stay):

```bash
bash skyrl-test/opd-blog-v2/orchestrate.sh stop h100-1
```

**After a preemption:** `02_setup_nodes.sh --only <node> --yes`, then the same `run <stage> --only <node> --yes`. The
interrupted job resumes from its last checkpoint ([`gcp/README.md`](gcp/README.md)).

## Fewer nodes

With 3 H100s, move h100-4's jobs after h100-2's, in your Mac's shell, before `02_setup_nodes.sh` and `orchestrate.sh`:

```bash
export V2_NODE_MAP="h100-4=h100-2"
```

The code and IF evals then run after RL_Math's, so 2a starts a few hours later, and MOPD waits for 2a's run and eval:
a day or two more. With 6 H100s there is nothing for the extra two to do.

## Decisions in this kit

- **Section 1 follows Thinking Machines' cookbook at the blog's commit** (`330b73d8d7`, 2025-10-27). The current
  cookbook runs Qwen3.5-9B; its last Qwen3 version (`58e781e78e`) has the same values. Sources and links:
  [`1-tml/README.md`](1-tml/README.md).
- **1a SFTs on every OpenThoughts-3 domain** (math, code, science), as the cookbook does. `OT3_DOMAINS=math` in
  `1-tml/sft.sh` keeps math only.
- **Sections 2 and 3 follow M2RL's MT-OPD**: its paper's appendix A and its launch script, pinned at `c94ce97c`, except
  in length, to save GPU time: section 2 runs 250 steps and section 3 the paper's 300 (the script runs 400).
- **2c's warm-up uses Qwen3-32B's answers to all 22,056 math prompts**, the set its OPD then trains on, and M2RL's own
  recipe for SFT on teacher answers (MT-OFF: lr 5e-5, batch 512). No paper gives a warm-up recipe.
- **1a starts from Qwen3-8B-Base with Qwen3-8B's settings files** (`common/fix_base_settings.py`): Qwen3-8B's tokenizer, end
  tokens and context, so it ends its answers at `<|im_end|>` like its teacher and fits the evals' long answers. SkyRL's
  export keeps those files, so 1a's output needs nothing more.
- **Each section's evals use one setting**: the Qwen3 report's for section 1 and the Qwen teachers, M2RL's for sections 2
  and 3 and the M2RL models.
- **MOPD has three teachers**, math, code and IF; M2RL's had five.

## Tradeoffs and what could go wrong

- **Nothing in this layout has run on a GPU.** New since the last smoke tests: the SFT trainer at 8B and 16k tokens,
  the eval harness, Qwen3-32B at two GPUs per engine (as eval model, answer generator and OPD teacher), and the warm-up.
  Step 4's smoke tests cover the plumbing, not throughput.
- **2a and 2b differ in teacher size as well as lineage** (4B against 32B). The smoke tests' reverse KL (0.11 against
  0.81) and 2c fixing 2b with the same 32B teacher are the evidence that alignment, not size, is the cause.
- **Qwen3-32B is a slow teacher on H100s.** 2d, 2e and 2f score every rollout on two engines of two GPUs; 2d's steps
  took about as long as 2a's (about 34 minutes). 2g's teacher had a node of its own (h100-7, four engines of two GPUs).
- **2c's warm-up hurt its student** at M2RL's SFT learning rate: at step 0, 26% of its eval answers ended in a loop and
  fewer were right than M2RL-SFT's. Neither a fifth of the learning rate (2e), nor only the answers of at most 8,192
  tokens (2f), nor answers sampled at temperature 1.0 (2g) repaired it. 2e and 2f keep 2c's answers, sampled from
  Qwen3-32B at temperature 0.6, top-p 0.95 and top-k 20. Sampled at temperature 1.0, 2c's warm-up student loops on 0.3%
  of its eval answers (26% at 0.6); 2g, warmed up on answers sampled at 1.0, looped on 14% at the eval's 0.6: half of
  2c's, still above the screen's 5%; it runs to the end anyway, against 2c
  ([`2-alignment/README.md`](2-alignment/README.md), "Repairing 2c's warm-up").
- **The critical path is long and single.** If 1a fails late, 1b moves by a day. Its checkpoints every 250 steps
  bound a preemption's cost to about 1.5 hours.
- **Section 1's learning rates are the cookbook's**, with no warmup: 1e-4 for the SFT, 5e-5 for full-FT OPD.
  [`1-tml/README.md`](1-tml/README.md) says how to rerun gentler.
- **Reproduction may miss for reasons that are not ours to fix:** LiveCodeBench's date windows and prompt, M2RL's
  eval top-p, and QwQ's math evaluator versus ours are assumptions ([`0-evals/README.md`](0-evals/README.md)).
- **Thinking Machines' numbers will be close, not equal:** their 400k subset is not public, and they trained on Tinker.
- **Novelty:** the Hub account `mhseo2` is posting checkpoints of a near-identical study (OPD of Klear-8B and
  Qwen3-8B-Base students on OpenThoughts-3 math, with SFT warm-ups on Qwen3-32B answers). No paper yet.

## Verified and assumed

Verified on 2026-11-10, on the Mac:

- `check_configs.sh`: all 46 job configs (23 jobs, normal and smoke) pass SkyRL's own SFT and OPD validators, the GPU
  budget and the length checks, and print the values each run's `HYPERPARAMETERS` block sets.
- Every source value: the cookbook at `330b73d8d7` and `58e781e78e`, the Tinker SDK of 2025-10-17, M2RL's launch
  script, slime's defaults and loss code at `c94ce97c`, and the Qwen3 report's tables and section 4.6, read directly.
- `fix_base_settings.py` on Qwen3-0.6B-Base with Qwen3-0.6B's files: ends at `<|im_end|>`, takes the 40,960 context,
  renders the student's prompt.
- `prepare_sft.py` on 300 OpenThoughts-3 rows, read back by SkyRL's own loader. The eval request builder and all
  three graders, on hand-written answers.

Verified earlier, on real nodes (2026-11-09, previous layout): node setup, Ray, data prep, and OPD smoke runs with an
8B and a 4B student, Qwen3-32B and RL_Math as single teachers of M2RL-SFT, and three routed teachers.

Not verified: anything else on a GPU (see the tradeoffs), `orchestrate.sh` and `common/chain.sh` against real nodes,
and every timing above.
