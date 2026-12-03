# The monitor: a stage kept going while nobody watches

A small CPU VM in the project, `kyuds-opd-v2-monitor`, runs a loop that keeps one stage of `../config.sh`'s job table
going: today stage 4, 1b-v2 (`../1-tml-v2/README.md`). It replaces the Mac-side watching that stalled whenever the Mac
slept. It calls GCP with a person's gcloud login, which can expire within hours ("Credentials" below), so it may not
cover a night. It is the backup for someone watching, not a replacement. Pause it before driving the stage by hand.

**It is on-demand, not spot** (Daniel, 2026-11-29): the one machine that has to last the night must not be preempted
itself. It is an `e2-medium`, about $0.03 an hour. Live migration keeps it up through host maintenance, and a systemd
service, `opd-monitor`, starts the loop at boot and again if it stops.

## What one pass does

Every 5 minutes ([`pass.sh`](pass.sh)), it reads every node and job of the stage (`orchestrate.sh status 4`), writes that
to `~/monitor/status.txt`, then:

| It sees | It does |
|---|---|
| every job of the stage done | stops asking for nodes and does nothing more. It leaves the GPU nodes as they are: stopping or deleting them is a person's call |
| a node not RUNNING (missing, or preempted) | starts `gcp/01_create_nodes.sh` for the stage's nodes (b200-3 to b200-5), unless it runs: every zone for a missing node, the node's own zone for a stopped one |
| a RUNNING node without Ray (new, or back from a preemption) | `gcp/02_setup_nodes.sh --only <those nodes> --yes`, one setup at a time |
| nodes ready with no chain running | `orchestrate.sh run 4 --only <them> --yes`: their jobs that are not done |

How it starts and restarts jobs:
- **The first start waits until all three nodes are ready.** Training then starts at once, with its teacher and both
  evaluators.
- **After that, each node on its own.** A node back from a preemption gets its jobs again without waiting for the
  others: training resumes from its last checkpoint, a worker from its claim.
- **Failures are capped.** A job that failed (not one cut off by a preemption) is started again at most 5 times in 6
  hours, then left for a person, with a `GAVE UP` line in the log.

It never stops or deletes a GPU node. The kit checkout on the VM follows the branch on GitHub, read at the start of each
pass while no setup or node request of its own is running, so a pushed fix takes effect without touching the VM.

## Running it

From `~/dev/skyrl` on your Mac. The keys come from your shell and go to the VM on stdin:

```bash
source ~/.zprofile
```

The plan (changes nothing):

```bash
bash skyrl-test/opd-blog-v2/monitor/up.sh
```

Create, set up and start it. From that moment it asks for the three B200s, sets them up and starts stage 4 once all
three are ready:

```bash
bash skyrl-test/opd-blog-v2/monitor/up.sh --yes
```

`--paused` sets it up looking only, until `ctl.sh resume`. `up.sh` also checks that the VM's service account may list
the project's VMs and open ssh to them, and stops if it may not.

Follow it:

```bash
bash skyrl-test/opd-blog-v2/monitor/ctl.sh status
```

```bash
bash skyrl-test/opd-blog-v2/monitor/ctl.sh log 100
```

Drive by hand (it keeps looking and logging, but acts no more):

```bash
bash skyrl-test/opd-blog-v2/monitor/ctl.sh pause
```

```bash
bash skyrl-test/opd-blog-v2/monitor/ctl.sh resume
```

Get and set up the nodes, but start no job (for a smoke test by hand), and let it go on afterwards:

```bash
bash skyrl-test/opd-blog-v2/monitor/ctl.sh hold
```

```bash
bash skyrl-test/opd-blog-v2/monitor/ctl.sh release
```

On the VM: `~/monitor/monitor.log` (one `seen:` line a pass, plus every action), `create.log` and `setup.log` (the
scripts it started), `failures/<job>` (the restarts counted), and `started`, `done` and `pause`.

## Credentials

The VM's gcloud acts as its default compute service account, which has **no roles** in this project (the org does not
give it Editor, checked 2026-11-29), and an Editor cannot grant it any. So the monitor acts as a person instead: log in on
the VM as yourself. **How long the login lasts varies**: one made at 2026-11-30 07:53 UTC was refused from 11:15 UTC
on (`Reauthentication failed`, the Mac's login expired at about the same time), and one made at 16:45 UTC still worked
6 hours later. The cause is not verified; a likely one is that the org's reauthentication clock counts from your last
full sign-in in the browser, not from the gcloud login. So a login may not cover a night. ssh in:

```bash
gcloud compute ssh kyuds-opd-v2-monitor --zone us-central1-a
```

Then, on the VM (open the URL it prints in your browser, paste the code back), and `exit`:

```bash
gcloud auth login --no-launch-browser
```

Then run `up.sh --yes` again from the Mac: its checks pass, and it starts the loop. When the login expires, the loop's
passes fail with an auth error in `monitor.log` (`orchestrate.sh status failed`) and it does nothing until you log in on
the VM again; the nodes and their jobs are not affected. The lasting fix is for a project owner to grant the service
account `roles/compute.instanceAdmin.v1` and `roles/iam.serviceAccountUser`. Then no login is needed.

## What could go wrong

- **The login can expire within hours** ("Credentials"). From then on it neither restarts a job nor asks for a
  preempted node until someone logs in on the VM again.
- **The service account may lack a permission** (listing VMs, creating them, adding its ssh key). `up.sh` checks the first
  and the last before starting the loop. Creating VMs is first tried when a node is missing.
- **Two drivers at once.** Someone running `02_setup_nodes.sh` or `orchestrate.sh run` from the Mac while the monitor acts
  can set up a node twice or start a chain twice. `orchestrate.sh` skips a busy node, but a setup has no lock across
  machines. Pause the monitor first.
- **The node request script stops after 24 hours** or once it holds all three; a later pass starts it again while a node
  is missing.
- **Done means idle B200s.** When `status` says DONE, the three nodes still bill until someone stops or deletes them (copy
  what is only on them first, as for the earlier nodes).
