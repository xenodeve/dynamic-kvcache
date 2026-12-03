# Colab rules

How DKV uses Google Colab. Section 1 is **copied verbatim** from `xenodeve/mip-research` at commit `553a708` (read
2026-12-03), at the developer's request ("นำกฎการใช้ colab มาจาก D:\Github\mip-research ทั้งหมด", take all the Colab usage
rules from mip-research; then "copy them verbatim, not rewritten", 2026-12-03, #82). Section 2 holds DKV's own Colab lessons.

**How to read section 1.** Each block is MIP's text as MIP states it: its wording, its citations, its reasons. A source line
above each block names the file and section. The text is never edited. Where a MIP name would mislead in DKV (a MIP path,
`tir4b`, vLLM, MIP's arms, a MIP issue number that GitHub would link to a DKV issue), a bracketed **[DKV: ...]** note follows
the block. Inside section 1:
- "the developer" is MIP's developer, who is also DKV's;
- "`AGENTS.md`" is mip-research's file;
- a bare `#n` is a mip-research issue;
- a link into mip-research has its target made absolute (pinned to `553a708`), with its text unchanged.

DKV runs its Colab sessions through MIP's own driver (`scripts/colab/session_driver.py` on the PC, `vm_stages.py` on the VM;
`colab/README.md`), so the driver's docstrings below are the operating notes of DKV's sessions too.

When a session is worth running at all is decided in `research.md` §4: simulation first, then this PC, then Colab. The test
report before any live run is `research.md` §5. Where section 2 and section 1 differ, section 2 is DKV's rule.

## 1. Copied from mip-research

### 1.1 Simulate before the A100; smoke; compute units; one session; accelerator by calculation

Source: mip-research `553a708`, `AGENTS.md` "Simulate until the system works at its best before using the NVIDIA A100", (developer, 2026-11-07), lines 358-399.

"Before using the NVIDIA A100, run the simulation until the system works as well as it can; only then use the A100, because the
A100 can only be used for a limited time." The A100 runs on Colab compute units, so an hour lost to a bug is an hour no test gets.

- **The simulation comes first, every time.** Replay the stored traces with `tools/igc/sim_replay.py` (`--recorded` for an arm's
  own traces) with the mechanism added. It shows where the mechanism acts, on how many cut answers out of how many, and whether it
  ever acts on a right answer.
- **The gate, and then go.** The A100 is used when all of these hold: zero misreads in the replay; no act on a right answer, or
  every such act read and understood; every test passing; and `vllm_refused` 0 in the replay's summary. Once they hold, go: the
  questions left are the A100's, and polishing past the gate spends time the simulation cannot turn into an answer. A result that
  still needs a fix is fixed and simulated again here.
- **Read every intervention that is not the model's own value** before asking for the A100: each must be a slip of the model with
  software's value right, never a misread, crash or hang. Report the count (misreads / interventions) when asking (2026-11-06:
  the replay found 6 false corrections of 6 that the unit tests missed, #18).
- **The simulation must also catch what the A100's engine refuses.** A replay does not build a vLLM request, so it cannot see
  vLLM's own limits: on 2026-11-07 a logit bias of 1,106 tokens (vLLM's cap is 1,024) killed all four arms of a round within
  minutes (#19). Every request the replay asks is checked against vLLM's known limits (`tir4b.vllm_refusal`, counted as
  `vllm_refused`), and a newly met limit is added there first.
- **A short smoke run before the full run.** Start the queue on 1-2 rows for about 5 minutes and read the log: the engine is
  alive, the mechanism fired, nothing was refused. Then run the rest.
- **The A100 answers only what a simulation cannot:** what the model writes after a mechanism acts. Give it the smallest set of
  rows that answers that, and stop it the moment the question has an answer.
- **Compute units.** Check the balance and tell the developer before opening a VM; stop the VM the moment the round ends. An idle
  VM burns units no test gets.
- **One Colab session carries every test that is ready** (developer, 2026-11-25; a main rule for every use of Colab, on the L4 and on
  the A100 alike). A session pays for its setup (the VM's start, the build, the model's download) before any answer is generated, so
  tests run apart pay it again each time. Before a VM is opened, list every live test that is ready or can be made ready on the PC
  first (a smoke, Gate 1 of a changed patch, fork tests, a probe, a development run) and run them in the same session, in stages:
  the cheapest and the one that can stop the rest first, each stage starting only if the one before passed, results pulled as each
  stage ends. A session for one test alone is opened only when nothing else is ready and waiting would hold the work up; the
  nine-item report names every stage of the session, what was left out and why. Build once per session and reuse the binaries;
  keep the session's limits (minutes and compute units) for the whole session, and stop the VM when the last stage ends.
- **The accelerator is chosen by calculation, before every session** (developer, 2026-11-25). Do not default to the L4 or to the
  A100: compute, for each card Colab offers that can run the job (T4, L4, A100, others), the session's cost in compute units =
  the card's rate per hour x (setup time + generated tokens / the card's total tokens per second at the number of slots the job
  can fill), and take the cheapest that fits. A large job can fill many slots, and a bigger card serves more slots at once, so the
  A100 can cost fewer units per answer than the L4 although it costs more per hour; a small job (a smoke, a few answers in flight)
  cannot fill it and belongs on the smaller card. What must hold for a card to count: the model and the KV cache of every answer in
  flight fit its memory at full context; the build is one the result's label allows (the W4A8 build is sm_89: a card of another
  architecture is another environment, labelled so and never pooled); the VM's CPU serves MIP's host work for that many answers.
  Use measured numbers (the rate from `colab usage` while a VM is active, tokens per second from a sweep on that card and engine);
  a card with no measurement gets a short speed probe as the first stage of the session it would serve, never a session of its own.
  The nine-item report shows the calculation for each card considered (item 6) and the expected units (item 5).

[DKV: `#18` and `#19` here are mip-research#18 and mip-research#19, not DKV issues. `tools/igc/sim_replay.py`, `tir4b`, vLLM, "the General arm" and the W4A8 sm_89 build are MIP's. DKV's simulation is the Phase -1 trace replay (`research.md` §4), and the nine-item report is `research.md` §5. The smoke here is the minimum: on Colab, DKV's smoke also reaches the run's peak load (DKV additions, #76).]

### 1.2 A confirmation layer before Colab

Source: mip-research `553a708`, `AGENTS.md` "The PC layer: between the simulation and the A100", lines 409-412.

- **A confirmation layer before Colab:** a round goes to Colab only when the PC layer shows the gain. **If the General arm gets
  more answers right than control, beyond noise, go on to the Colab confirmation. If it does not, or the difference is at noise
  level, review the method before any Colab time.** **The confirmation on Colab waits until the NVFP4 work is finished** (developer, 2026-12-01, translated from the Thai: "hold the confirmation on the A100 for now; we finish NVFP4 completely first, then test for real in one session to save CU (the other MIP modules included); but honestly the A100 is not needed, it is not worth it, as we have proved; the L4 is probably the most worth it in this case? that I don't know"): then one Colab session carries every ready MIP module, on the card chosen by calculation (the L4 measured cheaper: 3.95 against 9.12 CU per million tokens, [session 3 plan](https://github.com/xenodeve/mip-research/blob/553a708/docs/plans/2026-11-26-colab-session3-plan.md) 0b). Noise level, until an A/A of the PC layer exists: a one-sided sign test over the (row, sample) pairs
  where only one arm is right, p < 0.05, on the rule score and on the API reader's corrected score both; anything weaker is noise.

[DKV: This is MIP's gate and schedule. DKV's gate to go live is `research.md` §4. The link's target was made absolute (to mip-research at `553a708`); its text is unchanged.]

### 1.3 What this machine can run is run here first

Source: mip-research `553a708`, `AGENTS.md` "The PC layer", "How it runs", lines 434-437.

- **What this machine can run is run here first, to save Colab units** (developer, 2026-11-29: "ถ้าทำบนเครื่องได้ให้ทำก่อนเพื่อประหยัด CU"):
  a stage of a Colab session that needs no VM-only condition (model-written code outside the box, a card or build the PC lacks) runs on
  the PC layer first, both cards available, with the same nine-item report and gates; its results carry the PC layer's label and are
  never pooled with the VM's. The session then carries only what the PC cannot run.

[DKV: For DKV, "the PC layer" is this PC's two cards under `research.md` §6.]

### 1.4 The merged tree is checked as a whole before any live run

Source: mip-research `553a708`, `AGENTS.md` "Evidence before mechanisms", lines 49-52.

- **The merged tree is checked as a whole before any live run.** Branches that each pass alone can fail together (the L4 smoke's
  exit 1 was two flags meeting). After merging and before a VM: the whole unit suite, the parity scripts, and the preflight with
  each new flag alone on the base stack and then all together. A preflight step that was skipped is not passed; a skipped
  "patch applies" step blocks the run.

[DKV: The parity scripts and the preflight named here are MIP's. DKV's check is the full verify in `CLAUDE.md`, the bundle's dry-run, and `colab/bundle.py pack` refusing uncommitted code.]

### 1.5 The same rules as MIP's CLAUDE.md states them (rules 1, 1b, 1b2, 1c)

Source: mip-research `553a708`, `CLAUDE.md`, lines 44-63.

1. **Simulation → PC layer → Colab.** A mechanism leaves the simulation only when the replay (`tools/igc/sim_replay.py`) shows zero
   misreads, no act on a right answer (or every one read and understood), every test passing and `vllm_refused` 0. Then the **PC
   layer**: Qwen3.5-4B NVFP4 as W4A8 on the RTX 5060 Ti + RTX 4070 Super, one locked config (sm_89 build,
   `--no-cache-idle-slots`, a slot for every answer in flight; `-cram 0 --prio 2` proposed, see `AGENTS.md`), both arms on the same card. It tests the concept, confirms before Colab, and records a normal user's environment. **More right answers than control
   beyond noise (sign test p < 0.05, rule and API reader both): go on to the Colab confirmation; otherwise review the method first.**
   **The confirmation on Colab waits until the NVFP4 work is finished** (developer, 2026-12-01, translated from the Thai: "hold the confirmation on the A100 for now; we finish NVFP4 completely first, then test for real in one session to save CU (the other MIP modules included); but honestly the A100 is not needed, it is not worth it, as we have proved; the L4 is probably the most worth it in this case? that I don't know"): then one Colab session carries every ready MIP module, on the card chosen by calculation (the L4 measured cheaper: 3.95 against 9.12 CU per million tokens, [session 3 plan](https://github.com/xenodeve/mip-research/blob/553a708/docs/plans/2026-11-26-colab-session3-plan.md) 0b). NVFP4 loops
   more than bf16, so it is the hardest test of the anti-loop software and a normal user's real result; report it per environment,
   A frozen set measures once; once its round is read it becomes development rows and may be studied, and the next
   measurement (PC layer and A100) draws a new frozen set. On the A100: a
   5-minute smoke run, then the rest; check the compute-unit balance before opening a VM and stop it when the round ends.
1b. **One Colab session carries every test that is ready** (developer, 2026-11-25, a main rule for every use of Colab): a session
   pays for its setup before any answer, so list every live test that is ready (smoke, Gate 1, fork tests, probes, a run) and run
   them in one session, in stages, the cheapest first, each only if the one before passed; a session for one test alone only when
   nothing else is ready; the nine-item report names every stage. Full rule in `AGENTS.md`, "Simulate until ...".
1b2. **What this machine can run is run here first, to save Colab units** (developer, 2026-11-29): a stage that needs no VM-only
   condition runs on the PC layer first (both cards), same report and gates, PC-layer label; Colab carries only the rest.
1c. **The accelerator is chosen by calculation** (developer, 2026-11-25): before every session compute, per card that can run the
   job (T4, L4, A100, ...), units = rate x (setup + tokens / total tok/s at the slots the job can fill), and take the cheapest that
   fits memory, build label and CPU; a large job that fills many slots may be cheaper per answer on the A100, a small one is not.
   Measured numbers only; an unmeasured card gets a speed probe as a session's first stage. The nine-item report shows it.

[DKV: This is MIP's short mirror of the `AGENTS.md` text above. "`AGENTS.md`" means mip-research's file. The link's target was made absolute (to mip-research at `553a708`); its text is unchanged.]

### 1.6 The session driver and what each session taught

Source: mip-research `553a708`, `scripts/colab/session_driver.py`, module docstring, lines 1-53.

```text
"""session_driver.py: one Colab session that carries every ready test as a list of stages, run on the PC (2026-11-25).

  python scripts/colab/session_driver.py PLAN.json [--colab PATH] [--dry-run]

PLAN.json:
  {"session": "l4s", "gpu": "L4", "max_minutes": 90, "max_cu": 3.0, "poll_s": 120, "local": "C:/.../l4-run-<date>",
   "uploads": [["local path", "/content/remote path"], ...],
   "stages": [{"name": "smoke", "cmd": "shell command on the VM", "out": "/content/smoke_out", "setup": false}, ...]}

AGENTS.md "One Colab session carries every test that is ready": the stages run in order, the cheapest and the one that can stop the
rest first, each only if the one before passed; each stage's results are pulled as it ends; the session's limits (minutes and compute
units) hold for the whole session; the VM is stopped when the last stage ends, when a stage fails, or at the deadline.

What the L4 session of 2026-11-25 taught (each line a fix):
- the VM side (scripts/colab/vm_stages.py) writes an end marker per stage (`<name>.rc`) and for the plan (`DONE`), and a STATUS.json
  heartbeat, so the end is visible without the job's own output;
- an exec that fails is "unknown", not "running": the driver retries with backoff and reads the same markers with `colab download`
  too (two status execs failed in a row and the VM sat 10 minutes idle after its job had ended);
- a hard deadline, min(max_minutes, max_cu / the rate `colab usage` shows while the VM is active, less a margin): past it the driver
  pulls what exists and stops the VM;
- `colab new` answering "Service Unavailable" opens no VM and costs nothing: it is retried NEW_WAIT_S apart until the plan's
  `new_wait_total_s` (default 1200 s, wall clock from the first try, the time of the calls included) has passed;
- before any VM is opened every local file the plan uploads must exist and be non-empty (exit 3 with the list, no VM); after a failed
  upload or launch the VM is stopped at once (nothing started on it, nothing to pull), and a stage that has no start marker (its state
  never seen as started) is never pulled;
- at the end: the rate, the minutes, the units, the tokens of every pulled report.json, and units per million generated tokens
  (all in, and generation only when the plan marks its setup stage).

What the L4 session of 2026-11-26 taught (stage 2 was cut by the session's limit with 7 of 8 answers finished; its report was lost and
the driver could not pull it):
- at the deadline the driver writes /content/stages/CUT on the VM, waits up to CUT_WAIT_S for the runner to cut the stage (SIGTERM,
  tir4b writes what it has) and pack it, pulls it as it is (its pack, or the partial pack the runner rewrites while a stage runs, and
  its `<name>.cut`), and only then stops the VM; the VM side also cuts by itself at `session_s` (the deadline, sent in the plan), so
  a lost exec cannot leave a stage unpacked;
- a stage may carry `budget_min`: the runner cuts it when its budget ends and the next stage starts (one long answer cannot eat the
  session);
- the final report names every stage that was cut (budget or session) or still running at the stop, and the files pulled for it;
  a stage's tokens come from its report.json, or from tir4b's report.partial.json when the run was cut (marked partial).

What the second review of 2026-11-26 found (G7): a stop that fails once left the VM running. The stop is now tried until `colab usage`
shows no active assignment (STOP_TRIES, STOP_BACKOFF_S apart); if it never does, the run exits 4 and its last line says so, with the
commands to run by hand. Every upload and the launch exec are bounded by the time left before the stop, as the downloads were (R17).

What the third review of 2026-11-26 found (H9): `usage` counts the account's assignments, so "no active assignment" fails on a clean
stop whenever another VM of the account is up (465 s of retries, then exit 4). The stop now confirms the driver's OWN VM: the session
name the driver passes to `colab new -s` is its id; `colab sessions` ("List all active sessions") is read after `new` and, when it
names that session, the stop is confirmed when the listing no longer does; when it never named it (or the client has no listing), the
stop is confirmed when the `stop` call answered and `usage`'s assignments are back to the count seen before `new` (the baseline). An
account with no assignment at all confirms the stop in every case. `t_stop` is the time of the confirmation (the units are counted to
it); `t_stop_asked` is when the first stop was asked.

Never uploads a .env, a key or a credential file (refused by name, as the VM side's pack does); never pushes anything anywhere else.
"""
```

[DKV: DKV runs this driver itself (`colab/README.md`, "Launch"). "AGENTS.md" means mip-research's file. `tir4b` is MIP's runner, and DKV's stages are `colab/vm.sh`.]

### 1.7 The VM side: markers, partial packs and cuts

Source: mip-research `553a708`, `scripts/colab/vm_stages.py`, module docstring, lines 1-30.

```text
"""vm_stages.py: the VM side of a staged Colab session (scripts/colab/session_driver.py; AGENTS.md "One Colab session carries every test
that is ready", 2026-11-25).

  python3 vm_stages.py PLAN.json [--root /content/stages]       (started detached by the driver; returns at once with --detach)

PLAN.json: {"session_s": 4320, "stages": [{"name": "smoke", "cmd": "shell command", "out": "/content/smoke_out", "budget_min": 30},
...]}. The stages run in order, each only if the one before exited 0 or was cut by its own budget. For every stage, under ROOT:
  <name>.start            the time it started
  <name>.log              its stdout and stderr, each line with the unix time in front
  <name>.partial.tar.gz   while it runs: its `out` folder and log, packed every PARTIAL_PACK_S seconds (removed when the final pack exists)
  <name>.cut              when it was cut: why (`budget` or `session`) and the time
  <name>.rc               its exit code, then the time it ended (the stage's end marker)
  <name>.tar.gz           its `out` folder (and its log and cut marker), packed when it ends, cut or not, leaving out any .env, key or
                          credential file by name
and for the session:
  STATUS.json             rewritten every HEARTBEAT_S seconds and at every change: the stages' states, the stage running, the time
  DONE                    written once at the end: `ok`, `failed <stage>`, or `cut <stage>` (the session's limit; the end marker)

Cuts (2026-11-26: a stage cut by the session's limit with 7 of 8 answers finished lost its report and was pulled by hand):
- a stage's own budget (`budget_min`) ends: the stage is cut (`cut: budget`), packed, and the next stage starts: one long answer cannot
  eat the session;
- the session's limit: `session_s` seconds after this runner started (the driver's deadline), or a file ROOT/CUT the driver writes
  at its deadline: the stage is cut (`cut: session`), packed, and no stage after it starts.
A cut sends SIGTERM to the stage's process group (tir4b writes what it has on SIGTERM: tools/igc/run_writer.py), waits CUT_GRACE_S,
then kills what is left.

The driver reads STATUS.json and DONE with `colab download` as well as with `colab exec`, so the end is seen when one of the two
fails (2026-11-25: two status execs failed in a row and the VM sat 10 minutes idle after its job had ended). Nothing here talks to the
outside; nothing runs model-written code (a stage is a command the driver was given).
"""
```

[DKV: `tools/igc/run_writer.py` and `tir4b` are MIP's. DKV's stages save outputs as they are produced and resume from them.]

### 1.8 The backup puller

Source: mip-research `553a708`, `scripts/colab/backup_pull.py`, module docstring, lines 1-19.

```text
"""backup_pull.py: a second puller beside scripts/colab/session_driver.py, so no result of a Colab session is lost (developer,
2026-11-27: "make sure there is a backup system when something goes wrong, so none of the test results are lost").

  python scripts/colab/backup_pull.py --sessions s3m1 s3m2 ... --plans PLAN.json ... --root DIR [--mirror DIR] [--every-min 15]
                                      [--until-file FILE] [--once]

What it guards against, each seen on 2026-11-27 or before:
- the driver dies mid-run (the PC's memory reaper killed it three times): the VM keeps running and holds every result;
- the VM dies (Colab reclaims it, the 12-hour limit, an idle kill): what it held is gone;
- a local copy is overwritten or deleted.
So, every `every-min` minutes, for each session that answers: STATUS.json, every finished stage pack `<stage>.tar.gz` with its
markers, and the running stage's partial pack (vm_stages.py rewrites it every 5 minutes) are downloaded into ROOT/<session>/latest/;
each new pack is also kept as ROOT/<session>/history/<time>-<file> (the last KEEP copies of each file), and everything is copied to
MIRROR (another folder, e.g. on another disk or a synced folder) when given. A pack is first downloaded to a temporary name and kept
only when it opens as a gzip tar, so a broken download never replaces a good copy.
A session whose VM answers while no process runs session_driver.py on its plan (Windows: the process table's command lines) has lost
its driver: the backup has just pulled everything, writes ROOT/<session>/DRIVER_DEAD and prints an ALERT line (it does not stop the
VM: a stop is the master agent's act, after it has read the alert). Reads and downloads only; changes nothing on the VM.
"""
```

[DKV: The path is mip-research's script, which DKV can run as it is. The 15-minute pull is a DKV rule too (DKV additions).]

### 1.9 The accelerator cost

Source: mip-research `553a708`, `scripts/colab/accelerator_cost.py`, module docstring, lines 1-14.

```text
"""accelerator_cost.py: a Colab session's expected compute units per card, before the session (AGENTS.md "The accelerator is chosen by
calculation, before every session", 2026-11-25).

  python scripts/colab/accelerator_cost.py --tokens 100000 --slots 8 [--setup-s 656] [--card L4 ...]

units = the card's rate per hour x (setup seconds + generated tokens / the card's total tok/s at that many slots) / 3600

Only measured numbers go in CARDS, each with where it was measured; a card without a measurement prints "no measurement" (it gets a
short speed probe as the first stage of the session it would serve, never a session of its own). A rate is the `colab usage` rate
while that VM was active; tok/s is the total over the answers in flight, on that card, engine and build. Between two measured slot
counts the tok/s is interpolated linearly (an estimate, marked so); past the largest measured count it is not extrapolated.
What must also hold for a card to count, and is not computed here: the model and every slot's KV cache fit its memory at full
context, the build is one the result's label allows (the W4A8 build is sm_89), and the VM's CPU serves MIP's host work.
"""
```

[DKV: Its `CARDS` table holds MIP's measurements on MIP's builds. DKV's rates and break-even are in `colab/README.md`, "Budget". "MIP's host work" has no DKV counterpart.]

### 1.10 Cards compared by measurement

Source: mip-research `553a708`, `scripts/colab/card_smoke.sh`, header, lines 2-14.

```text
# card_smoke.sh: the same real workload on one card at several in-flight counts, to compare the L4 and the A100 by measurement
# (developer, 2026-11-27: "smoke against the L4 directly, no guessing"; docs/plans/2026-11-26-colab-session3-plan.md section 0a).
#
# For each LEVEL k (answers in flight per arm): the session's own concurrent path (run_sandbox_available.sh CHANNEL=1 CONCURRENT=1:
# real tir4b arms through the channel mux on one llama-server, the record-only channel on) with LIVE_EACH=k, so -np = k x arms + 1,
# -c = -np x CTX_PER_SLOT rounded up to 65,536, SAMPLES answers per row, every arm cut at WINDOW_MIN; scripts/colab/card_sampler.py
# reads the server's tokens_predicted_total (SERVER_METRICS=1 adds --metrics), the depth of the answers in flight, the load and the
# GPU every SAMPLE_S seconds. A level whose server does not start (the pool does not fit) is a finding: recorded, and no higher level
# is tried. The arms, rows, seeds, GGUF and flags are the same on every card; only the build's CUDA_ARCH (setup) and the levels differ.
# Env: ARMS, LEVELS ("3 6 12"), WINDOW_MIN (12), CTX_PER_SLOT (16384), SAMPLES (2), SAMPLE_S (60), OUT (/content/cs_out).
# Rows: the pilot's 20 MATH rows (development rows since 2026-11-26) for every arm, the bx-* arms too: bed 2's 40 rows measure the
# main session and are not run before it; only throughput is read here, no answer is scored or read.
# Exit 0 when the first level produced a measurement; 1 otherwise.
```

[DKV: The workload (arms, mux, rows, llama-server) is MIP's. What carries over is the method: the same real workload on each card at several in-flight counts, and a level that does not fit is recorded as a finding.]

### 1.11 A build per card architecture

Source: mip-research `553a708`, `scripts/colab/setup_l4.sh`, header, lines 2-4 and 9-10.

```text
# Stage 3 Colab L4 (sm_89) environment setup for 4B NVFP4 W4A8 · llama.cpp (locked commit 1deefcca3).
# Builds sm_89-only llama-server (NVFP4 weights with q8_1 activations, matching scripts/pc/build-w4a8.cmd)
# and converts AxionML/Qwen3.5-4B-NVFP4 to GGUF, with optional Google Drive caching.
# CUDA_ARCH: the build's architecture, 89 (the L4, the locked W4A8 build) unless set; 80 for the A100 (2026-11-27, the card smoke:
# at 1deefcca3 sm_80 and sm_89 take the same W4A8 path, mmq-config-ampere.cuh NVFP4 with q8_1 activations and vec_dot_nvfp4_q8_1)
```

[DKV: This is MIP's llama.cpp build. DKV runs transformers. The rule that carries over is that the card's architecture is part of the label (`research.md` §7).]

### 1.12 Uploads are flat

Source: mip-research `553a708`, `scripts/colab/mkplan_bed4.py`, line 72.

```text
uploads.append([str(merged), f'/content/rows-{stage}.jsonl'])   # flat: an upload makes no folder
```

### 1.13 One account per call; the login lives under USERPROFILE

Source: mip-research `553a708`, `scripts/a100/vm.py`, module docstring, lines 1-19.

```text
"""Drive one Colab account's A100 session. The account is named on every call (COLAB_ACCOUNT=a|b|c|d) and asserted, so a job cannot
land on another machine; results from different accounts are never compared (each is its own VM and vLLM install).

  a  C:\\Users\\xenod           session a1
  b  C:\\Users\\xenod\\colab-b   session b1
  c  C:\\Users\\xenod\\colab-c   session c1
  d  C:\\Users\\xenod\\colab-d   session d1 (a friend's account, added 2026-11-08)

A new account logs in once, in the developer's own PowerShell (copy-paste OAuth):
  $env:USERPROFILE = 'C:\\Users\\xenod\\colab-d'; colab usage

COLAB_ACCOUNT=a python vm.py new                     start the A100 session
COLAB_ACCOUNT=a python vm.py usage                   compute units left (prints `CU <balance>` last)
COLAB_ACCOUNT=a python vm.py probe                   hostname, GPU, /content
COLAB_ACCOUNT=a python vm.py up LOCAL REMOTE         upload a file (under 100 MB)
COLAB_ACCOUNT=a python vm.py get REMOTE LOCAL        download a file
COLAB_ACCOUNT=a python vm.py sh 'COMMAND' [timeout]  run a shell command on the VM, print its output
COLAB_ACCOUNT=a python vm.py bg 'COMMAND' LOG        start a command on the VM in the background
COLAB_ACCOUNT=a python vm.py stop                    stop the session (the compute units stop with it)"""
```

[DKV: These are the account folders on this PC. DKV runs `colab` through `session_driver.py --colab <path>` with `USERPROFILE` set per account (DKV additions). MIP never compares results across accounts; DKV resumes across accounts only under the checks in the DKV additions.]

### 1.14 The A100 launcher refuses, the watcher stops, the stack is pinned

Source: mip-research `553a708`, `scripts/a100/README.md`, lines 28-30 and 34-35.

3. A100, when the account has the units: `COLAB_ACCOUNT=a sh scripts/a100/launch9.sh` (refuses under `MIN_CU`=20, without a PASS stamp
   for this exact code, or with uncommitted code), then in the background `COLAB_ACCOUNT=a sh scripts/a100/watch9.sh` and
   `sh scripts/a100/readers9.sh`. The watcher stops the VM itself when both arms are copied.

The VM's stack is pinned (`setup_vm.py`: vllm 0.33.0, transformers 5.20.2) and checked by `run_vm9.sh`; each arm's folder gets
`setup.done`, `setup.freeze` and `provenance.txt` (rows and code hashes, the commit).

[DKV: The scripts, `MIN_CU` and the vLLM stack are MIP's round-9 tooling. What carries over is the rule: refuse to launch on a low balance, untested code or uncommitted code, and pin the VM's stack (#78).]

### 1.15 Lost tries, detached drivers, several sessions at once, the 12-hour limit

Source: mip-research `553a708`, `docs/plans/2026-11-26-colab-session3-plan.md`, section 0b, lines 128-142.

**Measured** (4B NVFP4 W4A8 · llama.cpp+MIP; the same 12 arms through the mux on the pilot's 20 MATH rows, 2 samples, 12 min a level,
`scripts/colab/card_smoke.sh`; generated tokens from the server's counter plus the slots in flight): Colab L4, 36 in flight: **163.7
tok/s** (GPU 42 % busy, load 5.3 of 12 CPUs), 3.95 CU per million tokens at 2.33 CU/h; 72 in flight did not start (KV 20.7 GB; about
17 KB a token). Colab A100-SXM4-40GB (sm_80, the same W4A8 kernels), 8.16 CU/h measured: 36 in flight 238.9 tok/s (GPU 33 %), 72 in
flight 248.6 tok/s (GPU 25 %), 9.12 CU per million tokens; 144 did not start (KV 40.3 GB). **The rule fixed before (lower CU per
token) chose the L4.** Neither card was busy: one VM is limited by MIP's host side and the channel's pause per answer (about 4.5 tok/s
an answer at 36), not by the GPU, so the pause now costs a run's time (AGENTS.md: look again when it does; backlog). Three L4 tries
before were lost to faults of the master agent's tools (stage0 replaced LD_LIBRARY_PATH; the sampler read /slots' list as an object)
and to the PC's memory reaper killing the driver; drivers now run as a detached process.
**The session's form** (developer: "open several sessions at once"): four L4 sessions at once, m1 the 19 MATH arms and fb, m2-m4
the 13 bed 2 arms (C:/Users/top00/mip-work/l4-session3/mkplan_multi.py), two seeds each, every arm smoked first in its own session;
then select_best.py on this machine on the pulled records, and m5 runs the final stage on the fresh rows. Colab's FAQ publishes no
concurrency limit; Google AI Pro gives 200 CU a month; a notebook runs at most 12 hours in general (24 on Pro+), so each plan's cap
stays under 10 hours. The gate passed on `45e4fec` (unit suite 1,772 OK, 97 skipped; 46 flag sets; every arm's flags checked against
the stamp in a dry run).

[DKV: The numbers are MIP's (4B NVFP4 W4A8 · llama.cpp+MIP, 2026-11-27), not DKV's. The paths are on MIP's machine.]

### 1.16 Every stage dry-run on the PC; the balance read before the VM

Source: mip-research `553a708`, `docs/plans/2026-11-26-colab-session3-plan.md`, section 4, items 6-7, lines 338-344.

6. **Every stage dry-run on the PC** (`dryrun.py plan.json --commit <BUNDLE_COMMIT>`): `bash -n` of every command; every pilot arm's,
   the router control's and the last stage's tir4b line (from the launcher's `DRY_RUN=1`) parsed by tir4b's argparse and passed through
   the refusals run() makes first (`write_convention`, `sandbox_available`, `stream_flags`); every fork_probe line of `fb` parsed and the
   bank read; the router stage's flags (the stack plus `--system-route`) parsed and checked against the stamp for the bundle's commit;
   `stage0.py` compiled. What cannot be checked before the VM: section 9.
7. **The balance:** 154.61 CU on record (2026-11-26). `colab usage` is read by the master agent and told to the developer before the
   VM opens (not run here: no Colab call of any kind was made for this plan).

[DKV: The tir4b and fork-probe checks are MIP's. The rule is that every stage command is dry-run on the PC before the VM.]

### 1.17 The VM's own cut and the bounded stop (review findings R16, R17)

Source: mip-research `553a708`, `docs/plans/2026-11-26-colab-session3-plan.md`, section 9, lines 758-760 (excerpt).

R16 the VM's own cut late by the upload time (fixed: `session_s` less the longest upload, and `SESSION_S` at the launch);
R17 the stop after the deadline unbounded (fixed: every call bounded by the stop time, the VM stopped by the deadline plus 5
minutes);

### 1.18 Colab seconds are never a speed claim; parity before a queue moves

Source: mip-research `553a708`, `docs/benchmarks.md`, lines 446-447, and "Colab parity (Strata-xeno#283)", lines 450-454.

Seconds from Colab are never a speed claim: one card and no D2x placement. Strata-xeno#283 measured A100 VRAM read 1,756 GB/s against
425 (5060 Ti) and 470 (4070 SUPER).

The criteria were fixed before the run on the 49 questions, as a band around this PC's own spread (right 69-77 plain, 72-80 close, tokens
within 15 %, close / plain 0.43-0.59). A100: 78 plain (one above the band, because both A100 rounds are the same run: 39 + 39), 76 close,
239,028 / 129,930 tokens, ratio 0.544, Linux unit tests pass. The queue moved on that result; the L4 was dropped (27 tok/s, not reproducible).
Boot on a Colab CPU spent 620 s hashing the 92 GB model for the MIP binding (0.2 GiB/s without SHA instructions); `STRATA_IGC_BINDING_CACHE`
(f9607519) keys the hash by path, size and write time and cut the next boot to 18 s.

[DKV: `STRATA_IGC_BINDING_CACHE` and the 49-question parity are Strata / MIP specific. The parity rule, with criteria fixed before the run, carries over.]

### 1.19 The API reader runs on this PC only, never on a VM that runs model code

Source: mip-research `553a708`, `AGENTS.md` "How a test is run", lines 495-498.

- **Every test with a written answer also goes through the API reader** (`tools/igc/answer_check.py`). Report the rule's score, the
  reader's and the corrected one, with a per-row verdict: really right, really wrong, or scorer wrong. Read every row where they
  differ. A suite scored by its own tests (LiveCodeBench) needs no reader. **The reader runs on this PC only, never on a VM that
  runs model code, so the key stays here.**

[DKV: `tools/igc/answer_check.py` and the API reader are MIP's. The rule that carries over: no API key goes to a VM.]

### 1.20 Model-written code runs on the throwaway VM

Source: mip-research `553a708`, `AGENTS.md` "How a test is run", lines 501-502.

- **Model-written code** runs on the A100 VM by default (2026-11-08). On the developer's PC only inside the AppContainer box
  (`--box`), and only with the developer's approval for that kind of use; bare CPython on the PC never.

[DKV: DKV runs no model-written code. The rule is kept in case it ever does.]

### 1.21 The smoke streams its logs and packs whatever happens

Source: mip-research `553a708`, `scripts/colab/smoke_l4.py`, module docstring, lines 1-12.

```text
"""The 2-row live smoke of the 2026-11-25 channel stack on a Colab L4 (4B NVFP4 W4A8 · llama.cpp+MIP · Colab L4), with every line of
tir4b's stdout and stderr streamed as it comes and the logs and partial results packed whatever happens.

Why (2026-11-25): the first smoke exited 1 after ~8 minutes and its traceback was lost, because the wrapper ran tir4b with
subprocess.run and packed nothing on failure. Here:
- tir4b runs with `python -u -X faulthandler`; stdout and stderr are read line by line on two threads, printed at once (prefixed
  `[tir4b]` / `[tir4b!]`) and written to OUT/tir4b.out.log, OUT/tir4b.err.log and OUT/tir4b.log (both, in order of arrival);
- the server's log is OUT/llama-smoke.log; on any failure its last lines and tir4b's stderr tail are printed again;
- in `finally` the server is stopped and OUT is packed to PACK (default /content/smoke_out.tar.gz), leaving out any `.env`, key or
  credential file by name; nothing is uploaded from here (the caller downloads PACK);
- SKIP_STOCK=1: the stock build is not built (setup_l4.sh honours it) and Gate 1 (stock vs patched, MIP off) is skipped;
  SKIP_SETUP=1: setup_l4.sh is not run (the binaries, GGUF and tokenizer are already in WORK).
```

[DKV: `tir4b`, the channel stack and Gate 1 are MIP's. What carries over: a stage streams its output as it comes and packs its folder on any exit, so a failure keeps its traceback.]

### 1.22 The merged-tree gate on a Colab CPU runtime

Source: mip-research `553a708`, `scripts/colab/run_gate_vm.sh`, header, lines 2-7.

```text
# run_gate_vm.sh: the merged tree checked whole (the unit suite, then scripts/pc/integration_gate.py) on a Colab CPU runtime, for when
# the developer's PC cannot run it (developer, 2026-11-27: "the PC cannot be used now; use Colab only"). The same commands as on the PC;
# the stamp it writes (out/preflight-stamp.json) is pulled back and goes into the GPU session's bundle (scripts/pc/make_bundle.py).
#
# Uploads (scripts/colab/session_driver.py plan): /content/repo.bundle (`git bundle create` of the branch: the gate runs `git diff`
# and `git rev-parse`, so it needs the history, not an archive) and /content/q4b-tok.tar.gz (the Qwen3.5-4B tokenizer folder).
```

[DKV: The gate scripts are MIP's. For DKV the gate is the full verify (`CLAUDE.md`), run on a Colab CPU runtime only when this PC cannot run it.]

### 1.23 Arms run concurrently because units are paid by wall time

Source: mip-research `553a708`, `scripts/colab/run_concurrent.py`, module docstring, lines 1-4.

```text
"""run_concurrent.py: several tir4b arms at once against ONE llama-server with the MIP channel (Colab session 3, the developer's
decision of 2026-11-27: the arms run concurrently to fill the server's slots and cut the session's wall time; compute units are paid
by wall time). Started by scripts/colab/run_sandbox_available.sh with CONCURRENT=1, which builds every arm's command; this file runs
them. Label of every arm: 4B NVFP4 W4A8 · llama.cpp+MIP · Colab L4.
```

[DKV: The arms, the channel and llama-server are MIP's. What carries over: compute units are paid by wall time, so a card is filled rather than left idle.]

## 2. DKV additions (2026-12-03)

These are lessons from DKV's own sessions (P1, P2, Phase -1A run-dev-1) and the developer's instructions of 2026-12-03.
Each one names its source and the reason it exists.

- **Race every logged-in Colab account for the VM** (dev 2026-12-03, #80). Run one driver per account, each with its
  own copy of the plan (its own session name and local folder) and its PID saved. The first driver whose VM opens wins.
  Every other driver is killed while it sleeps between tries. A driver that also got a VM is killed and its session
  stopped (`colab stop -s <session>` under that account's `USERPROFILE`), so only one VM runs. Then `colab usage` on every account confirms
  one rate above zero. *Why:* waiting on one
  account cost hours of "Service Unavailable". An account whose balance cannot cover the plan's `max_cu` is left out, or
  raced knowing that the run may be cut.
- **Select an account with `USERPROFILE` and give the driver `--colab <path>`** (dev 2026-12-03; section 1.13). The
  `colab` CLI keeps its login under the home folder. Every `colab` call and the driver run with `USERPROFILE` set to that
  account's folder, and `session_driver.py PLAN.json --colab <path to colab.exe>`. The driver's default looks under the
  current home's `.local\bin`, which is wrong once `USERPROFILE` is changed. *Why:* a job started under the wrong home
  lands on another account's VM and units.
- **Pull a running stage's partial pack to the PC every ~15 minutes** (dev 2026-12-03; section 1.8). Run `backup_pull.py`
  (`--every-min 15`) next to the driver for every raced or running session. *Why:* a VM that is lost takes everything on
  it, and periodic pulls limit the loss to one interval.
- **Stop the session as soon as the plan ends, then confirm it is gone** (dev 2026-12-03; section 1.6, G7 and H9). Once
  the last stage ends, fails or is cut, check that the driver's stop was confirmed. Then run `colab sessions` and
  `colab usage` under every raced account's `USERPROFILE`: no DKV session may be listed, and the rate must be 0 on
  every account that runs no other VM. *Why:* `colab usage` counts the whole account, so rate 0 confirms the stop only
  when nothing else of that account is up. `colab sessions` names the session itself.
- **`FIT=stage` checks one unit; read the full projection separately** (dev 2026-12-03; `colab/bundle.py` `fits`).
  `FIT=stage` lets the next stage start when one unit of it fits the time left: a batch to the cap, or one question at
  its largest T. It says nothing about whether the rest of the run fits this session, or how many sessions it needs. The
  `budget/budget.log` projection is read and reported separately before launch. *Why:* a passing `FIT=stage` reads like
  "the run fits", and it does not mean that.
- **The smoke decodes at the full batch near the cap** (#76). On Colab, the smoke reaches the run's peak load and
  measures the real memory peak there instead of adding it up. *Why:* in Phase -1A run-dev-1 the smoke counted weights,
  the cache and the prefill peak, but not the decode-time K/V copies or fragmentation. `gen-dev` then ran out of memory
  after about 80 minutes, with no batch saved and 6.03 CU spent.
- **`LD_LIBRARY_PATH` is prefixed, never overwritten** (DKV P1 / P2, `colab/vm.sh`; section 1.15). Write
  `export LD_LIBRARY_PATH="<dir>:${LD_LIBRARY_PATH:-}"`. *Why:* replacing it hides the VM's CUDA libraries.
- **Uploads are flat** (DKV P1 / P2, `colab/vm.sh`; section 1.12). Every remote path is a file directly under
  `/content`, and setup unpacks archives. *Why:* an upload creates no folder.
- **Carriage returns are stripped before a VM runs a script** (`colab/bundle.py` `stage_cmd`). Each stage command runs
  `tr -d '\r'` before `bash`. *Why:* this PC checks out with `core.autocrlf=true`, and a CR breaks bash.
- **One environment across accounts only when it is checked to be one** (adapting section 1.13). A resumed session counts
  as the same environment as the first only when all three of these hold:
  - preflight's `CARD` check passes (`colab/bundle.py` `card_matches`: `L4` matches `NVIDIA L4`, never `NVIDIA L40S`);
  - the manifest commit is the same (slice 6 refuses any other);
  - the DeltaNet kernel set is the same (#78: no source build that sometimes finishes).
  Otherwise its results carry their own label. *Why:* DKV resumes runs across raced accounts, while MIP never compared
  accounts at all.
- **A card of another architecture is another environment** (moved from `research.md` §4; mip `AGENTS.md` lines
  395-396 at `93a5170`). NVFP4 runs as W4A8 on an sm_89 build and as W4A4 on sm_120, so the two are labelled apart and
  never pooled. *Why:* a different kernel path is a different model.
- **The model and caches stay outside the output folder; each stage writes only its own folder; one GPU job at a time on
  the VM** (DKV P1 / P2, `colab/vm.sh`). *Why:* packs stay small, a stage cannot overwrite another's results, and a second
  job would change the timings the budget relies on.

**Not copied:** the line "No VM opens before the developer approves it" appears only in mip-research's archived handoff
(`docs/archive/2026-11-28-handoff.md`), not in a current rule. The current rule is "check the balance and tell the
developer" (section 1.1).

### 2.x Getting an A100 80 GB (developer, 2026-12-04, #87)

- **`colab new --gpu A100` alone gives an A100-SXM4-40GB** (DKV, account d, 2026-12-04: `nvidia-smi` read
  `NVIDIA A100-SXM4-40GB, 40960 MiB`; 7 min of it cost 0.81 CU, about 9.6 CU/h). The CLI has no size option
  (`--gpu` takes T4, L4, G4, H100, A100).
- **Ask with `--high-mem`:** `colab new -s <session> --gpu A100 --high-mem` (the request carries `shape=hm`). MIP's
  `scripts/a100/vm.py:57` asks this way and `docs/benchmarks.md` records "Colab A100 80 GB".
- **The developer's model of it:** with `--high-mem` an 80 GB card comes only when one is free; otherwise Colab may give a
  40 GB card instead. Without `--high-mem` it is always 40 GB. A refused request ("Service Unavailable") costs nothing.
- **The 40 GB card is not wanted** (developer: "เรารู้อยู่แล้วของ 40GB", MIP measured it: 9.12 CU per million tokens against
  the L4's 3.95). So check the card the moment the VM opens and stop it at once if `memory.total` is under 70 GB.
- **MIP's `session_driver.py` does not pass `--high-mem`.** DKV runs it with a stand-in for `colab.exe`
  (`--colab C:/Strata-exp/dkv-p1a/colab80/colab80.cmd`, which calls `colab80.py`): on `new` it appends `--high-mem`, reads
  `nvidia-smi --query-gpu=memory.total`, and below 70,000 MiB stops the session and exits 1, so the driver retries as if
  no VM was assigned. Every other command passes through unchanged.
- **Race it** like any VM (section 2, #80): one driver per account with CU to cover the plan, the first 80 GB VM wins, the
  rest are killed and any second VM stopped; then `colab usage` on every account.
- **H100: not an option for these accounts** (developer, 2026-12-04). The CLI lists `--gpu H100`, but that is the CLI's
  list, not what these accounts are given; it was never requested or checked here.
