# Research and development rules

How DKV is researched, measured and reported. Adapted from `xenodeve/mip-research` `AGENTS.md` at commit `93a5170`
(read 2026-12-02), at the developer's request ("bring every development and research rule that is needed or usable into
DKV", 2026-12-02). DKV shares that project's PC, model family (Qwen3.5-4B) and engine (Strata-xeno, ADR 0001), so it
shares its failure modes. Each rule names its source: **mip** = mip-research `AGENTS.md` line(s); **Strata** = Strata-xeno
`AGENTS.md`; **dev** = the developer's instruction to this project. **(adapted)** marks a rule reworded for DKV.

Engine work inside Strata-xeno follows that repository's own `AGENTS.md` as well (measure the mechanism before a fix,
same-session ABBA at high priority, the timeline tool, the blueprint, merge reports, a default path that stays
byte-identical). Those rules live there and are not copied here.

**The advisor** below is the reviewer model a Claude Code session consults through its `advisor` tool.

## 1. The plan comes first (mip 11-27, 55-57; dev 2026-11-25) (adapted)

DKV's one list of open work is `docs/OPEN-WORK-LEDGER.md`; `CLAUDE.md` "Session start" says when to read it. On top of that:

- **Update it in the same turn as the work:** a status, a measured number with its build label, a new item.
- **No item leaves it silently:** done with its result and where it is recorded, or cancelled with its reason. A plan that
  is partly built is listed with what is not built.
- **A new idea gets a row before it gets code,** with its gate.
- **"Next up" holds at most five items in hand,** each with its reach (section 2). At the start of a session the list is
  read against the repo and every finished or stale item is closed.

## 2. Evidence before mechanisms (mip 29-67; dev 2026-11-25) (adapted)

- **A mechanism's place in the order comes from what it can reach.** Before building a selection rule, a **Speculative
  Prefetch** path or a tier, state the measured share it could change: attention mass missed, **Demand Fetch** count, stall
  time, right→wrong. A mechanism with no such number is an idea, not a next step.
- **A replay is not a benefit.** High attention-mass recall in a trace replay says the selection found the heavy pages; it
  says nothing about whether answers change. The benefit is a paired live run, reported as right→wrong and wrong→right.
- **The test bed must be able to show the claim.** A trace shorter than **Sink + Recent Window** cannot exercise selection
  (RFC §6 keeps only thinking > 8K tokens for this reason). Every set's report says what share of its rows can exercise it.
- **Every count names its distinct questions.** "40,000 decode steps" from 12 questions is evidence from 12 questions.
- **Rows many agents replay are not a gate that stays clean.** A gate on stored traces needs a split by question fixed
  before anything is read, generated cases with an oracle that is not the code under test, and a slice nobody reads.
- **The merged tree is checked as a whole before any live run:** the unit suite, the parity scripts, each new flag alone on
  the base, then all together. A skipped step is not passed.
- **Say what was verified and by whom.** A subagent's report is a claim until the master agent has run or read the thing;
  every report separates "I ran it" from "the subagent reports", and a spot check is never called "reviewed".
- **Every constant has its source beside it:** derived (mathematics, a cost argument, the hardware) and written where the
  number is, or listed as fixed before any data was read. This is why `P = 64`, the 75/25 split, `≤ 8` pages and the
  RFC's gates are open rows in the ledger.
- **Nothing is built in the engine for a signal the model in hand cannot exercise.** Example: the MLA page format waits
  for an MLA model; the DeltaNet window for **Speculative Prefetch** is built only for a hybrid model.
- **A long job is resumable:** a trace dump, replay or build writes its progress as it goes and is restarted from where it
  stopped, not dropped.

## 3. No tuning to the test (mip 300-354, 425-430, 456) (adapted)

- **Fix the case the structure allows, never the test set** (dev 2026-11-11). A selection or eviction rule is justified by
  the attention mechanism or a cost argument, never by "this set's traces did X 70 % of the time". For each failure found:
  state the case in words with no set wording or row id; build the fix from that statement; test it on sets it was not
  written from; count evidence by distinct questions; measure the gain on rows it was not built from.
- **Development sets find bugs and gaps; they do not set thresholds.** Thresholds are measured on a frozen set read only
  after the run (mip 343). A frozen set measures once; once read it becomes development rows, and the next measurement runs
  on a newly drawn set, every id seen so far excluded (dev 2026-11-09). Record which set each result measured on.
- **A round on frozen rows changes no rule while it runs** (mip 456).
- **Never lower the model's ability** (dev 2026-11-02): a change that **loses** right answers fails, whatever it saves.
  How "loses" is decided is the gate in section 7.

## 4. Simulate first, then the PC, then Colab (mip 356-430; dev 2026-11-07, 2026-11-08, 2026-11-25, 2026-11-29) (adapted)

- **The order is simulation → PC layer → Colab.** DKV's simulation is the offline trace replay (Phase -1): it shows where a
  rule acts and what it would fetch before any kernel exists.
- **The gate to go live:** the replay passes its stated gate, every test passes, and every case where the rule acts against
  the reference has been read. Polishing past the gate spends time the simulation cannot turn into an answer.
- **The simulation must also catch what the engine refuses** (mip 371-374): every limit a live engine is known to enforce is
  checked in the replay, and a newly met limit is added there first.
- **A short smoke run before the full run:** 1-2 rows for about 5 minutes; read the log (engine alive, mechanism fired,
  nothing refused), then run the rest. A Colab smoke also reaches the run's peak load ([`colab.md`](colab.md), #76).
- **What this PC can run is run here first,** to save Colab compute units (dev 2026-11-29).
- **How a Colab session is run** (dev 2026-12-03, #82): [`colab.md`](colab.md), with every Colab rule copied from
  mip-research and DKV's additions. These include: check the unit balance and tell the developer before a VM opens;
  one session carries every ready test; race every logged-in account for the VM (#80); the accelerator chosen by
  calculation; a card of another architecture is another environment; a Colab smoke that reaches the run's peak load
  (#76); pulling partial packs; confirming the stop.

## 5. Running a test (mip 459-502; dev 2026-11-02 to 2026-11-11) (adapted)

- **Report the test before starting it, every time,** with nine items: (1) how many rows × seeds × arms; (2) from which sets;
  (3) difficulty; (4) kind; (5) expected minutes and how estimated; (6) which cards and what runs on each; (7) which engine
  and build (exe sha256); (8) what is tested, why, and what each result would mean; (9) every flag of every arm with one
  line on what it does. The source says: tell the developer and start only after. Under the AFK goal of 2026-12-02 the
  developer delegated that step: the report goes to the advisor and the issue before the run starts.
- **Full context, every round.** Never `--max-tokens`; report finishes by kind (stop, loop, length).
- **Accuracy arms are sampled** (T 0.6 with the model card's top-p / top-k, two or more seeds, a sampled control on the same
  rows and seeds). **Engine parity gates are greedy** (raw-token parity in the same session, as Strata-xeno requires).
- **Both arms on the same card;** a comparison never crosses cards (mip 445-446).
- **Pairing** (mip 485-487): an A/B counts as paired only on an engine shown to repeat a **sampled** run with the same seed.
  On Strata that is not yet shown (only greedy repeats are, Strata-xeno#283); until it is, cross-run comparisons are totals
  and a control's own change is the noise floor.
- **The smallest run that answers the question:** a first pass, then only the rows the change can reach, with a fresh
  control on the same rows; a whole suite only when a whole-suite number is asked for.
- **Graded written answers go through mip-research's API reader** (`tools/igc/answer_check.py`), on this PC only. Report the
  rule's score, the reader's and the corrected one, with a per-row verdict, and read every row where they differ. A scorer is
  gated on real replies before a run relies on it (mip 564).
- **A wrong scorer does not cost the run:** records keep the raw output; fix the scorer and score again.

## 6. GPUs and engines on this PC (mip 568-570; dev 2026-12-02; Strata) (adapted)

MIP work runs on this PC in parallel with DKV, and DKV may use both cards as long as it never collides with it (dev,
2026-12-02). Both projects use **one** lock implementation.

- **One engine per card, through the shared lock.** The source rule is one engine at a time on the PC (mip 568); since
  2026-12-02 MIP's own practice is one lock per card (`engine_lock.py --gpu N`, mip-research modules master plan Q4). Before
  starting any engine or CUDA job on card N (strata.exe, llama-server, transformers on CUDA, a trace dump), all three must pass:
  1. `python D:/Github/mip-research/scripts/pc/engine_lock.py acquire --owner dkv-<tag> --gpu N --pid <winpid>
     --need-bytes-of <model file>` (the free-RAM check is part of the rule, not optional), then on exit
     `release --owner dkv-<tag> --gpu N` (the same `--gpu`: a release without it touches another file). A launcher that
     omits `--gpu` holds `engine.lock`, which a per-card holder does not see, so DKV always passes `--gpu`.
  2. `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv` and that card's free memory.
  3. `tasklist` for a live engine.
  The lock is cooperative, so the other two checks stay mandatory. Hold it only for the run. Default lock path:
  `$MIP_ENGINE_LOCK`, else `C:/Users/xenod/mip-work/engine.lock` (`engine-gpuN.lock` per card).
- **Card roles** (Strata). RTX 5060 Ti (16 GB) is the primary. RTX 4070 SUPER is the display card and keeps 2.5 GB of
  headroom for other processes, the desktop included. Torch / HF runs set `CUDA_DEVICE_ORDER=PCI_BUS_ID` so the device index
  matches `nvidia-smi` and the lock's `--gpu N`.
- **No build or other CPU-heavy work while a measurement is in flight** (Strata), MIP's included: the lock does not cover
  the CPU.
- **Speed measurements run at high priority** (`--pool-priority 2 --process-priority 2` on Strata) in every arm (Strata).
- **Everything runs in the background,** with no window on the developer's display (mip 567; Strata).
- **Model-written code never runs bare on this PC** (mip 501-502).
- **Delete what is no longer needed, periodically** (dev 2026-12-04, #95). On 2026-12-04 drive C: filled up (33 GB of
  DKV dumps under `C:\Strata-exp\dkv-p1`, most already scored); in the same minute a Colab CLI `sessions.json` was
  truncated to 0 bytes and a live session was lost to the CLI.
  - **When:** after each result is recorded on its issue, at each phase boundary, and at session end; and at once when a
    drive has under 40 GB free (`df -h /c /d`), before starting anything that writes large files.
  - **Deletable:** a dump or intermediate (logits `.bin`/`.npz`, `.kld` bases, partial packs, superseded bundles, old
    run folders) whose result is already recorded on the tracker with its score files kept, and that can be regenerated.
  - **Never deleted:** model files, packs and GGUFs a pending gate still uses; oracle references that are costly to rebuild
    (HF logits); score JSON and logs; anything a pending issue names; anything not DKV's (MIP's `mip-work`, the pagefile).
    When unsure, keep it.
  - **Record** what was deleted, its size and where its result lives, in `RESUME.md` (and on the issue when the files were
    named there).

## 7. Reading and reporting a result (mip 504-532; dev 2026-11-01 to 2026-11-09) (adapted)

- **Every result names its build: weights · engine · machine,** for example **4B bf16 · HF transformers · 5060 Ti**
  (Phase -1 traces) or **4B NVFP4 · Strata-xeno · 5060 Ti**. Builds and environments are never pooled into one number, and a
  run that mixes them says so where its number is. "Qwen3.5-4B" alone is not a label. A DKV result is its own environment
  beside **Full Dense KV** on the same build.
- **The gate for "loses right answers"** (mip 181-182, carried in `README.md`): an arm that turns more right answers wrong
  than it fixes is stopped; one that leads by at least 2, one-sided sign test p < 0.05, is kept. RFC §6 still states
  `right→wrong = 0` for Phase 0; replacing it is an open ledger row, so a Phase 0 gate is fixed there before data.
- **Caught / should have caught, with the denominator,** never "it fired N times"; say where the denominator comes from.
- **Check every case before stating a cause.** A tool's flag list is a lead, not a classification.
- **The deep read, unasked:** the per-row split, the few rows that drag a total, then the next test. No total alone.
- **Before reading a per-question difference between two arms, find where their texts first part.** Paths that part
  before the change could act are path noise.
- **A number is not evidence until the code that produced it has been read:** ask what else could have produced it, prove
  the path ran from a log, try to break it against a reference.

## 8. How the work is presented (mip 534-543; dev 2026-11-08)

- **The latest state only;** no development history in the README.
- **Negative or unconfirmed data is never a result or a "limitation";** it goes in a footnote.
- **Every number is read from its source** with what it was measured on (model, set, n, machine, sampling). Records behind a
  published number are kept in the repository so it can be checked.
- **Withdrawn results never appear as results.**

## 9. The docs are the source of truth (mip 545-559; dev 2026-11-08) (adapted)

- **Where the truth lives:** open work in `docs/OPEN-WORK-LEDGER.md`; decisions in `docs/adr/`; withdrawn, corrected,
  unconfirmed or superseded claims in `docs/ERRATA.md`; the current state of results in a catalog `docs/INDEX.md`, created
  with the first result; the rules here. Issues and comments are the history, not the current state.
- **Update the docs in the same turn as the information.** A result that lives only in an issue or the chat is not yet known
  to the next agent. A change in Strata-xeno that changes a DKV result updates the catalog here too.
- **Never quote a number from an issue** without checking it against the catalog and `docs/ERRATA.md` first.
- **A contradiction found is fixed at once:** correct the doc, add a row to `docs/ERRATA.md`, put a banner at the top of the
  issue that holds the old claim and label it `has-errata`. The old text stays as written.

## 10. Working rules (mip 561-597; dev 2026-11-02 to 2026-11-25) (adapted)

- **Time spent is the cost:** check a job a minute after it starts; stop a run the moment its question has an answer;
  measure a machine's speed on one row before giving it a queue; script what repeats.
- **Run tracks in parallel** and never stop to wait for one.
- **Stop a plan the moment it clearly will not meet its goal, then fix it** (dev 2026-12-04, #97). Waiting for a run to
  finish when its outcome is already clear spends CU for nothing. On 2026-12-04 the Phase -1A dev replay read E4 vs E3
  1-17 and E6/E7 0-18 after 18 of 37 questions, while an A100 (13.1 CU/h) and an L4 kept running toward a held-out replay.
  - **Trigger:** partial results (a periodic pull, a partial pack) already decide the outcome against the plan, or the
    remaining budget, time or rows cannot reach the goal. A pre-registered stop rule that is certain to fire counts.
  - **Before stopping:** pull the latest partial packs, so nothing paid for is lost; keep held-out data unseen (pull it,
    never read it).
  - **Stop:** kill the driver and its pull loops, `colab stop` every session, and confirm `colab usage` shows rate 0.
  - **Record** the reading that triggered the stop, on the issue and in `RESUME.md`, labelled exploratory when it is not a
    gate.
  - **Next:** a root-cause analysis and a fix plan registered before any new run, not a rerun of the same plan.
- **The tracker holds the knowledge:** post at major progress; open an issue the moment a problem is found (language and
  `gh --repo`: `CLAUDE.md`, `docs/agents/issue-tracker.md`).
- **Code from other projects:** permissive licences may be copied with the notice kept; copyleft never; a new dependency
  needs a conversation first.
- **The reference is Python, the engine reimplements it:** the Phase -1 replay's selection and transfer logic is the
  reference; Strata's C++ must pass the same golden tests.
- **When the main session runs on Fable,** subagents are started as Opus or Sonnet explicitly, never as Fable and never as a
  fork, and Fable keeps the plan, the briefs, the decisions and the spot checks (dev 2026-11-25). Otherwise the delegation
  rules are `CLAUDE.md`'s.
- **Tests:** `sh scripts/check-docs.sh` today; the Phase -1 unit suite joins it, and `.claude/t4.json` `"verify"`, when it
  exists.

## 11. Not adopted

| mip-research rule | Why not here |
|---|---|
| "The aim" (mip 69-298): steering in the thinking, the rule of voice, hints, answer classes, MIP's modules, loop kinds, detectors judged inside their condition, every mechanism's status in the arm, every touch's three questions | MIP's own design; DKV does not write into the token stream. Its one overlap, "nothing reads or writes the model's hidden state", DKV already meets (RFC §1). |
| The General Style's put forms and profiles (mip 305-354) | MIP mechanisms, no DKV counterpart; the general procedure is in section 3. |
| The OpenCode review gate (mip 574-582) | DKV has no such workflow; its gates are `code-review` + `scrutinize` (`CLAUDE.md`). |
| `AGENTS.md` and `CLAUDE.md` mirror each other (mip 587) | DKV has no `AGENTS.md`; these rules are one file, pointed at from `CLAUDE.md`. |
| A merge into `main` needs the developer's word while Actions are locked (mip 579-581) | **Decided otherwise for DKV** (developer, 2026-12-02: "ทำการ auto merge ได้เลยเมื่อทำตาม workflow /t4-dev-workflow แล้ว", merge automatically once the workflow is followed): the agent merges a PR whose `t4-dev-workflow` is complete (the agent's reading: a referenced issue, every `T4-Gates:` entry with its reason, `code-review` + `scrutinize` findings fixed or answered, `verify` green). `.claude/t4.json` sets `"autoMerge": true`, which skips only the gate's review-confirmation ask; `verify` still runs, and a PR touching `.claude/`, `.githooks/`, `.github/workflows/` or `docs/adr/` would still ask, except that `"autoMergeEnforcementPaths": true` (developer, 2026-12-02, #15) drops that ask too, through a local change to `.claude/hooks/t4-gate` (`review_ask_required`). |
