# AGENTS.md — Operating rules for every agent in this repo

Permanent operating rule for ANY agent working in this repository via Antigravity:
the orchestrator itself and every worker it spawns. `CLAUDE.md` stays the Claude Code
operating manual; this file covers the Antigravity + OpenCode worker model and the
hard rules that apply alongside it. Where `CLAUDE.md` and this file overlap, the
stricter rule wins.

## 1. Antigravity role — orchestrator and gatekeeper ONLY

- Antigravity plans, splits tasks, coordinates parallel workers, and reviews every
  PR diff with `/code-review` (Standards + Spec) and `/scrutinize` before merging.
- Do NOT write bulk implementation code, run long builds, or run benchmarks directly
  inside Antigravity when an OpenCode worker can do it.

## 2. Primary subagent = OpenCode (mandatory)

- Always delegate coding, exploration, builds, and benchmarks to OpenCode CLI workers.
- **Model priority (HARD RULE).**
  - Primary (ALWAYS use first): `opencode-go/deepseek-v4.1-flash` — it uses less
    OpenCode Go quota and scores higher quality on AA.
  - Fallback (ONLY when `opencode-go/deepseek-v4.1-flash` errors or times out):
    `opencode-go/glm-5.3-flash`.
  - NEVER use any other model.
- **Invocation flags (Windows PowerShell 5.1).** Always invoke through `cmd /c` with
  `--pure --auto` and input redirected from NUL, with zero MCP enabled in
  `opencode.json`, so a worker never hangs or wastes tokens on MCP schemas. Avoid
  the redirect characters (the ones that stand for "in" and "out") inside prompt
  strings passed to `cmd /c`.
- **Focused prompts.** Keep each worker prompt scoped to one kernel or one subsystem
  so Flash models execute fast without timing out.

## 3. Branch, worktree and PR hygiene (HARD RULE)

- Every editing OpenCode worker gets its own dedicated git branch and isolated git
  worktree (e.g. `C:\Strata-exp\wt-<task-slug>`) so parallel workers never collide.
- Workers open a PR (or prepare the branch for PR); Antigravity then runs
  `/code-review` + `/scrutinize` and the full verify gates (`sh scripts/check-docs.sh`,
  ruff, pytest — see `CLAUDE.md` "Commands") before merging.

## 4. GPU safety (HARD RULE)

- Always check `nvidia-smi` first before running any GPU command, alongside the
  shared `engine.lock` and `tasklist` check (`docs/agents/research.md` §6).
- Respect active workloads on other GPUs: check `CUDA_DEVICE_ORDER=PCI_BUS_ID` and
  pin `CUDA_VISIBLE_DEVICES=0` when GPU 1 is reserved for MIP.

## 5. No unknown variable in a benchmark (HARD RULE)

Developer, 2026-12-11 (#188): "ทำการวินิจฉัยและพิสูจน์ให้ชัด ห้ามมีตัวแปรที่เราไม่รู้ที่ส่งผลต่อผลการ benchmark".
When a measurement surprises, diagnose it until every variable that moves the number is identified and proven by a
controlled experiment (one variable changed per arm, everything else pinned; disproof first), and record each run in a
ledger and on the issue. Never move a margin, threshold or bar to absorb an effect nobody has explained, and never run a
final measurement while one is open.

## 6. LANTA (HARD RULE)

Developer, 2026-12-15: "เขียน skill การใช้งาน Lanta ด้วยแล้วบังคับใช้ทั้งใน MIP และ DKV", and the same day, from the MIP session,
"ทำการ handoff เพื่อให้ DKV ใช้หลักการใช้ lanta เดียวกันด้วย" (translated: "hand off so that DKV uses the same LANTA principles").
Any work on the LANTA supercomputer (ThaiSC, project pc701123, 108 SHr shared by DKV and MIP) loads the `lanta` skill first
(`C:\Users\xenod\.agents\skills\lanta\SKILL.md`; Claude Code: skill `lanta`; full official guide, checked live:
`reference-official-guide.md` beside it). The principles, the same for DKV and MIP:

1. **The cycle** (developer, 2026-12-15): fast development and test loops on the PC; **Colab only when in a hurry, SHr not
   wanted and the PC not free** (no queue, the L4 cheap; a job that needs an A100 goes to LANTA first); once a result is stable
   or good enough (DKV: its own gate for the measurement in hand), the benchmark runs on LANTA. LANTA queues, so it is never the
   fast loop. LANTA results name the machine (`LANTA A100`, A100-SXM4-40GB) and are never pooled with PC or Colab numbers.
2. **Free partitions need no OK; SHr does** (developer, 2026-12-15: "ถ้าฝั่ง Lanta ใช้งานในส่วนไม่เสีย SHr ได้โดยไม่ต้องรอผมอนุมัติ").
   `gpu-limited`, `compute-limited`, `memory-limited` bill 0 (A100s free, 1 day per job, 4 nodes per job); a job there needs no
   developer OK, but a report to the developer before it and a ledger line. A job on `gpu`, `gpu-devel`, `compute`, `memory`
   costs SHr (1 A100-hour = 0.75 SHr, a GPU node-hour = 3) and needs the developer's OK for that job, with the expected SHr; SHr
   is for final benchmark results.
3. **Check every time that it is free** (developer, 2026-12-15: "ให้เช็คให้แน่ใจก่อนทุกครั้งว่าไม่เสีย SHr นะเพราะมันอาจมีการ
   เปลี่ยนแปลงได้"): submit free jobs only through `/project/pc701123-mipdkv/bin/free-sbatch dkv '<purpose>' <script>`, which reads
   the partition's billing weights live and refuses unless all are 0, records the balance and writes the ledger; after the job
   starts, `AllocTRES` has no billing term; after it ends, `sbill -j <id>` and `sbalance` show nothing spent.
4. Never open the password file `C:\Users\xenod\.lanta.env`; never get around the OTP (the developer types it); one persistent
   shell, `~/.lanta/lanta.sh`, shared with MIP (keep each command short).
5. Every job in `/project/pc701123-mipdkv/ledger.tsv`; DKV writes only under `/project/pc701123-mipdkv/dkv/` (plus `models/`, the
   ledger); always `-t`; at most 16 CPUs per GPU; nodes have no internet (weights via `transfer.lanta.nstda.or.th`); `scancel` as
   soon as the question is answered.
6. **Model-written code** (the `lanta` skill, rule 5): "Model-written code is not run on LANTA until the developer rules on it."
   DKV's engine fork and its runners are agent-written, so no DKV job runs on LANTA, free partition included, until the
   developer has ruled; the ruling is recorded here when given.

## Thai summary (สรุปภาษาไทย)

**กฎถาวรสำหรับเอเจนต์ทุกตัวที่ทำงานใน repo นี้ผ่าน Antigravity:**

1. **บทบาท Antigravity = ผู้คุมและผู้ประสานงานเท่านั้น** — วางแผน, แบ่งงาน, คุม worker ขนาน,
   และรีวิว diff ทุก PR ด้วย `/code-review` + `/scrutinize` ก่อน merge ห้ามเขียนโค้ด
   implementation เป็นก้อนใหญ่, รัน build ยาว, หรือรัน benchmark ใน Antigravity เอง
   ถ้า OpenCode worker ทำได้
2. **Subagent หลัก = OpenCode (บังคับ)** — ส่งงานเขียนโค้ด/สำรวจ/build/benchmark ให้ OpenCode
   CLI เสมอ **Model Priority (กฎแข็ง):** ตัวหลัก (ใช้ก่อนเสมอ) =
   `opencode-go/deepseek-v4.1-flash` (ใช้โควตา OpenCode Go น้อยกว่า และคุณภาพสูงกว่าตาม AA);
   ตัวสำรอง (ใช้เฉพาะเมื่อ `opencode-go/deepseek-v4.1-flash` error หรือ timeout) =
   `opencode-go/glm-5.3-flash`; ห้ามใช้โมเดลอื่นเด็ดขาด เรียกผ่าน
   `cmd /c` ด้วย `--pure --auto`, อินพุตจาก NUL, ปิด MCP ทั้งหมดใน `opencode.json`,
   ห้ามมีอักขระ redirect ใน prompt string เขียน prompt ให้เฉพาะเจาะจง (หนึ่ง kernel หรือ
   หนึ่ง subsystem ต่อ worker)
3. **Branch / Worktree / PR (กฎแข็ง)** — worker ที่แก้ไขแต่ละตัวได้ branch + git worktree
   ของตัวเอง (เช่น `C:\Strata-exp\wt-<task-slug>`) เพื่อไม่ให้ worker ขนานชนกัน worker
   เปิด PR (หรือเตรียม branch ไว้), แล้ว Antigravity รีวิว + รัน verify ครบก่อน merge
4. **ความปลอดภัย GPU (กฎแข็ง)** — เช็ค `nvidia-smi` ก่อนทุกคำสั่ง GPU, เคารพงานที่กำลังรัน
   บน GPU อื่น: ตรวจ `CUDA_DEVICE_ORDER=PCI_BUS_ID` และ pin `CUDA_VISIBLE_DEVICES=0`
   เมื่อ GPU 1 ถูกจองไว้ให้ MIP
5. **ห้ามมีตัวแปรที่ไม่รู้ใน benchmark (กฎแข็ง, #188)** — ผลวัดผิดคาดต้องวินิจฉัยจนรู้และพิสูจน์ตัวแปร
   ทุกตัวที่ทำให้ตัวเลขขยับ ด้วยการทดลองที่คุมตัวแปร (เปลี่ยนทีละตัว ที่เหลือ pin ไว้ ลองหักล้างก่อน)
   บันทึกทุกการรันลง ledger และ issue ห้ามขยับ margin เกณฑ์ หรือ bar เพื่อกลบผลที่ยังอธิบายไม่ได้
   และห้ามรัน final ระหว่างที่ยังมีข้อสงสัยค้างอยู่

6. **LANTA (กฎบังคับ, 2026-12-15)** — ใช้หลักเดียวกับ MIP ตาม skill `lanta`: พัฒนา/ทดสอบรอบเร็วบน PC, Colab เฉพาะตอนรีบ
   + ไม่อยากใช้ SHr + PC ไม่ว่าง (งานที่ต้องใช้ A100 ไป LANTA ก่อน), benchmark บน LANTA; partition ฟรี (`-limited`) ใช้ได้
   ไม่ต้องรอ OK แต่ต้องส่งผ่าน `free-sbatch` ที่เช็กทุกครั้งว่าไม่เสีย SHr; job ที่เสีย SHr ต้องได้ OK ทีละ job; ห้ามเปิด
   `.lanta.env`, ห้ามข้าม OTP, ทุก job ลง ledger, DKV เขียนเฉพาะใต้ `dkv/`; โค้ดที่ agent เขียน (engine fork และ runner ของ DKV)
   ห้ามรันบน LANTA จนกว่า developer จะตัดสิน รวมถึงบน partition ฟรีด้วย
