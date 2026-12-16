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

## 6. LANTA (HARD RULE, #217)

Developer, 2026-12-15: "เขียน skill การใช้งาน Lanta ด้วยแล้วบังคับใช้ทั้งใน MIP และ DKV", and the same day, from the MIP session,
"ทำการ handoff เพื่อให้ DKV ใช้หลักการใช้ lanta เดียวกันด้วย" (translated: "hand off so that DKV uses the same LANTA principles").
Any work on the LANTA supercomputer (ThaiSC, project pc701123, 108 SHr shared by DKV and MIP) loads the `lanta` skill first and
follows all of it (`C:\Users\xenod\.agents\skills\lanta\SKILL.md`; Claude Code: skill `lanta`; the official guide, checked live,
is `reference-official-guide.md` beside it). **The skill is the single source of the rules** (the cycle, free partitions through
`free-sbatch` and the live billing check, per-job OK for SHr jobs, the password file, the OTP, the shared shell, the ledger
`/project/pc701123-mipdkv/ledger.tsv`, CPU and memory per GPU); they are not restated here, so they cannot drift. What DKV adds:

1. DKV writes only under `/project/pc701123-mipdkv/dkv/` (plus `models/` and the ledger) and never touches MIP's files.
2. Every LANTA number names the machine (`LANTA A100`) and is never pooled with PC or Colab numbers until the same build's
   identity check (the skill's greedy-token comparison; for DKV also the KL rows of the dense, q8_0 and sfa16 arms) shows no
   difference; a difference is diagnosed under §5 before any LANTA result is read.
3. Each LANTA job is also recorded in DKV's own records: the issue it serves and `C:/Strata-exp/dkv-p1/RESUME.md`.
4. **Model-written code** (the skill, §0 rule 5): "Model-written code is not run on LANTA until the developer rules on it."
   **Ruled (developer, 2026-12-15):** "ก็ถ้าทดสอบผ่านตามขั้นตอนหมดแล้วก็สามารถส่งไป run บน Lanta ได้เลยไง" (translated: "if it
   has passed every test step, it can be sent to run on LANTA"). Read as (agent's reading of "every test step"): runners merged
   to `main` after `verify`, `code-review` and `scrutinize`; the engine only at a pinned commit whose tests and pin gate passed;
   every job records the commits and binary hashes it ran. The pin gate ran on the PC build: the A100 (sm_80) rebuild is another
   binary, so item 2's identity check must pass on it before any LANTA result is read.
5. **Where work runs (developer, 2026-12-16, #220):** "เขียน claude และ agent ด้วยว่าเราจะเริ่มใช้ lanta มากขึ้นตามแผน แต่ถ้าผมไม่อยู่หน้าจอใส่ 2FA
   ไม่ได้ให้สลับมาใช้ PC ก่อน" (translated: "write in claude and agent that we will start using LANTA more, per the plan; but if I am
   not at the screen to enter 2FA, switch to the PC first"). Earlier the same morning: "สิ่งที่ยังต้องทำบนเครื่องก็ทำบนเครื่องสิ เช่นพัฒนา
   Inference Engine เพื่อใช้ DKV ก่อนงี้" (translated: "what still has to be done on the machine, do on the machine, e.g. develop the
   inference engine for DKV first"). Read as (agent's reading): measurement runs (controls, RULER, finals, memory and speed
   instruments) go to LANTA; engine development, tests, smokes and analysis stay on the PC.
   When no LANTA session is live and the developer is not there to type the Authenticator code, do not wait: continue on
   the PC. PC results keep their machine label and are never pooled with LANTA rows (item 2).
6. **Download on LANTA, do not upload from the PC (developer, 2026-12-16, #217):** "ถ้าอันไหนไม่ต้อง upload จาก pc ให้
   หลีกเลี่ยงการ upload จาก pc แล้วไป lanta download จากแหล่งอื่น" (translated: "whatever need not be uploaded from the PC, avoid
   uploading it from the PC and download it on LANTA from another source"). Before any transfer, each file is sorted: already on
   LANTA (`/project/common/LLM`, the project's `models/`) is used in place; public (Hugging Face, GitHub, datasets) is downloaded
   on the transfer node at a pinned revision with its sha256 checked, and a file DKV derived from a public one is rebuilt there
   in a job and its hash compared; only data DKV made itself (corpora, refs, results) goes up from the PC, after `myquota`.
   A gated model's Hugging Face token never goes to LANTA (the skill, §0 rule 5): a non-gated mirror, or ask the developer.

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

6. **LANTA (กฎแข็ง, #217)** — งานบน LANTA ทุกอย่างโหลด skill `lanta` ก่อนและทำตามทั้งหมด skill เป็นแหล่งกฎแหล่งเดียว
   (ไม่คัดลอกมาไว้ที่นี่ จะได้ไม่คลาดกัน) สิ่งที่ DKV เพิ่ม: เขียนเฉพาะใต้ `dkv/`; ตัวเลขจาก LANTA ระบุเครื่อง `LANTA A100` และไม่รวม
   กับผลจาก PC หรือ Colab จนกว่า identity check ของ build เดียวกันจะไม่พบความต่าง; บันทึกทุก job ใน issue และ RESUME ของ DKV ด้วย;
   โค้ดที่ agent เขียน (engine fork และ runner ของ DKV) รันบน LANTA ได้เมื่อผ่านทุกขั้นตอนทดสอบของ repo แล้ว (developer ตัดสิน
   2026-12-15; ตีความว่า: runner ที่ merge เข้า `main` หลัง verify, code-review และ scrutinize, engine เฉพาะ commit ที่ pin และผ่าน test
   กับ pin gate แล้ว) บันทึก commit และ hash ของ binary ทุก job; binary ที่ build ใหม่บน A100 ต้องผ่าน identity check ก่อนอ่านผล
   ที่ทำงาน (developer 2026-12-16, #220): "เขียน claude และ agent ด้วยว่าเราจะเริ่มใช้ lanta มากขึ้นตามแผน แต่ถ้าผมไม่อยู่หน้าจอใส่ 2FA
   ไม่ได้ให้สลับมาใช้ PC ก่อน" และก่อนหน้านั้นในเช้าเดียวกัน "สิ่งที่ยังต้องทำบนเครื่องก็ทำบนเครื่องสิ เช่นพัฒนา Inference Engine เพื่อใช้ DKV
   ก่อนงี้" ตีความว่า (agent ตีความ): งานวัดผล (ชุดควบคุม, RULER, finals, เครื่องมือวัด memory และความเร็ว) ทำบน LANTA ส่วนการพัฒนา
   engine, test, smoke และการวิเคราะห์ทำบน PC ถ้าไม่มี session LANTA ที่เปิดอยู่และผู้พัฒนาไม่อยู่หน้าจอใส่ 2FA ให้ทำต่อบน PC แทนการรอ
   ผลจาก PC ยังระบุเครื่องและไม่รวมกับผลจาก LANTA (ข้อ 2)
   ไฟล์ที่ไม่ต้อง upload จาก PC ให้ไปดาวน์โหลดบน LANTA (developer 2026-12-16, #217): "ถ้าอันไหนไม่ต้อง upload จาก pc ให้หลีกเลี่ยง
   การ upload จาก pc แล้วไป lanta download จากแหล่งอื่น" ก่อนส่งไฟล์ใดก็ตาม ใช้ของที่มีบน LANTA แล้วก่อน (`/project/common/LLM`,
   `models/` ของโปรเจกต์); ของสาธารณะดาวน์โหลดบน transfer node โดยระบุ revision และเช็ค sha256 ไฟล์ที่ DKV แปลงจากของสาธารณะ
   ให้สร้างใหม่บน LANTA ใน job แล้วเทียบ hash; upload จาก PC เฉพาะข้อมูลที่ DKV สร้างเอง (corpus, ref, ผล) หลังเช็ค `myquota`;
   token ของโมเดล gated ห้ามขึ้น LANTA ใช้ mirror ที่ไม่ gated หรือถามผู้พัฒนา
