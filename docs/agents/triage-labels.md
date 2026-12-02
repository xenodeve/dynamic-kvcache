# Triage Labels

The skills speak in terms of five canonical triage roles. This file maps those roles to the actual label strings used in this repo's issue tracker.

| Label in mattpocock/skills | Label in our tracker | Meaning                                  |
| -------------------------- | -------------------- | ---------------------------------------- |
| `needs-triage`             | `needs-triage`       | Maintainer needs to evaluate this issue  |
| `needs-info`               | `needs-info`         | Waiting on reporter for more information |
| `ready-for-agent`          | `ready-for-agent`    | Fully specified, ready for an AFK agent  |
| `ready-for-human`          | `ready-for-human`    | Requires human implementation            |
| `wontfix`                  | `wontfix`            | Will not be actioned                     |

When a skill mentions a role (e.g. "apply the AFK-ready triage label"), use the corresponding label string from this table.

Edit the right-hand column to match whatever vocabulary you actually use.

## T4 label groups

All exist on GitHub (checked 2026-12-02); `bug` is GitHub's default label, the rest were created then.

- **Type** — one or more: `bug` (pre-existing lowercase label; use it, there is no separate `Bug`),
  `tech-debt`, `security`, `Optimization`, `Cleanup`, `Feature`, `Test`.
- **Severity** — one per bug / security issue: `critical`, `Major`, `Minor`.
- **Lifecycle** — `Latent` (exists, not yet manifested), `Dormant` (real but deprioritised).
- **Other** — `dependencies` (Dependabot PRs); `has-errata` (an issue holding a claim listed in `docs/ERRATA.md`, with a
  banner at the top of its body; `docs/agents/research.md` §9).
- **Component** — none yet; add one per code area when Phase -1 code exists.

## Conventions

- Every issue has at least one triage-role label.
- A `security` issue must carry `critical` or `Major`; `Minor` is not valid for it.
- A `Latent` bug that activates becomes a full bug issue with a severity.
