# Spec — <title>

| | |
|---|---|
| Source | <meeting, transcript, or issue: title, date, participants> |
| Status | Draft, pending approval; decisions required before work starts |
| Approved by | <name of the human reviewer> |

## Context

<2 to 4 sentences: the business problem, who it affects, and why now.>

## 1. What it does

- <expected behavior from the user's point of view>

## 2. How we will know it works

| Check | Method | Expected result |
|---|---|---|
| <e.g., March 2025 revenue> | <independent recalculation from raw data> | <matches to the cent> |
| <e.g., new calculation> | <test that fails before the change> | <passes afterward> |

## 3. What it must not break

- <existing flow, data, or behavior to preserve>

## Out of scope

| Request | Reason |
|---|---|
| <e.g., margin> | <the data does not include costs> |
| <e.g., export> | <deferred until the next review> |

## Assumptions

- <what is assumed due to missing information, and how to verify it>

## Open questions (maximum 3)

1. <question, who needs to answer it, and what is blocked without an answer>

## Organization: parallel development, stacked integration

| Order | Task | PR base |
|---|---|---|
| 1 | <foundation, e.g., calculations> | `main` |
| 2 | <e.g., widgets> | PR 1 branch |
| 3 | <e.g., filters> | PR 2 branch |

| Phase | Actor | Content | Mode |
|---|---|---|---|
| 0 | Coordinator | Decisions, contract, `<topic>/0-contract` branch | Before launch |
| 1 | Sessions 1, 2, and 3 | Development and tests in their own files | Parallel |
| 2 | Sessions 1, then 2, then 3 | Rebase onto parent layer, `npm test`, `npm run build`, PR | Short and sequential |
| 3 | Coordinator | Merge the stack in order 1 → 2 → 3 | Final |

### Phase 0 — Shared contract

<Contract files (types, signatures, empty components) with their code. The contract is frozen: a session that needs to change it must stop and ask the coordinator.>

### File ownership

| Files | Owner |
|---|---|
| <spec, contract, package.json> | Coordinator, phase 0 only |
| <task 1 files and their tests> | Session 1 |
| <task 2 files and their tests> | Session 2 |
| <task 3 files and their tests> | Session 3 |
| All other files | No owner: do not modify |

## Tasks

### PR 1 — <title>

**Agent prompt:** Read the spec `docs/specs/<file>.md` from the `<topic>/0-contract` branch. <single objective, owned files, and what not to touch.>
**Phase 1 (parallel):** <what can be done without waiting for others>
**Phase 2 (after rebase):** <what depends on the parent layer>
**Test that must fail before the change:** <description>
**Acceptance criterion:** <check from section 2>

### PR 2 — <title>

<same structure>

### PR 3 — <title>

<same structure>

## Decisions required before phase 0

1. <rule not settled by the meeting or code>: <where it will be recorded in the contract>

Do not invent these rules: no session starts until they have been recorded.