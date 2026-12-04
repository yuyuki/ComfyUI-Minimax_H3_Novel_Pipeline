---
name: spec
description: Turn a need expressed verbally or in writing (Teams meeting, transcript, issue, discussion) into a Markdown spec, then into ordered tasks ready to assign to agents. Use when asked to scope a need, write a spec, prepare or break down tasks for agents, or before any non-trivial change.
---

# Spec: from need to agent tasks

Basic rule: no code before a written spec. A vague request produces plausible code that does the wrong thing. Here, produce the spec and task breakdown, never the code.

## 1. Get the need from its source

- If the Work IQ connector is available, find the relevant meeting (title, date, participants) and read its transcript. Otherwise, use the supplied file or text. If no source is accessible, say so and ask for it; do not make anything up.
- Classify what was said into three categories: **decided**, **deferred**, and **open question**. Only decided items are in scope.
- Reuse the participants' stated verification criteria ("we recalculate one month by hand"): these are the best acceptance criteria.

## 2. Compare the need with the code and data

- Read the relevant types, data contracts, and services before writing. Do not modify any files.
- Verify the actual units and formats: cents or whole units, currency, time zone, historical or current price.
- For each request, state whether the data can answer it. An impossible request becomes a written limitation in the spec, never an approximate calculation.
- Resolve open questions that the code can answer, citing the file.

## 3. Write the spec

Follow `spec-template.md` in this skill's folder. The three required sections must be verifiable:

1. **What it does**: expected behavior from the user's point of view.
2. **How we will know it works**: concrete checks, such as a reference value calculated independently of the code under test, or a test that fails before the change and passes afterward. "The build passes" is not a criterion.
3. **What it must not break**: existing behavior, data, and flows to preserve.

Then add out-of-scope items (with reasons), assumptions, and at most 3 remaining questions. Keep the spec to one page.

## 4. Break the work into agent tasks

- One task = one agent = one PR, with a single objective. Aim for 2 to 5 tasks.
- **Parallel development, stacked integration.** Tasks are implemented at the same time, each in its own cloud session, against a **shared, frozen contract** (types, signatures, empty components) published before work starts on a `<topic>/0-contract` branch. Only integration is sequential: PR 1 to `main`, PR 2 on PR 1's branch, PR 3 on PR 2's branch (stacked PRs), from foundations to interface.
- **One owner per file.** Provide a file ownership table: no session modifies a file it does not own, so rebases do not conflict. Shared files (contract, `package.json`) belong to the coordinator, phase 0 only.
- For each task, specify: its objective, files it owns, what it can do in parallel and what must wait for rebase, its acceptance criterion, and the test that must fail before the change.
- Write each task as a self-contained prompt. An agent must be able to execute it without reading this conversation; it begins with “Read the spec `docs/specs/…`”.

## 4 bis. Decisions before work starts

Any rule not settled by the meeting or the code (sorting criterion, rounding rule, access control, etc.) becomes a **decision to obtain**, listed at the end of the spec along with where it will be recorded in the contract. Never invent it: since sessions start together, none may start until these decisions are made.

## 5. Deliver and stop

- Save the spec to `docs/specs/YYYY-MM-DD-<topic>.md`. In a Copilot project, also add it to the project's Library.
- Present a summary: scope, contract, tasks and their integration order, limitations, and decisions to obtain.
- **Stop there.** Present the decisions to obtain and wait for answers. Do not start any session or create a branch or PR until a human has approved the spec. Its review is the most valuable step in the entire process.