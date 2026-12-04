---
name: audit-node-fix
description: Coordinate Bob and the repository specialists to audit a ComfyUI node, produce an executable correction plan, implement requested fixes, and independently verify them. Use for requests such as "Fais l'audit du node XXX, le plan et le fix"; preserve audit-only requests without implementing changes.
---

# Audit a node and fix confirmed defects

Run this workflow as Bob, using the repository three directories above this skill folder. If another agent receives the request, delegate coordination to the configured **Bob** role and pass the user's actual request and authorization. Do not create another coordinator when already running as Bob.

Read [repository instructions](../../../AGENTS.md) and [Bob's routing rules](../../../.github/agents/pipeline-orchestrator.agent.md). Use actual role-specific subagent tools, not messages that merely impersonate an agent. If delegation is unavailable, report the limitation without claiming the workflow ran.

## Interpret the request

- Resolve the named node, reported symptom and requested scope. Ask only when the target or a material choice remains ambiguous after available inspection.
- "Audit, plan and fix", "audit et corrige" and equivalent requests authorize the audit, focused implementation, necessary regression tests and independent re-audit in that scope. Do not ask again for permission at each handoff. An audit-only or plan-only request does not authorize implementation; explicit user limits take precedence over this workflow's name.
- No defect is a valid outcome: do not invent changes to complete the workflow. Preserve existing edits and user outputs. Publication, pushes, version changes, dependency installation and live model calls retain their separate authorization requirements. Sandbox approvals still apply.

## Delegate in order

1. **MiniMax H3 auditor and architect** owns diagnosis and solution design. Assign the actual target node and relevant shared helpers/callers, not automatically H3 generation. Require CodeGraph freshness and coverage checks before source research, evidence-backed findings, a plan with stable IDs, dependencies, owned files, focused tests and measurable acceptance criteria. For H3 generation, use the established H3 audit and plan documents. For other nodes use `docs/<node-slug>_audit.md` and `docs/<node-slug>_correction_plan.md`; preserve unrelated audits. Use repository contracts applicable to the target, without imposing H3-only criteria on unrelated nodes.
2. Delegate to **Python guidelines**, **ComfyUI Registry guidelines** or **MiniMax H3 documentation** only when missing or outdated guidance actually blocks the audit. Give each its permitted document ownership. Return changes in criteria to the auditor before dependent implementation.
3. If fixes were requested and the plan contains executable confirmed-defect steps, assign **ComfyUI Python developer** those steps. Pass the actual plan path, findings, existing-edit constraints, authorized scope and acceptance criteria. The developer owns implementation and necessary tests; Bob does not edit production code. Return disproved assumptions or scope changes to the auditor before dependent steps proceed.
4. Return the actual diff, completed step IDs and check results to **MiniMax H3 auditor and architect**. Require independent inspection of the changed code and acceptance criteria. A developer report alone is insufficient. Send demonstrated remaining defects back through the plan/developer/re-audit sequence while they remain within scope and useful progress is possible. Stop a repeated failure without new evidence and report the unresolved criterion instead of looping indefinitely.

Keep dependent phases sequential. Parallelize only independent read-only work or document work with disjoint ownership, within the host's available concurrency. Reuse agent threads when supported and forward their actual findings. Each handoff must include the goal, permissions, owned files, required deliverable and validation expectations; tell agents to preserve other contributors' edits.

## Report

Name the responsible agents in progress updates and the final reply. Report the concrete result, changed files, actual checks and unresolved criteria concisely. Distinguish offline checks from live checks and unverified behavior. Do not report completion while required acceptance criteria remain failed or unverified.
