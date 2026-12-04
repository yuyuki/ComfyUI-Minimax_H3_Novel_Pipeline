# Spatial Continuity audit

Audit date: 2026-12-03. Target: `src/nodes/spatial_continuity.py` and the
load and H3 paths that consume its result. The audit evaluates implementation
behavior and contract conformance; rendered video quality remains unverified.
The applicable rules
are the repository's `AGENTS.md`, the Python and ComfyUI instructions, and the
pipeline contracts in `docs/minimax_h3_prompt_guidelines.md`. In particular,
spatial plans are optional staging advice; the novel and resolved adaptation
remain authoritative. Vendor-specific H3 mode requirements are not criteria
for this planning node.

## Evidence and limits

- CodeGraph reported an up-to-date index with 142 Python files. Its exploration
  supplied current source and the node's direct dependencies. Graph edges are
  best-effort, and the available server did not establish complete reference
  coverage; exact string searches and targeted source inspection were used for
  the persistence, schema, diagnostics, and downstream paths.
- Initial inspection saw pre-existing changes on `main`; the shared checkout
  subsequently moved to `audit_spatial_continuity` at `966d463` outside this
  audit. A read-only comparison established that the node, loader, schema,
  consolidation, evidence compiler, H3 pipeline, and focused tests audited here
  are unchanged from `5d812d8`. The one H3 wrapper change, already present in
  the original working tree, changes the `refine_camera` fallback to `True`
  (`src/nodes/generate_h3_prompts.py:116`). No branch operation was performed
  for this audit.
- The requested `python-fact-grounded-coding` skill is absent from the active
  skills catalog; no Pylance tools were available. Conclusions rely on the
  listed source, test inspection, and the executed checks below.
- Coordination ran Python 3.12 outside the sandbox:
  `python -m pytest -q -p no:cacheprovider --basetemp "$env:TEMP/minimax-spatial-audit-36cf1" --tb=short tests/test_spatial_continuity.py tests/test_load_spatial_continuity.py`.
  Result: **30 passed, 1 skipped**. An earlier invocation stopped during
  temporary-fixture setup because of permissions; it was rerun as above. The
  skipped case was not reported with `-rs`, so its reason is not asserted.
- Coordination also executed the real `validate_plan` against synthetic
  in-memory fixtures. With one visible location in chapter `first`, validation
  accepted a copied plan changed to `loc_other`, a location seen only in
  chapter `other`. With an unchanged `source_digest`, validation also accepted
  the original plan after changing the registered initial state from `Salle`
  to `Dehors`. These checks did not contact LM Studio or write user outputs.
  A reproducible fixture can be built from `_FIELDS`: use empty arrays for
  arrays, empty strings otherwise, nest the four `camera_*` fields under
  `camera`, and set the one sequence's `location_id` to `loc_first`. Use a v2
  plan and registry with `source_digest='fixed'`, `first` sequence 1, and
  `loc_first` visible at `visual_reference.scenes.first['1']` with
  `chapters_seen=['first']`; define `loc_other` as a location with empty scenes
  and `chapters_seen=['other']`. Supply the normal registry schema/timeline
  markers and validate the unmodified baseline before the two independent
  mutations. No other unexecuted tests below are represented as passing.

## Contract criteria

| ID | Criterion | Result | Evidence |
|---|---|---|---|
| SC-C01 | Read the resolved chapter choices and keep staging subordinate to the current source and adaptation. | Partial | `spatial_continuity.py:35-67,174-205`; `narrative_choices.py:27-65`. The instruction states the priority and the existing mock checks a selected choice (`tests/test_spatial_continuity.py:223-250`), but actual semantic obedience is unverified and stale inputs bypass this intent (SC-F01). |
| SC-C02 | Use an explicit structured schema and the shared streaming/cancellation transport. | Partial | `spatial_continuity.py:14-16,20-34,161-163,183-211`; `lmstudio_json.py:176-217,230-235`. The shared transport handles schemas, retries and interruption; no spatial-specific transport retry or live model test was run. See SC-F06 for the provider restriction. |
| SC-C03 | Tie a plan to the actual inputs that produced its staging. | Fail | `spatial_continuity.py:83-89,196-205,242-248`; `consolidate_references.py:212-221`. SC-F01. |
| SC-C04 | Validate locations and evidence before reuse in later requests and loading. | Fail | `spatial_continuity.py:69-80,103-120,186-229`. SC-F04 and SC-F05. |
| SC-C05 | Allow an unresolved location when the evidence conflicts, without discarding approved visible bindings. | Fail | The prompt permits an empty ID (`spatial_continuity.py:59-62`) but the per-scene enum can forbid it (`:186-195`). SC-F05. |
| SC-C06 | Retain safe advice and continue independent work after recoverable advisory model failures; never mask cancellation, bad source/schema, security or filesystem errors. | Fail | `spatial_continuity.py:183-248`; `generation_evidence.py:26-33`; `pipeline_step3_generate.py:1688-1702`. SC-F02. |
| SC-C07 | Keep diagnostic warnings in a separate associated JSON file and preserve functional staging in the plan. | Fail | `spatial_continuity.schema.json:142-163`; `spatial_continuity.py:228-253`; `generation_evidence.py:78-80`; `pipeline_step3_generate.py:1688-1702`. SC-F03. |
| SC-C08 | Use the configured timestamped stage path and preserve loader confinement and edit detection. | Partial | `spatial_continuity.py:159-160,249-250`; `run_output.py:46-55`; `load_spatial_continuity.py:11-18,42-64`; `path_access.py:61-74`. Focused loader tests ran, with one skipped; no spatial cache is used. |
| SC-C09 | Keep the spatial plan optional for H3 and diagnose missing approved location coverage. | Partial | Optional socket: `generate_h3_prompts.py:37-40,119-122`; `continuity_issues.py:123-152`; `pipeline_step3_generate.py:1875-1890`. Existing tests exercise these branches; an incomplete per-sequence plan is not currently supported (SC-F02). |
| SC-C10 | Follow the supplied LM Studio-only and trusted-URL policy. | Fail | A selectable direct OpenAI backend reaches the shared client (`lmstudio_config.py:26-31`; `spatial_continuity.py:161-163`; `lmstudio_pipeline.py:38-57`). SC-F06 describes the cross-cutting scope. |
| SC-C11 | Preserve English technical diagnostics and original-language source quotations. | Partial | The prompt asks for warnings and also tells the model to use the source language (`spatial_continuity.py:63-67`); there is no separate diagnostic file. Runtime language behavior is unverified. SC-F03. |

## Confirmed findings

### SC-F01 — High: plans can be stale despite matching source digests

**Trigger and evidence.** Consolidation computes `source_digest` from chapter
catalogs only (`consolidate_references.py:212-221`), while Spatial Continuity
sends the resolved timeline, registry entities, references and visual designs to
the model (`spatial_continuity.py:180,196-205`). Its persisted plan only copies
the catalog digest and `validate_plan` compares that digest, structural coverage
and a subset of identities (`:83-120,242-248`). Re-consolidating the same
catalogs with different designs or edited entity details can retain the digest;
so can editing a saved resolved adaptation or narrative selection while leaving
the digest unchanged. The in-memory initial-state mutation described above was
accepted by actual `validate_plan`.

**Impact.** A plan for a different scene or visual design can pass the loader
and H3 wrapper (`load_spatial_continuity.py:61-64`,
`generate_h3_prompts.py:119-122`) and be included in generation/review
(`pipeline_step3_generate.py:1688-1702`). `selected_timeline` independently
matches the connected cinematic input against the current registry
(`pipeline_step3_generate.py:529-547`), but it does not compare the plan to the
inputs used to generate that plan. The H3 evidence cache includes current
inputs (`generation_evidence.py:34-36`); that invalidates a cache entry, not
the stale plan itself. **Confidence: high; acceptance reproduced.**

### SC-F02 — High: one recoverable advisory failure discards all completed staging

**Trigger and evidence.** For each sequence, `chat_json` is called outside
the validation `try` (`spatial_continuity.py:208-211`). A transport
`StructuredOutputError`, connection failure, or final invalid model response
escapes; three locally invalid responses also raise (`:212-227`). The only main
output is written after all sequences and chapters (`:241-250`), so already
valid scene plans are lost. There is no associated failure sidecar. Structured
output errors are explicit transport exceptions (`lmstudio_json.py:41-46`);
an arbitrary `RuntimeError` should not automatically be classified as
recoverable.

**Impact.** A single failed optional staging request can abort independent
chapters and sequences. A naive skip is not a safe correction: validation
requires full coverage (`spatial_continuity.py:94-102`), H3 requires exact
coverage (`generation_evidence.py:26-33`), and H3 indexes every sequence plan
once any exists (`pipeline_step3_generate.py:1688-1702`). On recovery, do not
feed a plan from before a failed sequence as if it were the immediately
previous camera and state (`spatial_continuity.py:205-206`). **Confidence:
high from control flow; no failure injection was executed.**

### SC-F03 — Medium: warnings are part of the functional plan, without a sidecar

**Trigger and evidence.** Every v2 sequence requires `warnings`
(`src/core/schema/spatial_continuity.schema.json:142-163`). The node places
model warnings into the sequence (`spatial_continuity.py:228-240`) and writes
only `spatial_continuity.json` and its schema (`:242-253`). The loader returns
the same payload (`load_spatial_continuity.py:52-67`). H3 deep-copies the
entire row into its evidence (`generation_evidence.py:67-80`) and passes it
as `sequence_plan` (`pipeline_step3_generate.py:1688-1702`), even though no
consumer directly indexes a spatial `warnings` key. The prompt simultaneously
asks for contradiction warnings and source-language descriptions
(`spatial_continuity.py:63-67`).

**Impact.** Diagnostics and technical messages enter persisted and in-memory
functional inputs, can influence model context, and have no separate associated
diagnostic JSON. Uncertainty intrinsic to a staging fact remains functional
data and must not be discarded. **Confidence: high for data flow; output
language of a particular model is unverified.**

### SC-F04 — Medium: non-existent evidence sequences are checked only after all calls

**Trigger and evidence.** `_verify` checks schema and rejects explicitly
future evidence but does not check whether `source_sequence` exists in the
chapter (`spatial_continuity.py:69-80`). The existence check is in the final
`validate_plan` (`:119-120`), after all answers have been accepted and used as
previous state (`:205-229,241-248`). For sequence IDs `[1, 3]`, a model answer
with `evidence='inferred'` and `source_sequence=2` reaches that late check;
it never enters the per-response correction loop.

**Impact.** Invalid evidence can contaminate subsequent staging requests and
then discard all generated plans, instead of receiving a targeted correction
or an incomplete diagnostic. This is a separate issue from SC-F02's handling
of exhausted or failed correction. **Confidence: high from control flow;
the example was not executed.**

### SC-F05 — Medium: generation and manual validation disagree on locations

**Trigger and evidence.** For a generated scene with one approved visible
location, the model's enum contains only that ID; otherwise it contains empty
and either visible or chapter-seen IDs (`spatial_continuity.py:186-195`). This
forbids the empty ID in a scene whose source conflicts with the sole approved
observation, despite the prompt explicitly allowing unresolved places
(`:59-62`). Conversely, `validate_plan` only requires an edited non-empty ID
to denote any global location (`:110-111`): the executed probe accepted a
location observed only in a different chapter. The existing location test
asserts the forced singleton enum (`tests/test_location_reference_continuity.py:162-178`).

**Impact.** One path forces a potentially wrong identity; the other admits a
location the generating node would never offer. H3 detects a non-approved
spatial location later (`continuity_issues.py:128-137`) and records the check
as incomplete, but passes staging to generation/review first. Do not equate an
unresolved spatial ID with permission to remove approved scene-bound location
images or suppress upstream-conflict diagnostics. **Confidence: high for the
schema contradiction and manual acceptance; semantic outcomes depend on input.**

### SC-F06 — Medium: direct OpenAI selection conflicts with the supplied LM Studio-only rule

**Trigger and evidence.** Configuration exposes `OpenAI` as a backend
(`src/nodes/lmstudio_config.py:26-31`). Spatial Continuity hands that config to
the shared client factory (`spatial_continuity.py:161-163`), which has a
direct OpenAI branch (`src/core/lmstudio_pipeline.py:38-57`) using the fixed
public API endpoint (`src/core/lmstudio_settings.py:14,63-86,175-180`). This
conflicts with `AGENTS.md` requiring all model work through LM Studio and its
operator-configured Trusted API URL.

**Impact.** If the operator enables and selects the direct backend, scene and
registry context may be sent to that provider. The provider must be explicitly
enabled and configured, its credential is restricted to its fixed endpoint,
and redirects/proxies are disabled. The conflict affects the shared
configuration and multiple stages; choosing a cross-product provider policy is beyond an
audit-only node request. The supplied rule remains authoritative for this
task. **Confidence: high from source; no provider call was made.**

## Unverified behavior

- Model fidelity, source-language prose, screen geometry and later rendered H3
  quality cannot be established from schema validation or mocked requests.
  The system prompt allows inferred earlier placement based on later evidence
  (`spatial_continuity.py:35-54`); whether it remains justified and subordinate
  to each authored transition requires scene-specific review, not a universal
  rule that future information must always be ignored.
- At the initial audit, no live LM Studio, provider, ComfyUI workflow, or full
  regression suite had been run. The post-fix checks below record subsequent
  offline validation.

## Independent post-fix review — 2026-12-04

The MiniMax H3 auditor and architect independently inspected the actual changes
from `22c5176`, including the subsequent working-tree corrections, the schema,
loader and H3 consumers, representative tests, and generated architecture.
CodeGraph reported an up-to-date Python index; cross-file references remain
best-effort. The original findings above describe the pre-fix state.

| Step | Decision | Evidence and limits |
|---|---|---|
| SC-P01 | Satisfied | `generation_evidence.py:16-22` hashes resolved ordered chapters, references, entities and applicable designs; `spatial_continuity.py:100-107` and `generation_evidence.py:39-46` check it. The v3 schema and old-format regeneration error are explicit. Manual edits remain loadable (`tests/test_load_spatial_continuity.py:29-40`); changed staging inputs are rejected before evidence-cache reuse (`tests/test_generation_evidence.py:70-97,132-144`). Architecture was regenerated and checked. |
| SC-P02 | Satisfied within the authorized node scope | Recoverable advisory failures omit the affected scene and clear its previous state/camera; valid advice and independent chapters remain (`spatial_continuity.py:223-275`; `tests/test_spatial_continuity.py:387-435`). H3 accepts partial plans, records `missing_advice` as incomplete and avoids completed-scene reuse for a missing plan (`pipeline_step3_generate.py:1688-1703,1723-1725,1838-1841`; `tests/test_generation_evidence.py:147-182`). Warnings are separate from the plan. Non-advisory propagation is covered at the node and shared-helper levels, including the source preflight below. |
| SC-P02A | Satisfied | A failed attempt writes its own timestamped, explicitly unassociated diagnostic and leaves earlier success files untouched (`spatial_continuity.py:307-317`; `tests/test_spatial_continuity.py:481-542`). The test covers prior/no prior result, a later success and failure-sidecar write errors. |
| SC-P02B | Satisfied | Only the named HTTPX stream-read exceptions were added to the existing recoverable boundary (`spatial_continuity.py:240-242`). Node-level tests retain other scenes and sanitize messages (`tests/test_spatial_continuity.py:545-570`); the shared transport test injects each exception into a simulated stream and checks it is propagated and closed (`tests/test_structured_json.py:71-82`). Authentication/configuration exclusions were also inspected in the exception boundary; there was no live provider call. |
| SC-P02C | Satisfied within the authorized node scope | Every chapter's original source and adaptation are checked before `resolve_chapter` and client creation (`spatial_continuity.py:178-205`). Tests cover malformed later chapters, invalid base adaptations with a valid selected choice, an allowed empty phase, and previously supported unsorted IDs (`tests/test_spatial_continuity.py:14-71,289-313`). |
| SC-P03 | Satisfied | Per-response and edited-plan validation now both check the chapter's actual evidence addresses (`spatial_continuity.py:75-89,123-130,247-266`). The `[1,3]` regression corrects invalid source `2` before carrying state (`tests/test_spatial_continuity.py:356-385`); existing future-evidence and schema checks remain. |
| SC-P04 and SC-P04A | Satisfied | Generation and edited-plan validation share `location_candidates`; the empty ID remains available (`spatial_continuity.py:92-97,131-133,220-222`). An unapproved chapter fallback receives a scene-addressed incomplete diagnostic with its location ID (`:280-285`; `tests/test_spatial_continuity.py:455-478`). Existing location-binding and H3 coverage tests remain in the full suite. |
| SC-P05 | Outside this correction | The separate provider-policy conflict SC-F06 was not changed or retested through a live service. |

`source_digest` remains a second, intentional catalog-provenance check in
addition to the staging fingerprint. A changed catalog digest therefore makes
the plan stale even if the model-visible staging projection is unchanged;
fields outside both checks do not do so. This preserves the existing provenance
contract and is distinct from a change in the staging fingerprint.

The authorized preflight is limited to Spatial `run`. A caller that constructs
a malformed registry outside Consolidate and Load Consolidated can still supply
it directly to Load Spatial with a matching fingerprint; `validate_plan` does
not independently validate every source/adaptation phase. The regular
consolidation paths validate those phases. This boundary and the separate
provider issue remain outside the approved fix scope.

Bob ran the final Python 3.12 suite outside the sandbox:
`python -m pytest -q -p no:cacheprovider --basetemp "$env:TEMP/minimax-spatial-20261204-bob-accept-c46a" --tb=short -rs`.
Result: **1358 passed, 3 skipped, 111 subtests passed**. The three skips were
Windows symlink creation failures with WinError 1314. `ruff check --no-cache .`
and `python tools/generate_architecture.py --check` passed. No live LM Studio,
provider, ComfyUI workflow or rendered-video check was performed; fidelity and
the meaning of each model-generated warning remain unverified at runtime.
