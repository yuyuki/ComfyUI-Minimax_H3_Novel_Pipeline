# Spatial Continuity correction plan

This plan follows `spatial_continuity_audit.md`; it is not authorization to
implement. The audit-only request permits no production or test changes. Apply
the steps only after implementation is requested. Stable finding IDs refer to
the audit. Preserve user data, current socket/node IDs, resolved choices,
trusted endpoint checks, source/schema integrity, cancellation and filesystem
errors. Do not call a live model, install dependencies, push or change the
project version as part of these steps.

## SC-P01 — Define one current plan contract and a fingerprint (SC-F01, SC-F03)

**Priority:** high. **Dependencies:** none for design; implement before or
together with SC-P02 and SC-P03. **Affected:**
`src/nodes/spatial_continuity.py` (`run`, `validate_plan`),
`src/core/schema/spatial_continuity.schema.json`,
`src/nodes/load_spatial_continuity.py`, `src/core/generation_evidence.py`,
`src/nodes/generate_h3_prompts.py`, their focused tests and relevant docs.

1. Define a deterministic, documented fingerprint of the staging inputs
   actually consumed: resolved ordered chapter sequences, references, entity
   records including location observations and names/kinds, and the applicable
   visual designs. Base it on a shared canonical projection used both when
   building a plan and when validating one. Do not equate the existing
   chapter-catalog `source_digest` with the full staging input. Keep the
   catalog digest separately if a downstream contract needs it.
2. Update the editable spatial schema and version for the changed contract;
   reject obsolete saved plans with an explicit instruction to rerun Spatial
   Continuity, rather than silently accepting or converting them. Preserve
   manual edits to current-format plan data and avoid changing saved user files.
3. Give the LLM's response its own explicit structured schema if needed so it
   can still return diagnostic warnings without placing them in the public
   plan. Preserve usable `unknown`/inferred staging as functional data.
4. Update H3's freshness check to use the same fingerprint/validator, and
   keep exact-input evidence caching. Regenerate the architecture map if the
   existing contract is removed, as required by `AGENTS.md`.

**Acceptance:** identical inputs and an edited current-format plan validate;
mutating selected adaptation, a relevant entity/visibility field, reference,
or visual design with the catalog digest unchanged rejects the prior plan at
both loader and H3 boundaries before model work. Irrelevant changes do not
invalidate it if excluded by the documented projection. The old format gets a
clear regeneration error; no compatibility reader or project-version bump is
introduced. Tests must include the executed SC-F01 counterexample and verify
the H3 evidence cache cannot rescue a stale plan.

## SC-P02 — Preserve partial advice and diagnostics after recoverable failures (SC-F02, SC-F03)

**Priority:** high. **Dependencies:** SC-P01's schema/fingerprint design;
coordinate the functional schema changes with SC-P03 and SC-P04.
**Affected:** the SC-P01 files plus `src/core/pipeline_step3_generate.py` and
`src/core/continuity_issues.py` as needed, and focused node, loader, H3 and
location tests.

1. Define absence of staging for a sequence in the functional plan without
   storing a diagnostic status or fabricating a valid-looking scene plan. One
   viable representation is a sorted, unique subset of sequence plans per
   chapter, with explicitly documented missing entries meaning no advice;
   allow empty per-chapter lists when another valid result can safely be kept.
   Validate all supplied sequence addresses against the registry. Do not change
   cinematic sequences or scene bindings.
2. At the narrow per-scene model boundary, catch only identified recoverable
   advisory failures, including structured-output exhaustion and appropriate
   transient request errors; recheck interruption before recovery. Reject
   malformed source/input schema, unauthorized endpoints, cancellation and
   filesystem failures normally. After exhausted model corrections, omit that
   sequence's unusable advice, retain earlier valid advice and continue other
   sequences/chapters. If no valid advice can safely be retained, persist an
   appropriate failure diagnostic where safe and stop; never return fabricated
   or approved data.
3. Clear prior state and camera after a gap: the next request must not receive
   an older scene's final state as the immediately preceding scene. It may
   use the resolved chapter evidence independently, with unavailable prior
   staging expressed as absent rather than invented.
4. Write `spatial_continuity.diagnostics.json` beside the main plan, including
   chapter, sequence, stage/check, status and sanitized English failure reason.
   Route model warnings to this sidecar; preserve quoted source language. Mark
   unperformed or inconclusive checks `incomplete`, never approved. The plan
   and returned string/dict must exclude warnings, review details and retries.
5. Teach H3 evidence preparation, cache validation and scene iteration to
   handle missing advice per scene without indexing a nonexistent plan; review
   each scene against the adaptation and bindings as applicable. Report absent
   advice as an incomplete check where a review was expected. Do not turn off
   independent-clip/last-frame rules or the mandatory location-coverage checks.

**Acceptance:** mocked sequences `[1,2,3]` with valid 1, recoverable failure 2,
and valid 3 retain 1 and 3, record 2 as incomplete, and send neither sequence
1's old camera nor its final entities as sequence 3's immediate predecessor.
An independent chapter still runs. H3 and the loader accept the resulting
current-format partial plan, H3 generates the unaffected and missing-advice
scenes from their actual adaptations, and diagnostics never claim the missing
check passed. Model warnings occur only in the sidecar, while useful explicit
uncertainty stays in the plan. Tests must separately assert propagation of
cancellation, invalid source/schema, endpoint, and filesystem errors. Tests
make no network calls; outputs contain no credentials or unsanitized server errors.

## SC-P03 — Validate evidence before it becomes prior state (SC-F04)

**Priority:** medium. **Dependencies:** compatible with SC-P01/SC-P02; may be
developed independently before integration. **Affected:**
`src/nodes/spatial_continuity.py` (`_verify`, per-response validation,
`validate_plan`), `tests/test_spatial_continuity.py` and loader tests.

Move or share all relevant sequence-local semantic checks with the generated
answer validation, before appending it and before it can enter any later
request. In particular validate non-unknown `source_sequence` against the
chapter's actual IDs; keep the prohibition on an explicit future source and
allow a supported future source only as an inference. Feed a precise English
correction to the existing bounded retries. Apply equivalent rules to edited
plans in `validate_plan`, without weakening structural checks.

**Acceptance:** with sequence IDs `[1,3]`, an inferred source `2` is rejected
and corrected before scene 3 receives prior state; exhaustion takes SC-P02's
incomplete path. A valid inferred reference to sequence 3 remains accepted,
and explicit future evidence, chapter IDs used as entity IDs, malformed
schema, mismatched kind and invalid edited plans remain rejected. Diagnostics
exclude discarded responses, unsanitized arbitrary error text and secrets.

## SC-P04 — Align location candidate and edit semantics (SC-F05)

**Priority:** medium. **Dependencies:** SC-P01's contract; can be designed in
parallel with SC-P03. **Affected:**
`src/nodes/spatial_continuity.py` (candidate selection and validation),
`src/core/continuity_issues.py` only if diagnostic routing needs changes,
`tests/test_location_reference_continuity.py`, loader and spatial tests.

Use the same explicit per-scene eligibility policy for generated and edited
plans. Empty must remain available when the current identity cannot be resolved
or upstream evidence conflicts; non-empty choices must be scene-approved or,
only where no approved scene occurrence exists, among the same chapter-level
candidates the generation contract permits. Flag unapproved or contradictory
upstream observations in diagnostic JSON rather than silently treating them as
proof of a different current place. Do not remove or renumber legitimately
approved image bindings merely because the advisory ID is empty. Account for
the existing test that currently requires the singleton enum.

**Acceptance:** a known visible location remains available and its approved
scene-bound views still reach H3; an unresolved/conflicting scene can return
empty and records an incomplete explanation; a location seen only in another
chapter is not silently accepted as the current location. Validate the same
fixtures through both node response and edited-plan loader/H3 paths, and retain
the existing scene-local missing-binding diagnostic test.

## SC-P02A — Keep a failed attempt's diagnostic distinct from an older result

**Priority:** high. **Dependencies:** SC-P02. **Affected:**
`src/nodes/spatial_continuity.py` and focused spatial/loader tests.

The post-fix code writes the shared diagnostic before checking whether any
advice was retained (`spatial_continuity.py:284-286`). When a previous plan and
diagnostic already exist in the same output directory, an entirely failed
second run overwrites the previous diagnostic while leaving the previous plan
in place. With unchanged inputs, the loader can still accept that plan, so the
new diagnostic can appear to describe the earlier successful result.

Keep the existing plan and its associated diagnostic unchanged when a new
attempt retains no advice. Write a separate clearly labelled failure diagnostic,
for example `spatial_continuity.failure.diagnostics.json`, identifying the
failed attempt, its time, and that no main output belongs to that attempt. Its
file-write errors must propagate. Make the attempt chronology clear even if a
later successful run leaves an older failure diagnostic in place. Do not delete
or silently overwrite saved user data to handle this case.

**Acceptance:** in a temporary directory, first create a valid plan and its
sidecar, then run again against the same registry with every advisory request
failing. The second call raises, records an incomplete failure in the separate
file, and leaves the earlier plan and its sidecar byte-identical and correctly
associated. A failure writing the failure diagnostic propagates. Also check a
first-ever all-failed attempt and a subsequent successful run.

## SC-P02B — Recover narrowly identified streaming read failures

**Priority:** medium. **Dependencies:** SC-P02. **Affected:**
`src/nodes/spatial_continuity.py` and focused spatial/transport tests.

The OpenAI SDK's synchronous stream passes through `response.iter_bytes()`;
the shared `lmstudio_json.chat_json` converts `httpx.TimeoutException` but
re-raises other stream exceptions (`src/core/lmstudio_json.py:277-288`).
Installed HTTPX defines `ReadError` and `RemoteProtocolError` under
`HTTPError`, rather than the built-in `ConnectionError`. The node's current
recoverable exception tuple therefore misses those two specific read failures.

Handle those named transient advisory failures at the existing per-sequence
boundary, without catching the entire HTTPX hierarchy or altering the shared
transport. Preserve interruption checks, authentication/configuration errors,
invalid source/schema, and filesystem failures. Keep failure reasons sanitized.

**Acceptance:** offline mocks raising each of `httpx.ReadError` and
`httpx.RemoteProtocolError` during one sequence retain earlier valid advice,
record the affected scene as incomplete, and allow later independent work.
Exercise a representative SDK stream path as well as the node boundary, and
verify that authentication, cancellation, invalid source/schema, unsupported
configuration and filesystem errors still propagate.

## SC-P02C — Validate source and adaptation before spatial model work

**Priority:** high. **Dependencies:** SC-P02. **Affected:**
`src/nodes/spatial_continuity.py` (`run`) and focused spatial tests.

A current-schema marker does not itself validate chapter content
(`src/core/util.py:23-30`), and the post-fix Spatial node accepts a sequence
without an `adaptation` in its own test fixture. Current consolidation and its
loader both call `cinematic_references.parse_chapters`; that parser requires a
string `source` and string `initialState`, `event` and `endingState`, with at
least one phase nonblank (`src/core/cinematic_references.py:89-103`). Selected
narrative proposals have their own existing stricter validation.

Preflight every consolidated chapter in Spatial `run` before issuing any
spatial model request, and reject invalid input as an input error rather than
classifying it as a recoverable advisory failure. Reuse the applicable existing
validation where practicable, without imposing nonblank text in each individual
phase. Preserve Spatial's existing sorted handling of otherwise valid, unique
sequence IDs. This authorized correction does not change `validate_plan` or
the input contracts of Generate H3 and Load Spatial.

**Acceptance:** a missing/non-string source, missing/non-string phase, or three
blank phases in any chapter fails before the first spatial model call; a
chapter with one nonblank phase remains valid. Existing selected-choice rules,
valid unsorted sequence handling, cancellation and filesystem errors remain
intact. Update mock fixtures to represent valid consolidated sequences.

**Remaining boundary:** a registry constructed outside Consolidate and Load
Consolidated can still be passed directly to Load Spatial with a matching
fingerprint and malformed timeline; `validate_plan` does not independently
validate every adaptation. Document this limit; changing the other nodes is
outside the explicitly authorized scope.

## SC-P04A — Diagnose an unapproved chapter-level location fallback

**Priority:** medium. **Dependencies:** SC-P04. **Affected:**
`src/nodes/spatial_continuity.py` and focused spatial/location tests.

The post-fix candidate policy can offer a chapter-seen location when the
current sequence has no approved visible location (`spatial_continuity.py:89-94`).
If the model selects that fallback, the current diagnostic condition at
`:259-262` emits no location check. Record a scene-addressed incomplete
diagnostic stating that the selected location lacks an approved visible
occurrence and that its source evidence should be checked. Distinguish a
missing observation from a demonstrated contradiction; avoid claiming a
conflict where none was established. Preserve the selected usable advice and
H3's independent location-coverage check.

**Acceptance:** with no approved occurrence for the scene, a location seen
elsewhere in the chapter remains selectable but emits an English incomplete
check with the chapter, sequence and entity ID. An approved scene location
remains usable and bound; an empty ID remains valid when unresolved. Verify
the node sidecar independently of H3 and retain H3's missing-binding tests.

## SC-P05 — Resolve shared provider-policy conflict (SC-F06; not executable here)

**Priority:** medium. **Dependencies:** explicit cross-cutting product scope and
the shared configuration/security owner; do not make a provider-wide change as
part of this audit. **Affected if separately authorized:**
`src/nodes/lmstudio_config.py`, `src/core/lmstudio_pipeline.py`,
`src/core/lmstudio_settings.py`, frontend/provider documentation and tests,
plus all stages using the shared factory.

The supplied instruction requires LM Studio only, while current product code
explicitly offers direct OpenAI. Resolve the product/architecture discrepancy
before planning provider-wide removal or retention; no existing implementation
is approved merely by its presence. Any eventual change must obey the
applicable user instruction, preserve trusted endpoint validation before
credential retrieval, no ambient proxies/redirects, cancellation and other
nodes' socket contracts. Validate with mocks only; do not send a request.

## Verification after any authorized implementation

Run focused offline Python 3.12 tests outside the sandbox, including the spatial,
loader, location continuity, cinematic downstream and structured transport
tests, with failure, partial-plan, digest, edit, source-language and
cancellation regressions above. Run relevant lint and schema checks. If changes
alter layout/packaging, run the full pytest suite, `ruff check .` and
`python -m build` under the repository rules. Record skipped tests and their
reason from actual test output. Report static, mocked and any separately
authorized live results distinctly; no claim about rendered MiniMax output can
follow from offline tests alone.
