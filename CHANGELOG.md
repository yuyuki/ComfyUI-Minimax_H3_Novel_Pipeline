# Changelog

Summaries of all commit messages in the local Git history, newest first.
Related commits are grouped by commit date, with short hashes for traceability.
Dates and version bumps below describe repository history, not confirmed
Comfy Registry publication dates. Historical features may have been replaced
by later entries.

## Unreleased

- Update GitHub checkout and Python setup actions to Node.js 24 versions.

- Build a chapter reference dictionary during sequence extraction. Require local
  evidence for reuse and useful visual detail for new objects or filming spaces.
  Preserve depicted characters and identifiable offscreen speech, and audit
  ambiguous identities separately from extraction.

- Remove obsolete chapter-reference local links, first-phase fields and phase-based
  readers/tests. Require source-only catalogs through consolidation and H3, reject
  older outputs without migration, and update associated documentation and agent
  rules without changing the project version.

- Extract chapter references from sequence source text only, then consolidate local
  identities using ordered source windows and validated, source-quoted merge groups.
  Keep generic-name occurrences separate until confirmed, cache identity decisions
  independently, retain incomplete diagnostics on model failures, and preserve all
  original observations through consolidation and H3. Remove obsolete local links,
  strengthen source-language and location classification rules, and save extraction
  reviews/cache metadata in separate diagnostics. Update agent guidance and offline
  regressions without changing the project version.

- Verify current cinematic chapter output across loading, extraction,
  consolidation, spatial continuity and H3 input preparation with offline
  integration tests for direct and saved inputs, including incomplete reviews
  and independent diagnostic sidecars.

- Reference whole cinematic events by identifier with a null text marker instead
  of asking the planner to copy their wording. Resolve original text in Python
  for reviews, repairs and diagnostics; retain exact coverage checks for compound
  fragments and reject overlaps with whole-event references. Invalidate older
  resume approvals under review policy v10 and cover strict-schema transport,
  mixed plans, recovery and unchanged scene text with mocked regressions.

- Target cinematic planning retries at duplicate entity/aspect pairs and invalid
  source citations, retain earlier correction constraints, and rebuild the affected
  section after a repeated defect. Diagnose first differing Unicode characters and
  repeated response fingerprints. Save English human-readable review/timing diagnostics in
  a separate atomic per-chapter sidecar, including interrupted runs and recovered
  attempts; keep execution diagnostics out of downstream chapter data while
  preserving editable narrative choices. Add mocked retry/export regressions.
  Bump to 2.7.1 and regenerate the architecture map for the diagnostics module.

- Persist text-free cinematic planning attempt diagnostics with scene/stage,
  retry grouping, exact event/beat addresses, coverage counts and mismatch offsets.
  Fingerprint logical system prompts, schemas and request prompts; retain failed
  attempts after recovery and across interruption/resume, preserving fatal checkpoint
  errors. Cover privacy, request failures and fingerprint changes with mocked tests.

- Target cinematic fragment retries with the original event, validated prefix
  and exact remaining text, keeping correction context out of warning diagnostics.
  Clarify that simple actions retain tool/destination complements in one beat;
  keep planning instructions book-independent and cover scene 10 punctuation,
  paraphrase, partial-fragment correction and multilingual retry cases.

- Decompose compound cinematic events into verbatim action fragments, with
  original event indices reusable across sequential beats. Validate complete
  ordered text coverage without omissions, duplication or rewriting, preserve
  timing splits and revalidate cached fragments on resume. Reject old planning
  references and checkpoints under review policy v9; cover prologue scenes 13/14
  and strict-schema transport retries with mocked regressions.

- Keep independent cinematic semantic checks running after planning failures,
  retaining partial findings without approval. Report safe planning validation
  codes and field paths, retire stale physical facts across aspect changes, and
  normalize definite articles without merging qualified prop names. Preserve
  timing splits through partial reviews and resume under review policy v8.

- Reserve a 25% timing allowance for successive cinematic beats and require an
  actual source-preserving split on timing repair. Recheck every replacement;
  cover prologue scene 14's optimistic eight-second estimate with a regression.

- Add structured cinematic timing estimates with sequential/simultaneous action
  beats and pauses. Split oversized scenes inside sentences without losing source,
  independently review estimates and retain persistent overruns as incomplete.
  Carry bounded source-cited physical context across scenes and reading windows;
  validate citations and preserve planning/context in v2 resume checkpoints.
  Strengthen support/spatial/transient-motion prompts and held-scene handling.
  Add regression coverage, refresh architecture and bump package to 2.7.1.

- Clarify cinematic scene grouping, evidence preservation and source-supported
  physical transitions in generation, repair and review prompts. Avoid premature
  actions and numbered event items; default the adapter token budget to 16384.

- Align Generate H3 Prompts reasoning-control tests with its enabled-by-default
  thinking setting, retaining coverage of explicit enable/disable overrides.

- Continue cinematic adaptation after advisory review failures with warning logs
  and persisted scene/check diagnostics. Keep incomplete reviews unapproved and
  preserve warnings across resume and downstream reference catalogs. Document the
  preference for recoverable warnings in AGENTS.md.

- Use the node's full token budget for cinematic reviews and focused checks.
  Finalize and checkpoint scenes in source order before reviewing successors,
  including split repairs; resume pending work without regenerating saved scenes.

- Adapt cinematic length recovery immediately: reduce generation reading windows
  without token-budget escalation, and replace an exhausted scene review with
  bounded fidelity, pacing and previous-scene transition checks. Preserve complete
  source/actions, strict schemas and thinking; never approve incomplete checks.

- Review cinematic adaptations one scene at a time with only the immediately
  previous scene, including across reading windows and resume. Recheck changed
  scenes and their successors; preserve source fidelity and maximum scene duration.
  Keep thinking enabled and bound semantic reviews and transport retries by the
  node's configured output budget.

- Repair persistent cinematic source-copy failures through ordered segment IDs,
  reconstruct excerpts from the source before semantic review, and retain bounded
  expected/received context in final errors. Normalize curly double quotes and
  Unicode line/paragraph separators consistently in source and generated text.
  Add regression coverage for lossless recovery, retries and strict boundaries.

- Replace H3 runtime source-file hashing and AST inspection with explicit
  per-stage cache contracts. Preserve exact inputs, model settings, integrity,
  validation and chapter-local resume; invalidate affected request/artifact caches
  on contract changes. Add regression coverage, document version maintenance and
  refresh the generated architecture map.

- Reuse cinematic semantic approvals only for unchanged scenes and neighboring
  context, including across resumed runs. Keep semantic recovery local to rejected
  scenes, recheck affected neighbors, and retain learned smaller reading windows
  after copy/output failures. Add request-count and resume regression coverage.

- Add cinematic adapter `resume_run` to restore matching accepted scenes and
  pending drafts from a previous timestamped run into the current run, validating
  source coverage, input hashes, model controls and settings before reuse.

- Persist cinematic drafts, review results and corrections atomically under each
  chapter's node-local cache; save accepted scenes individually before the chapter
  finishes. Cover cancellation and later-window failures without reducing review.

- Normalize cinematic source and generated text typography (NFC, apostrophes,
  nonbreaking spaces and line endings). Preserve source-validated sequences when
  semantic repairs fail, resolve remaining issues through narrative proposals,
  and provide precise mismatch positions and bounded retry context. Add regression tests.

- Adapt cinematic chapters with a source cursor and deferred incomplete scenes;
  reduce duplicated repair context, split oversized or output-limited reviews,
  recover output-limited adaptation windows and log source progress/request sizes.

- Generate reads duration from each cinematic chapter; remove its duplicate widget and record per-chapter duration in execution snapshots.

- 2.6.0: Direct cinematic input for H3, duration-aware adaptation, strict evidence citations, early metadata validation and updated workflow/tests.

- Normalize missing whitespace after H3 dialogue language tags before validation,
  preserving spoken text and avoiding unnecessary model repairs. Clarify dialogue
  validation errors and add regression coverage.

- Resume completed H3 scene files from a matching previous run, preserving their
  continuity context and continuing with missing scenes.

- Fix character identity consolidation through explicit full-name/nickname
  bridges, and include established canonical names and aliases in pairwise
  model requests. Preserve source evidence, homonym separation and temporal
  traits; add regression coverage for shared identities across chapters.

- Reuse shared streaming SHA-256 hashing in the four editable character/spatial
  loaders after output-path validation, replacing the inline reads flagged by
  the registry scanner. Preserve content-based edit detection and add confinement
  regression coverage. Prepare version 2.5.1 for registry publication.

- Rework Provider Configuration with an enabled, configured provider selector,
  automatic saved-model display and Qwen-only controls. Read the URL from provider
  settings and preserve manual node sizing across workflow saves and refreshes.

- Filter models with past shutdown dates from fetched provider lists using the UTC
  date; retain today's, future, missing and invalid dates.

- Start the OpenAI model dropdown empty, place Fetch models before Test, and show
  actionable errors when an outdated server returns a missing endpoint or non-JSON response.

- Add OpenAI model retrieval beside Test in ComfyUI settings. Populate the dropdown
  with all available model IDs, preserve available selections, and retain the fetched
  list on Save. Reuse protected local routes and credential destination checks.

- Replace flat connection settings with collapsible LM Studio/OpenAI cards, masked keys,
  explicit Test/Save actions, and independent enable switches. Render both cards in one full-width
  ComfyUI settings panel; enforce disabled providers and validate settings atomically.
  Remove the previous settings route and UI without migration paths.

- Add an OpenAI backend with separate settings credentials, an editable model, and
  structured-output requests through the shared pipeline.

- Enrich one cinematic chapter from edited global character profiles: apply selections
  and identity links, preserve reusable designs, and export source-linked local states
  with a schema. Bound visual generation/review requests and pass character enrichment
  through reference consolidation to H3 prompts. Add offline regression coverage and
  update workflow and architecture documentation.

- Bound character-profile consolidation requests with separate identity and precise-trait
  passes, cross-batch reconciliation, shared quotation tables and resumable caches.
  Export editable v2 profiles and their schema; add Load Character Profiles with
  source/reference checks, editable selections and direct identity links. Add offline
  coverage for batching, retries, cancellation and manual edits; refresh wiring docs.

- Move `thinking` from shared LM Studio configuration to each processing node;
  enable it by default except for H3 prompt generation. Update execution records,
  the example workflow, documentation and offline regression coverage.

- Separate ComfyUI nodes into `src/nodes/` and shared logic and schemas into
  `src/core/`; update imports, package assets, architecture scanning and tests
  while preserving node IDs, socket types and frontend entrypoints.

- Advance cinematic adaptation progress between passage generation and narrative
  review, including single-passage chapters; cover progress and review failures offline.

- Continue cinematic adaptation after unresolved narrative reviews with editable
  scene proposals and automatic selection; propagate selected adaptations and
  review metadata through loaders, extraction, consolidation and H3 planning.
  Record extraction doubts without stopping, detect edited files, refresh caches,
  document the editing workflow and cover selection propagation offline.

- Review cinematic source fidelity and phase states with bounded targeted repairs;
  distinguish object instances, aggregate chapter speech flags, invalidate extraction
  caches and cover semantic retries, cancellation and identity regressions offline.

- Enforce H3 reference budgets (9 images, 3 audio), 4–15 second scenes and
  consistent shot limits; validate numeric inputs before execution, prevent
  audio-only bindings, and repair example widget values with unlimited scenes.

- Bundle the spatial continuity JSON Schema, reuse it for runtime validation,
  and export it beside generated plans with a relative editor schema link.

- Add Load Spatial Continuity for manually corrected JSON, with consolidation
  validation and content-based ComfyUI cache invalidation.

- Finish chapter-wide Spatial Continuity integration: consume v2 sequence plans
  in generation, reject stale/incomplete output, validate structured states, and
  replace obsolete node tests and wiring documentation.

- Complete missing model attribution scope only from a unique matching source
  observation; explain ambiguous scopes on retries and keep import validation strict.

- Include the complete reference-link response schema in model instructions,
  including required `kind` values; cover missing-kind retries without guessing
  or dropping links.

- Replace nonblank-string schema patterns with anchored, explicit Unicode
  character classes supported by LM Studio grammar conversion; preserve
  whitespace rejection and multiline text validation.

- Store editable JSON schemas in bundled `src/schema/` files; load them for
  validation and copy them unchanged to run outputs.

- Constrain model reference-link proposals by kind so identity links require null
  sequence/phase; explain scope corrections on retries while retaining strict import validation.

- Keep Consolidate's reference_links_path visible regardless of links_only;
  enable links_only by default and retain the selected path for the subsequent full consolidation.

- Resolve contextual mentions using previously extracted references; generalize
  editable attributions to descriptive fragments of people, places and objects,
  preserving phase observations without creating extra assets or identity traits.

- Add editable reference links with a review-only pass, source fingerprints,
  protected identity decisions, scoped sound attributions and narrative relations.
  Keep manifestations out of character assets and preserve their source events.
- Export editor JSON schemas for reference links and visual designs; validate
  imports offline before inference and invalidate node caching on file edits.
  Add jsonschema to aligned runtime dependencies, documentation and regressions.

- Remove old configuration-widget migration, cinematic narrative bundles and their
  unused state compiler, tests and documentation, plus the removed anchors_json
  direct-call argument. Require current run configuration and relative output
  folders; remove stale historical-source references and add a no-legacy rule
  to AGENTS.md.

- Add Load Cinematic Chapters to resume extraction from saved cinematic chapter
  JSON files or folders, with shared validation, confined paths and natural ordering.

- Return and save cinematic chapters as objects with a single top-level
  `chapter_name` (the source filename without its extension) and a `sequences`
  array; cover the chapter structure and saved output with offline regressions.

- Save completed cinematic chapter JSON before progress updates or cancellation
  checks; verify saved chapters survive later failures and cancellation offline.

- Recover from invalid cinematic adaptation responses on long passages by retrying
  smaller passages with strict source coverage, sequential state continuity and
  bounded recovery; add offline regression coverage.

- Return cinematic sequence adaptations as objects with `initialState`, `event`
  and `endingState` strings; preserve ordered events and chapter continuity.

- Fix narrative contract review evidence matching for decoded dialogue, line breaks
  and reformatted complete JSON excerpts; retain strict rejection of unsupported
  quotes and cover evidence matching with offline regression tests.

- Rework narrative extraction around indexed source evidence and deterministic event
  replay; add a prose-preserving Narrative Continuity node, retain existing Simplifier
  wiring, and cover continuity compilation and downstream integration offline.

- Clarify original-language evidence and sequential state replay in narrative
  extraction; give targeted correction feedback and test bounded retries without
  accepting translated quotations or stale event preconditions.

- Verify cinematic review complaints against source and candidate evidence before
  rewriting prose; cover false complaints, genuine conflicts and invalid verification.

- Review corrected narrative candidates independently of previous validation errors
  and give explicit correction instructions with source-grounded fidelity checks.

- Remove the standalone Narrative State Tracker node; retain integrated narrative
  state tracking and continuity validation in cinematic preprocessing and H3 generation.

- Let Qwen correct invalid camera post-processing notes using precise validation
  feedback, bounded by `repair_attempts`, before falling back to the original prompt.
- Add optional camera-only post-processing after H3 prompt validation, preserving
  existing shot structure and reporting rejected camera notes.
- Add scene-duration guidance, a configurable maximum shot count with pacing
  checks, and optional camera direction in H3 generation.
- Add operator-defined spatial anchors and per-scene LM Studio continuity
  resolution, using future scenes and prior final states when generating H3
  prompts; include offline regression tests.
- Add this changelog and require updates before each push to `master` or `main`.
- Pass the complete changelog to Comfy CLI when publishing so new registry
  versions include it in their `changelog` field.

## 2026-09-23

- Use the trusted LM Studio API URL and key in settings and improve connection
  handling (`451d8db`).

## 2026-09-22

- Add a check-only publishing option and a registry status checking tool
  (`c47a22f`).

## 2026-09-18

- Add generated architecture analysis and merge its pull request
  (`f8696f4`, `adf2c1b`).

## 2026-09-17

- Preserve off-screen dialogue replies and source order during scene selection
  (`78c1c8d`).
- Require non-empty audio brief descriptions and generation prompts (`28894c5`).
- Enforce continuous shots and refine pacing instructions and shot validation
  (`2f71443`, `cdebf1f`).
- Add asset sheets and copy-paste scene prompts (`81353ac`).
- Test subject definitions containing whitespace and colons (`2325fed`).
- Bump versions to 1.10.3, 1.10.4 and 1.10.5, including author metadata updates
  (`ab7849c`, `44b937b`, `14cda86`).

## 2026-09-16

- Improve view-specific appearance rules, facial appearance and identity
  projection, with regression coverage (`57beaf6`, `8ea0587`).
- Snapshot execution settings and normalize prompt appearances (`3d1c36a`).
- Handle execution results for ComfyUI progress and test workflow completion
  (`1f7bf7c`).
- Correct project repository URLs (`fb7db59`).
- Bump versions to 1.10.0, 1.10.1 and 1.10.2, including author metadata updates
  (`bc36ba3`, `da2365b`, `b2354c3`).

## 2026-09-13

- Add pipeline progress tracking, completion times and improved context handling
  (`d5325b6`, `b8ef17f`).
- Improve H3 prompt normalization and formatting validation (`5f63786`).
- Improve extraction logging and Qwen model handling (`0718396`).
- Validate canonical names and test blank names against user message content
  (`dbc0db6`, `30b1dca`).
- Refine extraction parameters and compact retry schemas to preserve entity
  details and visual information (`431ad19`).
- Add Qwen/Mistral model-family selection, model profiles, request settings,
  cache fingerprints, documentation and migration tests (`43b2cf6`).
- Bump versions to 1.5.0, 1.8.0 and 1.9.0
  (`8e2b5f8`, `15d47f9`, `995ae8f`).

## 2026-09-12

- Remember successful ChatML preferences and improve LM Studio JSON error
  handling and retries, with tests (`84f73c3`, `177bf87`).
- Add consolidation registry summaries and improve visual design handling
  (`8c3b376`).
- Bump the version to 1.4.0 (`791c2a1`).

## 2026-09-11

- Add deterministic image prompt exports, editable visual designs, prompt/cache
  fingerprints, bounded semantic retries and execution output directories;
  refactor the pipeline and add regression coverage (`c358700`).

## 2026-09-06

- Introduce the Select Chapters node and replace `saved_chapter` inputs with
  `chapter_selection` in extraction and generation; update mappings,
  documentation and tests (`f9fe34b`, `f29ab32`, `54f7823`, `7619806`).
- Clarify the thinking control and remove manual output-token and Qwen chunk
  controls, updating token/chunk handling and documentation
  (`6219e5c`, `31cd260`, `2f8f25b`).
- Bump the version to 1.0.0 (`2cf5115`).

## 2026-09-05

- Add pipeline nodes, shared bundled execution, local route restrictions,
  scene selection with H3 reference ordering, file/JSON helpers, chapter-picker
  and API-key frontend controls, examples and credential/access/pipeline tests
  (`4b1d80b`, `a70c316`, `943ed71`).
- Confine filesystem paths, validate Windows filenames, improve path errors
  and output-directory handling, and test upload preservation (`1922178`).
- Upgrade catalog/reference schemas to v3, strengthen schema and API error
  handling, return prompt text from generation, remove the deprecated scene
  selection node and add validation tests (`44febfd`).
- Remove the model parameter from configuration and related nodes (`390cc0b`).
- Clarify workflow documentation and streamline agent instructions (`3283571`).

## 2026-09-03

- Refine plugin structure, LM Studio configuration, chapter extraction and
  Qwen3.5 parameters (`cb6cbc9`).
- Fix chapter selection validation with an empty enum for single-file fallback
  (`a780836`).
- Refactor node return types and output handling; update project metadata
  (`d54d5cb`).
- Add Comfy Registry publishing, project configuration/dependencies and the
  root ComfyUI entrypoint; revert the package version to 0.9.0
  (`f4f6060`, `abed170`, `106bf80`, `73252f2`).
- Add v2.4.1 installation/workflow documentation and requirements, then remove
  the README and requirements from the historical flat bundle
  (`fd697d7`, `10a9314`).
- Remove legacy migration functions (`9ca6843`).
- Handle ComfyUI Stop requests in JSON chat across pipeline stages (`3f018b9`).

## 2026-08-31

- Improve the saved chapter picker, upload validation and legacy migration;
  use an on-completion callback for chapter deletion and dialog handling
  (`dfc0414`, `dd21723`).

## 2026-08-30

- Introduce the MiniMax H3 Novel plugin: chapter processing, H3 prompt
  generation, saved catalog/reference loaders, JavaScript chapter selection,
  file/JSON utilities, compatibility mappings and dependencies (`1602fc0`).
- Refactor extraction, generation and shared pipeline execution; add ordered
  scene selection, concise catalog/reference summaries and workflow
  documentation (`a288297`).
- Add chapter deletion and improve input handling (`1ebe76b`).
- Immediately select uploaded chapters and synchronize the chapter paths
  widget (`d95231f`).
