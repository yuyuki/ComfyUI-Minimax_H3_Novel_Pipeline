---
applyTo: "__init__.py,src/**/*.py,src/core/schema/**/*.json,web/**/*,tests/**/*,tools/**/*.py,pyproject.toml,requirements*.txt,MANIFEST.in,.comfyignore,.github/workflows/**/*"
---

# ComfyUI development and Registry instructions

**Mandatory reading for every developer agent before changing nodes, frontend,
dependencies, packaging, or release workflows.** Read this file together with
[AGENTS.md](../../AGENTS.md), [architecture](../../docs/architecture.md), and the
[reference contract](../../docs/neutral_visual_references.md). The
[ComfyUI Python developer role](../agents/comfyui-python-developer.agent.md)
must load this file before implementation. Follow applicable
parent instructions and the user's authorized scope. These instructions add
ComfyUI practice; they do not authorize a migration, version bump, push, or publication.

Official sources below were checked on **2026-12-03**. Recheck the relevant source
before changing an API or release requirement. Distinguish upstream requirements
from this repository's stricter policy; report a material conflict instead of
silently changing the contract.

## Start with the installed environment and current contract

- Prefer small, validated setup changes. Preserve existing edits, user data,
  models, outputs, and the [src layout](../../src/).
- When `.codegraph/` exists, use CodeGraph before source research: check index
  status/freshness and language coverage, locate the relevant symbols, then trace
  callers and dependencies. Current installed CLI supports `codegraph status`,
  `codegraph explore "query"`, and `codegraph node`; consult its help if a skill's
  command catalog differs. Indexed edges do not prove complete dynamic coverage.
  Use text search for exact configuration keys, logs, prose, and manifests.
- Identify the Python executable belonging to the intended ComfyUI installation;
  install dependencies with that executable's `-m pip`, never an assumed global pip.
  Document missing custom-node dependencies and explicit installation steps.
- Keep imports cheap: no network requests, model downloads, subprocess installs,
  execution, or user-file mutations at import time. Do not mask a broken required
  dependency with an empty successful registration.

## Registration and node execution

This package currently uses V1 classes. V1 remains supported upstream; preserve it
for ordinary maintenance. Its checkout [entrypoint](../../__init__.py) re-exports
[registrations](../../src/__init__.py); [node exports](../../src/nodes/__init__.py)
must agree. Keep registered IDs, input names/order, socket strings, output order,
and saved workflow widget positions stable. Give new IDs a package-specific name;
display labels can differ from IDs. Verify registration through both checkout and
installed-package imports. [Official lifecycle](https://docs.comfy.org/custom-nodes/backend/lifecycle).

- Define classmethod `INPUT_TYPES` with `required` and applicable `optional`/`hidden`
  inputs; match execution keywords and optional defaults. Align `FUNCTION`,
  `CATEGORY`, `RETURN_TYPES`, `RETURN_NAMES`, and result arity. Single outputs need
  tuples; UI dictionaries need an ordered `result` tuple.
- Validate linked payloads during execution. `VALIDATE_INPUTS` sees constants,
  returns `True` or an error string, and skips default checks for accepted inputs.
  Avoid broad `**kwargs`/`input_types` bypasses. Enforce bounds and schemas yourself
  wherever default validation is replaced.
- Treat custom sockets as explicit data contracts, not runtime schema validation.
  Pass the pipeline's dictionaries/lists; do not mutate upstream cached values.
  Do not enable `INPUT_IS_LIST` or `OUTPUT_IS_LIST` merely because a payload contains
  a Python list: those flags control Comfy's execution-list mapping.
  [Properties](https://docs.comfy.org/custom-nodes/backend/server_overview),
  [list semantics](https://docs.comfy.org/custom-nodes/backend/lists).
- Use `OUTPUT_NODE` for intended endpoints. `IS_CHANGED` returns a comparable
  fingerprint, never a boolean flag. Preserve intentional `float("nan")` behavior
  for run allocation/generated files. Loader fingerprints must include resolved
  file contents and folder membership to detect external edits.
- Enforce dependencies through graph connections. Do not assume sibling execution
  order or monkey-patch the executor. Avoid global state keyed only by node class;
  preserve execution-scoped run allocation and synchronization.
  [Execution model](https://docs.comfy.org/development/comfyui-server/execution_model_inversion_guide).

For an explicitly scoped new-API task, evaluate V3 `io.ComfyNode`, `define_schema`,
`io.NodeOutput`, `ComfyExtension`, and `comfy_entrypoint`; verify the supported
ComfyUI/API version before adoption. V3 uses classmethod execution and has no
per-instance node state. It supports async execution for I/O. Do not mix V1 return
conventions into V3 or force a repository-wide migration to follow an example.
[V3 guide](https://docs.comfy.org/custom-nodes/v3_migration).

## Long-running work, state, and failure handling

- Keep wrappers in [nodes](../../src/nodes/) thin; place reusable logic in
  [core](../../src/core/). Preserve the shared progress and interruption wrappers.
  Check interruption before expensive work, between scenes/chunks, while consuming
  streams, and before retries. Re-raise cancellation; never relabel it as an
  advisory review failure. Close clients/streams on success, error, and cancellation.
- Use bounded timeouts and retry counts. Async routes must not run blocking LLM,
  PDF, or filesystem-heavy work on the event loop. If a change requires workers,
  use bounded concurrency, propagate cancellation and request context, and protect
  shared mutable state. Do not start detached jobs that outlive the workflow.
- Retain valid results after recoverable advisory/review errors, continue independent
  work, and record the affected stage/scene and reason. Incomplete checks stay
  incomplete. Stop on cancellation, security failures, source/schema corruption,
  or filesystem errors when safe output cannot be retained.
- Every node writes a clearly associated diagnostic JSON beside its main output.
  Keep warnings, reviews, retries, validation reports, and execution metadata out of
  main files and socket payloads. Retain downstream functional data and editable
  adaptation choices. Diagnostic explanations are English; preserve source quotes.
- Resolve stage folders with [stage_output](../../src/core/run_output.py). Keep
  caches only at `<timestamp>/<out_dir>/.cache/`, chapter entries beneath
  `.cache/<chapter_id>/`, and resume from the same layout in the selected old run.
  Do not create shared-root caches, redundant node-name folders, legacy fallbacks,
  or unused caches. Validate cached schemas and request fingerprints before reuse.
- Loader paths use the existing confined input/output roots, reject traversal and
  escaping links, and require an absolute path for input/output ambiguity. File
  and folder inputs must both detect edits; chapter folder scans are nonrecursive.

## LLM transport and narrative integrity

- Follow [AGENTS.md](../../AGENTS.md)'s LM Studio contract; do not introduce new
  providers, CLIP inputs, model-loading paths, or endpoint trust exceptions as an
  incidental improvement. If current source behavior differs from that contract,
  report it before expanding the task.
- Create clients through [lmstudio_pipeline](../../src/core/lmstudio_pipeline.py)
  `make_client_and_model`; use [lmstudio_json](../../src/core/lmstudio_json.py)
  `chat_json` with explicit `name`, `strict`, and `schema`. Send
  `response_format.type = "json_schema"` initially and on retry. Do not add
  `json_object`, missing schemas, or node-specific transport forks. Preserve Qwen
  controls, streaming, cancellation, and shared ChatML fallbacks.
- Mock request assertions must verify schemas on initial/retried requests. Compact
  retries shorten prose without dropping independent entities, evidence, or scenes.
- Keep configuration controls in `LMStudioConfigurationNode` and
  `MINIMAX_LMSTUDIO_CONFIG`. Validate the operator's trusted endpoint before
  retrieving credentials. Keep authenticated redirects and ambient proxies disabled.
  The implemented credential UI is ComfyUI settings; do not advertise an unimplemented
  environment-key selector. Never put secrets into sockets, workflow JSON, URLs,
  diagnostics, logs, cache fingerprints, examples, or committed source.
- Preserve v5 reference schemas; require regeneration of incompatible saved data.
  Extract only resolved adaptation `initialState` then `event`. Keep identities and
  traits source-grounded, scene bindings explicit, and momentary action in adaptation.
  Do not add carry-forward inference, fabricate reference media, or move an opening
  image into numbered reference bindings. Follow the full
  [neutral reference rules](../../docs/neutral_visual_references.md).

## Frontend and local routes

- Serve the existing [frontend](../../web/js/) through `WEB_DIRECTORY`:
  checkout root exports `./web/js`; installed package resolves its bundled web assets.
  Never copy extensions into ComfyUI's own web tree. Register a unique extension
  name with `app.registerExtension`; use the official app/API imports and hooks.
  [Extension loading](https://docs.comfy.org/custom-nodes/js/javascript_overview).
- Scope hooks to this package's IDs. Prefer current documented settings, menu,
  widget, and lifecycle APIs over prototype hijacking or internal DOM assumptions.
  Remove listeners/timers when appropriate and preserve workflow serialization.
  Test fresh creation, reload, reconnect, and multiple instances; do not duplicate
  controls or leak one node's state into another.
  [Hooks](https://docs.comfy.org/custom-nodes/js/javascript_hooks).
- Keep frontend controls descriptive of user choices; backend checks remain
  authoritative. Handle failed requests visibly without logging secrets. Preserve
  API-mode execution where the existing configuration contract supports it.
- Protect routes with [route_access](../../src/core/route_access.py) checks before
  body parsing, credential access, or mutations. Preserve direct-local-browser
  origin/host checks and filesystem confinement; never weaken them for convenience.

## Packaging, tests, and review

- Keep [requirements](../../requirements.txt) and
  [project metadata](../../pyproject.toml) aligned. Current runtime dependencies
  include `pypdf`, `openai>=1.0,<3`, `httpx>=0.27,<1`, and `jsonschema>=4.18,<5`.
  Python support currently starts at 3.10; do not use newer syntax/APIs without an
  intentional support change. Keep host-provided ComfyUI imports mockable in tests.
- Preserve setuptools' `src` package mapping and the root `web` mapping into
  `minimax_h3_novel_pipeline.web`. Verify schemas and browser assets in wheels;
  [MANIFEST.in](../../MANIFEST.in) also governs source-distribution content.
  Use package-relative imports/resources, independent of the working directory.
- Install dev tools with `python -m pip install -e ".[dev]"`. Run Python tests and
  validation outside the sandbox as required by [AGENTS.md](../../AGENTS.md).
  Add focused offline regressions for affected behavior: registration, schemas,
  loader invalidation, route security, cancellation, output/diagnostic separation,
  and transport retries as applicable. Mock network calls; require neither a running
  ComfyUI server nor LM Studio in the offline suite.
- For layout/packaging changes run `python -m pytest`, `ruff check .`, and
  `python -m build`; inspect both distribution formats and installed imports/assets.
  Report actual failures; do not suppress active-package lint errors. Separate any
  targeted trusted-endpoint integration result from offline results. A docs-only
  edit needs link/content/diff checks, not a live workflow or model call.

## Registry metadata and release procedure

The [Registry](https://registry.comfy.org/) publishes this package. Its
[specification](https://docs.comfy.org/registry/specifications) requires project
name/version, repository URL, and `tool.comfy.PublisherId`. Names are case-insensitive,
under 100 characters, begin with a letter, allow alphanumerics/hyphens/underscores/
periods, and forbid consecutive special characters. Avoiding “ComfyUI” is recommended.
Use `MAJOR.MINOR.PATCH` for breaking changes/features/fixes. License metadata is
optional upstream; retain this repository's GPL license and notices. DisplayName
and icons are optional. For an icon choose a square no larger than 400×400; the
specification and publishing example disagree, so recheck before release. Declare
host/frontend compatibility from tested requirements.

- Preserve existing identity: project `minimax_h3_novel_pipeline`, publisher
  `yuyuki`, and repository URL in [pyproject.toml](../../pyproject.toml). The node
  project ID and publisher ID are immutable after creation; the publisher ID need
  not equal a GitHub username. Verify publisher ownership and token scope before an
  authorized release. Never run `comfy node init` over existing metadata casually.
- Registry archives and wheels are different artifacts. `comfy node publish`
  normally includes git-tracked files; [.comfyignore](../../.comfyignore) excludes
  development content and `tool.comfy.includes` can force-include build folders.
  Inspect publish contents for runtime modules, schemas, frontend, license, and
  required documentation, and exclude secrets, data, caches, models, and outputs.
  [Publishing guide](https://docs.comfy.org/registry/publishing).
- Before any authorized default-branch push, reconcile [CHANGELOG.md](../../CHANGELOG.md)
  against commit subjects **and bodies**, newest dates first, grouped with short
  hashes and no omissions/duplicate merge descriptions. Use `Unreleased` for
  uncommitted changes. A real release needs a new `project.version`; ordinary
  development or instruction edits do not authorize a bump. Regenerate architecture
  when the version changes or obsolete contracts are removed, per
  [AGENTS.md](../../AGENTS.md).
- Preserve [publish_node.yml](../workflows/publish_node.yml)'s secret-based
  `REGISTRY_ACCESS_TOKEN` and explicit `--changelog-file CHANGELOG.md`; local
  changelog presence alone does not populate registry metadata. New versions receive
  a snapshot; publishing does not backfill old versions. Check workflow triggers
  before editing metadata: the current workflow can publish on a main-branch
  metadata push or manual dispatch. Keep publication separate from offline checks.
- Prepare reviewable changes and validation first. Publish, dispatch publishing
  actions, or push release-triggering changes only within the user's authorization.
  Never expose a publishing token in command output or source. Do not claim a
  release exists until the Registry confirms its actual version and result.
