---
applyTo: "**/*.py"
---

# Python programming instructions

## Scope and repository baseline

Read [AGENTS.md](../../AGENTS.md) before acting. Its operational, narrative,
security and pipeline contracts remain authoritative. These instructions add
Python design guidance; they do not authorize a rewrite, new dependencies or
changes to saved data, models, outputs or public contracts.

- Preserve the existing `src/` layout and keep changes focused on the task.
- Use Python 3.12 for local development when available; this does not change the
  supported package minimum or replace compatibility checks on Python 3.10.
- [pyproject.toml](../../pyproject.toml) currently declares Python `>=3.10` and
  Ruff's `py310` target. Use syntax and standard-library APIs available on 3.10;
  a newer local interpreter does not raise the package minimum. Do not introduce
  newer features such as `type` alias statements, `typing.Self` or
  `ExceptionGroup` without an explicitly justified compatibility decision.
- Ruff's configured line length is 140. Follow the active configuration rather
  than imposing another formatter or expanding lint rules during unrelated work.
- Mypy is configured with strict defaults and test overrides. Keep new or changed
  annotations accurate and respect those settings; do not turn a focused task
  into annotation work across untouched modules.
- Before locating or researching code, use CodeGraph when `.codegraph/` exists.
  Check index freshness, returned source and coverage; capped results and missing
  dynamic edges do not prove that a dependency or caller is absent. Use text
  search for exact strings, configuration and prose. Do not initialize an index
  when the repository has none.

## Reuse and simplicity: KISS, YAGNI and DRY

- Look for existing functions, schemas, validators, path helpers, clients and
  tests before implementing equivalent behavior. Read their contracts and
  callers so reuse preserves cancellation, security and error semantics.
- Keep one authoritative implementation of the same business rule or technical
  policy. Extract duplication when the behavior and reasons for change are the
  same; similar-looking code in independent domains can remain separate.
- Choose the smallest clear solution that meets the present requirement.
  A function and ordinary data are often enough. Do not introduce a class,
  framework, plugin mechanism or configuration option for a hypothetical use.
- Create an abstraction around a stable concept with a clear contract. Avoid
  helpers with many flags, callbacks or special cases merely to unify unrelated
  code. Name shared code for its responsibility rather than adding to a generic
  utility module by default.
- Prefer explicit control flow and readable intermediate values over dense
  comprehensions, nested conditional expressions or clever metaprogramming.
  Reduce nesting when it improves comprehension, without arbitrary function-size
  or complexity quotas. Optimize only against an observed workload or constraint.

These are design heuristics. Python's [PEP 20](https://peps.python.org/pep-0020/)
supports readability, explicit behavior and practical simplicity; it is not a
prescription to maximize abstractions.

## SOLID, applied pragmatically in Python

- **Single responsibility:** group cohesive behavior by reason to change.
  Separate domain transformations from HTTP, filesystem and ComfyUI orchestration
  where that makes the code easier to understand and test. A module or function
  can provide this boundary; a class per operation is unnecessary.
- **Open/closed:** use an existing extension point when a real variation needs
  it. A callable, mapping or composed collaborator can be sufficient. Do not
  build a speculative inheritance hierarchy or preserve obsolete contracts as
  extension points.
- **Liskov substitution:** replacements must preserve accepted inputs, result
  meaning, mutation, exceptions and resource ownership expected by callers.
  Matching signatures alone is insufficient. Prefer composition when a subclass
  would weaken these promises.
- **Interface segregation:** accept the smallest useful capability. Use a
  `Callable`, collection ABC or narrow `Protocol` when it expresses an actual
  boundary. Do not require a large concrete service for one operation.
- **Dependency inversion:** pass external collaborators explicitly at useful
  seams, such as a client, clock or persistence operation. Keep domain rules
  independent of infrastructure where practical. Ordinary parameters usually
  provide dependency injection; avoid service locators and container machinery
  without a demonstrated need.

Use duck typing and composition naturally. A `Protocol` can document structural
typing without requiring implementations to inherit from it; it does not
validate external data at runtime. Do not translate C# interface naming,
getter/setter boilerplate or abstract-factory layers mechanically into Python.
See [PEP 544](https://peps.python.org/pep-0544/).

## Domain modeling when the domain warrants it

- Use the vocabulary of the novel pipeline consistently: chapter, sequence,
  cinematic adaptation, observation, reference identity, asset and scene binding
  have different meanings. Avoid a generic record model that obscures them.
- Let domain invariants determine boundaries. Keep reusable appearance separate
  from narrative action and local state; preserve identity and explicit presence
  evidence instead of inferring them from a shared name or description.
- Use entities when identity matters and value objects when equality by value is
  appropriate. Introduce aggregates or domain services only when real invariant
  ownership or cross-object behavior justifies them. Simple loaders and transport
  adapters do not need a full DDD architecture.
- Keep domain decisions testable without live HTTP or ComfyUI. Translate between
  internal models and external representations at explicit boundaries; retain
  dictionaries/lists between nodes as required by the existing contract.

This is a selective application of [Domain-Driven Design](https://martinfowler.com/bliki/DomainDrivenDesign.html),
which is most useful when domain rules are complex. Do not reorganize the
repository into DDD layers merely to adopt its terminology.

## Idiomatic code, types and data

- Follow [PEP 8](https://peps.python.org/pep-0008/) with the repository's existing
  conventions: four-space indentation, `snake_case` functions/variables/modules,
  `PascalCase` classes and `UPPER_CASE` constants. Preserve external names such as
  ComfyUI node methods and fixed JSON keys. Avoid shadowing built-ins.
- Use clear names that express domain meaning and units. Write docstrings for
  public or non-obvious contracts: accepted values, returned data, mutation,
  ownership and material exceptions. Explain rationale and invariants in comments.
- Annotate changed public functions and meaningful boundaries. Prefer supported
  forms such as `list[str]`, `dict[str, object]` and `T | None`; use `TypedDict`
  when a stable dictionary shape benefits callers. Keep `Any` localized to a
  genuine dynamic boundary. Avoid suppressions or casts that conceal invalid
  data; explain necessary exceptions narrowly.
- Type hints are not runtime validation. Validate JSON, paths and external
  responses using the existing schema and semantic validators before trusting
  them. Keep missing, `None`, empty and false values distinct when the contract
  distinguishes them. See the [Python 3.10 typing documentation](https://docs.python.org/3.10/library/typing.html).
- Use a dataclass for cohesive internal records when generated initialization
  and value semantics help. Do not add one solely to wrap a dictionary or replace
  mandated node payloads. Dataclasses do not validate field types. `frozen=True`
  does not make contained lists or dictionaries immutable. Use `field(default_factory=...)`
  for mutable fields; never share mutable function defaults or instance state
  accidentally. See [dataclasses](https://docs.python.org/3.10/library/dataclasses.html)
  and [default arguments](https://docs.python.org/3.10/tutorial/controlflow.html#default-argument-values).
- Prefer iteration, `enumerate`, collection methods and small comprehensions
  when clearer than index arithmetic. Do not mutate a collection while iterating
  over it unless the algorithm deliberately handles that behavior.
- Keep imports explicit and avoid wildcard imports. Keep network calls, file
  creation, credentials and model work out of ordinary module import paths.
  Preserve the package entrypoints' required node and route registration.

## Errors, resources and concurrency

- Catch specific exceptions at a boundary that can recover or add useful
  context. Keep the protected block narrow. Preserve exception causes with
  `raise ... from error` when translating failures. Never use a blanket catch to
  return a success-shaped empty result or mark an incomplete review approved.
- Preserve cancellation and interruption. Catch `BaseException` only for required
  cleanup or equivalent transport handling, then re-raise; broad `Exception`
  handlers must also respect the project's interruption behavior.
- Distinguish recoverable advisory/review LLM failures from invalid source or
  schema data, security failures and filesystem failures. Retain valid results
  and continue independent work only under the recovery policy in
  [AGENTS.md](../../AGENTS.md), with explicit incomplete diagnostics.
- Use context managers or `try/finally` for resources, locks, streams and scoped
  state. Establish who closes a client supplied by a caller; do not close shared
  resources unexpectedly. Cleanup must not suppress the original failure.
- Follow the existing synchronous or asynchronous execution model. Add async,
  threads or parallel requests only for a demonstrated need, accounting for
  cancellation, mutable state, API limits and ComfyUI's lifecycle.

See the official [exception and cleanup guidance](https://docs.python.org/3.10/tutorial/errors.html).

## Repository integration and security requirements

- Keep node wrappers small and preserve node IDs/socket types. Reuse shared core
  logic; do not duplicate JSON parsing, retry, backend or streaming policies.
- For new LLM work, use the authorized shared path through
  [make_client_and_model](../../src/core/lmstudio_pipeline.py) and
  [chat_json](../../src/core/lmstudio_json.py), preserving any stage-specific
  caching wrapper. Supply an explicit JSON schema with `name`, `strict`, `schema`
  and `response_format.type = "json_schema"` on requests and retries. Do not add
  `json_object`, schema-less requests, CLIP paths or independently configured
  clients. Keep supported backend behavior governed by [AGENTS.md](../../AGENTS.md).
- Preserve shared streaming cancellation, backend settings and structured-output
  fallbacks. Compact retries may shorten prose but must preserve independent
  entities, evidence and required observations.
- Keep credentials out of workflow inputs, committed code, cache keys, persisted
  outputs and logs. Retrieve them through the authorized settings path only after
  endpoint validation. Preserve disabled redirects/ambient proxies and route
  access checks before body parsing or filesystem mutation.
- Use existing [path confinement helpers](../../src/core/path_access.py) and JSON
  persistence helpers. A `Path` object or textual prefix check does not establish
  confinement. Preserve absolute/relative loader behavior, ambiguity checks,
  edit detection and explicit encodings. Never deserialize untrusted pickle or
  evaluate input with `eval`/`exec`.
- Resolve stage directories through [stage_output](../../src/core/run_output.py).
  Keep caches only in that stage's `<timestamp>/<out_dir>/.cache/`, with chapter
  entries below `.cache/<chapter_id>/`. Preserve cache integrity, schema and
  dependency checks; never reuse incomplete or invalid responses as approved data.
- Keep downstream functional payloads separate from diagnostic sidecars beside
  the main output. Put warnings, review status, retries and execution metadata in
  diagnostics, with scene/stage/failure context. Write technical explanations in
  English while preserving quoted text and required source-language prose.
- Keep logs concise and actionable, following the surrounding reporting style.
  Sanitize errors from external services; raw exception text, URLs, request bodies
  or object representations can disclose secrets. Do not add duplicate reporting
  at every layer or configure the application's root logger from library code.
- Enforce current schemas and contracts. Reject removed formats with an explicit
  regeneration message rather than adding compatibility readers. Keep runtime
  dependencies aligned in [requirements.txt](../../requirements.txt) and
  [pyproject.toml](../../pyproject.toml); do not add dependencies for facilities
  already provided by the standard library or project helpers.

## Verification

- For substantive behavior changes, add focused regression coverage for the
  affected contract, including relevant failure and cancellation paths. Mock
  external services and isolate filesystem effects with temporary directories.
  Tests must run without ComfyUI or live LM Studio.
- New LLM nodes need mocked request checks for explicit schemas on initial and
  retry requests, and for preservation of entity/evidence coverage during compact
  retries. Test observable behavior rather than reproducing implementation steps.
- Run focused tests first, plus relevant lint/type checks for changed Python.
  Ruff currently selects `F`, `S102`, `S307` and `W293`; do not claim that it
  enforces every PEP 8 recommendation. Do not disable checks to hide failures.
- Run Python tests and validation outside the sandbox as required by
  [AGENTS.md](../../AGENTS.md). Use the configured tooling rather than introducing
  a second pytest configuration or unrelated tool migration.
- Layout/packaging changes require `python -m pytest`, `ruff check .` and
  `python -m build`, with installed imports, registrations and bundled assets
  checked when relevant. Follow architecture-generation requirements for version
  changes and removed contracts. Do not bump the version as routine cleanup.
- Keep live endpoint checks separate from offline tests and report their results
  separately. State precisely which checks ran and any failures or limitations;
  do not imply unperformed checks passed. Documentation-only edits do not need
  Python test execution.

External references were checked on 2026-12-03. The Python 3.10 documentation
links describe this repository's declared minimum; they do not imply that 3.10
is the latest Python release or an upstream-supported runtime. Recheck
[pyproject.toml](../../pyproject.toml) and [AGENTS.md](../../AGENTS.md) when applying
these instructions, because project requirements may change.
