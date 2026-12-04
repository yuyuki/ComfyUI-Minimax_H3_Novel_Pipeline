"""Deterministic upstream evidence snapshots for H3; never calls a model."""
from copy import deepcopy
import json

from .generation_requests import atomic_json, cache_dependencies, cache_event, digest
from .configuration_snapshot import content_digest
from .lmstudio_pipeline import comfy_interrupt_check
from .narrative_choices import resolve_chapter
from .path_access import confined_path


# Bump for evidence compiler changes; caller projection versions are dependencies.
VERSION = 3


def staging_fingerprint(registry):
    """Hash the resolved chapters, references, entities and designs consumed by staging."""
    chapters = {cid: {"sequences": sorted(resolve_chapter(timeline)["sequences"], key=lambda s: s["sequence"]),
                      "references": timeline.get("references", {})}
                for cid, timeline in registry.get("chapter_timelines", {}).items()}
    designs = {k: v for k, v in registry.get("visual_designs", {}).items() if k != "character_profiles"}
    return content_digest({"chapters": chapters, "entities": registry.get("entities", []), "visual_designs": designs})


def prepare(refs, chapter_id, sequences, spatial_plan, period, cache_dirs, *,
            catalog_for, dependencies, force=False):
    """Reuse only exact upstream inputs, carry forward and return detached data.

    Callers supply resolved/validated timeline and spatial inputs. Source text,
    selected phases, reference observations and inferred staging remain separate.
    Model settings deliberately do not participate in this deterministic key.
    """
    comfy_interrupt_check()
    sequence_ids = [row["sequence"] for row in sequences]
    if len(set(sequence_ids)) != len(sequence_ids):
        raise ValueError("Duplicate sequences in H3 evidence inputs.")
    spatial = ({row["sequence"]: row for row in spatial_plan["chapters"][chapter_id]["sequences"]}
               if spatial_plan is not None else {})
    if spatial_plan is not None:
        if (spatial_plan.get("schema_version") != "minimax-spatial-continuity.v3"
                or spatial_plan.get("source_digest") != refs.get("source_digest", "")
                or spatial_plan.get("staging_fingerprint") != staging_fingerprint(refs)):
            raise ValueError("H3 spatial evidence is stale or obsolete; rerun Spatial Continuity.")
        if (not set(spatial) <= set(sequence_ids)
                or len(spatial) != len(spatial_plan["chapters"][chapter_id]["sequences"])):
            raise ValueError("H3 spatial evidence contains invalid sequence addresses.")
    key = digest([VERSION, refs, chapter_id, sequences, spatial_plan, period, dependencies])
    cache_dependencies("evidence", dict(contract=VERSION, upstream=refs, sequences=sequences,
                                       spatial_plan=spatial_plan, period=period, implementation=dependencies))
    target = confined_path("evidence_bundle.json", cache_dirs[0])
    reasons = []
    if force:
        cache_event("evidence", "force")
    for index, directory in enumerate(cache_dirs if not force else []):
        try:
            record = json.loads(confined_path("evidence_bundle.json", directory).read_text(encoding="utf-8"))
            if record["version"] != VERSION or record["key"] != key:
                cache_event("evidence", "contract_mismatch" if record["version"] != VERSION else "dependencies_changed", source=index)
                reasons.append("dependencies_changed")
                continue
            bundle = record["bundle"]
            if record["bundle_digest"] != digest(bundle) or not _valid(bundle, chapter_id, sequence_ids):
                cache_event("evidence", "integrity_mismatch" if record["bundle_digest"] != digest(bundle) else "validation_failed", source=index)
                reasons.append("invalid_bundle")
                continue
        except FileNotFoundError:
            cache_event("evidence", "missing", source=index)
            reasons.append("missing")
            continue
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
            cache_event("evidence", "unreadable_record", source=index)
            reasons.append("invalid_bundle")
            continue
        comfy_interrupt_check()
        if directory != cache_dirs[0]:
            atomic_json(target, record)
        cache_event("evidence", "hit", source=index)
        return deepcopy(bundle), {"status": "cached", "digest": record["bundle_digest"]}

    rows = []
    for sequence in sequences:
        comfy_interrupt_check()
        number = sequence["sequence"]
        catalog = catalog_for(refs, chapter_id, number)
        # Each occurrence retains chapter/sequence/phase provenance, even when
        # two phases contain exactly the same text. No summary or inferred state.
        phases = [{"id": digest([chapter_id, number, phase]), "chapter_id": chapter_id,
                   "sequence": number, "phase": phase, "text": text,
                   "origin": "resolved_cinematic_adaptation"}
                  for phase, text in sequence["adaptation"].items()]
        rows.append({"sequence": deepcopy(sequence), "catalog": deepcopy(catalog),
                     "phases": phases,
                     "spatial_plan": deepcopy(spatial.get(number))})
    bundle = {
        "chapter_id": chapter_id, "source_digest": refs.get("source_digest", ""),
        "upstream_digest": digest(refs), "period_instruction": period,
        "sequences": rows,
        "references": {name: deepcopy(refs.get(name, []))
                       for name in ("entities", "picture_assets", "audio_assets")},
        "chapter_entity_map": deepcopy(refs.get("chapter_entity_map", {}).get(chapter_id, {})),
        "visual_designs": deepcopy({key: value for key, value in refs.get("visual_designs", {}).items()
                                    if key != "character_profiles"}),
    }
    if not _valid(bundle, chapter_id, sequence_ids):
        raise ValueError("Invalid compiled H3 evidence bundle.")
    record = {"version": VERSION, "key": key, "bundle": bundle, "bundle_digest": digest(bundle)}
    comfy_interrupt_check()
    atomic_json(target, record)
    return deepcopy(bundle), {"status": "compiled", "digest": record["bundle_digest"],
                              "reason": "force" if force else ",".join(dict.fromkeys(reasons))}


def _valid(bundle, chapter_id, sequence_ids):
    if not isinstance(bundle, dict) or bundle.get("chapter_id") != chapter_id:
        return False
    rows = bundle.get("sequences")
    if not isinstance(rows, list) or [row["sequence"]["sequence"] for row in rows] != sequence_ids:
        return False
    if not isinstance(bundle.get("period_instruction"), str) or not isinstance(bundle.get("visual_designs"), dict):
        return False
    if not isinstance(bundle.get("chapter_entity_map"), dict):
        return False
    refs = bundle.get("references", {})
    if any(not isinstance(refs.get(key), list) for key in ("entities", "picture_assets", "audio_assets")):
        return False
    for row in rows:
        if (not isinstance(row["catalog"], list) or any(not isinstance(item, dict) for item in row["catalog"])
                or not isinstance(row["phases"], list)
                or not (row["spatial_plan"] is None or isinstance(row["spatial_plan"], dict))):
            return False
        number = row["sequence"]["sequence"]
        expected = [{"id": digest([chapter_id, number, phase]), "chapter_id": chapter_id,
                     "sequence": number, "phase": phase, "text": text,
                     "origin": "resolved_cinematic_adaptation"}
                    for phase, text in row["sequence"]["adaptation"].items()]
        if row["phases"] != expected:
            return False
    return True
