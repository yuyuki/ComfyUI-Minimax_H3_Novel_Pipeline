"""Chapter-wide spatial staging from consolidated cinematic timelines.

All sequences in the chapter are supplied to every planning call, allowing future
facts to constrain earlier placement without pulling future actions backward.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from uuid import uuid4

from jsonschema import Draft202012Validator
from httpx import ReadError, RemoteProtocolError
from openai import APIConnectionError, InternalServerError, RateLimitError
from typing import Any

from ..core import progress, lmstudio_pipeline, util
from ..core.narrative_choices import resolve_chapter
from ..core.lmstudio_json import StructuredOutputError, chat_json
from ..core.run_output import stage_output
from ..core.editable_schemas import SCHEMA_DIR, export_schema, validate_document
from ..core.generation_evidence import staging_fingerprint

SPATIAL_SCHEMA = json.loads((SCHEMA_DIR / "spatial_continuity.schema.json").read_text(encoding="utf-8"))
_ENTITY = SPATIAL_SCHEMA["$defs"]["entity"]["properties"]
# LM Studio receives a flat, self-contained per-sequence response schema.
_FIELDS = {
    **{k: v for k, v in SPATIAL_SCHEMA["$defs"]["sequence"]["properties"].items()
       if k not in ("sequence", "camera", "initial_entities", "final_entities")},
    **SPATIAL_SCHEMA["$defs"]["camera"]["properties"],
    **{k: {"type": "array", "items": SPATIAL_SCHEMA["$defs"]["entity"]}
       for k in ("initial_entities", "final_entities")},
    "warnings": {"type": "array", "items": {"type": "string"}},
}
_SCHEMA = {
    "name": "chapter_spatial_sequence_v3", "strict": True,
    "schema": {"type": "object", "properties": _FIELDS,
               "required": list(_FIELDS), "additionalProperties": False},
}
_SYSTEM = """You are a screenplay spatial-continuity supervisor.
Study the ENTIRE ordered chapter timeline, not just the adjacent sequence.
Return staging ONLY for target_sequence, considering explicit facts anywhere
in the chapter, prior established positions, and future constraints.
Look forward AND backward: if a later sequence states a character is near a
fixed prop and no intervening movement occurs, place them there from the
earlier sequence. NEVER import later actions into earlier sequences.
Distinguish world-space (fixed in the setting), person-relative and
screen-space (dependent on camera). Camera movements or cuts can change screen
placement without moving an actor. Preserve immutable location geometry,
object anchoring, possession, facing and interactions; do not teleport actors.
The target sequence's source and adaptation are authoritative for actions and
visibility. first_sequence marks the first source observation, not
physical creation. Earlier placement inferred from later evidence must remain
inferred and offscreen until the source reveals it. Never label future evidence
as an explicit current fact. Keep distinct instances (such as a lost torch and
its replacement, or a suspension rope and a torch line) distinct in state prose.
Return initial and final states including important offscreen persistent
entities. A change requires an event in the target sequence; record its cause
in justified_changes. When placement is not supportable, use 'unknown', not
fabricated coordinates. Use consolidated global IDs where available; never
pretend an ambiguous name is a certain match.
Use each matched entity's exact consolidated canonical_name; use an empty
canonical_name when entity_id has no matching consolidated global_id.
Use an approved visible location ID for location_id when the current space is
established. chapter_id is the address of the chapter, never an entity ID.
If the place cannot be resolved to a registry location, return an empty ID and
describe the evidence or uncertainty in staging prose. Do not invent an ID.
Every inferred position must identify the supporting source_sequence; explicit facts must cite their
actual sequence. Flag contradictions and missing evidence in English warnings.
Respect consolidated designs unless the source contradicts them.
Do not invent events, props, dialogue or camera cuts. Keep descriptions
concise and in the source language. Return only the requested JSON."""

def _verify(data: dict[str, Any], sequence_id: int, sequence_ids: list[int] | None = None) -> None:
    errors = list(Draft202012Validator(_SCHEMA["schema"]).iter_errors(data))
    if errors:
        raise ValueError(f"Sequence {sequence_id}: invalid spatial output: {errors[0].message}")
    for entity in data["initial_entities"] + data["final_entities"]:
        if (sequence_ids is not None and entity["evidence"] != "unknown"
                and entity["source_sequence"] not in sequence_ids):
            raise ValueError(f"Sequence {sequence_id}: spatial evidence cites an unknown sequence.")
        if entity["evidence"] == "explicit" and entity["source_sequence"] > sequence_id:
            raise ValueError(
                f"Sequence {sequence_id}: spatial output treats future evidence as current fact "
                f"for {entity['entity_id']} (source sequence {entity['source_sequence']}); "
                "rerun Spatial Continuity. Earlier placement must be inferred, not explicit; "
                "future actions and revelations must not happen now."
            )


def location_candidates(registry: dict[str, Any], chapter_id: str, sequence: int) -> tuple[list[str], list[str]]:
    locations = [entity for entity in registry.get("entities", []) if entity["entity_type"] == "location"]
    approved = [entity["global_id"] for entity in locations
                if entity.get("visual_reference", {}).get("scenes", {}).get(chapter_id, {}).get(str(sequence), {}).get("presence") == "visible"]
    candidates = approved or [entity["global_id"] for entity in locations if chapter_id in entity.get("chapters_seen", [])]
    return approved, candidates


def validate_plan(payload: dict[str, Any], registry: dict[str, Any]) -> None:
    """Reject stale, malformed or obsolete plans before generation starts."""
    if not isinstance(payload, dict) or payload.get("schema_version") != "minimax-spatial-continuity.v3":
        raise ValueError("Obsolete spatial continuity; rerun Spatial Continuity with the current consolidation.")
    validate_document(payload, SPATIAL_SCHEMA, "invalid spatial output")
    if (payload.get("source_digest") != registry.get("source_digest", "")
            or payload.get("staging_fingerprint") != staging_fingerprint(registry)):
        raise ValueError("Spatial continuity is stale; rerun it with the current consolidation.")
    chapters = payload.get("chapters")
    timelines = registry.get("chapter_timelines", {})
    names = {entity["global_id"]: entity["canonical_name"] for entity in registry.get("entities", [])}
    kinds = {entity["global_id"]: entity["entity_type"] for entity in registry.get("entities", [])}
    if not isinstance(chapters, dict) or set(chapters) != set(timelines):
        raise ValueError("Spatial continuity must cover every consolidated chapter.")
    if not any(chapter.get("sequences") for chapter in chapters.values() if isinstance(chapter, dict)):
        raise ValueError("Spatial continuity contains no valid advice; rerun Spatial Continuity.")
    for cid, timeline in timelines.items():
        chapter = chapters[cid]
        plans = chapter.get("sequences") if isinstance(chapter, dict) else None
        expected = [s["sequence"] for s in timeline["sequences"]]
        addresses = [p.get("sequence") for p in plans] if isinstance(plans, list) and all(isinstance(p, dict) for p in plans) else []
        if not isinstance(plans, list) or len(addresses) != len(plans) or addresses != sorted(set(addresses)) or not set(addresses) <= set(expected):
            raise ValueError(f"{cid}: spatial continuity sequence addresses must be unique, valid and ordered.")
        for plan in plans:
            camera = plan.get("camera")
            if not isinstance(camera, dict):
                raise ValueError(f"{cid}: invalid spatial camera.")
            answer = {k: v for k, v in plan.items() if k not in ("sequence", "camera")}
            answer.update(camera)
            answer["warnings"] = []
            _verify(answer, plan["sequence"], expected)
            _, allowed_locations = location_candidates(registry, cid, plan["sequence"])
            if answer["location_id"] and answer["location_id"] not in allowed_locations:
                raise ValueError(f"{cid}: spatial location_id is not an eligible location for this sequence.")
            for entity in answer["initial_entities"] + answer["final_entities"]:
                if entity["entity_id"] in chapters:
                    raise ValueError(f"{cid}: a chapter ID cannot identify a spatial entity.")
                if entity["canonical_name"] != names.get(entity["entity_id"], ""):
                    raise ValueError(f"{cid}: spatial canonical_name does not match consolidated references.")
                if entity["kind"] != kinds.get(entity["entity_id"], entity["kind"]):
                    raise ValueError(f"{cid}: spatial kind does not match consolidated references.")


class SpatialContinuityNode:
    """Plan spatial continuity using the complete consolidated chapter."""

    DESCRIPTION = ("Plan physical placement of characters, objects, locations and camera "
                   "across ALL consolidated cinematic sequences. Save a per-sequence JSON "
                   "with evidence and explicit uncertainty; does not rewrite source scenes.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "lmstudio_config": ("MINIMAX_LMSTUDIO_CONFIG",),
            "thinking": ("BOOLEAN", {"default": True, "tooltip": "Request reasoning for Qwen, Gemma and Mistral through LM Studio. GPT-OSS always reasons; OpenAI has no thinking control."}),
            "max_tokens": ("INT", {"default": 32768, "min": 1024, "max": 32768}),
            "temperature": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01, "round": 0.01}),
            "consolidated_references": ("MINIMAX_REGISTRY",),
            "out_dir": ("STRING", {"default": "spatial_continuity",
                                   "tooltip": "Relative folder inside the current timestamped run."}),
        }}

    RETURN_TYPES = ("MINIMAX_SPATIAL_CONTINUITY", "STRING", "STRING")
    RETURN_NAMES = ("spatial_continuity", "spatial_json", "summary")
    FUNCTION = "run"
    CATEGORY = "MiniMax H3 Novel"
    OUTPUT_NODE = True

    @progress.node_progress
    def run(self, consolidated_references: dict[str, Any], lmstudio_config: dict[str, Any],
            temperature: float = 0.1, max_tokens: int = 32768,
            out_dir: str = "spatial_continuity", thinking: bool = True) -> dict[str, Any]:
        util.require_schema(consolidated_references, util.REGISTRY_SCHEMA)
        timelines = consolidated_references.get("chapter_timelines")
        if not isinstance(timelines, dict) or not timelines:
            raise ValueError("Consolidated references have no chapter_timelines.")
        if not isinstance(lmstudio_config, dict):
            raise TypeError("Connect LM Studio Configuration.")
        tasks = []
        for chapter_id, timeline in timelines.items():
            sequences = timeline.get("sequences") if isinstance(timeline, dict) else None
            if not isinstance(sequences, list) or not sequences or any(not isinstance(s, dict) for s in sequences):
                raise ValueError(f"{chapter_id}: malformed sequences.")
            sequence_ids = [seq.get("sequence") for seq in sequences]
            if any(type(s) is not int or s < 1 for s in sequence_ids) or len(set(sequence_ids)) != len(sequence_ids):
                raise ValueError(f"{chapter_id}: invalid or duplicate sequence IDs.")
            for sequence in sequences:
                label = f"{chapter_id} sequence {sequence['sequence']}"
                if not isinstance(sequence.get("source"), str):
                    raise ValueError(f"{label}: source must be a string.")
                adaptation = sequence.get("adaptation")
                phases = ("initialState", "event", "endingState")
                if not isinstance(adaptation, dict) or any(not isinstance(adaptation.get(p), str) for p in phases):
                    raise ValueError(f"{label}: adaptation requires initialState, event and endingState strings.")
                if not any(adaptation[p].strip() for p in phases):
                    raise ValueError(f"{label}: adaptation must not be empty.")
            ordered = sorted(resolve_chapter(timeline)["sequences"], key=lambda seq: seq["sequence"])
            tasks.append((chapter_id, timeline, sequence_ids, ordered))
        lmstudio_config = {**lmstudio_config, "thinking": bool(thinking)}
        started = datetime.now(timezone.utc)
        attempt_id = f"{started.strftime('%Y%m%dT%H%M%S%fZ')}-{uuid4().hex}"
        output = stage_output(lmstudio_config, out_dir)
        output.mkdir(parents=True, exist_ok=True)
        pipeline = lmstudio_pipeline.load("generate")
        client, model = lmstudio_pipeline.make_client_and_model(
            pipeline, str(lmstudio_config["api_url"]), lmstudio_config)
        chapters: dict[str, Any] = {}
        names = {entity["global_id"]: entity["canonical_name"]
                 for entity in consolidated_references.get("entities", [])}
        kinds = {entity["global_id"]: entity["entity_type"]
                 for entity in consolidated_references.get("entities", [])}
        diagnostics: list[dict[str, Any]] = []
        with client:
            for chapter_id, timeline, sequence_ids, ordered in progress.steps(tasks):
                planned: list[dict[str, Any]] = []
                previous = None
                for sequence in ordered:
                    lmstudio_pipeline.comfy_interrupt_check()
                    seq_id = sequence["sequence"]
                    approved, location_ids = location_candidates(consolidated_references, chapter_id, seq_id)
                    schema = deepcopy(_SCHEMA)
                    schema["schema"]["properties"]["location_id"]["enum"] = ["", *location_ids]
                    request = {
                        "target_sequence": seq_id,
                        "chapter_id": chapter_id,
                        "whole_chapter_timeline": ordered,
                        "entity_registry": consolidated_references.get("entities", []),
                        "approved_visible_location_ids": approved,
                        "chapter_references": timeline.get("references", {}),
                        "visual_designs": {k: v for k, v in consolidated_references.get("visual_designs", {}).items()
                                           if k != 'character_profiles'},
                        "previous_final_state": previous["final_entities"] if previous else [],
                        "previous_camera": previous["camera"] if previous else {},
                    }
                    answer = None
                    for attempt in range(3):
                        try:
                            answer = chat_json(client, model, _SYSTEM,
                                               json.dumps(request, ensure_ascii=False),
                                               schema, float(temperature), int(max_tokens))
                        except (StructuredOutputError, APIConnectionError, InternalServerError, RateLimitError,
                                ReadError, RemoteProtocolError, ConnectionError, TimeoutError) as error:
                            lmstudio_pipeline.comfy_interrupt_check()
                            diagnostics.append({"chapter": chapter_id, "sequence": seq_id, "stage": "spatial_advice",
                                                "status": "incomplete", "reason": type(error).__name__,
                                                "message": "Spatial advice could not be completed after a model request failure."})
                            answer = None
                            break
                        try:
                            _verify(answer, seq_id, sequence_ids)
                            if answer["location_id"] not in schema["schema"]["properties"]["location_id"]["enum"]:
                                raise ValueError("Use an allowed consolidated location_id for this sequence.")
                            if any(entity["entity_id"] in timelines
                                   for entity in answer["initial_entities"] + answer["final_entities"]):
                                raise ValueError("Chapter IDs cannot be used as spatial entity IDs.")
                            if any(entity["kind"] != kinds.get(entity["entity_id"], entity["kind"])
                                   for entity in answer["initial_entities"] + answer["final_entities"]):
                                raise ValueError("Use the registry's kind for each matched entity.")
                        except ValueError as error:
                            if attempt == 2:
                                diagnostics.append({"chapter": chapter_id, "sequence": seq_id, "stage": "spatial_validation",
                                                    "status": "incomplete", "reason": "invalid_advice",
                                                    "message": "Spatial advice failed validation after bounded corrections."})
                                answer = None
                                break
                            request["correction_required"] = str(error)
                        else:
                            break
                    if answer is None:
                        previous = None
                        continue
                    if answer["warnings"]:
                        diagnostics.append({"chapter": chapter_id, "sequence": seq_id, "stage": "spatial_review",
                                            "status": "incomplete", "reason": "model_warning",
                                            "message": "The model reported unresolved spatial evidence or contradictions.",
                                            "warnings": answer["warnings"]})
                    if not answer["location_id"] or len(approved) > 1:
                        diagnostics.append({"chapter": chapter_id, "sequence": seq_id, "stage": "location_identity",
                                            "status": "incomplete", "reason": "location_ambiguity",
                                            "message": "The available scene evidence does not establish one unambiguous current location."})
                    elif answer["location_id"] not in approved:
                        diagnostics.append({"chapter": chapter_id, "sequence": seq_id, "stage": "location_identity",
                                            "status": "incomplete", "reason": "location_not_scene_approved",
                                            "location_id": answer["location_id"],
                                            "message": "The selected chapter location has no approved visible occurrence in this sequence. "
                                                       "Review the source evidence before relying on this location."})
                    for entity in answer["initial_entities"] + answer["final_entities"]:
                        entity["canonical_name"] = names.get(entity["entity_id"], "")
                    previous = {
                        "sequence": seq_id,
                        "location_id": answer["location_id"],
                        "location_layout": answer["location_layout"],
                        "camera": {key: answer[key] for key in
                                   ("camera_position", "camera_direction", "camera_movement", "camera_axis")},
                        "initial_entities": answer["initial_entities"],
                        "final_entities": answer["final_entities"],
                        "justified_changes": answer["justified_changes"],
                    }
                    planned.append(previous)
                chapters[chapter_id] = {"sequences": planned}
        payload = {
            "$schema": "spatial_continuity.schema.json",
            "schema_version": "minimax-spatial-continuity.v3",
            "source_digest": consolidated_references.get("source_digest", ""),
            "staging_fingerprint": staging_fingerprint(consolidated_references),
            "chapters": chapters,
        }
        if not any(chapter["sequences"] for chapter in chapters.values()):
            failure_path = output / f"spatial_continuity.failure.{attempt_id}.diagnostics.json"
            util.save_json(failure_path, {"attempt_started_at": started.isoformat(),
                                         "attempt_finished_at": datetime.now(timezone.utc).isoformat(),
                                         "status": "incomplete", "main_output": None, "checks": diagnostics})
            raise ValueError(f"Spatial Continuity produced no valid advice; see {failure_path}.")
        validate_plan(payload, consolidated_references)
        util.save_json(output / "spatial_continuity.diagnostics.json", {
            "attempt_started_at": started.isoformat(), "attempt_finished_at": datetime.now(timezone.utc).isoformat(),
            "checks": diagnostics})
        export_schema(output, "spatial_continuity")
        util.save_json(output / "spatial_continuity.json", payload)
        rendered = json.dumps(payload, ensure_ascii=False, indent=2)
        count = sum(len(c["sequences"]) for c in chapters.values())
        summary = f"Spatial continuity: {len(chapters)} chapters, {count} sequences; saved to {output / 'spatial_continuity.json'}"
        return {"ui": {"text": [summary]}, "result": (payload, rendered, summary)}
