from tests.neutral_reference_helpers import entity as neutral_entity
from tests.cinematic_generation_helpers import chapter_input
"""Offline coverage for queued runs, editable designs and copy-paste exports."""
import copy
from contextlib import nullcontext
from datetime import datetime
import json
import math
from types import SimpleNamespace

import pytest

from minimax_h3_novel_pipeline.core import continuity_issues, image_prompt_export, lmstudio_json, lmstudio_pipeline, path_access, prompt_cache, reference_requests, run_output, util, visual_designs
from minimax_h3_novel_pipeline.nodes.consolidate_references import ConsolidateReferencesNode
from minimax_h3_novel_pipeline.nodes.generate_h3_prompts import GenerateH3PromptsNode
from minimax_h3_novel_pipeline.nodes.lmstudio_config import LMStudioConfigurationNode
from minimax_h3_novel_pipeline.nodes.load_consolidated_references import LoadConsolidatedReferencesNode


@pytest.fixture
def output_root(tmp_path, monkeypatch):
    root = tmp_path / "output"
    root.mkdir()
    monkeypatch.setattr(path_access, "storage_root", lambda kind: root)
    monkeypatch.setattr(run_output, "storage_root", lambda kind: root)
    monkeypatch.setattr(run_output, "execution_id", lambda: "queue-one")
    return root


def entity(kind="character", gid="CHAR_001"):
    return neutral_entity({"global_id": gid, "entity_type": kind, "canonical_name": "Aster",
            "stable_visual_description": "A silver silhouette.", "distinguishing_features": ["A star marking."],
            "importance": "major", "reference_priority": "optional", "chapters_seen": ["chapter"],
            "timeline": {}, "source_entities": [], "speaks": False})



def character_with_wardrobe():
    item = entity()
    for state in item["visual_reference"]["scenes"]["chapter"].values():
        state["traits"] = [{"attribute": "wardrobe_coat", "description": "A gray wool coat.",
                           "scope": "scene", "evidence": "A gray wool coat."}]
    return item


def options():
    return SimpleNamespace(max_character_base_views=4, max_location_base_views=3, max_object_base_views=2,
                           asset_batch_size=4,
                           temperature=0.12, max_tokens=2500, image_style="realistic photographic")


@pytest.mark.parametrize("allow_correction", [True, False])
def test_location_prompts_review_scene_staging_and_include_approved_landmarks(monkeypatch, allow_correction):
    step = lmstudio_pipeline.load("consolidate")
    scenery = "Des parois rocheuses verticales."
    markings = "Des rangées parallèles de caractères."
    framing = "Vue frontale de la paroi et de la dalle de pierre intégrée, gravée de rangées parallèles de caractères."
    wall = neutral_entity({"global_id": "LOC_001", "canonical_name": "paroi", "entity_type": "location",
                           "stable_visual_description": scenery}, sequences=(1, 2))
    slab = neutral_entity({"global_id": "LOC_002", "canonical_name": "dalle", "entity_type": "location",
                           "stable_visual_description": markings}, sequences=(1, 2))
    slab_states = slab["visual_reference"]["scenes"]["chapter"]
    slab_states["1"]["traits"] = [{"attribute": "condition", "description": "Un éclat récent.",
                                  "scope": "scene", "evidence": "Un éclat récent."}]
    character = entity()
    args = options()
    args.max_attempts = 3 if allow_correction else 1
    args.reference_diagnostics = []
    args.visual_designs = {"LOC_002": {"exclude_image": True}, "CHAR_001": {"exclude_image": True}}
    args.temporal_context_by_chapter = {"chapter": {"sequences": [
        {"sequence": i, "adaptation": {"initialState": "La dalle de pierre est intégrée à la paroi.",
                                        "event": "Aster grimpe vers la dalle."}} for i in (1, 2)
    ]}}
    plans, reviews = [], []

    def chat(client, model, system, user, schema, *unused):
        assert schema["strict"] is True
        data, end = json.JSONDecoder().raw_decode(user)
        if schema == step.LOCATION_VIEW_SCHEMA:
            first, second = [row["landmark_candidates"] for row in data["scenes"]]
            assert [row["entity_id"] for row in first] == [slab["global_id"]]
            assert first[0]["appearance_passages"][0] == second[0]["appearance_passages"][0]
            if not plans:
                # A local condition cannot be cited in a view shared with another scene.
                cited = first[0]["appearance_passages"][1]["id"] if allow_correction else first[0]["appearance_passages"][0]["id"]
                text = "Vue sur la dalle et Aster en train de grimper."
            elif len(plans) == 1:
                assert "available in all scenes" in user[end:]
                cited = first[0]["appearance_passages"][0]["id"]
                text = "Vue sur la dalle et Aster en train de grimper."
            else:
                assert "staging" in user[end:]
                cited = first[0]["appearance_passages"][0]["id"]
                text = framing
            plans.append(text)
            return {"views": [{"view_type": "wide_establishing", "camera_axis": "Face à la paroi",
                    "framing": text, "landmark_passage_ids": [data["appearance_passages"][0]["id"], cited],
                    "scene_ids": [1, 2]}]}
        if schema == step.LOCATION_VIEW_REVIEW_SCHEMA:
            text = data["views"][0]["framing"]
            reviews.append(text)
            return {"checks": [{"view_type": "wide_establishing", "issues": ["staging"] if "Aster" in text else []}]}
        assert schema == step.APPEARANCE_SCHEMA
        assert "Aster" not in user
        return {"appearance": scenery}

    monkeypatch.setattr(step, "chat_json", chat)
    specs = step.build_picture_specs([wall, slab, character], args, model="mock")
    asset, = step.generate_picture_assets(None, "mock", specs, args)
    check, = args.reference_diagnostics
    assert asset["scene_bindings"] == {"chapter": [1, 2]}
    assert "Aster" not in asset["generation_prompt"]
    assert "grimper" not in asset["generation_prompt"]
    assert scenery in asset["generation_prompt"]
    if allow_correction:
        assert reviews == plans[1:]
        assert "rangées parallèles de caractères" in asset["generation_prompt"]
        assert check["status"] == "passed"
        assert check["landmark_evidence"][1] == {"entity_id": "LOC_002", "text": markings}
    else:
        assert reviews == plans
        assert "dalle" not in asset["generation_prompt"]
        assert check["status"] == "incomplete"
        assert check["view_issues"] == {"wide_establishing": ["staging"]}


def node_defaults(cls):
    result = {}
    for section in ("required", "optional"):
        for name, spec in cls.INPUT_TYPES().get(section, {}).items():
            if len(spec) > 1 and "default" in spec[1]:
                result[name] = spec[1]["default"]
    return result


def design_checks(user, verdict="compatible_addition", reason="Compatible with source."):
    return {"checks": [{"trait": trait, "verdict": verdict, "reason": reason}
                       for trait in json.loads(user)["added_details"]]}


@pytest.mark.parametrize("model", ["qwen", "mistral"])
def test_consolidation_preserves_french_briefs_and_audio_language_context(monkeypatch, tmp_path, model):
    step = lmstudio_pipeline.load("consolidate")
    item = entity()
    item.update(canonical_name="Éloïse", stable_visual_description="Cheveux noirs et yeux verts.",
                distinguishing_features=[], speaks=True, voice_description="",
                reference_priority="recommended")
    args = options()
    args.max_character_base_views = 1
    args.audio_threshold = "recommended"
    source = item["stable_visual_description"]
    brief = "Une référence claire et réutilisable."
    instruction = "Éclairage doux sur fond uni."
    seen = set()

    def chat(client, selected_model, system, user, schema, temperature, max_tokens):
        assert selected_model == model
        policy = " ".join(system.lower().split())
        assert "source language" in policy
        assert "not translate into english" in policy
        data = json.loads(user)
        seen.add(schema["name"])
        if schema["name"] == "reference_appearance":
            assert data.get("stable_visual_description", data.get("appearance")) == source
            return {"appearance": source}
        if schema["name"] == "audio_asset_briefs_v2":
            assert data[0]["voice_description"] == ""
            assert data[0]["stable_visual_description"] == source
        else:
            assert data[0]["appearance"] == source
        return {"assets": [{"asset_id": spec["asset_id"], "description": brief,
                            "generation_prompt": instruction} for spec in data]}

    monkeypatch.setattr(step, "chat_json", chat)
    pictures = step.generate_picture_assets(None, model, step.build_picture_specs([item], args), args)
    audio = step.generate_audio_assets(None, model, step.build_audio_specs([item], args), args)
    assert seen == {"reference_appearance", "picture_asset_briefs_v2", "audio_asset_briefs_v2"}
    assert source in pictures[0]["generation_prompt"]
    for asset in pictures + audio:
        assert asset["description"] == brief
        assert instruction in asset["generation_prompt"]
    output = tmp_path / "reference_asset_prompts.txt"
    step.write_asset_prompts(output, pictures, audio)
    saved = output.read_text(encoding="utf-8")
    assert source in saved and brief in saved and "Éloïse" in saved


def test_all_consolidation_prompts_request_source_language():
    step = lmstudio_pipeline.load("consolidate")
    for system in (step.RECONCILE_SYSTEM, step.AUDIT_SYSTEM, step.APPEARANCE_SYSTEM,
                   step.FACIAL_APPEARANCE_SYSTEM, step.VIEW_APPEARANCE_SYSTEM,
                   step.PICTURE_BRIEF_SYSTEM, step.AUDIO_BRIEF_SYSTEM,
                   visual_designs.DESIGN_SYSTEM):
        policy = " ".join(system.lower().split())
        assert "source language" in policy
        assert "not translate into english" in policy
        assert "json keys" in policy
    assert "technical reasons in English" in visual_designs.CONFLICT_SYSTEM


def test_runs_share_queue_and_advance_on_collision(output_root, monkeypatch):
    class Clock:
        @staticmethod
        def now():
            return datetime(2026, 9, 11, 15, 30, 42)

    monkeypatch.setattr(run_output, "datetime", Clock)
    first = run_output.reserve_run()
    assert first == "20260911153042"
    assert run_output.reserve_run() == first
    monkeypatch.setattr(run_output, "execution_id", lambda: "queue-two")
    assert run_output.reserve_run() == "20260911153043"
    assert (output_root / first).is_dir()
    assert math.isnan(LMStudioConfigurationNode.IS_CHANGED())


def test_configuration_nodes_share_run_and_repeat_queues(output_root, monkeypatch):
    from minimax_h3_novel_pipeline.core import lmstudio_settings
    monkeypatch.setattr(lmstudio_settings, "get_api_key", lambda api_url=None: "test-secret")
    monkeypatch.setattr(lmstudio_settings, "validate_api_url", lambda url: url)
    monkeypatch.setattr(lmstudio_settings, "_lmstudio_model", "qwen3.5-test")
    first, _ = LMStudioConfigurationNode().run()
    other, _ = LMStudioConfigurationNode().run()
    assert first["run_folder"] == other["run_folder"]
    monkeypatch.setattr(run_output, "execution_id", lambda: "next-queue")
    second, _ = LMStudioConfigurationNode().run()
    assert first["run_folder"] != second["run_folder"]
    assert "test-secret" not in json.dumps(first)


def test_stage_paths_require_current_config_and_relative_subfolder(output_root):
    config = {"run_folder": run_output.reserve_run()}
    target = output_root / config["run_folder"] / "references"
    assert run_output.stage_output(config, "references") == target
    for value in (str(output_root / "references"), str(output_root / "20250101010101" / "references"), "../escape", str(output_root.parent / "outside"), "C:escape", "references/file:stream"):
        with pytest.raises(ValueError):
            run_output.stage_output(config, value)
    for invalid in ({}, {"run_folder": "../bad"}):
        with pytest.raises(ValueError):
            run_output.stage_output(invalid, "references")
        assert "run_folder" not in invalid or invalid["run_folder"] == "../bad"


@pytest.mark.parametrize("kind,gid,expected", [
    ("character", "CHAR_001", ["face_front", "full_body_front", "three_quarter", "back_view"]),
    ("location", "LOC_001", ["wide_establishing"]),
    ("object", "OBJ_001", ["front_view", "detail_closeup"]),
])
def test_all_entity_coverage_prioritizes_core_views(kind, gid, expected):
    step = lmstudio_pipeline.load("consolidate")
    item = entity(kind, gid)
    item["reference_view_hints"] = step.ALLOWED_VIEWS[kind]
    args = options()
    specs = step.build_picture_specs([item], args)
    assert [spec["view_type"] for spec in specs] == expected


def test_prompts_repeat_stable_identity_design_style_without_temporal_state(monkeypatch):
    step = lmstudio_pipeline.load("consolidate")
    item = entity()
    args = options()
    args.image_style = "watercolor"
    args.visual_designs = {"CHAR_001": {"added_details": {"hair": "Short copper hair."}}}
    seen_temperatures = []

    def chat(client, model, system, user, schema, temperature, max_tokens):
        if system == step.FACIAL_APPEARANCE_SYSTEM:
            return {"appearance": "Short copper hair."}
        if schema["name"] == "reference_appearance":
            state = json.loads(user)["chapter_visual_state"]
            return {"appearance": "A silver silhouette. A star marking. Short copper hair." + (" " + state if state else "")}
        seen_temperatures.append(temperature)
        return {"assets": [{"asset_id": s["asset_id"], "description": "A clear reference.",
                            "generation_prompt": "Soft even lighting, plain background."} for s in json.loads(user)]}

    monkeypatch.setattr(step, "chat_json", chat)
    assets = step.generate_picture_assets(None, "qwen", step.build_picture_specs([item], args), args)
    assert len(assets) == 4
    assert seen_temperatures == [args.temperature]
    for asset in assets:
        prompt = asset["generation_prompt"]
        facial = asset["view_type"] in step.FACIAL_VIEWS
        assert all(text in prompt for text in ("Aster", "Short copper hair.", "watercolor"))
        assert ("A silver silhouette." in prompt) == (not facial)
        assert step.VIEW_FRAMING[asset["view_type"]] in prompt
        assert ("Wearing a red coat." in prompt) == (asset["variant"] == "chapter" and not facial)
        assert "<Picture" not in prompt


@pytest.mark.parametrize("bad", [
    [],
    [{"asset_id": "a", "description": "d", "generation_prompt": "p"}] * 2,
    [{"asset_id": "unknown", "description": "d", "generation_prompt": "p"}],
    [{"asset_id": "a", "description": "d", "generation_prompt": "  "}],
])
def test_invalid_asset_batches_retry_then_succeed(monkeypatch, bad):
    step = lmstudio_pipeline.load("consolidate")
    args = options()
    args.max_character_base_views = 1
    specs = step.build_picture_specs([entity()], args)
    specs[0]["asset_id"] = "a"
    responses = iter([{"assets": bad}, {"assets": [{"asset_id": "a", "description": "d", "generation_prompt": "Even light."}]}])
    calls = []

    def chat(*args):
        if args[4]["name"] == "reference_appearance":
            return {"appearance": "A silver silhouette with a star marking."}
        calls.append(args)
        return next(responses)

    monkeypatch.setattr(step, "chat_json", chat)
    monkeypatch.setattr(lmstudio_json, "QWEN35_LENGTH_RETRIES", 1)
    assert len(step.generate_picture_assets(None, "qwen", specs, args)) == 1
    assert len(calls) == 2


def test_noisy_source_is_normalized_once_and_exported_without_reappending(output_root, monkeypatch):
    step = lmstudio_pipeline.load("consolidate")
    item = entity()
    item["canonical_name"] = "Henry Jones Jr."
    item["stable_visual_description"] = (
        "Yeux noisette, cicatrice sur le menton. Carries a backpack with a side pocket. "
        "Suspended by a rope around chest and armpits."
    )
    item["distinguishing_features"] = [
        "Yeux noisette", "Cicatrice sur le menton", "Carries a backpack with a side pocket",
        "Holds torch between teeth during fall", "Étudiant en linguistique",
    ]
    original = copy.deepcopy(item)
    args = options()
    args.visual_designs = {"CHAR_001": {"added_details": {"default_outfit": "A dark robe.",
                                                         "hair": "Dark brown hair."}}}
    appearance_calls = []
    base = "Hazel eyes, a scar on the chin and dark brown hair. A backpack with a side pocket. A dark robe."
    variant = base.replace("A dark robe.", "A red coat.")

    def chat(client, model, system, user, schema, *unused):
        data = json.loads(user)
        if system == step.FACIAL_APPEARANCE_SYSTEM:
            assert data["appearance"] in (base, variant)
            return {"appearance": "Hazel eyes, a scar on the chin and dark brown hair."}
        if system == step.VIEW_APPEARANCE_SYSTEM:
            return {"appearance": "Dark brown hair. A backpack with a side pocket. A dark robe."}
        if schema["name"] == "reference_appearance":
            appearance_calls.append(data)
            return {"appearance": variant if data["chapter_visual_state"] else base}
        assert all("stable_visual_description" not in spec for spec in data)
        return {"assets": [{"asset_id": spec["asset_id"], "description": "A clear reference.",
                            "generation_prompt": "Soft even lighting against a plain background."} for spec in data]}

    monkeypatch.setattr(step, "chat_json", chat)
    assets = step.generate_picture_assets(None, "qwen", step.build_picture_specs([item], args), args)
    assert len(appearance_calls) == 1  # All base views share stable appearance only.
    assert appearance_calls[0]["distinguishing_features"] == item["distinguishing_features"]
    assert appearance_calls[0]["added_details"] == args.visual_designs["CHAR_001"]["added_details"]
    assert item == original
    for asset in assets:
        prompt = asset["generation_prompt"]
        assert prompt.count("Hazel eyes") == (0 if asset["view_type"] == "back_view" else 1)
        facial = asset["view_type"] in step.FACIAL_VIEWS
        assert prompt.count("side pocket") == (0 if facial else 1)
        assert prompt.count("Henry Jones Jr.") == 1
        assert "Jr.." not in prompt
        assert "Yeux" not in prompt and "Étudiant" not in prompt and "torch" not in prompt
        assert "Base visual design:" not in prompt
        assert ("A dark robe." in prompt) == (asset["variant"] == "base" and not facial)
        assert ("A red coat." in prompt) == (asset["variant"] == "chapter" and not facial)
    records, _ = image_prompt_export.export_image_prompts(
        {"entities": [item], "picture_assets": assets}, output_root / "image_prompts",
    )
    assert [p["generation_prompt"] for p in records[0]["prompts"]] == [a["generation_prompt"] for a in assets]
    saved = json.loads((output_root / "image_prompts/image_prompts.json").read_text(encoding="utf-8"))
    assert saved["entities"] == records
    exported = (output_root / "image_prompts" / records[0]["text_file"]).read_text(encoding="utf-8")
    assert "COPY-PASTE PROMPT:\n" + assets[0]["generation_prompt"] in exported


@pytest.mark.parametrize("appearance", ["", "x" * 12001, "<Picture 1>",
                                         "Hazel eyes and brown hair. HAZEL EYES AND BROWN HAIR!"])
def test_invalid_normalized_appearance_retries(monkeypatch, appearance):
    step = lmstudio_pipeline.load("consolidate")
    monkeypatch.setattr(lmstudio_json, "QWEN35_LENGTH_RETRIES", 1)
    responses = iter([{"appearance": appearance}, {"appearance": "A silver silhouette with a star marking."}])
    calls = []

    def chat(*args):
        calls.append(args)
        return next(responses)

    monkeypatch.setattr(step, "chat_json", chat)
    specs = step.build_picture_specs([entity()], options())
    normalized = step.prepare_picture_appearances(None, "qwen", specs, options())
    assert normalized == {("CHAR_001", "base"): "A silver silhouette with a star marking."}
    assert len(calls) == 2
    assert "Previous response was invalid" in calls[1][3]


def test_facial_crops_use_filtered_identity_for_composition_and_export(output_root, monkeypatch):
    step = lmstudio_pipeline.load("consolidate")
    args = options()
    specs = step.build_picture_specs([entity()], args)
    template = specs[0]
    for view in ("profile", "expression_closeup"):
        specs.append({**template, "asset_id": "PIC_CHAR_001_" + view.upper(), "view_type": view})
    specs.append({**template, "asset_id": "PIC_CHAR_001_CHAPTER_FACE_FRONT", "variant": "chapter",
                  "chapter_visual_state": "A fresh cut on the left cheek. Mud on the boots."})
    face = "A young adult with hazel eyes, dark brown hair and a strong jawline."
    body = face + " Lean forearms, cargo pants, hiking boots, backpack, hammer, pickaxe and torch holder."
    cut = " A fresh cut on the left cheek."
    projected = []

    def chat(client, model, system, user, schema, *unused):
        data = json.loads(user)
        if system == step.FACIAL_APPEARANCE_SYSTEM:
            projected.append(data)
            assert data["appearance"].startswith(face)
            return {"appearance": face + (cut if data["variant"] == "chapter" else "")}
        if schema["name"] == "reference_appearance":
            return {"appearance": body + (cut if data["chapter_visual_state"] else "")}
        for spec in data:
            if spec["view_type"] in step.FACIAL_VIEWS:
                assert spec["appearance"] == face + (cut if spec["variant"] == "chapter" else "")
                assert "added_details" not in spec
            else:
                assert spec["appearance"] == body
        return {"assets": [{"asset_id": spec["asset_id"], "description": "Identity reference.",
                            "generation_prompt": "Plain background and soft even light."} for spec in data]}

    monkeypatch.setattr(step, "chat_json", chat)
    assets = step.generate_picture_assets(None, "qwen", specs, args)
    assert len(projected) == 2  # One facial projection per state, shared across facial views.
    for asset in assets:
        prompt = asset["generation_prompt"]
        assert prompt.startswith(step.VIEW_FRAMING[asset["view_type"]])
        assert face in prompt
        if asset["view_type"] in step.FACIAL_VIEWS:
            assert all(word not in prompt for word in (
                "forearms", "cargo pants", "boots", "backpack", "hammer", "pickaxe", "torch holder",
            ))
            assert (cut in prompt) == (asset["variant"] == "chapter")
        else:
            assert body in prompt
    records, _ = image_prompt_export.export_image_prompts(
        {"entities": [entity()], "picture_assets": assets}, output_root / "image_prompts",
    )
    assert [p["generation_prompt"] for p in records[0]["prompts"]] == [a["generation_prompt"] for a in assets]


@pytest.mark.parametrize("invalid", ["", "x" * 12001, "<Picture 1>"])
def test_facial_projection_retries_invalid_results(monkeypatch, invalid):
    step = lmstudio_pipeline.load("consolidate")
    monkeypatch.setattr(lmstudio_json, "QWEN35_LENGTH_RETRIES", 1)
    specs = step.build_picture_specs([entity()], options())[:1]
    replies = iter([{"appearance": invalid}, {"appearance": "Hazel eyes."}])
    calls = []

    def chat(*args):
        calls.append(args)
        return next(replies)

    monkeypatch.setattr(step, "chat_json", chat)
    result = step.picture_view_appearances(None, "qwen", specs, options(),
                                           {("CHAR_001", "base"): "Hazel eyes. A backpack."})
    assert result == {specs[0]["asset_id"]: "Hazel eyes."}
    assert len(calls) == 2
    assert "Previous response was invalid" in calls[1][3]


@pytest.mark.parametrize("kind, view, wide, canonical, cropped", [
    ("character", "back_view", "full_body_front",
     "Hazel eyes. Blue coat with a chest badge. Black backpack.", "Blue coat. Black backpack."),
    ("character", "costume_detail", "three_quarter",
     "Hazel eyes. Blue wool coat with brass buttons. Brown boots.", "Blue wool with brass buttons."),
    ("location", "key_detail", "wide_establishing",
     "A courtyard with a carved oak gate and a distant tower.", "Carved oak gate."),
    ("location", "interior_zone", "secondary_angle",
     "Red stone facade. A hall with oak benches.", "A hall with oak benches."),
    ("location", "exterior_approach", "reverse_angle",
     "Red stone facade and gravel path. Enclosed hall with oak benches.", "Red stone facade and gravel path."),
    ("object", "detail_closeup", "hero_three_quarter",
     "A long steel sword with a star engraved on its brass pommel.", "A star engraved on a brass pommel."),
])
def test_view_scope_filters_composition_and_final_prompt(monkeypatch, kind, view, wide, canonical, cropped):
    step = lmstudio_pipeline.load("consolidate")
    args = options()
    template = step.build_picture_specs([entity(kind)], args)[0]
    specs = [{**template, "asset_id": "crop", "view_type": view},
             {**template, "asset_id": "wide", "view_type": wide}]
    projection_calls = []

    def chat(client, model, system, user, schema, *unused):
        data = json.loads(user)
        if system == step.VIEW_APPEARANCE_SYSTEM:
            projection_calls.append(data)
            assert data["appearance"] == canonical
            assert data["view_type"] == view
            assert data["view_scope"] == step.VIEW_APPEARANCE_RULES[view]
            return {"appearance": cropped}
        if schema["name"] == "reference_appearance":
            return {"appearance": canonical}
        assert kind != "location"
        assert {item["asset_id"]: item["appearance"] for item in data} == {"crop": cropped, "wide": canonical}
        return {"assets": [{"asset_id": item["asset_id"], "description": "Reference.",
                            "generation_prompt": "Soft even light."} for item in data]}

    monkeypatch.setattr(step, "chat_json", chat)
    assets = step.generate_picture_assets(None, "qwen", specs, args)
    assert len(projection_calls) == 1
    assert cropped in assets[0]["generation_prompt"]
    assert canonical not in assets[0]["generation_prompt"]
    assert canonical in assets[1]["generation_prompt"]
    assert [asset["asset_id"] for asset in assets] == ["crop", "wide"]


def test_view_projection_keeps_entity_state_and_detail_separate(monkeypatch):
    step = lmstudio_pipeline.load("consolidate")
    template = step.build_picture_specs([entity()], options())[0]
    specs = [
        {**template, "asset_id": "changed", "variant": "chapter", "view_type": "costume_detail",
         "chapter_visual_state": "The blue collar is now red."},
        {**template, "asset_id": "base", "view_type": "costume_detail"},
        {**template, "asset_id": "other", "linked_global_id": "CHAR_002", "view_type": "costume_detail"},
        {**template, "asset_id": "rear", "view_type": "back_view"},
    ]
    appearances = {("CHAR_001", "base"): "Blue collar and black boots.",
                   ("CHAR_001", "chapter"): "Red collar and black boots.",
                   ("CHAR_002", "base"): "Gold cuffs."}
    responses = iter(["Blue collar.", "Gold cuffs.", "Black boots.", "Red collar."])

    def chat(client, model, system, user, schema, *unused):
        data = json.loads(user)
        if data["variant"] == "chapter":
            assert data["base_view_appearance"] == "Blue collar."
            assert data["appearance"] == appearances[("CHAR_001", "chapter")]
        else:
            assert "base_view_appearance" not in data
        return {"appearance": next(responses)}

    monkeypatch.setattr(step, "chat_json", chat)
    assert step.picture_view_appearances(None, "qwen", specs, options(), appearances) == {
        "base": "Blue collar.", "other": "Gold cuffs.", "rear": "Black boots.", "changed": "Red collar.",
    }


@pytest.mark.parametrize("response", [{}, {"appearance": None}, {"appearance": "   "},
                                      {"appearance": "x" * 12001}])
def test_exhausted_appearance_retries_warn_and_continue(monkeypatch, caplog, response):
    step = lmstudio_pipeline.load("consolidate")
    args = options()
    args.max_attempts = 2
    calls = []

    def chat(*request):
        calls.append(request)
        assert request[4]["schema"]["properties"]["appearance"]["minLength"] == 1
        return response

    monkeypatch.setattr(step, "chat_json", chat)
    specs = step.build_picture_specs([entity()], args)
    appearances = step.prepare_picture_appearances(None, "qwen", specs, args)
    assert appearances == {("CHAR_001", "base"): "Appearance unspecified."}
    assert len(calls) == 2
    assert "Return a nonblank appearance string" in calls[1][3]
    assert "entity=CHAR_001, variant=base" in caplog.text
    assert "appearance type=" in caplog.text and "length=" in caplog.text
    views = step.picture_view_appearances(None, "qwen", specs, args, appearances)
    assert set(views) == {spec["asset_id"] for spec in specs}
    assert set(views.values()) == {"Appearance unspecified."}
    assert "view=facial" in caplog.text


@pytest.mark.parametrize("error", [RuntimeError("connection failed"), KeyboardInterrupt()])
def test_appearance_fallback_does_not_swallow_execution_errors(monkeypatch, error):
    step = lmstudio_pipeline.load("consolidate")

    def chat(*request):
        raise error

    monkeypatch.setattr(step, "chat_json", chat)
    with pytest.raises(type(error)):
        step.prepare_picture_appearances(None, "qwen", step.build_picture_specs([entity()], options()), options())


def test_normalized_appearances_do_not_cross_entities(monkeypatch):
    step = lmstudio_pipeline.load("consolidate")
    args = options()
    items = [entity(), entity("object", "OBJ_001")]
    specs = step.build_picture_specs(items, args)
    replies = iter([{"appearance": "A silver character."}, {"appearance": "A golden object."}])
    monkeypatch.setattr(step, "chat_json", lambda *unused: next(replies))
    assert step.prepare_picture_appearances(None, "qwen", specs, args) == {
        ("CHAR_001", "base"): "A silver character.", ("OBJ_001", "base"): "A golden object.",
    }


@pytest.mark.parametrize("field", ["description", "generation_prompt"])
@pytest.mark.parametrize("blank", ["", "   "])
def test_audio_briefs_retry_blank_fields_with_unspecified_voice(monkeypatch, field, blank):
    step = lmstudio_pipeline.load("consolidate")
    args = options()
    args.audio_threshold = "recommended"
    character = entity(gid="CHAR_002")
    character.update(canonical_name="Doriane", speaks=True,
                     reference_priority="recommended", voice_description="")
    specs = step.build_audio_specs([character], args)
    valid = {"asset_id": "AUD_CHAR_002_VOICE",
             "description": "A reusable voice reference for Doriane; source vocal traits are unspecified.",
             "generation_prompt": "Record a neutral, consistent delivery without music or reverb."}
    calls = []

    def chat(client, model, system, user, schema, *unused):
        calls.append(user)
        assert "empty input voice_description" in system
        assert "Both text fields must be non-empty" in system
        properties = schema["schema"]["properties"]["assets"]["items"]["properties"]
        assert properties[field]["minLength"] == 1
        if len(calls) == 1:
            assert json.loads(user)[0]["voice_description"] == ""
            return {"assets": [{**valid, field: blank}]}
        assert f"AUD_CHAR_002_VOICE needs non-empty {field}" in user
        return {"assets": [valid]}

    monkeypatch.setattr(lmstudio_json, "QWEN35_LENGTH_RETRIES", 1)
    monkeypatch.setattr(step, "chat_json", chat)
    assets = step.generate_audio_assets(None, "model", specs, args)
    assert len(calls) == 2
    assert len(assets) == 1
    assert assets[0]["description"] == valid["description"]
    assert assets[0]["generation_prompt"] == valid["generation_prompt"]
    assert assets[0]["linked_global_id"] == "CHAR_002"
    assert character["voice_description"] == ""


def test_asset_retries_are_bounded_and_cancelable(monkeypatch):
    monkeypatch.setattr(lmstudio_json, "QWEN35_LENGTH_RETRIES", 1)
    calls = []
    def chat(*args):
        calls.append(1)
        return {"assets": []}
    with pytest.raises(ValueError, match="bounded retries"):
        reference_requests.validated_request(chat, None, "model", "system", [], {"name": "assets"}, options(),
                                             lambda result: reference_requests.validate_assets(result, [{"asset_id": "a"}]))
    assert len(calls) == 2
    def stop():
        raise RuntimeError("interrupted")
    monkeypatch.setattr(reference_requests, "comfy_interrupt_check", stop)
    with pytest.raises(RuntimeError, match="interrupted"):
        reference_requests.validated_request(chat, None, "model", "system", [], {"name": "assets"}, options(), lambda x: None)
    assert len(calls) == 2


@pytest.mark.parametrize("path", ["", "   "])
def test_blank_design_import_generates_new_designs(output_root, path):
    calls = []

    def chat(client, model, system, user, schema, *args):
        calls.append(schema["name"])
        return {"added_details": []}

    designs = visual_designs.prepare_designs(chat, None, "model", [character_with_wardrobe()], options(), path)
    assert calls == ["visual_design_additions"]
    assert designs["entities"][0]["added_details"] == {}


@pytest.mark.parametrize("path", ["missing/visual_designs.json", "."])
def test_unavailable_design_import_invalidates_cache_without_error(output_root, path):
    fingerprint = ConsolidateReferencesNode.IS_CHANGED(visual_designs_path=path)
    assert fingerprint != fingerprint


def test_design_import_cache_tracks_creation_edits_and_removal(output_root):
    path = output_root / "visual_designs.json"
    def fingerprint():
        return ConsolidateReferencesNode.IS_CHANGED(visual_designs_path="visual_designs.json")
    missing = fingerprint()
    assert missing != missing
    path.write_text('{"entities": []}', encoding="utf-8")
    first = fingerprint()
    assert first == fingerprint()
    path.write_text('{"entities": [{}]}', encoding="utf-8")
    assert first != fingerprint()
    path.unlink()
    removed = fingerprint()
    assert removed != removed
    assert ConsolidateReferencesNode.IS_CHANGED(visual_designs_path="") == ""


@pytest.mark.parametrize("path", ["missing/visual_designs.json", "."])
def test_invalid_design_import_fails_before_model_work(output_root, monkeypatch, path):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid import must fail before loading the pipeline or calling LM Studio")

    monkeypatch.setattr(lmstudio_pipeline, "load", unexpected)
    monkeypatch.setattr(lmstudio_pipeline, "make_client_and_model", unexpected)
    params = {**node_defaults(ConsolidateReferencesNode), "visual_designs_path": path}
    chapter = {"schema_version": util.CHAPTER_SCHEMA, "chapter_id": "chapter", "chapter_name": "chapter",
               "source": {}, "timeline_version": util.REFERENCE_TIMELINE_VERSION,
               "characters": [], "locations": [], "objects": [],
               "sequences": [{"sequence": 1, "source": "text", "adaptation": {
                   "initialState": "Aster waits.", "event": "Aster moves.", "endingState": "Aster stops."}}]}
    with pytest.raises(ValueError, match="Clear visual_designs_path to generate new designs"):
        ConsolidateReferencesNode().run([chapter], {}, **params)
    assert list(output_root.iterdir()) == []


def test_edit_design_then_import_reuses_additions(output_root):
    calls = []
    def chat(client, model, system, user, schema, *args):
        calls.append(schema["name"])
        if schema is visual_designs.CONFLICT_SCHEMA:
            return design_checks(user)
        return {"added_details": [{"trait": "hair", "description": "Copper hair."}]}
    item = character_with_wardrobe()
    original = copy.deepcopy(item)
    payload = visual_designs.prepare_designs(chat, None, "model", [item], options())
    assert item == original
    payload["entities"][0]["added_details"] = {"hair": "Black hair."}
    util.save_json(output_root / "visual_designs.json", payload)
    calls.clear()
    # Reworded source text on a later consolidation run must not block editing.
    item["stable_visual_description"] = "Silver silhouette."
    edited = visual_designs.prepare_designs(chat, None, "model", [item], options(), "visual_designs.json")
    assert edited["entities"][0]["added_details"] == {"hair": "Black hair."}
    assert calls == ["visual_design_conflicts"]


def test_exclude_image_round_trips_and_preserves_audio(output_root):
    step = lmstudio_pipeline.load("consolidate")
    entities = [entity(kind, gid) for kind, gid in (
        ("character", "CHAR_001"), ("location", "LOC_001"), ("object", "OBJ_001"), ("object", "OBJ_002"),
    )]
    entities[-1]["canonical_name"] = "Brass bell"
    entities[0]["speaks"] = True
    args = options()
    args.audio_threshold = "optional"
    designs = visual_designs.prepare_designs(lambda *a: {"added_details": []}, None, "mock", entities, args)
    assert all(row["exclude_image"] is False for row in designs["entities"])
    for row in designs["entities"][:3]:
        row["exclude_image"] = True
    del designs["entities"][-1]["exclude_image"]
    path = output_root / "visual_designs.json"
    util.save_json(path, designs)

    def unexpected_request(*args):
        pytest.fail("An imported image exclusion should not make an LLM request.")

    args.character_designs = {"CHAR_001": {"added_details": {}, "exclude_image": False}}
    imported = visual_designs.prepare_designs(unexpected_request, None, "mock", entities, args, path)
    args.visual_designs = {row["global_id"]: row for row in imported["entities"]}
    assert [row["exclude_image"] for row in imported["entities"]] == [True, True, True, False]
    specs = step.build_picture_specs(entities, args, model="mock")
    assert {row["linked_global_id"] for row in specs} == {"OBJ_002"}
    assert [row["linked_global_id"] for row in step.build_audio_specs(entities, args)] == ["CHAR_001"]
    row = {"catalog": [{"global_id": "LOC_001", "entity_type": "location", "presence": "visible",
                         "available_picture_views": []}]}
    assert continuity_issues.location_coverage(row, {"subjects": []})
    assert not continuity_issues.location_coverage(row, {"subjects": []}, {"LOC_001"})
    designs["entities"][0]["exclude_image"] = "true"
    util.save_json(path, designs)
    with pytest.raises(ValueError, match="exclude_image"):
        visual_designs.resolve_designs_path(path)


@pytest.mark.parametrize("change", ["id", "duplicate"])
def test_design_import_matches_names_and_rejects_duplicate_ids(output_root, change):
    item = character_with_wardrobe()
    design = {"global_id": item["global_id"], "canonical_name": item["canonical_name"],
              "entity_type": item["entity_type"], "source_facts": visual_designs.source_facts(item),
              "added_details": {"skin": "Gold instead of silver."}}
    if change == "id":
        design["global_id"] = "CHAR_999"
    util.save_json(output_root / "designs.json", {"schema_version": visual_designs.DESIGN_SCHEMA_VERSION,
                                                "image_style": "realistic photographic",
                                                "entities": [design, design] if change == "duplicate" else [design]})
    def chat(client, model, system, user, *args):
        return design_checks(user, "conflict", "color contradicts the silver source description")
    if change == "duplicate":
        with pytest.raises(ValueError, match="Duplicate"):
            visual_designs.prepare_designs(chat, None, "model", [item], options(), "designs.json")
    else:
        result = visual_designs.prepare_designs(chat, None, "model", [item], options(), "designs.json")
        design, = result["entities"]
        assert design["global_id"] == item["global_id"]
        assert design["added_details"] == {"skin": "Gold instead of silver."}


def test_export_preserves_current_registry_assets(output_root):
    registry = {"schema_version": util.REGISTRY_SCHEMA, "timeline_version": util.REFERENCE_TIMELINE_VERSION, "entities": [entity()], "picture_assets": [{
        "asset_id": "PIC_CHAR_001_FACE_FRONT", "linked_global_id": "CHAR_001", "view_type": "face_front",
        "variant": "base", "description": "portrait", "generation_prompt": "A silver figure facing forward.",
    }]}
    before = copy.deepcopy(registry)
    records, text = image_prompt_export.export_image_prompts(registry, output_root / "image_prompts")
    assert registry == before
    assert "None recorded." in text
    assert records[0]["prompts"][0]["generation_prompt"] in text
    assert (output_root / "image_prompts" / records[0]["text_file"]).is_file()
    saved = util.load_json(output_root / "image_prompts/image_prompts.json")
    assert saved["entities"] == records


def test_consolidation_loader_and_generation_export_in_new_run(output_root, monkeypatch):
    step = lmstudio_pipeline.load("consolidate")
    monkeypatch.setattr(lmstudio_pipeline, "make_client_and_model", lambda *a: (nullcontext(), "mock-qwen"))
    monkeypatch.setattr(step, "reconcile_chapter", lambda *a: [entity()])
    monkeypatch.setattr(step, "audit_registry", lambda client, model, registry, args: registry)
    def chat(client, model, system, user, schema, *args):
        if schema is visual_designs.DESIGN_SCHEMA:
            return {"added_details": [{"trait": "hair", "description": "Copper hair."},
                                      {"trait": "default_outfit", "description": "A belted wool tunic."}]}
        if schema is visual_designs.CONFLICT_SCHEMA:
            return design_checks(user)
        if schema["name"] == "reference_appearance":
            return {"appearance": "A silver silhouette with a star marking and copper hair."}
        return {"assets": [{"asset_id": s["asset_id"], "description": "Reference.",
                            "generation_prompt": "Soft light."} for s in json.loads(user)]}
    monkeypatch.setattr(step, "chat_json", chat)
    config = dict(api_url="http://127.0.0.1:1234/v1", thinking=False, qwen35_length_retries=2,
                  qwen35_top_k=20, qwen35_min_p=0, qwen35_repeat_penalty=1.05,
                  run_folder=run_output.reserve_run())
    chapter = {"schema_version": util.CHAPTER_SCHEMA, "chapter_id": "chapter", "chapter_name": "chapter",
               "source": {"file": "chapter.txt"}, "timeline_version": util.REFERENCE_TIMELINE_VERSION,
               "characters": [], "locations": [], "objects": [],
               "sequences": [{"sequence": 1, "source": "text", "adaptation": {
                   "initialState": "Aster waits.", "event": "Aster moves.", "endingState": "Aster stops."}}]}
    params = node_defaults(ConsolidateReferencesNode)
    response = ConsolidateReferencesNode().run([chapter], config, **params)
    result, summary = response["result"]
    assert response["ui"] == {"text": [summary]}
    assert ConsolidateReferencesNode.RETURN_TYPES == ("MINIMAX_REGISTRY", "STRING")
    assert ConsolidateReferencesNode.RETURN_NAMES == ("consolidated_references", "registry_summary")
    assert summary == (
        "1 chapters: 1 characters, 0 locations, 0 objects\n"
        f"{len(result['picture_assets'])} picture briefs, {len(result['audio_assets'])} audio briefs"
    )
    saved = output_root / config["run_folder"] / "references/consolidated_references.json"
    loaded, = LoadConsolidatedReferencesNode().run(str(saved))
    assert loaded == result
    assert (saved.parent / "visual_designs.json").is_file()
    assert (saved.parent / "image_prompts/characters/CHAR_001_Aster.txt").is_file()
    assert saved.parent.joinpath("reference_asset_prompts.txt").is_file()
    monkeypatch.setattr(run_output, "execution_id", lambda: "next-run")
    next_config = {**config, "run_folder": run_output.reserve_run()}
    generate = lmstudio_pipeline.load("generate")
    monkeypatch.setattr(generate, "process_chapter", lambda *a: {"chapter_id": "chapter", "outputs": []})
    monkeypatch.setattr(util, "discover_inputs", lambda paths: paths)
    response = GenerateH3PromptsNode().run(
        loaded, next_config, [chapter_input(loaded)], **node_defaults(GenerateH3PromptsNode))
    prompts, scene_text, image_text = response["result"]
    assert response["ui"] == {"text": [scene_text, image_text]}
    assert scene_text == ""
    assert "Copper hair." in image_text
    assert "A belted wool tunic." in image_text
    assert prompts["image_prompts"][0]["global_id"] == "CHAR_001"
    assert (output_root / next_config["run_folder"] / "h3_prompts/image_prompts/image_prompts.json").is_file()
    assert saved.is_file()
    assert GenerateH3PromptsNode.RETURN_TYPES == ("MINIMAX_PROMPTS", "STRING", "STRING")


def test_cache_changes_with_prompt_sampling_and_scene_settings(monkeypatch):
    args = SimpleNamespace(temperature=0.1, max_tokens=2000, max_shots=4, force=False, out_dir="old")
    first = prompt_cache.fingerprint("qwen", args, "prompt.v1")
    args.force, args.out_dir = True, "new"
    assert first == prompt_cache.fingerprint("qwen", args, "prompt.v1")
    assert first != prompt_cache.fingerprint("qwen", args, "prompt.v2")
    args.max_shots = 5
    assert first != prompt_cache.fingerprint("qwen", args, "prompt.v1")
    args.max_shots = 4
    monkeypatch.setattr(lmstudio_json, "QWEN35_TOP_K", 42)
    assert first != prompt_cache.fingerprint("qwen", args, "prompt.v1")


def test_design_verdicts_distinguish_source_facts_from_additions(output_root):
    def chat(client, model, system, user, schema, *args):
        if schema is visual_designs.DESIGN_SCHEMA:
            return {"added_details": [{"trait": "skin", "description": "A silver silhouette."},
                                      {"trait": "hair", "description": "Copper hair."}]}
        return {"checks": [{"trait": "skin", "verdict": "already_in_source", "reason": "Explicitly stated."},
                           {"trait": "hair", "verdict": "compatible_addition", "reason": "Source does not specify hair."}]}
    designs = visual_designs.prepare_designs(chat, None, "model", [character_with_wardrobe()], options())
    assert designs["entities"][0]["added_details"] == {"hair": "Copper hair."}


@pytest.mark.parametrize("invalid_details, feedback", [
    ([{"trait": "hair", "description": "é" * 181}], "'hair' description has 181 characters"),
])
def test_design_format_retry_receives_previous_details(output_root, monkeypatch, invalid_details, feedback):
    monkeypatch.setattr(lmstudio_json, "QWEN35_LENGTH_RETRIES", 1)
    requests = []
    corrected = "Curly copper hair."

    def chat(client, model, system, user, schema, *args):
        if schema is visual_designs.DESIGN_SCHEMA:
            requests.append(user)
            description = schema["schema"]["properties"]["added_details"]["items"]["properties"]["description"]
            assert description["maxLength"] == 180
            assert schema["schema"]["properties"]["added_details"]["maxItems"] == 8
            if len(requests) == 1:
                return {"added_details": copy.deepcopy(invalid_details)}
            assert feedback in user
            assert json.dumps({"added_details": invalid_details}, ensure_ascii=False) in user
            return {"added_details": [{"trait": "hair", "description": corrected}]}
        return design_checks(user)

    designs = visual_designs.prepare_designs(chat, None, "model", [character_with_wardrobe()], options())
    assert len(requests) == 2
    assert designs["entities"][0]["added_details"] == {"hair": corrected}


@pytest.mark.parametrize("duplicate_description", ["Copper hair.", "Curly hair."])
@pytest.mark.parametrize("count", [2, 9])
def test_duplicate_design_traits_keep_first_without_retry(output_root, monkeypatch, duplicate_description, count):
    monkeypatch.setattr(lmstudio_json, "QWEN35_LENGTH_RETRIES", 0)
    requests = []

    def chat(client, model, system, user, schema, *args):
        requests.append(schema["name"])
        if schema is visual_designs.DESIGN_SCHEMA:
            return {"added_details": [{"trait": "hair", "description": "Copper hair."}]
                    + [{"trait": "hair", "description": duplicate_description} for _ in range(count - 1)]
                    + [{"trait": "accessories", "description": "A brass ring."}]}
        assert json.loads(user)["added_details"] == {"hair": "Copper hair.", "accessories": "A brass ring."}
        return design_checks(user)

    designs = visual_designs.prepare_designs(chat, None, "model", [character_with_wardrobe()], options())
    assert designs["entities"][0]["added_details"] == {"hair": "Copper hair.", "accessories": "A brass ring."}
    assert requests == ["visual_design_additions", "visual_design_conflicts"]


@pytest.mark.parametrize("length", [180, 181])
def test_design_description_length_schema_and_validator_agree(output_root, monkeypatch, length):
    from jsonschema import Draft202012Validator

    monkeypatch.setattr(lmstudio_json, "QWEN35_LENGTH_RETRIES", 0)
    response = {"added_details": [{"trait": "hair", "description": "é" * length}]}
    validator = Draft202012Validator(visual_designs.DESIGN_SCHEMA["schema"])
    assert validator.is_valid(response) == (length == 180)
    requests = []

    def chat(client, model, system, user, schema, *args):
        requests.append(schema["name"])
        return response if schema is visual_designs.DESIGN_SCHEMA else design_checks(user)

    if length == 180:
        designs = visual_designs.prepare_designs(chat, None, "model", [character_with_wardrobe()], options())
        assert designs["entities"][0]["added_details"]["hair"] == "é" * length
    else:
        args = options()
        args.reference_diagnostics = []
        result = visual_designs.prepare_designs(chat, None, "model", [character_with_wardrobe()], args)
        assert result['entities'][0]['added_details'] == {}
        assert args.reference_diagnostics[0]['status'] == 'incomplete'
        assert '181 characters' in args.reference_diagnostics[0]['message']
        assert requests == ["visual_design_additions"]


def test_new_design_conflict_regenerates_within_retry_budget(output_root, monkeypatch):
    monkeypatch.setattr(lmstudio_json, "QWEN35_LENGTH_RETRIES", 1)
    generations = []
    def chat(client, model, system, user, schema, *args):
        if schema is visual_designs.DESIGN_SCHEMA:
            generations.append(1)
            return {"added_details": [{"trait": "skin", "description": "Gold." if len(generations) == 1 else "Silver."}]}
        if len(generations) == 1:
            return design_checks(user, "conflict", "Gold contradicts source silver.")
        return design_checks(user, "already_in_source", "Silver is source-supported.")
    designs = visual_designs.prepare_designs(chat, None, "model", [character_with_wardrobe()], options())
    assert len(generations) == 2
    assert designs["entities"][0]["added_details"] == {}


def test_completed_extraction_invalidates_when_prompt_changes(output_root, monkeypatch):
    from minimax_h3_novel_pipeline.core import cinematic_references as cr
    from tests.test_cinematic_references import chapter
    step = lmstudio_pipeline.load("extract")
    args = SimpleNamespace(force=False, chunk_chars=5500, temperature=0.12, max_tokens=2200)
    calls = []
    def extract(client, model, system, user, schema, *unused):
        if schema["name"] == "narrative_semantic_review":
            return {"issues": []}
        calls.append(json.loads(user))
        return {"characters": [], "locations": [], "objects": [], "chunk_summary": "A passage."}
    monkeypatch.setattr(step, "chat_json", extract)
    cr.process_chapter(chapter(), output_root, None, "qwen", args, "chapter")
    cr.process_chapter(chapter(), output_root, None, "qwen", args, "chapter")
    assert len(calls) == 3
    monkeypatch.setattr(step, "EXTRACT_SYSTEM", step.EXTRACT_SYSTEM + "\nNew extraction instruction.")
    cr.process_chapter(chapter(), output_root, None, "qwen", args, "chapter")
    assert len(calls) == 6



def test_visual_designs_receive_only_relevant_chapter_periods(output_root):
    item = character_with_wardrobe()
    item["chapters_seen"] = ["chapter"]
    args = options()
    args.temporal_context_by_chapter = {
        "chapter": {"default_temporal_context": "1925", "sequences": []},
        "other": {"default_temporal_context": "2040", "sequences": []},
    }
    def chat(client, model, system, user, schema, *unused):
        data = json.loads(user)
        assert data["temporal_context_by_chapter"] == {"chapter": args.temporal_context_by_chapter["chapter"]}
        assert "flashbacks" in system and "not source evidence" in system
        assert "default_temporal_context" not in data["source_facts"]
        return {"added_details": []}
    visual_designs.prepare_designs(chat, None, "model", [item], args)


@pytest.mark.parametrize("explicit_period", ["", "In 2040, Aster waits."])
def test_temporal_design_review_retries_anachronisms_and_preserves_source_priority(output_root, monkeypatch, explicit_period):
    monkeypatch.setattr(lmstudio_json, "QWEN35_LENGTH_RETRIES", 1)
    args = options()
    args.temporal_context_by_chapter = {
        "chapter": {"default_temporal_context": "1880", "sequences": [{"source": explicit_period}]},
    }
    generations = []
    reviews = []
    def chat(client, model, system, user, schema, *unused):
        # Semantic retries append feedback after the original JSON request.
        data, _ = json.JSONDecoder().raw_decode(user)
        assert data["temporal_context_by_chapter"] == args.temporal_context_by_chapter
        assert "flashbacks" in system
        if schema is visual_designs.DESIGN_SCHEMA:
            assert "added_details MUST fit the supplied default period" in system
            generations.append(user)
            detail = "Digital watch." if len(generations) == 1 else "Mechanical pocket watch."
            return {"added_details": [{"trait": "accessories", "description": detail}]}
        assert "introduces an anachronism" in system
        assert "never use the fallback period to reject" in system
        reviews.append(data)
        incompatible = not explicit_period and data["added_details"]["accessories"] == "Digital watch."
        return design_checks(json.dumps(data), "conflict" if incompatible else "compatible_addition",
                             "Digital watch is anachronistic in 1880." if incompatible else "Fits explicit 2040 or default 1880.")
    designs = visual_designs.prepare_designs(chat, None, "model", [character_with_wardrobe()], args)
    assert len(generations) == (1 if explicit_period else 2)
    assert len(reviews) == len(generations)
    expected = "Digital watch." if explicit_period else "Mechanical pocket watch."
    assert designs["entities"][0]["added_details"] == {"accessories": expected}
    if not explicit_period:
        assert "1880" in generations[1] and "Previous response was invalid" in generations[1]


def test_imported_design_is_rechecked_against_current_temporal_default(output_root):
    item = character_with_wardrobe()
    path = output_root / "designs.json"
    util.save_json(path, {
        "schema_version": visual_designs.DESIGN_SCHEMA_VERSION,
        "image_style": "realistic photographic",
        "entities": [{**{key: item[key] for key in ("global_id", "entity_type", "canonical_name")},
                      "source_facts": visual_designs.source_facts(item),
                      "added_details": {"accessories": "Digital watch."}}],
    })
    original = path.read_bytes()
    args = options()
    args.reference_diagnostics = []
    args.temporal_context_by_chapter = {"chapter": {"default_temporal_context": "1880", "sequences": []}}
    def chat(client, model, system, user, schema, *unused):
        assert schema is visual_designs.CONFLICT_SCHEMA
        assert json.loads(user)["temporal_context_by_chapter"] == args.temporal_context_by_chapter
        assert "BOTH generated and imported added_details" in system
        return design_checks(user, "conflict", "Digital watch is anachronistic in 1880.")
    result = visual_designs.prepare_designs(chat, None, "model", [item], args, path)
    assert result["entities"][0]["added_details"] == {"accessories": "Digital watch."}
    review, = args.reference_diagnostics
    assert review["status"] == "incomplete"
    assert "Digital watch is anachronistic in 1880." in review["message"]
    assert path.read_bytes() == original


@pytest.mark.parametrize("kind,gid,field", [
    ("character", "CHAR_001", "hair"), ("location", "LOC_001", "materials"), ("object", "OBJ_001", "materials"),
])
@pytest.mark.parametrize("choice", ["", "Manual appearance."])
def test_edited_designs_reach_reference_appearance(output_root, monkeypatch, kind, gid, field, choice):
    step = lmstudio_pipeline.load("consolidate")
    item = character_with_wardrobe() if kind == "character" else entity(kind, gid)
    args = options()
    details = {field: choice} if choice else {}
    design = {key: item[key] for key in ("global_id", "entity_type", "canonical_name")}
    design.update(source_facts=visual_designs.source_facts(item), added_details=details)
    path = output_root / "visual_designs.json"
    util.save_json(path, {"schema_version": visual_designs.DESIGN_SCHEMA_VERSION,
                         "image_style": args.image_style, "entities": [design]})
    result = visual_designs.prepare_designs(
        lambda client, model, system, user, *unused: design_checks(user), None, "mock", [item], args, path)
    assert result["entities"][0]["added_details"] == details
    args.visual_designs = {gid: result["entities"][0]}

    def appearance(client, model, system, user, schema, *unused):
        facts = json.loads(user)
        assert facts["added_details"] == details
        assert facts["stable_visual_description"] == item["stable_visual_description"]
        assert "in place of any competing" in system
        return {"appearance": choice or facts["stable_visual_description"]}

    monkeypatch.setattr(step, "chat_json", appearance)
    specs = step.build_picture_specs([item], args)
    assert {sequence for spec in specs for sequence in spec["scene_bindings"]["chapter"]} == {1, 2, 3}
    resolved = step.prepare_picture_appearances(None, "mock", specs, args)
    assert set(resolved.values()) == {choice or item["stable_visual_description"]}


def test_material_override_removes_source_material_from_normalization_and_prompt():
    step = lmstudio_pipeline.load("consolidate")
    item = entity("object", "OBJ_001")
    item.update(canonical_name="Statuette en bois", aliases=["Statuette"])
    item["visual_reference"]["common_traits"] = [
        {"attribute": "material", "description": "bois", "scope": "intrinsic"},
        {"attribute": "shape", "description": "forme triangulaire", "scope": "intrinsic"},
    ]
    args = options()
    args.visual_designs = {"OBJ_001": {"added_details": {"materials": "bronze"}}}
    spec = step.build_picture_specs([item], args)[0]
    assert spec["canonical_name"] == "Statuette en bois"
    assert spec["stable_visual_description"] == "forme triangulaire"
    prompt = step.complete_image_prompt(spec, "", "Une statuette triangulaire en bronze.")
    assert "image of Statuette." in prompt
    assert "bois" not in prompt
