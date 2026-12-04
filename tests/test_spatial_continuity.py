from tests.cinematic_generation_helpers import chapter_input, metadata_scene
"""Offline validation of the spatial continuity interface and resolver."""
import json

import pytest

from minimax_h3_novel_pipeline.nodes.spatial_continuity import SpatialContinuityNode
from minimax_h3_novel_pipeline.core import continuity_issues, pipeline_step3_generate as generate
from tests.h3_review_helpers import issue

ADAPTATION = {'initialState': 'Before', 'event': 'Action', 'endingState': 'After'}


@pytest.mark.parametrize('bad_sequence', [
    {'sequence': 1, 'source': 'Scene'},
    {'sequence': 1, 'source': None, 'adaptation': ADAPTATION},
    {'sequence': 1, 'source': 'Scene', 'adaptation': {'initialState': 'Before', 'event': '', 'endingState': 7}},
    {'sequence': 1, 'source': 'Scene', 'adaptation': {'initialState': '', 'event': ' ', 'endingState': ''}},
])
def test_spatial_preflights_every_chapter_before_client_creation(monkeypatch, bad_sequence):
    from minimax_h3_novel_pipeline.nodes import spatial_continuity as spatial
    from minimax_h3_novel_pipeline.core import util
    from unittest.mock import Mock

    registry = {'schema_version': util.REGISTRY_SCHEMA, 'timeline_version': util.REFERENCE_TIMELINE_VERSION,
                'source_digest': 'same', 'entities': [], 'chapter_timelines': {
                    'valid': {'sequences': [{'sequence': 1, 'source': 'Scene', 'adaptation': ADAPTATION}]},
                    'invalid': {'sequences': [bad_sequence]}}}
    client = Mock(side_effect=AssertionError('client must not be created'))
    monkeypatch.setattr(spatial.lmstudio_pipeline, 'make_client_and_model', client)
    with pytest.raises(ValueError, match='invalid sequence 1'):
        spatial.SpatialContinuityNode().run(registry, {'api_url': 'unused'})
    client.assert_not_called()


@pytest.mark.parametrize('bad_adaptation', [None, {'initialState': 'Before', 'event': '', 'endingState': 7}])
def test_spatial_rejects_bad_base_even_with_selected_valid_choice(monkeypatch, narrative_review, bad_adaptation):
    from minimax_h3_novel_pipeline.nodes import spatial_continuity as spatial
    from minimax_h3_novel_pipeline.core import util
    from unittest.mock import Mock

    sequence = {'sequence': 1, 'source': 'Scene'}
    if bad_adaptation is not None:
        sequence['adaptation'] = bad_adaptation
    registry = {'schema_version': util.REGISTRY_SCHEMA, 'timeline_version': util.REFERENCE_TIMELINE_VERSION,
                'source_digest': 'same', 'entities': [], 'chapter_timelines': {'chapter': {
                    'sequences': [sequence], 'narrative_review': narrative_review}}}
    client = Mock(side_effect=AssertionError('client must not be created'))
    monkeypatch.setattr(spatial.lmstudio_pipeline, 'make_client_and_model', client)
    with pytest.raises(ValueError, match='adaptation requires'):
        spatial.SpatialContinuityNode().run(registry, {'api_url': 'unused'})
    client.assert_not_called()


def test_spatial_allows_an_empty_adaptation_phase(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from minimax_h3_novel_pipeline.nodes import spatial_continuity as spatial
    from minimax_h3_novel_pipeline.core import path_access, util

    registry = {'schema_version': util.REGISTRY_SCHEMA, 'timeline_version': util.REFERENCE_TIMELINE_VERSION,
                'source_digest': 'same', 'entities': [], 'chapter_timelines': {'chapter': {'sequences': [{
                    'sequence': 1, 'source': 'Scene',
                    'adaptation': {'initialState': '', 'event': 'Action', 'endingState': 'After'}}]}}}
    monkeypatch.setattr(path_access, 'storage_root', lambda kind: tmp_path)
    monkeypatch.setattr(spatial, 'stage_output', lambda *args: tmp_path)
    monkeypatch.setattr(spatial.lmstudio_pipeline, 'make_client_and_model', lambda *args: (nullcontext(), 'qwen'))
    answer = {key: [] if value['type'] == 'array' else 'unknown' for key, value in spatial._FIELDS.items()}
    answer['location_id'] = ''
    monkeypatch.setattr(spatial, 'chat_json', lambda *args: answer)
    result = spatial.SpatialContinuityNode().run(registry, {'api_url': 'unused'})['result'][0]
    assert result['chapters']['chapter']['sequences'][0]['sequence'] == 1


def test_removed_anchor_argument_is_rejected():
    with pytest.raises(TypeError):
        SpatialContinuityNode().run(anchors_json='{"tablet.wall": "right wall"}')


def test_spatial_node_requires_consolidation_and_configuration():
    inputs = SpatialContinuityNode.INPUT_TYPES()["required"]
    assert inputs["consolidated_references"] == ("MINIMAX_REGISTRY",)
    assert inputs["lmstudio_config"] == ("MINIMAX_LMSTUDIO_CONFIG",)


def test_review_receives_final_wording_bindings_and_distant_scenes(monkeypatch):
    scene = generate.Scene("Now", "He sees the tablet", "He looks", "room", [], [], [], False, "")
    later = generate.Scene("Later", "x" * 1500 + "tablet is on the right", "Tablet", "room", [], [], [], False, "")
    history = [{"prompt": "Tablet on the right", "bindings": {"global_id": "tablet"}}]
    captured = []

    def fake_chat(client, model, system, user, schema, temperature, max_tokens):
        from tests.test_continuity_context import expanded
        captured.append(expanded(json.loads(user)))
        assert schema["name"] == "scene_continuity_review_v3"
        return {"errors": [issue("Turn the character toward the tablet on the right.")]}

    monkeypatch.setattr(generate, "chat_json", fake_chat)
    future = [later] * 7
    designs = {"entities": [{"global_id": "room", "added_details": {"layout": "Tablet on the right wall"}}]}
    errors = generate.check_prompt_continuity(None, "qwen", scene, "He looks left",
                                              {"subjects": ["tablet"]}, {"visual_designs": designs}, history, future, 8000)
    assert len(captured[0]["future_requirements"]) == 7
    assert captured[0]["continuity_plan"]["visual_designs"] == designs
    assert captured[0]["future_requirements"][-1]["source_excerpt"].endswith("tablet is on the right")
    assert captured[0]["previous_final_prompts"] == history
    assert captured[0]["current_prompt"] == "He looks left"
    assert captured[0]["bindings"] == {"subjects": ["tablet"]}
    assert [error["message"] for error in errors] == ["Turn the character toward the tablet on the right."]


@pytest.mark.parametrize("result", [{}, {"errors": "wrong"}, {"errors": [42]}, {"errors": [""]}])
def test_malformed_review_is_not_treated_as_success(monkeypatch, result):
    scene = generate.Scene("Now", "Source", "Event", "", [], [], [], False, "")
    monkeypatch.setattr(generate, "chat_json", lambda *args: result)
    with pytest.raises(ValueError, match="invalid scene continuity review"):
        generate.check_prompt_continuity(None, "qwen", scene, "prompt", {}, {}, [], [], 8000)


def test_misplaced_prompt_section_requires_precise_retry(monkeypatch):
    scene = generate.Scene("Now", "Source", "Event", "", [], [], [], False, "")
    calls = []

    def review(*args):
        calls.append(args)
        return {"errors": [issue("Include the rope", path=(
            "/current_prompt/detailed_description" if len(calls) == 1
            else "/current_prompt_sections/detailed_description"))]}

    monkeypatch.setattr(generate, "chat_json", review)
    prompt = "\n".join(f"{name}:\nExact {name} text." for name in generate.SECTIONS)
    errors = generate.check_prompt_continuity(None, "qwen", scene, prompt, {}, {}, [], [], 8000)
    assert len(calls) == 2
    feedback = json.loads(calls[1][3])["review_validation_feedback"]
    assert feedback["unresolved_evidence_paths"] == ["/current_prompt/detailed_description"]
    assert "/current_prompt_sections/detailed_description" in feedback["allowed_evidence_paths"]
    assert errors[0]["evidence_paths"] == ["/current_prompt_sections/detailed_description"]
    assert errors[0]["evidence"] == [{
        "path": "/current_prompt_sections/detailed_description", "value": "Exact detailed_description text."}]


@pytest.mark.parametrize("retry_valid", [True, False])
def test_review_retries_unresolved_evidence_once_and_fails_closed(monkeypatch, caplog, retry_valid):
    scene = generate.Scene("Now", "Source", "He calls for help.", "", [], [], [], False, "")
    calls = []

    def review(client, model, system, user, schema, temperature, max_tokens):
        payload = json.loads(user)
        calls.append((system, payload))
        if len(calls) == 1:
            return {"errors": [issue("Check the call", path="/current_scene/visual_event/description")]}
        assert schema["name"] == "scene_continuity_review_v3"
        assert "diagnostic only, not evidence" in system
        assert payload["review_validation_feedback"]["unresolved_evidence_paths"] == [
            "/current_scene/visual_event/description"]
        return {"errors": [issue("Check the call", path=(
            "/current_scene/visual_event" if retry_valid
            else "/review_validation_feedback/rejected_review/errors/0/message"))]}

    monkeypatch.setattr(generate, "chat_json", review)
    if retry_valid:
        errors = generate.check_prompt_continuity(
            None, "qwen", scene, "prompt", {}, {}, [], [], 8000)
        assert errors[0]["evidence"] == [{
            "path": "/current_scene/visual_event", "value": "He calls for help."}]
    else:
        with pytest.raises(continuity_issues.UnresolvedEvidenceError):
            generate.check_prompt_continuity(None, "qwen", scene, "prompt", {}, {}, [], [], 8000)
        assert "failed evidence validation" in caplog.text
    assert "retrying" in caplog.text
    assert "/current_scene/visual_event/description" in caplog.text
    assert len(calls) == 2
    assert calls[0][1]["current_scene"] == calls[1][1]["current_scene"]


@pytest.mark.parametrize("resolved", [True, False])
def test_corrections_are_rechecked_and_unresolved_conflicts_invalidate_prompt(monkeypatch, resolved):
    from argparse import Namespace
    scene = generate.Scene("Now", "Source", "Event", "", [], [], [], False, "")
    checked = []
    history = [{"prompt": "Tablet on right"}]

    def review(client, model, scene, prompt, bindings, continuity, previous, future, max_tokens, camera):
        assert max_tokens == 9000
        checked.append(prompt)
        return [] if resolved and prompt == "corrected" else [issue()]

    def repair(client, model, prompt, scene, bindings, validation, duration, args, continuity):
        assert "previous_final_prompts" not in continuity
        assert "future_requirements" not in continuity
        assert "Scene continuity: Wrong eyeline" in validation.errors
        return "corrected"

    monkeypatch.setattr(generate, "check_prompt_continuity", review)
    monkeypatch.setattr(generate, "repair_prompt", repair)
    monkeypatch.setattr(generate, "validate_prompt", lambda *args: generate.Validation(True, [], 100))
    prompt, validation, errors, attempts = generate.review_and_repair_continuity(
        None, "qwen", scene, "wrong", {}, {}, history, [], Namespace(repair_attempts=1, duration=8, max_tokens=9000),
    )
    assert checked == ["wrong", "corrected"]
    assert prompt == "corrected" and attempts == 1
    assert validation.ok is resolved
    assert errors == ([] if resolved else [issue()])


@pytest.mark.parametrize("external_plan", [False, True])
def test_chapter_reviews_after_camera_and_on_cache_hits_and_saves_corrected_text(tmp_path, monkeypatch, cinematic_registry, external_plan):
    import json
    from types import SimpleNamespace
    from minimax_h3_novel_pipeline.core import path_access

    monkeypatch.setattr(path_access, "storage_root", lambda kind: tmp_path)
    chapter = tmp_path / "chapter.txt"
    chapter.write_text("He enters. He sees the tablet. " * 20, encoding="utf-8")
    bindings = {"subjects": [{"h3_subject_label": "<Subject 1>", "canonical_name": "Hero",
                              "entity_type": "character", "global_id": "hero", "pictures": []}],
                "picture_input_order": [], "audio": []}
    args = SimpleNamespace(out_dir=tmp_path / "output", force=False, chunk_chars=3000,
                           overlap_paragraphs=0, max_scenes=0, duration=8, max_shots=1,
                           max_tokens=9000, repair_attempts=1, refine_camera=True)
    monkeypatch.setattr(generate, "prepare_cinematic_scene", metadata_scene)
    designs = {"entities": [{"global_id": "hero", "added_details": {"hair": "Black hair"}}]}

    if external_plan:
        from tests.cinematic_generation_helpers import stamp_spatial_plan
        args.spatial_plan = stamp_spatial_plan(
            {"chapters": {"chapter": {"sequences": [{"sequence": 1, "camera": "right"}]}}},
            cinematic_registry(chapter, visual_designs=designs))

    monkeypatch.setattr(generate, "build_bindings", lambda *a: bindings)
    monkeypatch.setattr(generate, "generate_prompt", lambda *a: "draft")
    monkeypatch.setattr(generate, "validate_prompt", lambda *a: generate.Validation(True, [], 100))
    camera_calls = []

    def camera(*a):
        camera_calls.append(True)
        return "camera wording with wrong eyeline", []

    reviews = []

    def review(client, model, scene, prompt, bindings, continuity, previous, future, max_tokens, camera):
        assert max_tokens == 9000
        assert continuity["visual_designs"] == designs
        if external_plan:
            assert continuity["sequence_plan"]["camera"] == "right"
        reviews.append((prompt, list(previous)))
        return [issue()] if prompt != "corrected" else []

    monkeypatch.setattr(generate, "refine_camera_prompt", camera)
    monkeypatch.setattr(generate, "check_prompt_continuity", review)
    monkeypatch.setattr(generate, "repair_prompt", lambda *a: "corrected")
    for _ in range(2):
        manifest = generate.process_chapter(chapter_input(cinematic_registry(chapter, visual_designs=designs)), cinematic_registry(chapter, visual_designs=designs), None, "qwen", args)
        for entry in manifest["outputs"]:
            asset_file = args.out_dir / "chapter" / entry["assets_file"]
            assert json.loads(asset_file.read_text())["copy_paste_prompt"] == (
                "corrected" if external_plan else "camera wording with wrong eyeline")
            assert entry["valid"]
            if external_plan:
                assert not entry["continuity_review"]["errors"]
            else:
                assert "continuity_review" not in entry
    assert len(camera_calls) == 1  # Reused cached prompts retain their camera pass.
    if not external_plan:
        assert reviews == []
        assert "spatial_continuity" not in manifest
        return
    assert len(reviews) == 3  # Initial review, repaired review, cache-hit review.
    assert reviews[0][0] == "camera wording with wrong eyeline"
    assert reviews[2] == ("corrected", [])
    sidecar = args.out_dir / "chapter" / manifest["outputs"][0]["diagnostics_file"]
    assert json.loads(sidecar.read_text(encoding="utf-8"))["continuity_review"]["status"] == "approved"
    assert not (args.out_dir / "chapter/spatial_continuity.json").exists()
    assert "corrected" in (args.out_dir / "chapter/all_prompts.txt").read_text()


def spatial_answer():
    from minimax_h3_novel_pipeline.nodes import spatial_continuity as spatial
    answer = {k: [] if v['type'] == 'array' else 'unknown' for k, v in spatial._FIELDS.items()}
    answer['location_id'] = ''
    entity = {k: 'unknown' for k in spatial._ENTITY}
    entity.update(entity_id='hero', kind='character', evidence='inferred', source_sequence=3,
                  world_position='Beside the fixed tablet')
    answer['initial_entities'] = [entity]
    answer['final_entities'] = [dict(entity)]
    return answer


@pytest.mark.parametrize('canonical_name', ['Éloïse', None])
def test_complete_chapter_is_visible_from_first_sequence(tmp_path, monkeypatch, canonical_name, narrative_review):
    import json
    from contextlib import nullcontext
    from minimax_h3_novel_pipeline.nodes import spatial_continuity as spatial
    from minimax_h3_novel_pipeline.core import path_access, util
    registry = {'schema_version': util.REGISTRY_SCHEMA, 'timeline_version': util.REFERENCE_TIMELINE_VERSION, 'source_digest': 'source',
                'entities': ([{'global_id': 'hero', 'canonical_name': canonical_name, 'entity_type': 'character'}]
                             if canonical_name is not None else []),
                'chapter_timelines': {'chapter': {'sequences': [
                    {'sequence': i, 'source': 'Near tablet' if i == 3 else 'Waits', 'adaptation': ADAPTATION} for i in (3, 1, 2)]}}}
    registry['chapter_timelines']['chapter']['narrative_review'] = narrative_review
    monkeypatch.setattr(path_access, 'storage_root', lambda kind: tmp_path)
    monkeypatch.setattr(spatial, 'stage_output', lambda *a: tmp_path)
    monkeypatch.setattr(spatial.lmstudio_pipeline, 'make_client_and_model', lambda *a: (nullcontext(), 'qwen'))
    requests = []

    def chat(client, model, system, user, *args):
        requests.append(json.loads(user))
        return spatial_answer()

    monkeypatch.setattr(spatial, 'chat_json', chat)
    payload, rendered, _ = spatial.SpatialContinuityNode().run(registry, {'api_url': 'unused'})['result']
    assert [s['sequence'] for s in requests[0]['whole_chapter_timeline']] == [1, 2, 3]
    assert requests[0]['whole_chapter_timeline'][2]['source'] == 'Near tablet'
    assert requests[0]['whole_chapter_timeline'][0]['adaptation']['event'] == 'B chosen event'
    assert 'A chosen' not in json.dumps(requests)
    expected_state = spatial_answer()['final_entities']
    expected_state[0]['canonical_name'] = canonical_name or ''
    assert requests[1]['previous_final_state'] == expected_state
    for sequence in payload['chapters']['chapter']['sequences']:
        for field in ('initial_entities', 'final_entities'):
            assert sequence[field][0]['canonical_name'] == (canonical_name or '')
    assert json.loads(rendered) == json.loads((tmp_path / 'spatial_continuity.json').read_text(encoding='utf-8')) == payload
    from jsonschema import Draft202012Validator
    from minimax_h3_novel_pipeline.core.editable_schemas import SCHEMA_DIR
    schema_file = tmp_path / "spatial_continuity.schema.json"
    assert schema_file.read_bytes() == (SCHEMA_DIR / schema_file.name).read_bytes()
    schema = json.loads(schema_file.read_text())
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(payload)
    assert payload["$schema"] == schema_file.name
    spatial.validate_plan(payload, registry)
    entity = payload['chapters']['chapter']['sequences'][0]['initial_entities'][0]
    entity['canonical_name'] = 'Incorrect name'
    with pytest.raises(ValueError, match='canonical_name does not match'):
        spatial.validate_plan(payload, registry)
    del entity['canonical_name']
    with pytest.raises(ValueError, match='invalid spatial output'):
        spatial.validate_plan(payload, registry)
    entity['canonical_name'] = canonical_name or ''
    registry['source_digest'] = 'changed'
    with pytest.raises(ValueError, match='stale'):
        spatial.validate_plan(payload, registry)
    registry['source_digest'] = 'source'
    payload['chapters']['chapter']['sequences'].pop()
    spatial.validate_plan(payload, registry)


@pytest.mark.parametrize('field,value', [('kind', 'alien'), ('source_sequence', '3'), ('world_position', 42)])
def test_spatial_output_validates_entity_types(field, value):
    from minimax_h3_novel_pipeline.nodes import spatial_continuity as spatial
    answer = spatial_answer()
    answer['initial_entities'][0][field] = value
    with pytest.raises(ValueError, match='invalid spatial output'):
        spatial._verify(answer, 1)


def test_spatial_rejects_nonexistent_evidence_before_reuse(tmp_path, monkeypatch, narrative_review):
    from contextlib import nullcontext
    from minimax_h3_novel_pipeline.nodes import spatial_continuity as spatial
    from minimax_h3_novel_pipeline.core import path_access, util

    registry = {'schema_version': util.REGISTRY_SCHEMA, 'timeline_version': util.REFERENCE_TIMELINE_VERSION,
                'source_digest': 'same', 'entities': [],
                'chapter_timelines': {'chapter': {'narrative_review': narrative_review,
                    'sequences': [{'sequence': i, 'source': 'A scene', 'adaptation': ADAPTATION} for i in (1, 3)]}}}
    monkeypatch.setattr(spatial, 'stage_output', lambda *args: tmp_path)
    monkeypatch.setattr(path_access, 'storage_root', lambda kind: tmp_path)
    monkeypatch.setattr(spatial.lmstudio_pipeline, 'make_client_and_model', lambda *args: (nullcontext(), 'qwen'))
    requests = []

    def chat(client, model, system, user, *args):
        request = json.loads(user)
        requests.append(request)
        answer = spatial_answer()
        if len(requests) == 1:
            for entity in answer['initial_entities'] + answer['final_entities']:
                entity['source_sequence'] = 2
        return answer

    monkeypatch.setattr(spatial, 'chat_json', chat)
    payload = spatial.SpatialContinuityNode().run(registry, {'api_url': 'unused'})['result'][0]
    assert 'unknown sequence' in requests[1]['correction_required']
    assert requests[2]['target_sequence'] == 3
    assert requests[2]['previous_final_state'][0]['source_sequence'] == 3
    spatial.validate_plan(payload, registry)


def test_partial_plan_gap_fingerprint_and_diagnostics(tmp_path, monkeypatch, narrative_review):
    from contextlib import nullcontext
    from copy import deepcopy
    from minimax_h3_novel_pipeline.nodes import spatial_continuity as spatial
    from minimax_h3_novel_pipeline.core import path_access, util

    registry = {'schema_version': util.REGISTRY_SCHEMA, 'timeline_version': util.REFERENCE_TIMELINE_VERSION,
                'source_digest': 'same', 'entities': [],
                'visual_designs': {'entities': []}, 'chapter_timelines': {
                    cid: {'narrative_review': narrative_review,
                          'sequences': [{'sequence': i, 'source': 'Scene', 'adaptation': ADAPTATION} for i in ids]}
                    for cid, ids in [('first', (1, 2, 3)), ('second', (1,))]}}
    monkeypatch.setattr(spatial, 'stage_output', lambda *args: tmp_path)
    monkeypatch.setattr(path_access, 'storage_root', lambda kind: tmp_path)
    monkeypatch.setattr(spatial.lmstudio_pipeline, 'make_client_and_model', lambda *args: (nullcontext(), 'qwen'))
    requests = []

    def chat(client, model, system, user, *args):
        request = json.loads(user)
        requests.append(request)
        if request['chapter_id'] == 'first' and request['target_sequence'] == 2:
            raise spatial.StructuredOutputError('secret server error')
        answer = spatial_answer()
        if request['chapter_id'] == 'second':
            for entity in answer['initial_entities'] + answer['final_entities']:
                entity['source_sequence'] = 1
        answer['warnings'] = ['Uncertain staging']
        return answer

    monkeypatch.setattr(spatial, 'chat_json', chat)
    payload = spatial.SpatialContinuityNode().run(registry, {'api_url': 'unused'})['result'][0]
    assert [s['sequence'] for s in payload['chapters']['first']['sequences']] == [1, 3]
    assert len(payload['chapters']['second']['sequences']) == 1
    third = next(r for r in requests if r['chapter_id'] == 'first' and r['target_sequence'] == 3)
    assert third['previous_final_state'] == [] and third['previous_camera'] == {}
    diagnostic = json.loads((tmp_path / 'spatial_continuity.diagnostics.json').read_text(encoding='utf-8'))
    assert any(c['sequence'] == 2 and c['status'] == 'incomplete' for c in diagnostic['checks'])
    assert 'secret server error' not in json.dumps(diagnostic)
    assert 'warnings' not in json.dumps(payload)
    spatial.validate_plan(payload, registry)
    changed = deepcopy(registry)
    changed['visual_designs']['entities'].append({'global_id': 'new'})
    with pytest.raises(ValueError, match='stale'):
        spatial.validate_plan(payload, changed)
    changed = deepcopy(registry)
    changed['chapter_timelines']['first']['sequences'][0]['source'] = 'Changed scene'
    with pytest.raises(ValueError, match='stale'):
        spatial.validate_plan(payload, changed)


@pytest.mark.parametrize('error', [OSError('disk failure'), ValueError('invalid input'), KeyboardInterrupt()])
def test_spatial_does_not_recover_non_advisory_errors(tmp_path, monkeypatch, error):
    from contextlib import nullcontext
    from minimax_h3_novel_pipeline.nodes import spatial_continuity as spatial
    from minimax_h3_novel_pipeline.core import util

    registry = {'schema_version': util.REGISTRY_SCHEMA, 'timeline_version': util.REFERENCE_TIMELINE_VERSION,
                'source_digest': 'same', 'entities': [],
                'chapter_timelines': {'chapter': {'sequences': [{'sequence': 1, 'source': 'Scene', 'adaptation': ADAPTATION}]}}}
    monkeypatch.setattr(spatial, 'stage_output', lambda *args: tmp_path)
    monkeypatch.setattr(spatial.lmstudio_pipeline, 'make_client_and_model', lambda *args: (nullcontext(), 'qwen'))
    def fail(*args):
        raise error
    monkeypatch.setattr(spatial, 'chat_json', fail)
    with pytest.raises(type(error)):
        spatial.SpatialContinuityNode().run(registry, {'api_url': 'unused'})


def test_chapter_location_without_scene_approval_is_retained_and_diagnosed(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from minimax_h3_novel_pipeline.nodes import spatial_continuity as spatial
    from minimax_h3_novel_pipeline.core import path_access, util

    registry = {'schema_version': util.REGISTRY_SCHEMA, 'timeline_version': util.REFERENCE_TIMELINE_VERSION,
                'source_digest': 'same', 'entities': [{'global_id': 'loc', 'canonical_name': 'Place',
                    'entity_type': 'location', 'chapters_seen': ['chapter'], 'visual_reference': {'scenes': {}}}],
                'chapter_timelines': {'chapter': {'sequences': [{'sequence': 1, 'source': 'Scene', 'adaptation': ADAPTATION}]}}}
    monkeypatch.setattr(path_access, 'storage_root', lambda kind: tmp_path)
    monkeypatch.setattr(spatial, 'stage_output', lambda *args: tmp_path)
    monkeypatch.setattr(spatial.lmstudio_pipeline, 'make_client_and_model', lambda *args: (nullcontext(), 'qwen'))
    answer = {key: [] if value['type'] == 'array' else 'unknown' for key, value in spatial._FIELDS.items()}
    answer['location_id'] = 'loc'
    monkeypatch.setattr(spatial, 'chat_json', lambda *args: answer)
    payload = spatial.SpatialContinuityNode().run(registry, {'api_url': 'unused'})['result'][0]
    assert payload['chapters']['chapter']['sequences'][0]['location_id'] == 'loc'
    spatial.validate_plan(payload, registry)
    checks = json.loads((tmp_path / 'spatial_continuity.diagnostics.json').read_text(encoding='utf-8'))['checks']
    assert any(check['chapter'] == 'chapter' and check['sequence'] == 1
               and check['status'] == 'incomplete' and check['reason'] == 'location_not_scene_approved'
               and check['location_id'] == 'loc'
               for check in checks)


@pytest.mark.parametrize('previous_success', [False, True])
def test_failed_attempt_preserves_prior_result_and_records_distinct_failure(tmp_path, monkeypatch, previous_success):
    from contextlib import nullcontext
    from minimax_h3_novel_pipeline.nodes import spatial_continuity as spatial
    from minimax_h3_novel_pipeline.core import path_access, util

    registry = {'schema_version': util.REGISTRY_SCHEMA, 'timeline_version': util.REFERENCE_TIMELINE_VERSION,
                'source_digest': 'same', 'entities': [],
                'chapter_timelines': {'chapter': {'sequences': [{'sequence': 1, 'source': 'Scene', 'adaptation': ADAPTATION}]}}}
    monkeypatch.setattr(path_access, 'storage_root', lambda kind: tmp_path)
    monkeypatch.setattr(spatial, 'stage_output', lambda *args: tmp_path)
    monkeypatch.setattr(spatial.lmstudio_pipeline, 'make_client_and_model', lambda *args: (nullcontext(), 'qwen'))
    answer = {key: [] if value['type'] == 'array' else 'unknown' for key, value in spatial._FIELDS.items()}
    answer['location_id'] = ''
    monkeypatch.setattr(spatial, 'chat_json', lambda *args: answer)
    node = spatial.SpatialContinuityNode()
    args = (registry, {'api_url': 'unused'})
    plan = tmp_path / 'spatial_continuity.json'
    sidecar = tmp_path / 'spatial_continuity.diagnostics.json'
    if previous_success:
        node.run(*args)
        before_plan, before_sidecar = plan.read_bytes(), sidecar.read_bytes()

    def fail(*args):
        raise spatial.StructuredOutputError('secret server error')
    monkeypatch.setattr(spatial, 'chat_json', fail)
    with pytest.raises(ValueError, match='no valid advice') as error:
        node.run(*args)
    failure, = tmp_path.glob('spatial_continuity.failure.*.diagnostics.json')
    assert str(failure) in str(error.value)
    report = json.loads(failure.read_text(encoding='utf-8'))
    assert report['status'] == 'incomplete' and report['main_output'] is None
    assert report['checks'][0]['sequence'] == 1 and report['checks'][0]['status'] == 'incomplete'
    assert 'secret server error' not in failure.read_text(encoding='utf-8')
    if previous_success:
        assert plan.read_bytes() == before_plan and sidecar.read_bytes() == before_sidecar
    else:
        assert not plan.exists() and not sidecar.exists()
    monkeypatch.setattr(spatial, 'chat_json', lambda *args: answer)
    node.run(*args)
    assert json.loads(sidecar.read_text(encoding='utf-8'))['attempt_started_at'] >= report['attempt_started_at']
    assert failure.exists()


def test_failure_diagnostic_write_error_propagates(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from minimax_h3_novel_pipeline.nodes import spatial_continuity as spatial
    from minimax_h3_novel_pipeline.core import util

    registry = {'schema_version': util.REGISTRY_SCHEMA, 'timeline_version': util.REFERENCE_TIMELINE_VERSION,
                'source_digest': 'same', 'entities': [],
                'chapter_timelines': {'chapter': {'sequences': [{'sequence': 1, 'source': 'Scene', 'adaptation': ADAPTATION}]}}}
    monkeypatch.setattr(spatial, 'stage_output', lambda *args: tmp_path)
    monkeypatch.setattr(spatial.lmstudio_pipeline, 'make_client_and_model', lambda *args: (nullcontext(), 'qwen'))
    def fail_request(*args):
        raise spatial.StructuredOutputError('failure')
    def fail_write(*args):
        raise OSError('disk failure')
    monkeypatch.setattr(spatial, 'chat_json', fail_request)
    monkeypatch.setattr(spatial.util, 'save_json', fail_write)
    with pytest.raises(OSError, match='disk failure'):
        spatial.SpatialContinuityNode().run(registry, {'api_url': 'unused'})


@pytest.mark.parametrize('error_type', ['ReadError', 'RemoteProtocolError'])
def test_stream_failure_retains_other_scenes(tmp_path, monkeypatch, error_type):
    from contextlib import nullcontext
    import httpx
    from minimax_h3_novel_pipeline.nodes import spatial_continuity as spatial
    from minimax_h3_novel_pipeline.core import path_access, util

    registry = {'schema_version': util.REGISTRY_SCHEMA, 'timeline_version': util.REFERENCE_TIMELINE_VERSION,
                'source_digest': 'same', 'entities': [], 'chapter_timelines': {'chapter': {'sequences': [
                    {'sequence': number, 'source': 'Scene', 'adaptation': ADAPTATION} for number in (1, 2)]}}}
    monkeypatch.setattr(path_access, 'storage_root', lambda kind: tmp_path)
    monkeypatch.setattr(spatial, 'stage_output', lambda *args: tmp_path)
    monkeypatch.setattr(spatial.lmstudio_pipeline, 'make_client_and_model', lambda *args: (nullcontext(), 'qwen'))
    answer = {key: [] if value['type'] == 'array' else 'unknown' for key, value in spatial._FIELDS.items()}
    answer['location_id'] = ''
    def request(client, model, system, user, *args):
        if json.loads(user)['target_sequence'] == 1:
            raise getattr(httpx, error_type)('secret stream failure')
        return answer
    monkeypatch.setattr(spatial, 'chat_json', request)
    payload = spatial.SpatialContinuityNode().run(registry, {'api_url': 'unused'})['result'][0]
    assert [row['sequence'] for row in payload['chapters']['chapter']['sequences']] == [2]
    text = (tmp_path / 'spatial_continuity.diagnostics.json').read_text(encoding='utf-8')
    assert 'secret stream failure' not in text
    assert any(check['sequence'] == 1 and check['reason'] == error_type and check['status'] == 'incomplete'
               for check in json.loads(text)['checks'])
