from tests.cinematic_generation_helpers import chapter_input
"""Offline execution records, settings coverage and credential exclusion."""
from contextlib import nullcontext
import json

import pytest

from minimax_h3_novel_pipeline.core import configuration_snapshot as snapshots, lmstudio_pipeline, path_access, run_output, util
from minimax_h3_novel_pipeline.nodes import extract_chapter_references as extract
from minimax_h3_novel_pipeline.nodes import consolidate_references as consolidate
from minimax_h3_novel_pipeline.nodes import generate_h3_prompts as generate
from minimax_h3_novel_pipeline.nodes.lmstudio_config import LMStudioConfigurationNode


ADAPTED = [{"chapter_name": "chapter", "sequences": [{"sequence": 1, "source": "Text",
            "adaptation": {"initialState": "A character.", "event": "", "endingState": ""}}]}]

def defaults(cls):
    return {key: spec[1]["default"]
            for fields in cls.INPUT_TYPES().values() for key, spec in fields.items()
            if len(spec) > 1 and "default" in spec[1]}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(path_access, "storage_root", lambda kind: tmp_path)
    monkeypatch.setattr(run_output, "storage_root", lambda kind: tmp_path)
    config = {**defaults(LMStudioConfigurationNode), "api_url": "http://127.0.0.1:1234/v1", "model_family": "Qwen",
              "run_folder": "20260916120000",
              "api_key": "secret-must-not-be-saved", "unexpected": "secret-must-not-be-saved"}
    chapter = tmp_path / "chapter.txt"
    chapter.write_text("A chapter with a character and a location.\n" * 10, encoding="utf-8")
    monkeypatch.setattr(lmstudio_pipeline, "make_client_and_model", lambda *a: (nullcontext(), "qwen3.5-test"))
    return tmp_path, config, chapter


@pytest.mark.parametrize("stage,module,cls", [
    ("extract", extract, extract.ExtractChapterReferencesNode),
    ("consolidate", consolidate, consolidate.ConsolidateReferencesNode),
    ("generate", generate, generate.GenerateH3PromptsNode),
])
def test_each_node_records_all_controls_and_result_hashes(setup, monkeypatch, stage, module, cls, cinematic_registry):
    root, config, chapter = setup
    pipeline = lmstudio_pipeline.load(stage)
    catalog = {"schema_version": util.CHAPTER_SCHEMA, "chapter_id": "chapter", "chapter_name": "chapter",
               "source": {}, "timeline_version": util.REFERENCE_TIMELINE_VERSION,
               "characters": [], "locations": [], "objects": [],
               "sequences": [{"sequence": 1, "source": "text", "adaptation": {
                   "initialState": "Aster waits.", "event": "Aster moves.", "endingState": "Aster stops."}}]}
    registry = cinematic_registry(chapter, schema_version=util.REGISTRY_SCHEMA, entities=[], picture_assets=[], audio_assets=[])
    if stage == "extract":
        def process(path, output, *args):
            saved = output / "chapter_references.json"
            util.save_json(saved, catalog)
            return saved
        monkeypatch.setattr(extract.cinematic_references, "process_chapter", process)
        inputs = {"cinematic_chapters": ADAPTED}
    elif stage == "consolidate":
        monkeypatch.setattr(pipeline, "reconcile_chapter", lambda *args: [])
        monkeypatch.setattr(pipeline, "audit_registry", lambda *args: [])
        monkeypatch.setattr(module, "prepare_designs", lambda *args: {"entities": []})
        inputs = {"chapter_catalogs": [catalog]}
    else:
        def process(path, registry, client, model, args):
            manifest = {"chapter_id": "chapter", "outputs": []}
            util.save_json(args.out_dir / "chapter/manifest.json", manifest)
            return manifest
        monkeypatch.setattr(pipeline, "process_chapter", process)
        inputs = {"cinematic_chapter": [chapter_input(registry)], "consolidated_references": registry}
    params = defaults(cls)
    # Optional defaults must be recorded even when old workflows omit them.
    if stage == "consolidate":
        params.pop("image_style")
    if stage == "generate":
        params.pop("resume_run")
    cls().run(lmstudio_config=config, **inputs, **params)
    output = root / config["run_folder"] / params["out_dir"]
    path = output / f"{stage}_configuration.json"
    text = path.read_text(encoding="utf-8")
    record = json.loads(text)
    assert "secret-must-not-be-saved" not in text
    assert record["lmstudio_config"] == {**defaults(LMStudioConfigurationNode), "api_url": config["api_url"], "model_family": "Qwen"}
    expected_settings = defaults(cls)
    assert record["node_settings"] == expected_settings
    assert record["resolved_model"] == "qwen3.5-test"
    assert record["status"] == "completed"
    assert record["completed_at"] >= record["started_at"]
    assert record["outputs"]
    assert record["inputs"]
    for artifact in record["outputs"]:
        assert snapshots.file_digest(output / artifact["file"]) == artifact["sha256"]
    if stage == "extract":
        assert record["inputs"]["chapters"][0]["sha256"] == extract.cinematic_references.chapter_digest(ADAPTED[0])
    assert record["model_controls"]["top_p"] == 0.8
    assert record["model_controls"]["settings"]["thinking"] is expected_settings["thinking"]


@pytest.mark.parametrize("connected", [False, True])
def test_generate_continuity_plan_connection(setup, monkeypatch, connected, cinematic_registry):
    root, config, chapter = setup
    pipeline = lmstudio_pipeline.load("generate")
    captured = []

    def process(path, registry, client, model, args):
        captured.append(getattr(args, "spatial_plan", None))
        return {"chapter_id": "chapter", "outputs": []}

    monkeypatch.setattr(pipeline, "process_chapter", process)
    params = defaults(generate.GenerateH3PromptsNode)
    assert "enable_spatial_continuity" not in params
    registry = cinematic_registry(chapter, schema_version=util.REGISTRY_SCHEMA, entities=[], picture_assets=[], audio_assets=[])
    if connected:
        from minimax_h3_novel_pipeline.nodes.spatial_continuity import _FIELDS
        from tests.cinematic_generation_helpers import stamp_spatial_plan
        answer = {k: [] if v['type'] == 'array' else 'unknown' for k, v in _FIELDS.items()}
        answer["location_id"] = ""
        camera = {k: answer.pop(k) for k in list(answer) if k.startswith('camera_')}
        answer.pop("warnings")
        params["spatial_continuity"] = stamp_spatial_plan({"chapters": {"chapter": {"sequences": [
            {"sequence": 1, "camera": camera, **answer}]}}}, registry)
    generate.GenerateH3PromptsNode().run(registry, config, [chapter_input(registry)], **params)
    assert captured == [params.get("spatial_continuity")]
    record = util.load_json(root / config["run_folder"] / params["out_dir"] / "generate_configuration.json")
    assert "enable_spatial_continuity" not in record["node_settings"]


def test_failed_execution_does_not_claim_completed_results(setup, monkeypatch):
    root, config, _ = setup
    def fail(*args):
        raise RuntimeError("secret-must-not-be-saved")
    monkeypatch.setattr(extract.cinematic_references, "process_chapter", fail)
    with pytest.raises(RuntimeError):
        extract.ExtractChapterReferencesNode().run(config, ADAPTED, **defaults(extract.ExtractChapterReferencesNode))
    text = (root / config["run_folder"] / "chapter_catalogs/extract_configuration.json").read_text()
    assert "secret-must-not-be-saved" not in text
    assert json.loads(text)["status"] == "started"
    assert json.loads(text)["outputs"] == []


def test_generate_uses_each_chapter_duration_and_records_it(setup, monkeypatch, cinematic_registry):
    from copy import deepcopy
    root, config, source = setup
    refs = cinematic_registry(source, schema_version=util.REGISTRY_SCHEMA)
    second = deepcopy(refs['chapters'][0])
    second.update(chapter_id='second', source_file=str(source.with_name('second.txt')))
    refs['chapters'].append(second)
    refs['chapter_timelines']['second'] = deepcopy(refs['chapter_timelines']['chapter'])
    chapters = [chapter_input(refs), chapter_input(refs, 'second')]
    chapters[0]['duration'], chapters[1]['duration'] = 6, 12
    captured = []
    def process(chapter, registry, client, model, args):
        captured.append(args)
        return {'chapter_id': 'chapter' if len(captured) == 1 else 'second', 'outputs': []}
    monkeypatch.setattr(lmstudio_pipeline.load('generate'), 'process_chapter', process)
    params = defaults(generate.GenerateH3PromptsNode)
    generate.GenerateH3PromptsNode().run(refs, config, chapters, **params)
    assert [args.duration for args in captured] == [6, 12]
    record = util.load_json(root / config['run_folder'] / params['out_dir'] / 'generate_configuration.json')
    assert 'duration' not in record['node_settings']
    assert [c['duration'] for c in record['inputs']['chapters']] == [6, 12]


def test_mistral_records_node_thinking_and_ignores_qwen_sampling(setup, monkeypatch):
    root, config, _ = setup
    config.update(model_family="Mistral", qwen35_top_k=90)
    def process(path, output, *args):
        saved = output / "chapter_references.json"
        util.save_json(saved, {"chapter_id": "chapter"})
        return saved
    monkeypatch.setattr(extract.cinematic_references, "process_chapter", process)
    monkeypatch.setattr(lmstudio_pipeline, "make_client_and_model", lambda *a: (nullcontext(), "mistral-test"))
    params = defaults(extract.ExtractChapterReferencesNode)
    params["thinking"] = True
    extract.ExtractChapterReferencesNode().run(config, ADAPTED, **params)
    record = util.load_json(root / config["run_folder"] / "chapter_catalogs/extract_configuration.json")
    assert "thinking" not in record["lmstudio_config"]
    assert record["node_settings"]["thinking"] is True
    assert record["model_controls"]["settings"] == {"thinking": True}
    assert record["model_controls"]["request_extra_body"] == {
        "reasoning_effort": "high", "chat_template_kwargs": {"reasoning_effort": "high"}}
    assert record["model_controls"]["chatml_fallback_allowed"] is False
    assert "merge_batch_size" not in record["node_settings"]


def test_generate_has_no_obsolete_narrative_socket():
    inputs = generate.GenerateH3PromptsNode.INPUT_TYPES()
    assert set(inputs["optional"]) == {
        "spatial_continuity", "camera_direction", "resume_run", "camera_thinking", "review_thinking", "continue_from_last_frame",
    }
    assert inputs["optional"]["continue_from_last_frame"][1]["default"] is True
