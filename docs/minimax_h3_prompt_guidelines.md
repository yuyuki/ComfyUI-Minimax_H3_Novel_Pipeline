# MiniMax H3 prompt guidelines

These guidelines support authoring and reviewing prompts for this pipeline. They describe the **MiniMax H3 video model**, not Hailuo 01/02 or H3 Image. MiniMax describes H3 as a multimodal video and native stereo audio model with multi-shot capability. The hosted H3-Context-IR prepares a representation for H3-Base; the public API also accepts natural-language instructions. A structured rewrite is recommended guidance for H3-Base, not proof that the online interface requires those exact fields or that a given instruction will be obeyed. [MiniMax H3 announcement, 2026-07-31](https://www.minimax.io/blog/minimax-h3); [H3 model card](https://huggingface.co/MiniMaxAI/MiniMax-H3).

Sources were checked on **2026-12-03**. Hosted products, APIs, and other providers can differ; verify their current controls and upload mapping before generating. This document distinguishes **official guidance**, **pipeline contract**, and **heuristic**. Examples are illustrative, not rendered or empirically validated.

## Choose the actual mode

The [official API guide](https://platform.minimax.io/docs/guides/video-generation) lists text-to-video, first/last-frame image-to-video, and reference generation as separate entries. Its H3 API currently specifies 4–15 integer seconds, 768P or 2K, and up to 7,000 prompt characters. The first/last-frame entry accepts up to two images. The reference entry allows up to nine images, three videos and three audio clips, with a combined maximum of 12 files; each video or audio clip is 2–15 seconds, with a 15-second total per medium. These limits apply to that API, not necessarily every UI or backend. The API's `generate_audio` defaults to true and can be set false. The [model card](https://huggingface.co/MiniMaxAI/MiniMax-H3) identifies separate base checkpoints for frame and reference modes.

**Pipeline contract:** later sequences default to an opening image supplied directly in MiniMax; continuing action uses the previous clip's last frame, while an authored opening cut uses an image of the new opening state. Chapter openings are independent, and continuation can be disabled. The opening image is outside the pipeline registry and numbered reference bindings. Scene-appropriate location views remain separate bindings. See [architecture](architecture.md) and [neutral visual references](neutral_visual_references.md).

**Integration gap:** the official API describes distinct frame and reference entries; the sources do not establish that every interface accepts this pipeline's unnumbered opening image and numbered reference assets simultaneously. Check the actual MiniMax interface and its asset numbering. Do not silently relabel the opening as a registry picture or claim a combined mode is supported. If necessary, choose the available mode and explicitly assess lost controls.

## Structure and labels

For full-reference rewrites the [official reference guide](https://github.com/MiniMax-AI/MiniMax-H3/blob/main/.agents/skills/h3-prompt-writing/references/ref-en.txt) uses, in order:

1. `subject_definitions`: define each referenced subject and cite the source images, stating each view's role.
2. `summary`: identify the task and the target audiovisual result.
3. `retention_analysis`: explain which referenced attributes remain or change.
4. `detailed_description`: describe visible and audible events in playback order.
5. `overall_soundscape`: describe ambience, physical sounds and nonverbal vocal sounds.
6. `non_diegetic_music`: describe audience-only music, or `N/A` when absent.

The pipeline uses these six sections even for scenes with no bound assets. Its exact scene binding table determines labels; never invent or renumber them. An unbound visible person, object or location is ordinary prose. Do not expose internal registry IDs in the copy-paste prompt.

In the official reference notation, `<Subject N>` identifies reusable visible content; `<Picture N>` identifies an image, `<Video N>` a video source or structure, and `<Audio N>` an audio source. One subject may cite multiple images of the same entity. An image used only to define that subject need not have its own standalone picture definition; a picture used as a shot or frame anchor does. Keep meanings stable throughout. A label in text does not upload an asset: map it to the correct uploaded file in the chosen interface. The local pipeline's assigned picture labels are its own binding convention; they do not prove the service's upload numbering or combined-mode behavior.

For visible reference retention, the official guide uses `fully_preserved`, `partially_preserved`, `attribute_transfer`, and `weak_reference`. For audio it uses `fully_copy`, `partially_copy`, `reference`, and `weak_reference`. Select a marker based on the stated role: referencing a voice timbre is different from copying audio. Use only assets actually assigned to the scene.

For base text/first/last-frame modes, the [official base guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md) instead specifies `integrated_multimodal_description`, `overall_soundscape`, and `non_diegetic_music`; its first-frame example assigns `<Picture 1>` to the first frame and uses a first-line alignment instruction. This mode-specific convention must not be transplanted into the pipeline's six-section prompt while pretending that its unnumbered opening image is registry `<Picture 1>`. For first-and-last frames, describe the path between them; the guide generally favors one continuous shot. For last-frame-only generation, approach the given ending from a plausible earlier state without inventing unsupported story facts.

## Scene, motion, and continuity

**Pipeline contract:** the resolved adaptation and novel govern the sequence. Follow opening state, event, and ending state in order; put momentary details where they occur. Do not carry future actions, wardrobe, damage, props, or characters backward. Reference images describe reusable appearance, while the prompt stages the action. Bind only scene-applicable assets; describe an unbound subject in prose. Report missing continuity-critical bindings and source conflicts in scene diagnostics, even if a prompt remains usable. Spatial Continuity is optional staging guidance, not a second authoritative timeline.

For a continuing clip, establish the opening image's framing, visible positions and ongoing action first. Anchor the recurring location to its assigned location subject and relevant complementary views, even if the opening image shows only part of the place. Describe camera movement relative to durable landmarks, preserving geometry and screen relationships as appropriate. An authored cut or change of time or location takes precedence over mechanical continuity. End with the adaptation's final state so the next sequence can begin from it. Review against the previous ending, current adaptation and bindings, and the next opening where available.

**Heuristics:** give each action a clear actor, direction, object, and observable result. Describe a feasible progression instead of an abstract plot summary. Reserve enough time for movement, reaction and dialogue; reduce simultaneous changes or split the adaptation into appropriately sized sequences if needed. Avoid contradictory directions such as a locked camera and an unexplained moving viewpoint. These are editorial aids, not guaranteed model behavior.

The official base guide describes camera movement in natural sentences. Distinguish a pan (stationary camera rotates) from a truck (camera translates), a tilt from a pedestal, and a push-in from a zoom. A tracking shot follows the subject; an arc moves around it. Specify speed and range when they matter, and describe what is revealed or kept in frame. A cut should add a meaningful change rather than merely simulate a small camera movement.

Use `[Shot 1]` without a timestamp. Later cuts use sequential labels such as `[Shot 2] At 00:03.500, ...`, with increasing times inside the clip duration. Timecodes indicate intended cuts, not guaranteed frame-accurate control. The local generator also limits shot count based on duration and the operator's setting. Prefer one coherent shot when an extra cut adds no necessary information. The official reference guide suggests 350–500 English words for generation descriptions, but dialogue-heavy clips prioritize an achievable spoken timeline; this is guidance, not a required quota or quality guarantee.

## Dialogue, sound, and language

Use stable speaker IDs `(S1)`, `(S2)` only for vocal sources; preserve the same ID across shots. Give each speaker enough identity and voice context, and write selected dialogue exactly as authored using `<d>[Language] original words</d>`. Indicate delivery and speaker outside the tags. For on-screen voiceover, the official guide uses `says in an off-screen voiceover` and specifies closed lips. For a line crossing a cut, use `<scenetrans>` at the connecting points and explicitly describe audio continuity; use `<cutoff>` only for intentionally truncated speech. Quote visible text exactly in double quotation marks. Offscreen speakers may be audible without an invented visible appearance.

Place synchronized speech, song and source-in-world music at the relevant point in the detailed timeline; use the soundscape for ambience and physical sounds, and the music section for audience-only score. Do not claim a voice asset or copy relationship without an assigned source. If full silence is required, request it explicitly; on the official API, set `generate_audio=false` for silent output rather than relying solely on prose. The [official base guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md) recommends `N/A` for a completely silent soundscape and for absent non-diegetic music.

The official rewrite guidance uses English descriptive sections while preserving the original language and punctuation of dialogue, lyrics and on-screen text. The [H3 model card](https://huggingface.co/MiniMaxAI/MiniMax-H3) reports stable dialogue support for Arabic, Chinese, English, French, German, Italian, Japanese, Korean, Portuguese, Russian and Spanish; other languages vary. This is a vendor statement, not a promise of pronunciation, synchronization, or exact text. Preserve source narration language for upstream summaries and descriptive prose under the pipeline contract; English H3 rewrite instructions do not authorize translation of dialogue or names. For unsupported or uncertain speech, review the result and plan an alternative audio workflow if needed.

## Negative instructions and iteration

**Heuristic:** express the desired state directly and use a short exclusion only when it prevents a material ambiguity. Avoid lengthy contradictory negative lists, unsupported traits and claims of guaranteed fidelity. The sources checked do not establish a universal H3 negative-prompt field, exact weighting syntax, seed reproducibility, or guaranteed exclusion. Follow the selected provider's actual controls.

Review generated video and audio against the adaptation, the actual reference uploads, the opening and ending states, speech, spatial relations and cut timing. Revise the specific failed instruction or asset and compare another render; generation is stochastic and prompts cannot ensure exact geometry, identity, lip sync, text or motion. Preserve usable results and record unresolved review issues in diagnostics rather than calling an incomplete review approved.

## Example: reference prompt

The invented assets below illustrate the six fields. They are illustrative only; actual numbering and content come from the scene bindings. No opening image is assumed.

```text
subject_definitions:
<Subject 1> is the room shown in <Picture 1> and <Picture 2>; the first view establishes the window and table, the second the doorway and their shared layout.
<Subject 2> is the traveler shown in <Picture 3>.

summary:
[reference generation] The traveler crosses the room and pauses beside the window.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - keep the room's layout and fixed landmarks.
<Subject 2> (appears in [Shot 1]): fully_preserved - retain the traveler's referenced appearance.

detailed_description:
The target video has a naturalistic cinematic style.
[Shot 1] In <Subject 1>, <Subject 2> stands by the doorway. The traveler walks past the table toward the window, then stops beside it. The camera tracks slowly alongside, keeping the table between the camera and the window; the doorway recedes behind the traveler. The traveler remains beside the window at the end.

overall_soundscape:
Soft footsteps cross the floor over a steady indoor room tone.

non_diegetic_music:
N/A
```

For a continuation, replace the opening description with the actual supplied opening frame's visible composition and ongoing action, and preserve the separate location binding. Do not insert an invented numbered picture for the opening frame.

## Review checklist

Record pass, fail, or incomplete with supporting evidence for each applicable item; absence of evidence is not a pass.

- **H3-01 Mode:** chosen interface, mode, duration, assets and limits are compatible; any frame-plus-reference limitation is identified.
- **H3-02 Story:** the opening, ordered event and ending match the resolved adaptation; no later state is imported.
- **H3-03 Opening:** continuation or authored cut uses the appropriate image and starts from its visible state; chapter starts and independent clips are handled correctly.
- **H3-04 Bindings:** labels and uploaded assets match the scene table, multiple views retain one identity, and unbound entities remain prose.
- **H3-05 Location:** the applicable location reference is bound when available; landmarks, spatial relationships, and camera movement agree with it and neighboring clips.
- **H3-06 Structure:** sections and retention markers match the pipeline's six-section contract; internal IDs and invented assets are absent.
- **H3-07 Timing:** ordered shots and cut times fit the duration; movement, pauses and selected speech are feasible.
- **H3-08 Dialogue:** speaker identity, exact words, language, voiceover and offscreen behavior are correct; any cross-cut speech is marked.
- **H3-09 Audio:** assigned references, on-screen sounds, ambient sound, score and silence instructions have distinct intended roles.
- **H3-10 Review:** inspect the resulting video and sound, report missing continuity-critical references or conflicts in the scene diagnostic, and mark unperformed or inconclusive checks incomplete.
