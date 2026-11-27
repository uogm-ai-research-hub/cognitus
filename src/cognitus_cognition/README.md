# cognitus_cognition

The robot's brain: what to say, when, and from which facts (package version 2.0.0). Only what was measured is said:
every fact reaches the language model precomputed, and the model only phrases it.

| Module | What it does |
|---|---|
| `brain.py` | the ROS-free decision layer: greeting, an overview of each new view, relations, where the robot appears to be, changes the place's object map notices, a watch list for objects asked about and not yet seen, turn-taking |
| `answering.py`, `answer_v1.py`, `answer_v2.py` | the answering engines, one per version: `answer-v2` (default, paper 04) checks every premise of a question against the measurements and answers, asks which one or declines in fixed words; `answer-v1` (baseline) looks up what was measured about the objects a question names, with counts, relations and comparisons decided in code |
| `presupposition.py`, `answerability.py`, `measured_scene.py` | answer-v2's parts: what a question takes for granted, the decision rule, and the measured scene the rule checks and the answer is phrased from |
| `agent.py`, `skills.py`, `capabilities.py`, `verify.py`, `trace.py` | Brain v2 (`brain: v2`): one turn of the conversation as a language model with the robot's tools, the tools and the gate every call passes, the check of every stated distance, per-turn traces |
| `conversation.py`, `hearing.py`, `onboarding.py` | the wake phrase and the conversation window; misheard object names matched to the detector's; activation and what to keep an eye out for |
| `episodic.py`, `clock.py`, `object_facts.py`, `map_graph.py` | the episodic memory (SQLite with full-text search), how to say when, what is said from the place's object map, RTAB-Map's node poses |
| `llm_client.py`, `llm_settings.py` | the language model clients (local Ollama or Google Gemini) and the mode the robot keeps |
| `brain_node.py` | the ROS node |

## Versions

| Parameter | Versions | Default |
|---|---|---|
| `answer_engine` | `answer-v1` (look-up baseline), `answer-v2` (measurement-grounded abstention, [paper 04](../../papers/04-measurement-grounded-abstention/)) | `answer-v2` |
| `brain` | `rules` (the rule-based conversation), `v2` (the language model with the robot's tools) | `v2` |

Both brains answer a question about particular objects with the selected answering engine; replays take the same
choice (`--answer-engine`) and every recorded session names the engine it ran.

## Node `brain`

Subscribes to `/cognitus/scene_graph`, `/cognitus/heard`, `/cognitus/question`, `/cognitus/speaking`,
`/cognitus/person_speaking` and `/cognitus/perception/labels`; calls `/cognitus/find_objects`; publishes
`/cognitus/utterance`, `/cognitus/asked` (each question taken, as understood), `/cognitus/scene/view` and
`/cognitus/names/preload` (a search may follow: perception loads its name encoder). The full interface is in the
node's docstring. Parameters: [`config/brain.yaml`](config/brain.yaml); the launch files set the databases under
`data_dir`. Tests: `make test` (on the robot).
