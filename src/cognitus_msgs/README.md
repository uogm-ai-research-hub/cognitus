# cognitus_msgs

The typed interfaces between the COGNITUS modules (package version 1.6.0).

| Interface | What it carries |
|---|---|
| `SceneGraph` | one frame: the engine that produced it, `objects`, `relations`, `support` (srm-v3), `context`, `gravity` (`mount` / `depth` / `none`), stage times |
| `ObjectObservation` | one object: tracked identity and label belief, box, depth descriptor, 3D position, instance-mask outline |
| `SpatialRelation` | a typed edge with the measurement that decided it; `unknown` when the sensor could not decide (kept, never voiced) |
| `SupportEdge` | srm-v3: what holds an object (object, floor, surface, hidden), how (`ground`, `below`, `behind`), whether measured, and the evidence |
| `ContextTag` | a detection that is not an object (place, structure, material, abstract, image, part), with confidence and image coverage |
| `FoundObject` | an object found by a search by name, with its relations in that view |
| `Utterance`, `SpeechAudio` | what the robot said and why; the sound of a sentence or of one of its parts, naming its whole sentence |
| `SceneReset` | a new world (another scene, a scene started again, another input): every node drops its scene state |
| `DatasetFrame` | a frame the dataset player published: its images' stamp, the scene and the frame number (the picture of a scene graph, on disk) |
| `Place` | where the robot is: finding out, a place it knows, a new one, carried (or no map running), with the place's id, name and the places found to be it |
| `srv/FindObjects` | search the last seconds of perception by name |
| `srv/SelectInput` | switch perception between the dataset player and the robot's camera at run time |
| `srv/DatasetCommand` | load / play / pause / stop / loop a recorded scene on the dataset player |
| `srv/PlaceCommand` | rename a place, or forget every place and map (served by the place manager; no client yet) |

See the `.msg` / `.srv` files for field documentation.
