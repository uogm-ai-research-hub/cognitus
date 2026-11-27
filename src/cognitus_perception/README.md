# cognitus_perception

ROS 2 node that turns aligned RGB-D frames into typed, tracked scene graphs
using `cognitus_spatial` (package version 4.0.0, spatial perception v4).

**Node `perception`** (`perception_node`)

| | Name | Type |
|---|---|---|
| sub | `/camera/color/image_raw` | `sensor_msgs/Image` (bgr8/rgb8) |
| sub | `/camera/depth/image_raw` | `sensor_msgs/Image` (16UC1 mm or 32FC1 m, registered to colour) |
| sub | `/camera/color/camera_info` | `sensor_msgs/CameraInfo` |
| sub (input `dataset`) | `/cognitus/dataset/color/image_raw`, `…/depth/image_raw`, `…/color/camera_info` | the dataset player's recorded scenes |
| srv | `/cognitus/input/select` | `cognitus_msgs/srv/SelectInput` (`camera` / `dataset`, at run time) |
| pub | `/cognitus/input/active` | `std_msgs/String` (JSON, latched: input, topics, sensor profile, depth range) |
| pub / sub | `/cognitus/scene/reset` | `cognitus_msgs/SceneReset` (a new world: tracks and keyframes start again) |
| pub | `/cognitus/scene_graph` | `cognitus_msgs/SceneGraph` (objects, relations with `unknown`, support edges, context tags, gravity source, engine) |
| pub | `/cognitus/searches` | `std_msgs/String` (JSON log of searches) |
| pub (optional) | `/cognitus/perception/debug_image` | `sensor_msgs/Image` |
| srv | `/cognitus/find_objects` | `cognitus_msgs/srv/FindObjects` |
| sub | `/cognitus/names/preload` | `std_msgs/Empty` (the brain asks the language model what a question is about: load the name encoder) |
| pub | `/cognitus/camera/mount` | `std_msgs/String` (JSON, latched: the camera mount measured from the floor, set by hand or assumed; its depth noise law) |
| sub | `/cognitus/console/mount` | `std_msgs/String` (JSON: `{"action": "measure"}` or `{"action": "set", "pitch_deg", "roll_deg", "height_m"}`) |

Continuous perception runs the prompt-free detector (`detector.model`,
YOLOE-26s-seg-pf: instance masks for 4,585 names; its TensorRT engine
`<stem>_fp16.engine` next to the weights is used when it exists, built on the
robot by the installer, again with `make engine`) and the relation engine
`relation_engine` (`srm-v4` by default; `srm-v3`, the frozen baseline, `srm-v2` and
`srm-v1` selectable). Searches by name
match each name to one of the detector's labels (`search.text_encoder`,
YOLOE's MobileCLIP, with the embeddings cached in `search.name_index`; the
encoder is loaded in the background on the brain's `/cognitus/names/preload`
and only used for a phrase not embedded before), look for that label in the
keyframe buffer and read what they find from that view's relation engine
results, together with the objects of that view. srm-v3's depth-only stages
(gravity, grid, structure) run on a worker thread while the detector runs;
the outlines of the masks are computed only for confirmed objects.

**Node `camera_supervisor`**: the robot's camera runs only while it is
perception's input, so its driver and the registration leave their memory to
the stack while recorded scenes play. It follows `/cognitus/input/active` and
`/cognitus/platform` (a depth camera present), starts `ros2 launch
<camera_launch>` in its own process group when the camera is selected and
stops the group (SIGINT, then SIGTERM, SIGKILL) when another input is or the
node ends. It latches `/cognitus/camera/state` (`std_msgs/String`, JSON
`{"state", "reason"}`: `unavailable`, `off`, `starting`, `on` once the
registered camera info arrives, `failed` when the launch ends by itself or
gives no frame within `start_timeout_s`). `camera_control.py` holds the
ROS-free rule.

**Node `depth_registration`** (`registration_node`): the Dabai's depth
registered to its colour camera in software from the factory calibration
(the colour stream is a separate UVC device), published as the
`/camera/...` triple perception's `camera` input reads. It registers on
demand: the newest pair once perception has published the graph of the
previous one (`ready_topic`, received without decoding; after
`ready_timeout_s` anyway), at most at perception's rate (`max_rate_hz`, passed
by the camera supervisor), with a compiled footprint and z-buffer kernel.
It undoes the depth camera's lens distortion, validates the depth-to-colour
rotation and baseline at start, checks the colour/depth edge alignment per
image quadrant (first pair, then every minute) and the colour/depth time
offsets, and latches the result on `/cognitus/camera/check` (JSON) for the
Console.

**Camera mount** (in `perception`): with the robot's camera as the input,
the mount (pitch, roll, height above the floor) and the depth noise law are
measured from the floor while the robot stands still
(`cognitus_spatial/mount.py`: an inverse-depth weighted floor fit); at once
when `camera.mount_file` holds none, again after a drift beyond about 1.25°,
and on the Console's request. The physical engines (srm-v3, srm-v4) reason with it (gravity and H0), the
tracker and the brain's distance comparisons use its noise law.

Parameters are in [`config/perception.yaml`](config/perception.yaml): the
input at start and each input's topics and sensor profile (`camera.*`,
`dataset.*`), detector and search models, `relation_engine`, tracker and
search buffer; the launch files set the model paths from `models_dir`. Only
the subscriptions of the input in use exist; `inputs.py` holds the ROS-free
selection rule.
Frames that arrive while one is being processed are dropped, so the graph
always describes the latest view. `conversions.py` maps between ROS messages
and `cognitus_spatial` types without `cv_bridge`.
