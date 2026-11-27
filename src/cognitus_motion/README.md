# cognitus_motion

Motion and navigation of COGNITUS on the standard ROS 2 navigation stack (package version 2.0.0, motion v2). The
core is robot-independent: a robot is described by a profile, and its base reaches the core through an adapter.
Nothing moves unless the motion stack was started (`scripts/motion.sh`) and the robot was activated; every velocity
passes the collision monitor and the motion governor.

| Module | What it does |
|---|---|
| `robot.py`, `adapters/` | the robot profile (`config/robots/<robot>/`: outline, drive, sensors, limits) and the base's own status message turned into one `BaseState` (`agilex_limo.py` for the LIMO's `limo_base`) |
| `kinematics.py` | what each kind of drive can do with a velocity (differential, Ackermann, omnidirectional), one class per drive |
| `description.py`, `description_node.py` | the robot as a URDF from its profile, kept on the camera's measured tilt and height |
| `drops.py`, `drop_node.py` | where the floor ends (a step, a stair, a platform edge) from the depth camera, as obstacle points remembered in the map |
| `mapping.py` | RTAB-Map configured for the sensors the profile places on the base (`config/rtabmap.yaml`) |
| `places.py`, `place_node.py` | the robot's places: one RTAB-Map map each, which one it is in, and whether it was carried |
| `navigation.py`, `nav_supervisor.py` | Nav2 and the Collision Monitor for the drive the base is in (`config/nav2/`: shared, per drive, behaviour trees), restarted when the drive changes |
| `governor.py`, `governor_node.py` | the motion governor: the only publisher of what the base drives; caps speed and acceleration to the drive's limits and sends zero whenever the activation, the stop latch, a sensor or the base is in doubt |
| `commands.py` | the fixed set of spoken motion commands, validated in code before anything moves |
| `missions.py`, `mission_node.py` | missions (a command, exploring, going home) turned into Nav2 actions, and which one goes first (stop before a command, a command before exploring) |
| `frontiers.py`, `coverage.py` | exploring: frontiers of the known map (Yamauchi, 1997) and what the camera has not yet seen of a place |
| `base_node.py`, `support_node.py`, `ros.py` | the base status node, the helper nodes in one process, the shared QoS |

Launch files: `launch/motion.launch.py` (everything that runs for a whole run, for the robot a profile describes) and
`launch/navigation.launch.py` (started by the navigation supervisor, not by hand). The design, its safety chain and
its tests: [docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md) and
[docs/MODULES.md](../../docs/MODULES.md#6-motion-and-navigation). Tests: `make test` (on the robot).
