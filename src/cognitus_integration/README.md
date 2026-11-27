# cognitus_integration

Launch files (package version 1.1.0). None of them starts the drive base, navigation or anything on `cmd_vel`.

| Launch | Starts |
|---|---|
| `cognitus_core.launch.py` | perception, brain, tts, stt: identical on the robot and in simulation |
| `limo_pro.launch.py` | the core with the `limo_dabai` profile, speaker and microphone, hardware discovery, the dataset player and the camera supervisor (the camera runs only while it is perception's input); `perception` / `brain_voice` select one half |
| `camera_dabai.launch.py` | the ORBBEC Dabai driver plus software depth registration; started and stopped by the camera supervisor |
| `sim.launch.py` | the core with the `nyu_kinect` profile, plus the virtual camera, a scenario's simulated person and the session recorder; ends by itself when the sequence is over |

```bash
ros2 launch cognitus_integration limo_pro.launch.py
ros2 launch cognitus_integration sim.launch.py scenario:=<file.yaml> session:=<dir>
```

Every launch takes `models_dir` (all model files, default `/models`, the containers' mount); the core and the robot
launch also take `data_dir` (persistent data such as the episodic memory, default `/workspace/data`), and the
simulation takes `data_root` (the folder the scenario's sequence path is relative to, default `/workspace`). On the LIMO
Pro COGNITUS runs natively (system ROS 2 Humble, a Python virtual environment, both set up by `scripts/install.sh`), and
`scripts/run_stack.sh` (the `cognitus-stack` service) passes the installation's own folders:

```bash
./scripts/run_stack.sh                   # models_dir:=<repository>/models data_dir:=<repository>/data
```

The launch-argument values reach each node as a parameter file written under the node's own name, so they override
the packaged configuration on ROS 2 Foxy too (Foxy ranks a node's own section above the `/**` section launch_ros
writes for a dict).
