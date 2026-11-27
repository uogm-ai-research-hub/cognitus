"""COGNITUS Console: the robot's screen and the source of the demo videos.

A small aiohttp server feeds one web front end from either a recorded session (replay) or the live ROS 2 stack; the
messages are built in :mod:`cognitus_console.state`.
"""

PROTOCOL = 1
