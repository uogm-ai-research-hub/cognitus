"""The motion stack's helper nodes in one process (each stays its own node: they share only the interpreter):

* ``base_state`` (:mod:`cognitus_motion.base_node`): the vendor's base status as one base state;
* ``drop_detector`` (:mod:`cognitus_motion.drop_node`): the edges of drops as obstacle points, and their memory;
* ``nav_supervisor`` (:mod:`cognitus_motion.nav_supervisor`): Nav2 for the drive the base is in;
* ``place_manager`` (:mod:`cognitus_motion.place_node`): which of the robot's places it is in;
* ``mission_manager`` (:mod:`cognitus_motion.mission_node`): a person's commands and exploring, through Nav2;
* ``description_follower`` (:mod:`cognitus_motion.description_node`): the robot's description on the camera's
  measured tilt.

One Python process instead of six saves the memory of five interpreters and ROS contexts on a computer that also
runs perception and a language model, and the nodes that need transforms share one buffer (TF is read once). The
governor is not among them: the last gate before the wheels runs alone.  One thread runs every callback: none of
them waits (the navigation supervisor's stop of Nav2 is moved on by its timer; the mission manager chooses exploring's
next view on a thread of its own, a choice taking up to a second here), and rclpy's single-threaded executor
costs much less per message than its multi-threaded one, which hands each callback to a thread pool.  SIGINT and
SIGTERM end it through its own handler (rclpy's is off), so Nav2, which the navigation supervisor runs as a child
launch, is always stopped with it; once the stop has begun, further signals are ignored (a second one used to cut
the stop of Nav2 short when the motion unit's stop reached every process as well as the launch, before
KillMode=mixed).
"""

from __future__ import annotations

import signal

import rclpy
from rclpy.executors import SingleThreadedExecutor

from .base_node import BaseNode
from .description_node import DescriptionNode
from .drop_node import DropNode
from .mission_node import MissionNode
from .nav_supervisor import NavSupervisor
from .place_node import PlaceNode


def _interrupt(_signum, _frame) -> None:
    raise KeyboardInterrupt


def main() -> None:
    try:                                                # the stop of Nav2 must run on SIGINT and SIGTERM alike
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except ImportError:                                 # pragma: no cover - an rclpy without the option
        rclpy.init()
    signal.signal(signal.SIGINT, _interrupt)
    signal.signal(signal.SIGTERM, _interrupt)
    missions = MissionNode()                            # its transform buffer serves the other nodes too
    places = PlaceNode(missions.tf)
    nodes = [BaseNode(), DropNode(missions.tf), NavSupervisor(missions.tf), missions, places, DescriptionNode()]
    executor = SingleThreadedExecutor()
    for node in nodes:
        executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    except Exception:                                    # raised by a callback the stop overtook (it published
        if rclpy.ok():                                   # after the context was shut down): the stop's, no fault
            raise
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)    # the stop is under way: a repeated signal must not cut it
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        missions.close()                                # no request left behind, no view being chosen
        nodes[2].close()                                # Nav2 stopped with its supervisor
        places.close()                                  # the places saved
        for node in nodes:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
