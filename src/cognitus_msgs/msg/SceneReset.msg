# A new world: another recorded scene, a scene started again, or another input.  Every node drops what it knows
# about the scene (tracks, keyframes, scene memory, conversation) and ignores data stamped before ``stamp``.
builtin_interfaces/Time stamp
string input         # the perception input of the new world: dataset | camera
string scene         # dataset scene id; empty for the camera
string reason        # what happened, for logs ("load kitchen_0010", "restart", "input camera")
