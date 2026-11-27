# Where the robot is: the place it recognised, or a new one (latched on /cognitus/place by the place manager).
# A place is a map of the robot's map library (RTAB-Map's maps joined by a recognised loop closure are one place).

uint8 NONE = 0            # no map runs (the motion stack is off): the robot does not know places
uint8 RECOGNISING = 1     # a map runs and the robot is finding out whether it knows the place
uint8 KNOWN = 2           # a place it has mapped before
uint8 NEW = 3             # a place it has not seen before (being mapped now)
uint8 MOVED = 4           # it was lifted and carried: where it is will be found again once it is set down

std_msgs/Header header
uint8 state
string id                 # stable across visits ("place-3"); empty while RECOGNISING or NONE
string name               # given by the operator; empty until named
bool explored             # explored to its end at least once
string[] aliases          # ids of places found to be this one (their memories belong to it now)
