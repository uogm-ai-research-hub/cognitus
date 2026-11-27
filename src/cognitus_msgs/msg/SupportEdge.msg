# srm-v3: what holds objects[subject].

uint16 subject
int16 holder         # index of the holding object; -1 when the holder is not a detected object
string holder_kind   # object | floor | surface (a structure surface no object owns) | hidden | none
string type          # ground | below (carried from underneath) | behind (hangs on / fixed into a surface)
bool measured        # decided by a measurement (depth or image test) rather than a prior or a default
string evidence      # depth | image | prior | default | probe
