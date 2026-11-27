# An object located by an open-vocabulary search, measured by the depth-aware layer.

string query                  # the phrase searched for; empty for other objects seen during the search
float32 age_s                 # how old the view it was found in is
ObjectObservation observation # box, depth descriptor and 3D position in that view
string[] relation_labels      # typed relations with the confirmed objects of that view, this object being
uint32[] relation_tracks      # the subject: relation_labels[i] with the object of track relation_tracks[i]
