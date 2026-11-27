# A typed directed edge of the scene graph: objects[subject] <relation> objects[object].

uint16 subject
uint16 object
string relation   # srm-v3: left_of right_of above below in_front_of behind near on attached_to coplanar
                  #         occludes occluded_by overlap
                  # srm-v1/v2: left_of right_of above below near_refined overlap_refined on_refined
                  #         in_front_of behind occludes occluded_by near_three_d coplanar
float32 value     # the measurement that decided it (m, degrees, share or IoU); NaN when none applies
bool unknown      # srm-v3: the sensor could not decide the relation (kept, never voiced)
