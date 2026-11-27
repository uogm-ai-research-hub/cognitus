# One detected object, its depth descriptor and its tracked identity.

uint32 track_id              # 0 until the tracker has seen it
string name                  # the name said, with a number ("chair#2", "furniture#1"), by the naming engine;
                             # empty until confirmed, and under naming-v2 until the rule names the track
string label                 # the label the tracker has committed to (raw detector label until confirmed)
string[] label_alternatives  # other labels with a sizeable share of the tracked evidence
string[] name_alternatives   # the kinds the robot may say it could also be (naming-v1; empty under naming-v2)
float32 label_certainty      # share of the tracked evidence behind label, in [0, 1]
float32 confidence           # detector score in [0, 1]
bool confirmed               # seen in enough consecutive frames to be trusted
float32[4] bbox              # x_min, y_min, x_max, y_max in colour-image pixels
float32 bearing_deg          # horizontal angle from straight ahead, + = right: about the gravity vertical (srm-v3),
                             # else of the box centre from the optical axis
float32 range_m              # horizontal distance from the camera, m (srm-v3; NaN otherwise)
float32 low_m                # height of the object's lowest points (5 %) along gravity, relative to the camera, m
float32 high_m               # height of its highest points (95 %), relative to the camera, m (both NaN without gravity)
float32[] world              # the centroid x, y, z in the map frame, m; empty when the robot's pose is not known
float32[] colour             # srm-v3/v4: its colour (cognitus_spatial.appearance): hue histogram (12 bins of 30
                             # degrees), then dark, grey, light; sums to 1; empty when too little of it was read
float32 width_m              # srm-v3/v4: its size from its points: the long side of its plan and its height along
float32 height_m             # gravity, m (NaN: unknown)
bool extent_whole            # seen whole (not cut by the image's edge, not hidden): the size is not a lower bound
float32[] colour_names       # its basic colour terms (cognitus_spatial.colour_names.NAMES): each one's share over
                             # its mask in a lit frame; empty when not read (unlit, no mask, unconfirmed)

# Depth descriptor (NaN fields when depth_quality is UNKNOWN)
string depth_quality         # KNOWN | NOISY | UNKNOWN
float32 depth_p10            # m, near surface of the object
float32 depth_p50            # m, median depth
float32 depth_p90            # m, far surface of the object
float32 depth_sigma          # m, half inter-decile spread
float32 valid_ratio          # share of box pixels with a usable depth reading
geometry_msgs/Point position # 3D centroid in the camera optical frame (x right, y down, z forward), m
float32[] contour            # instance-mask outline, x0 y0 x1 y1 ... in colour-image pixels; empty without a mask
