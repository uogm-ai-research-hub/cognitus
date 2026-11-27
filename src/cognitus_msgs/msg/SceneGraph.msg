# The typed scene graph of one RGB-D frame.

std_msgs/Header header            # stamp and frame of the colour image it was computed from
string engine                     # relation engine that produced it, e.g. "srm-v3"
ObjectObservation[] objects
SpatialRelation[] relations       # srm-v3/v4: without the edges msg_to_frame rebuilds (cognitus_spatial.compact)
SupportEdge[] support             # srm-v3: one per object that has a support edge
ContextTag[] context              # detections that are not objects (places, floor, materials ...)
string gravity                    # srm-v3: where "up" came from: mount | depth | none
float32 camera_height_m           # srm-v3: the camera's height above the measured floor, m (NaN when none is seen)
float32 detect_ms
float32 depth_ms
float32 relations_ms
uint32 width                      # the colour image's size, pixels
uint32 height
float32[] intrinsics              # fx fy cx cy of the colour image, pixels (empty: unknown)

# Stage 3, when the motion stack knows where the camera is (empty otherwise): what the object map needs to tell an
# object it did not see from one it could not see
float64[] camera_pose             # the colour camera's optical frame in the map at the image's time: x y z qx qy qz qw
uint16 depth_view_rows            # the coarse depth view (cognitus_spatial.depth_view): blocks down and across
uint16 depth_view_cols
uint16[] depth_view               # the median depth of each block, mm, row by row (0: not measured)
