cmake_minimum_required(VERSION 3.8)
project(cognitus_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/ObjectObservation.msg"
  "msg/SpatialRelation.msg"
  "msg/SceneGraph.msg"
  "msg/SupportEdge.msg"
  "msg/ContextTag.msg"
  "msg/Utterance.msg"
  "msg/SpeechAudio.msg"
  "msg/FoundObject.msg"
  "msg/MatchedName.msg"
  "msg/SceneReset.msg"
  "msg/DatasetFrame.msg"
  "msg/Place.msg"
  "srv/FindObjects.srv"
  "srv/SelectInput.srv"
  "srv/DatasetCommand.srv"
  "srv/PlaceCommand.srv"
  DEPENDENCIES builtin_interfaces geometry_msgs std_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
