cmake_minimum_required(VERSION 3.8)
project(multi_ppp_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "action/ExecuteTask.action"
  "msg/ProhibitedContact.msg"
  "srv/CheckStandby.srv"
  "srv/CaptureScene.srv"
  "srv/ObserveStandby.srv"
)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
