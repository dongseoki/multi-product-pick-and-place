cmake_minimum_required(VERSION 3.8)
project(multi_ppp_bringup)

find_package(ament_cmake REQUIRED)
find_package(multi_ppp_interfaces REQUIRED)
find_package(mujoco_ros2_control_plugins REQUIRED)
find_package(pluginlib REQUIRED)

add_library(standby_monitor SHARED src/standby_monitor.cpp)
target_compile_features(standby_monitor PRIVATE cxx_std_17)
ament_target_dependencies(standby_monitor multi_ppp_interfaces mujoco_ros2_control_plugins pluginlib)
pluginlib_export_plugin_description_file(mujoco_ros2_control_plugins standby_plugins.xml)
install(TARGETS standby_monitor LIBRARY DESTINATION lib)

install(DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)

install(DIRECTORY config
  DESTINATION share/${PROJECT_NAME}
)

set(V0_SCENE "${CMAKE_CURRENT_SOURCE_DIR}/../../scenes/v0.xml")
set(V0_ROBOT "${CMAKE_CURRENT_SOURCE_DIR}/../../scenes/_mycobot/robot.xml")
set(V0_URDF "${CMAKE_CURRENT_SOURCE_DIR}/../../scenes/_mycobot/mycobot.urdf")
if(NOT EXISTS "${V0_SCENE}" OR NOT EXISTS "${V0_ROBOT}" OR NOT EXISTS "${V0_URDF}")
  message(FATAL_ERROR
    "Missing MuJoCo or ROS v0 model. Run scripts/prepare_v0_robot.py before colcon build.")
endif()

install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../scenes/"
  DESTINATION share/${PROJECT_NAME}/scenes
)

# Reuse the exact camera, calibration and detector modules exercised by the v0 tests.
set(VISION_DIR "${CMAKE_CURRENT_SOURCE_DIR}/..")
install(FILES "${VISION_DIR}/rgb_camera.py" "${VISION_DIR}/calibration.py"
  "${VISION_DIR}/vision_targets.py"
  DESTINATION share/${PROJECT_NAME}/python/src)
get_filename_component(UV_SITE "${CMAKE_CURRENT_SOURCE_DIR}/../../.venv/lib/python3.12/site-packages" ABSOLUTE)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/uv_site.txt" "${UV_SITE}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/uv_site.txt" DESTINATION share/${PROJECT_NAME})

ament_package()
