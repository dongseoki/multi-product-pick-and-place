cmake_minimum_required(VERSION 3.8)
project(multi_ppp_bringup)

find_package(ament_cmake REQUIRED)

install(DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)

install(DIRECTORY config
  DESTINATION share/${PROJECT_NAME}
)

set(V0_SCENE "${CMAKE_CURRENT_SOURCE_DIR}/../../scenes/v0.xml")
set(V0_ROBOT "${CMAKE_CURRENT_SOURCE_DIR}/../../scenes/_mycobot/robot.xml")
if(NOT EXISTS "${V0_SCENE}" OR NOT EXISTS "${V0_ROBOT}")
  message(FATAL_ERROR
    "MuJoCo v0 assets are missing. Run scripts/prepare_v0_robot.py before colcon build.")
endif()

install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../scenes/"
  DESTINATION share/${PROJECT_NAME}/scenes
)

ament_package()
