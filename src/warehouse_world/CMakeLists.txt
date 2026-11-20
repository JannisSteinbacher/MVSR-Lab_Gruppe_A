cmake_minimum_required(VERSION 3.8)
project(warehouse_world)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY launch models worlds meshes config maps
  DESTINATION share/${PROJECT_NAME}
)

install(
  PROGRAMS
    scripts/linear_marker_mover.py
    scripts/nav2_go_to.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
