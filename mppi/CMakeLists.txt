cmake_minimum_required(VERSION 3.5)
project(mppi)

# Find dependencies
foreach(PACKAGE
  ament_cmake
  ament_cmake_python
  rclpy
  geometry_msgs
  nav_msgs
  ackermann_msgs
  visualization_msgs)

  find_package(${PACKAGE} REQUIRED)

endforeach()

# Native kernel for the opt-in curvature detour planner.
add_library(mppi_detour SHARED src/detour_dp.c src/obstacle_grid.c)
set_target_properties(mppi_detour PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON)
target_compile_options(mppi_detour PRIVATE -O3 -ffp-contract=off)
target_link_libraries(mppi_detour PRIVATE m)
install(TARGETS mppi_detour LIBRARY DESTINATION lib/${PROJECT_NAME})

# Install Python modules
ament_python_install_package(${PROJECT_NAME})
install(FILES scripts/detour_native.py DESTINATION lib/${PROJECT_NAME})

# Install Python executables
install(PROGRAMS
  scripts/mppi_node.py
  scripts/opponent_node.py
  scripts/latency_node.py
  scripts/scan_box_node.py
  scripts/lines.py
  scripts/pose_fusion.py
  scripts/pose_fusion_node.py
  scripts/h2h.py
  scripts/utils.py
  DESTINATION lib/${PROJECT_NAME}
)

# Install the launch files: the autograder starts your nodes with them
install(DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)

# Install the waypoint files, so the node finds them wherever the package is built
install(DIRECTORY waypoints maps config
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # uncomment the line when a copyright and license is not present in all source files
  #set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # uncomment the line when this package is not in a git repo
  #set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
