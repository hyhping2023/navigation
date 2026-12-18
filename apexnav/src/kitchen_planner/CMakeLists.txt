cmake_minimum_required(VERSION 3.0.2)
project(kitchen_planner)
set(CMAKE_CXX_STANDARD 14)
find_package(catkin REQUIRED COMPONENTS roscpp rospy sensor_msgs nav_msgs geometry_msgs std_msgs cv_bridge
  message_generation plan_env path_searching trajectory_manager vis_utils lkh_mtsp_solver)
find_package(Eigen3 REQUIRED)
find_package(PCL REQUIRED)
find_package(OpenCV REQUIRED)
find_package(ompl REQUIRED)
add_service_files(FILES GetPlan.srv)
generate_messages(DEPENDENCIES sensor_msgs nav_msgs geometry_msgs plan_env std_msgs)
catkin_package(CATKIN_DEPENDS message_runtime plan_env path_searching trajectory_manager)
include_directories(include ${catkin_INCLUDE_DIRS} ${EIGEN3_INCLUDE_DIR} ${PCL_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS} ${OMPL_INCLUDE_DIRS}
  ../planner/exploration_manager/include)
add_executable(kitchen_planner_node src/kitchen_planner_node.cpp
  ../planner/exploration_manager/src/exploration_manager.cpp)
add_dependencies(kitchen_planner_node ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(kitchen_planner_node ${catkin_LIBRARIES} ${PCL_LIBRARIES} ${OpenCV_LIBRARIES})
