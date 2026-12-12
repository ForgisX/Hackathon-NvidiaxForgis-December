cmake_minimum_required(VERSION 3.8)
project(robot_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/RobotState.msg"
  "msg/RobotCapabilities.msg"
  "action/MoveJ.action"
  "action/MoveL.action"
  "action/MoveC.action"
  "srv/Command.srv"
  "srv/SetOutput.srv"
  "srv/SetToolOutput.srv"
  "srv/ServoPoseTrajectory.srv"
  "srv/ServoTrajectory.srv"
  DEPENDENCIES builtin_interfaces geometry_msgs std_msgs trajectory_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
