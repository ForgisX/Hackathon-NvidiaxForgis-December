"""Thin client around MoveIt's standard planning interfaces (the lead's spec, §1, "Optional helper"):
plan_to_joints, plan_to_pose (straight lines: Pilz LIN through a motion profile). Plans only: the trajectory is then sent to the robot node's
/robot/execute_trajectory by the application (spec §6). Runs on the caller's node, spun by the caller's executor or by
these methods while they wait (spin.Waiter)."""

import math
import time
from dataclasses import replace
from typing import Any

from geometry_msgs.msg import Point, Pose
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (
    Constraints,
    JointConstraint,
    MotionPlanRequest,
    MoveItErrorCodes,
    OrientationConstraint,
    PositionConstraint,
    RobotState,
)
from moveit_msgs.srv import GetPositionFK
from rclpy.action import ActionClient
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from trajectory_msgs.msg import JointTrajectory

from cell_skills.arm import CONTINUOUS, GROUP, JOINTS
from cell_skills.motion_profiles import TYPES, Profile, cell_limits, load_profiles, tool_point
from cell_skills.spin import Waiter, callbacks

TIP = "tcp"  # the tool point (cell_description/urdf/cell.urdf.xacro)
# MoveIt's planning frame (the model's root). The programs' "base" is turned arm.yaml's base_yaw_deg from it (arm.py)
FRAME = "world"
# a speed set by `speeds` accelerates at its own fraction of the maximum, but at least this one: a slow motion
# still starts and stops briskly (0.1: 0.31 rad/s^2, 0.2 m/s^2, about the profiles' own)
ACCEL_FLOOR = 0.1


def _joint_range(name: str, low: float, high: float) -> JointConstraint:
    """A joint inside [low, high] (rad)."""
    return JointConstraint(
        joint_name=name,
        position=(low + high) / 2,
        tolerance_above=(high - low) / 2,
        tolerance_below=(high - low) / 2,
        weight=1.0,
    )


class PlanningClient:
    """Plans with move_group; every plan_* returns (JointTrajectory or None, message)."""

    def __init__(
        self,
        node,
        velocity_scaling: float = 0.064,  # for profiles that don't set one: 0.2 rad/s (x pi rad/s, the UR5e's)
        acceleration_scaling: float = 0.095,  # 0.3 rad/s^2
        profiles_file: str | None = None,
    ):
        self.node = node
        self.waiter = Waiter(
            node
        )  # spins the node while waiting, unless the caller's executor does
        group = callbacks()
        # the motion profiles (config/motion_profiles.yaml): checked here, so a mistake stops the program at start
        self.profiles = load_profiles(profiles_file)
        self.limits = (
            cell_limits()
        )  # the cell's joint ranges (the profile's joint_limits.yaml), rad
        self.velocity_scaling, self.acceleration_scaling = velocity_scaling, acceleration_scaling
        # profile -> speed factor (0..1, of joint_limits.yaml's or the tool's maximum) in place of its scaling: the
        # caller's Speed (e.g. a speed slider). Its acceleration the same factor, at least ACCEL_FLOOR
        self.speeds: dict[str, float] = {}
        self.joints: Any = None  # latest /robot/joint_states (the robot node's)
        node.create_subscription(
            JointState,
            "/robot/joint_states",
            lambda m: setattr(self, "joints", m),
            10,
            callback_group=group,
        )
        self.move = ActionClient(
            node, MoveGroup, "/move_action", callback_group=group
        )  # action client: sends goals to move_group's planning action
        self.fk = node.create_client(
            GetPositionFK, "/compute_fk", callback_group=group
        )  # service client: asks move_group for forward kinematics
        # plan from these joints (UR order, rad) instead of the arm's: to plan several moves ahead, or rehearse a
        # sequence without moving. None: from where the arm is (the default). tcp_pose() follows it too
        self.plan_from: list[float] | None = None

    def wait(self, future, timeout: float = 30.0):
        """The future's result, or None after timeout (spins the node meanwhile, unless an executor does)."""
        return self.waiter.wait(future, timeout)

    def ready(self, timeout: float = 10.0) -> bool:
        """Joint states received and move_group's interfaces available."""
        end = time.time() + timeout
        while self.joints is None and time.time() < end:
            self.waiter.spin(0.1)
        return (
            self.joints is not None
            and self.move.wait_for_server(timeout_sec=timeout)
            and self.fk.wait_for_service(timeout_sec=timeout)
        )

    def current_joints(self) -> list[float]:
        """The arm's joints now, in UR order (rad)."""
        by_name = dict(zip(self.joints.name, self.joints.position, strict=True))
        return [by_name[j] for j in JOINTS]

    def state(self) -> RobotState:
        """The state plans start from: the arm's, or plan_from's joints when set."""
        if self.plan_from is not None:
            return RobotState(
                joint_state=JointState(name=list(JOINTS), position=list(self.plan_from)),
                is_diff=False,
            )
        return RobotState(joint_state=self.joints, is_diff=False)

    def tcp_pose(self) -> Pose:
        """The tool point's pose now, in FRAME (forward kinematics by move_group)."""
        request = GetPositionFK.Request(fk_link_names=[TIP], robot_state=self.state())
        request.header.frame_id = FRAME
        return self.wait(self.fk.call_async(request)).pose_stamped[0].pose

    # take joints pose and transform it in a Moveit goal (not just "these joitns angles") but a set of conditions
    # build constraints internally then returns a trajectory
    # -> are the joints within 0.001 rad of the target
    def profile(self, name: str, planner: str | None = None) -> Profile | None:
        """The motion profile `name` (None: unknown), its speed as `speeds` sets it; planner: its type replaced (a key
        of TYPES)."""
        p = self.profiles.get(name)
        if p is not None and planner is not None:
            if planner not in TYPES:
                raise ValueError(f"unknown planner {planner!r} (known: {', '.join(TYPES)})")
            p = replace(p, type=planner)
        speed = self.speeds.get(name)
        if p is None or speed is None:
            return p
        return replace(p, velocity_scaling=speed, acceleration_scaling=max(speed, ACCEL_FLOOR))

    def plan_to_joints(
        self, joints: list[float], profile: str = "free", planner: str | None = None
    ) -> tuple[JointTrajectory | None, str]:
        """Arm to the six joint values (rad). profile: its type (ompl, or ptp: Pilz's deterministic joint motion) and
        its speed; the other keys are for pose goals. planner: a type in place of the profile's (Move's OMPL fallback
        for a ptp profile: its speed and tolerances kept)."""
        p = self.profile(profile, planner)
        if p is None:
            return None, f"unknown motion profile {profile!r} (known: {', '.join(self.profiles)})"
        if p.type in ("lin", "circ"):
            return (
                None,
                f"profile {profile!r} ({p.type}) moves the tool along a line or an arc: it needs a pose target",
            )

        ##### 6 joints values goal from the list "joints" #####
        # -> here transformed into a 6 joints values + tolerance around them
        goal = Constraints(
            joint_constraints=[
                JointConstraint(
                    joint_name=n,
                    position=v,
                    tolerance_above=0.001,
                    tolerance_below=0.001,
                    weight=1.0,
                )
                for n, v in zip(JOINTS, joints, strict=True)
            ]
        )
        #######################################################

        ##### sends the goal to MoveIt/OMPL for trajectory computation and waits for results #####
        trajectory, message = self._plan(
            goal,
            planner=TYPES[p.type],
            velocity_scaling=p.velocity_scaling,
            acceleration_scaling=p.acceleration_scaling,
        )
        ####################################################################

        if trajectory is None:
            return trajectory, message

        # a goal outside the joint limits (the cell's: its profile's joint_limits.yaml) is moved to the limit by MoveIt,
        # which still reports success ("Assuming maximum bounds instead"): refuse a plan that doesn't end at the goal
        end = dict(zip(trajectory.joint_names, trajectory.points[-1].positions, strict=True))
        for name, want in zip(JOINTS, joints, strict=True):
            off = end[name] - want
            if name in CONTINUOUS:  # unlimited joint: the same angle one turn away is the same goal
                off = math.atan2(math.sin(off), math.cos(off))
            if abs(off) > 0.002:
                return None, (
                    f"goal outside the joint limits: {name} {math.degrees(want):.1f} deg, MoveIt would stop at "
                    f"{math.degrees(end[name]):.1f} deg"
                )
        return trajectory, message

    # take a pose and transform it in a MoveIt goal (not just "the tool there") but a set of conditions
    # build constraints internally then returns a trajectory
    # -> tcp within the profile's tolerances of the target ("free": 1 mm, 0.01 rad)
    # -> the arm inside the profile's and the request's joint ranges at the goal
    def plan_to_pose(
        self,
        pose: Pose,
        profile: str = "free",
        joint_ranges: dict[str, tuple[float, float]] | None = None,
        planner: str | None = None,
    ) -> tuple[JointTrajectory | None, str]:
        """Tool point to the pose (in FRAME), with a motion profile (config/motion_profiles.yaml: goal tolerances and
        joint ranges, path constraints, speed). joint_ranges {joint: (min, max) rad}: more goal ranges for this
        request only, e.g. computed from the arm's current state (where a profile also limits a joint, both apply).
        At most five joints in all: with all six, MoveIt ignores the tool pose. planner: a type in place of the
        profile's (plan_to_joints)."""

        ##### load and parses the instruction linked to the motion profile #####
        p = self.profile(profile, planner)
        if p is None:
            return None, f"unknown motion profile {profile!r} (known: {', '.join(self.profiles)})"
        if p.type == "circ":
            return (
                None,
                f"profile {profile!r} is an arc (circ): it needs a third point, use plan_arc",
            )
        ranges = dict(p.goal_joint_ranges)
        if p.type != "ompl" and joint_ranges:
            return (
                None,
                f"profile {profile!r} ({p.type}, Pilz): joint_ranges not possible, Pilz computes the motion",
            )
        #########################################################################

        ##### verify feasibility of all the joints constrained #####
        for name, (low, high) in (joint_ranges or {}).items():
            if name not in JOINTS:
                return None, f"joint_ranges: unknown joint {name!r}"
            if low > high:
                return None, f"joint_ranges: {name}: must be (min, max)"
            if name in ranges:  # the profile limits it too: both apply
                low, high = max(low, ranges[name][0]), min(high, ranges[name][1])
                if low > high:
                    return None, f"joint_ranges: {name} doesn't overlap profile {profile!r}'s range"
            cell_low, cell_high = self.limits.get(name, (-math.inf, math.inf))
            if high < cell_low or low > cell_high:
                return None, (
                    f"joint_ranges: {name} [{math.degrees(low):.0f}, {math.degrees(high):.0f}] deg is outside "
                    f"the cell's joint limits [{math.degrees(cell_low):.0f}, {math.degrees(cell_high):.0f}]"
                )
            ranges[name] = (low, high)
        if len(ranges) == len(JOINTS):
            return None, "joint ranges on all six joints: leave one free (or use plan_to_joints)"
        #############################################################

        ##### the path constraints of the profile: respected along the whole motion #####
        # ONLY FOR OMPL: Pilz (ptp / lin) computes the motion and takes no path constraints (the loader also refuses
        # a path section for them), so for Pilz the Constraints object stays empty
        path = Constraints()
        if p.type == "ompl":
            path.joint_constraints = [
                _joint_range(j, low, high) for j, (low, high) in p.path_joint_ranges.items()
            ]
            if p.keep_orientation is not None:
                keep = OrientationConstraint(
                    link_name=TIP,
                    orientation=pose.orientation,
                    absolute_x_axis_tolerance=p.keep_orientation[0],
                    absolute_y_axis_tolerance=p.keep_orientation[1],
                    absolute_z_axis_tolerance=p.keep_orientation[2],
                    parameterization=OrientationConstraint.ROTATION_VECTOR,
                    weight=1.0,
                )
                keep.header.frame_id = FRAME
                path.orientation_constraints = [keep]

            if p.tool_region is not None:  # a point of the tool stays in a box all along the motion
                point, box_min, box_max = p.tool_region
                region = PositionConstraint(link_name=TIP, weight=1.0)
                region.header.frame_id = FRAME
                # the tcp, or further along the tool axis (motion_profiles.TOOL_POINTS)
                region.target_point_offset.z = tool_point(point)
                region.constraint_region.primitives = [
                    SolidPrimitive(
                        type=SolidPrimitive.BOX,
                        dimensions=[b - a for a, b in zip(box_min, box_max, strict=True)],
                    )
                ]
                centre = Pose()
                centre.position.x, centre.position.y, centre.position.z = (
                    (a + b) / 2 for a, b in zip(box_min, box_max, strict=True)
                )
                centre.orientation.w = 1.0
                region.constraint_region.primitive_poses = [centre]
                path.position_constraints = [region]
        ##################################################################################

        ##### describe the goal by the tool: position and orientation within the profile's tolerances (+ the joint ranges) #####
        # no joint values here: MoveIt finds them (IK) while planning, inside the joint limits and the ranges
        goal = self._pose_goal(pose, p.position_tolerance, p.orientation_tolerance, ranges)
        ############################################################################################

        ##### sends the goal to MoveIt/OMPL for trajectory computation and waits for results #####
        trajectory, message = self._plan(
            goal,
            planner=TYPES[p.type],
            path=path,
            planning_time=p.planning_time,
            attempts=p.attempts,
            velocity_scaling=p.velocity_scaling,
            acceleration_scaling=p.acceleration_scaling,
        )
        ##########################################################################################

        return trajectory, message

    def plan_arc(
        self, pose: Pose, via: Point, profile: str = "arc", via_is_centre: bool = False
    ) -> tuple[JointTrajectory | None, str]:
        """Tool point along a circular arc (Pilz CIRC, like UR's movec) from where it is to the pose (in FRAME).
        via (in FRAME): a point the tool passes through on the way, or with via_is_centre the circle's centre (then
        start and pose must be at the same distance from it). The orientation turns smoothly from start to pose.
        profile: of type circ (speed, goal tolerances). Refused (not cut short) if no such arc exists: e.g. a via
        point on the straight line from start to pose, or an arc through a singularity."""
        p = self.profile(profile)
        if p is None:
            return None, f"unknown motion profile {profile!r} (known: {', '.join(self.profiles)})"
        if p.type != "circ":
            return (
                None,
                f"profile {profile!r} is of type {p.type}: plan_arc needs a profile of type circ",
            )

        ##### the third point: Pilz reads it from the path constraints, named "interim" or "center" #####
        # (not a real path constraint: one position constraint on the tool point, at that point). Pilz only reads its
        # position; MoveIt's final check (ValidateSolution) does treat it as a real one, along the whole arc: a small
        # sphere would make every point but the via point fail. So the sphere is made 2 m wide, larger than any arc
        # the UR3 can reach: always satisfied, and the final check still checks collisions and joint limits.
        aux = PositionConstraint(link_name=TIP, weight=1.0)
        aux.header.frame_id = FRAME
        aux.constraint_region.primitives = [
            SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[2.0])
        ]
        marker = Pose(position=via)
        marker.orientation.w = 1.0
        aux.constraint_region.primitive_poses = [marker]
        path = Constraints(
            name="center" if via_is_centre else "interim", position_constraints=[aux]
        )
        ####################################################################################################

        goal = self._pose_goal(pose, p.position_tolerance, p.orientation_tolerance, {})
        return self._plan(
            goal,
            planner=TYPES[p.type],
            path=path,
            velocity_scaling=p.velocity_scaling,
            acceleration_scaling=p.acceleration_scaling,
        )

    @staticmethod
    def _pose_goal(
        pose: Pose,
        position_tolerance: float,
        orientation_tolerance: float,
        joint_ranges: dict[str, tuple[float, float]],
    ) -> Constraints:
        """The goal: tool point within position_tolerance of the pose (m), orientation within orientation_tolerance
        (rad), and the arm inside the joint ranges (rad)."""
        position = PositionConstraint(link_name=TIP, weight=1.0)
        position.header.frame_id = FRAME
        position.constraint_region.primitives = [
            SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[position_tolerance])
        ]
        region = Pose(position=pose.position)
        region.orientation.w = 1.0
        position.constraint_region.primitive_poses = [region]
        orientation = OrientationConstraint(
            link_name=TIP,
            orientation=pose.orientation,
            absolute_x_axis_tolerance=orientation_tolerance,
            absolute_y_axis_tolerance=orientation_tolerance,
            absolute_z_axis_tolerance=orientation_tolerance,
            weight=1.0,
        )
        orientation.header.frame_id = FRAME
        return Constraints(
            position_constraints=[position],
            orientation_constraints=[orientation],
            joint_constraints=[
                _joint_range(j, low, high) for j, (low, high) in joint_ranges.items()
            ],
        )

    ##### Compute and return a trajectory (JointTrajectory) -> a list of multiple points over several seconds #####
    def _plan(
        self,
        goal: Constraints,
        plan_only: bool = True,
        path: Constraints | None = None,
        planning_time: float = 5.0,
        attempts: int = 1,
        velocity_scaling: float | None = None,
        acceleration_scaling: float | None = None,
        planner: tuple[str, str] = ("ompl", ""),
    ) -> tuple[JointTrajectory | None, str]:

        ##### define all the parameters of our trajectory request #####
        request = MotionPlanRequest(
            group_name=GROUP,  # which joints are allowed to move
            goal_constraints=[goal],  # the goal computed before
            pipeline_id=planner[0],  # what planner: ompl, or pilz_industrial_motion_planner
            planner_id=planner[1],  # Pilz: PTP / LIN; OMPL: its default (RRTConnect)
            path_constraints=path
            or Constraints(),  # respected along the whole motion (motion profiles)
            num_planning_attempts=attempts,  # OMPL runs (the best is kept)
            allowed_planning_time=planning_time,  # time before give up
            max_velocity_scaling_factor=velocity_scaling or self.velocity_scaling,  # speed factor
            max_acceleration_scaling_factor=acceleration_scaling or self.acceleration_scaling,
        )
        if self.plan_from is None:
            request.start_state.is_diff = (
                True  # from MoveIt's current state (the robot node's joints)
            )
        else:
            # from plan_from's joints, as a change to MoveIt's state: a full state (is_diff False) would replace it and
            # drop what is attached to the robot (the calibration board), planning as if it weren't held
            request.start_state = self.state()
            request.start_state.is_diff = True
        #######################################################

        ##### wrap the request into the action s goal message #####
        goal_msg = MoveGroup.Goal(request=request)
        goal_msg.planning_options.plan_only = plan_only
        ##################################################################################

        ##### self.move is an action -> self.move = ActionClient(node, MoveGroup, "/move_action") #####
        # send computation request
        handle = self.wait(self.move.send_goal_async(goal_msg))
        ###############################################################################################

        if handle is None or not handle.accepted:
            return None, "move_group refused the request"
        # send request to get the results of the computation
        response = self.wait(handle.get_result_async())  # result of the planning
        if response is None:
            return None, "no result from move_group"
        code = response.result.error_code.val
        if code != MoveItErrorCodes.SUCCESS:
            return None, f"planning failed (MoveIt error {code})"

        # Return the planned trajectory
        return response.result.planned_trajectory.joint_trajectory, "planned"

    ###############################################################################################################
