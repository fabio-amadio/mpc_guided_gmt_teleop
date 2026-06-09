from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "onnx_path",
                default_value=PathJoinSubstitution(
                    [
                        FindPackageShare("mpc_guided_gmt_teleop"),
                        "policies",
                        "g1_yahmp_mpc_v2-3.onnx",
                    ]
                ),
                description="Path to the ONNX policy to load.",
            ),
            Node(
                package="mpc_guided_gmt_teleop",
                executable="mpc_guided_gmt_joint_pos_teleop",
                name="mpc_guided_gmt_joint_pos_teleop",
                output="screen",
                arguments=["--onnx-path", LaunchConfiguration("onnx_path")],
                parameters=[],
                respawn=False,
                emulate_tty=True,
                additional_env={},
            ),
        ]
    )
