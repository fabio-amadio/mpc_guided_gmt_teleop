from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            Node(
                package="mpc_guided_gmt_teleop",
                executable="mpc_guided_gmt_future_teleop",
                name="mpc_guided_gmt_future_teleop",
                output="screen",
                parameters=[],
                respawn=False,
                emulate_tty=True,
                additional_env={},
            ),
        ]
    )
