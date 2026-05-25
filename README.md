# MPC-guided GMT Teleoperation for Unitree G1

ROS 2 deploy node for Unitree G1 teleoperation using an MPC-guided GMT (General Motion Tracking) policy.

We utilize [YAHMP](https://github.com/hucebot/yahmp/) as GMT policy and [HURo](https://github.com/hucebot/huro/) for deployment.

The current-reference deploy node `mpc_guided_gmt_teleop`

- reads `/lowstate`
- reads `/g1/mpc_motion_reference`
- runs the packaged ONNX policy
- publishes `/lowcmd`

The future-reference deploy node `mpc_guided_gmt_future_teleop`

- reads `/lowstate`
- reads `/g1/mpc_future_motion_reference`
- runs the packaged YAHMP-Future ONNX policy
- publishes `/lowcmd`

The joint-pos deploy node `mpc_guided_gmt_joint_pos_teleop`

- reads `/lowstate`
- reads `/g1/mpc_motion_reference`
- runs the packaged joint-pos YAHMP ONNX policy
- publishes `/lowcmd`

Default policies:

- current: [`policies/g1_yahmp_mpc.onnx`](./policies/g1_yahmp_mpc.onnx)
- future: [`policies/g1_yahmp_future_mpc.onnx`](./policies/g1_yahmp_future_mpc.onnx)
- joint-pos: [`policies/g1_yahmp_mpc_only_pos.onnx`](./policies/g1_yahmp_mpc_only_pos.onnx)

## Reference Input

The `mpc_guided_gmt_teleop` node subscribes to `humanoid_mpc_msgs/msg/MpcMotionJointState`.

`motion_cmd` is treated as the canonical reference input:

```text
# JointStateAnchorRpMotionCommand
# [joint_pos, joint_vel, base_linear_velocity_x_body, base_linear_velocity_y_body,
#  base_yaw_rate_body, base_height_world, base_roll, base_pitch]
float32[] motion_cmd
```

The `mpc_guided_gmt_future_teleop` node subscribes to `humanoid_mpc_msgs/msg/MpcFutureMotionJointState`.

```text
# FutureJointStateAnchorRpMotionCommand
# step-major compact command blocks:
# [step0, step1, ...], each step encoded as
# [joint_pos, joint_vel, base_linear_velocity_x_body, base_linear_velocity_y_body,
#  base_yaw_rate_body, base_height_world, base_roll, base_pitch]
int32[] steps
float32 dt
float32[] motion_cmd
```

For the future node, `motion_cmd` is required and the incoming `steps` layout must match
the ONNX metadata exported with the policy.

The `mpc_guided_gmt_joint_pos_teleop` node subscribes to `humanoid_mpc_msgs/msg/MpcMotionJointPos`.

```text
# JointPosAnchorRpMotionCommand
# [joint_pos, base_linear_velocity_x_body, base_linear_velocity_y_body,
#  base_yaw_rate_body, base_height_world, base_roll, base_pitch]
float32[] motion_cmd
```

## Startup

- No commands are sent before the first `/lowstate`.
- At startup, the node blends from the measured joint state to `STARTUP_JOINT_POS`.
- During that blend, external references are masked out.
- After startup, if no reference has been received yet, the node keeps using the internal startup reference.
- Press `x` to disable motors.

## Docker

From the workspace root:

```bash
cd /home/famadio/Workspace/RL/DEPLOY/mpc_guided_gmt_teleop/docker
./build.sh
./run.sh
```

This starts `mpc_guided_gmt_teleop_container`, mounts `huro`, `humanoid_mpc_msgs`, and `mpc_guided_gmt_teleop`, builds the workspace, and opens a shell in `/huro_ws`.

## Sim Quickstart

Terminal 1, inside the container:

```bash
source /huro_ws/setup_uri.sh lo
ros2 launch huro g1_sim.launch.py
```

Terminal 2, inside the same container:

```bash
source /huro_ws/setup_uri.sh lo
ros2 launch mpc_guided_gmt_teleop mpc_guided_gmt_teleop.launch.py
```

Future-reference variant:

```bash
source /huro_ws/setup_uri.sh lo
ros2 launch mpc_guided_gmt_teleop mpc_guided_gmt_future_teleop.launch.py
```

Joint-pos variant:

```bash
source /huro_ws/setup_uri.sh lo
ros2 launch mpc_guided_gmt_teleop mpc_guided_gmt_joint_pos_teleop.launch.py
```

## Robot Quickstart

Use the HURo Ethernet setup:

```text
IP address: 192.168.123.222
Netmask: 24
Gateway: 192.168.123.1
```

Find your Ethernet interface:

```bash
ip a
```

Terminal 1, inside the container:

```bash
source /huro_ws/setup_uri.sh ETH_INTERFACE
ros2 launch huro g1_rviz.launch.py
```

Terminal 2, inside the same container:

```bash
source /huro_ws/setup_uri.sh ETH_INTERFACE
ros2 launch mpc_guided_gmt_teleop mpc_guided_gmt_teleop.launch.py
```

Future-reference variant:

```bash
source /huro_ws/setup_uri.sh ETH_INTERFACE
ros2 launch mpc_guided_gmt_teleop mpc_guided_gmt_future_teleop.launch.py
```

Joint-pos variant:

```bash
source /huro_ws/setup_uri.sh ETH_INTERFACE
ros2 launch mpc_guided_gmt_teleop mpc_guided_gmt_joint_pos_teleop.launch.py
```

## Direct Run

```bash
ros2 run mpc_guided_gmt_teleop mpc_guided_gmt_teleop
```

or

```bash
ros2 run mpc_guided_gmt_teleop mpc_guided_gmt_future_teleop
```

or

```bash
ros2 run mpc_guided_gmt_teleop mpc_guided_gmt_joint_pos_teleop
```
