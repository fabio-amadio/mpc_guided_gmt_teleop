from glob import glob
from setuptools import setup


package_name = "mpc_guided_gmt_teleop"


setup(
    name=package_name,
    version="0.0.1",
    packages=[package_name],
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            [f"resource/{package_name}"],
        ),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
        (f"share/{package_name}/config", glob("config/*")),
        (f"share/{package_name}/policies", glob("policies/*.onnx")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="famadio",
    maintainer_email="f.amadio@example.com",
    description="ROS 2 teleoperation deployment node for a G1 MPC-guided GMT policy.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "mpc_guided_gmt_teleop = "
            "mpc_guided_gmt_teleop.mpc_guided_gmt_teleop:main",
            "mpc_guided_gmt_future_teleop = "
            "mpc_guided_gmt_teleop.mpc_guided_gmt_future_teleop:main",
            "mpc_guided_gmt_joint_pos_teleop = "
            "mpc_guided_gmt_teleop.mpc_guided_gmt_joint_pos_teleop:main",
        ],
    },
)
