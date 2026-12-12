from glob import glob

from setuptools import setup

package_name = "gripper_system"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Matteo Cozzi",
    maintainer_email="matteocozzi2004@gmail.com",
    description="ROS 2 nodes owning the cell's gripper, Robotiq Hand-E (on a UR or a Dobot) or 2F-85 / 2F-140, OnRobot RG2-FT, SCHUNK Co-act EGP-C, Zimmer GEP2000, the Franka Hand, a Damiao motor's, a ChangingTek CTAG2F90-D or a Weiss / SCHUNK WSG 50: state topic, grip action, open/close/stop services.",
    license="Proprietary",
    entry_points={
        "console_scripts": [
            "rg2ft_node = gripper_system.rg2ft_node:main",
            "egpc_node = gripper_system.egpc_node:main",
            "gep2000_node = gripper_system.gep2000_node:main",
            "hand_e_node = gripper_system.hand_e_node:main",
            "robotiq_2f_node = gripper_system.robotiq_2f_node:main",
            "franka_hand_node = gripper_system.franka_hand_node:main",
            "dobot_hand_e_node = gripper_system.dobot_hand_e_node:main",
            "damiao_node = gripper_system.damiao_node:main",
            "ctag2f90d_node = gripper_system.ctag2f90d_node:main",
            "wsg_node = gripper_system.wsg_node:main",
        ],
    },
)
