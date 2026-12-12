from glob import glob

from setuptools import setup

package_name = "robot_system"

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
    maintainer="Corentin Plumet",
    maintainer_email="corentin.plumet@forgis.com",
    description="ROS 2 node owning the UR3 (state publishing and motions over RTDE).",
    license="Proprietary",
    entry_points={
        "console_scripts": [
            "robot_node = robot_system.robot_node:main",
        ],
    },
)
