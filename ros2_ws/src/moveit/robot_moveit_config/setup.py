from glob import glob

from setuptools import setup

package_name = "robot_moveit_config"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Corentin Plumet",
    maintainer_email="corentin.plumet@forgis.com",
    description="MoveIt configuration of the cell (arm.yaml: the arm planned with): move_group plans only; static world loader.",
    license="Proprietary",
    entry_points={
        "console_scripts": [
            "static_world = robot_moveit_config.static_world:main",
            "obstacle_map_markers = robot_moveit_config.obstacle_map_markers:main",
            "wait_for = robot_moveit_config.wait_for:main",
        ],
    },
)
