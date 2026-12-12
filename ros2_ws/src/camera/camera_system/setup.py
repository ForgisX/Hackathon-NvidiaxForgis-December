from glob import glob

from setuptools import setup

package_name = "camera_system"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name, package_name + ".drivers"],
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
    description="ROS 2 node owning the fixed Basler cameras.",
    license="Proprietary",
    entry_points={
        "console_scripts": [
            "camera_node = camera_system.camera_node:main",
            "depth_camera_pose = camera_system.depth_camera_pose:main",
            "depth_filter = camera_system.depth_filter:main",
        ],
    },
)
