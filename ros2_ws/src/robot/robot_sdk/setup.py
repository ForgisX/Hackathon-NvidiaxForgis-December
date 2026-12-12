from glob import glob

from setuptools import find_packages, setup

package_name = "robot_sdk"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    # the KUKA iisy's controller settings, beside its supervisor (iisy/joint_trajectory_controller.yaml)
    package_data={"robot_sdk.iisy": ["*.yaml"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Corentin Plumet",
    maintainer_email="corentin.plumet@forgis.com",
    description="The shared robot core: the backend interface, the backends, the robot node around them.",
    license="Proprietary",
    entry_points={
        "console_scripts": [
            "robot_node = robot_sdk.node:main",
            # the KUKA iisy's RSI driver, one fresh process per link (robot_sdk/iisy/supervisor.py)
            "iisy_driver = robot_sdk.iisy.supervisor:main",
        ],
    },
)
