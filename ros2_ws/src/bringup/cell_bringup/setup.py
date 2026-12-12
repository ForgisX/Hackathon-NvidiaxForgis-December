from glob import glob

from setuptools import setup

package_name = "cell_bringup"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Corentin Plumet",
    maintainer_email="corentin.plumet@forgis.com",
    description="One launch file for the cell: cameras, robot, robot model (TF) and the Foxglove bridge.",
    license="Proprietary",
    entry_points={
        "console_scripts": [
            "wait_for = cell_bringup.wait_for:main",
        ],
    },
)
