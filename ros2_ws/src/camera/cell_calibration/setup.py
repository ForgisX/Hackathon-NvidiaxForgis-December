from glob import glob

from setuptools import setup

package_name = "cell_calibration"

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
    description="Camera calibration of the cell: intrinsics and base_T_camera from a ChArUco board held by the robot.",
    license="Proprietary",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "calibrate = cell_calibration.calibrate:main",
            "calibration_node = cell_calibration.calibration_node:main",
        ],
    },
)
