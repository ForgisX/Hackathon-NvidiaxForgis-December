from setuptools import find_packages, setup

package_name = "cell_recorder"

setup(
    name=package_name,
    version="0.2.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Corentin Plumet",
    maintainer_email="corentin.plumet@forgis.com",
    description="The teams' demonstrations: episodes recorded on the Jetson (rosbag2, MCAP), uploaded to a store.",
    license="Proprietary",
    entry_points={
        "console_scripts": [
            "recorder_node = cell_recorder.recorder_node:main",
            "uploader_node = cell_recorder.uploader_node:main",
        ],
    },
)
