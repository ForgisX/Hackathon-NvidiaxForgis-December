from setuptools import find_packages, setup

package_name = "cell_jog"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Corentin Plumet",
    maintainer_email="corentin.plumet@forgis.com",
    description="Jogging the tool with a DualShock 3 or a SpaceMouse on the cell's Jetson.",
    license="Proprietary",
    entry_points={"console_scripts": ["jog_node = cell_jog.jog_node:main"]},
)
