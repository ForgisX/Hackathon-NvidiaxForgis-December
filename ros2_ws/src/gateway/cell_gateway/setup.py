from setuptools import find_packages, setup

package_name = "cell_gateway"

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
    description="The teams' gateway: the cell from a laptop (ZeroMQ, JSON, a token per cell).",
    license="Proprietary",
    entry_points={
        "console_scripts": [
            "gateway_node = cell_gateway.gateway_node:main",
        ],
    },
)
