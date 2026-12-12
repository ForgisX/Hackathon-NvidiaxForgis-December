from setuptools import setup

package_name = "cell_skills"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    tests_require=["pytest"],
    zip_safe=True,
    maintainer="Riccardo Maggioni",
    maintainer_email="riccardo.maggioni@forgis.com",
    description="The cell's skills: several ROS calls combined in one, run on the caller's node. Move, Look, Freedrive, Attach.",
    license="Proprietary",
    entry_points={
        "console_scripts": [
            "freedrive = cell_skills.freedrive_cli:main",
            "example = cell_skills.example:main",
        ],
    },
)
