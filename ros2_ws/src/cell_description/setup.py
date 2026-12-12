from glob import glob

from setuptools import setup

package_name = "cell_description"

setup(
    name=package_name,
    version="0.1.0",
    packages=[],  # model files only, no Python module
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/urdf", glob("urdf/*.xacro")),
        ("share/" + package_name + "/config", glob("config/*.yaml") + glob("config/*.txt")),
        # the gripper's CAD (the cell profile's tool.xacro), when there is one
        ("share/" + package_name + "/meshes/gripper", glob("meshes/gripper/*.stl")),
        # the grippers' CAD a profile's tool.xacro can name (package://cell_description/meshes/grippers/<model>/)
        *[
            ("share/" + package_name + "/" + d, glob(d + "/*.stl"))
            for d in sorted(glob("meshes/grippers/*"))
        ],
        # the UFactory 850's model (urdf/uf850.urdf.xacro): UFactory's meshes and their licence
        ("share/" + package_name + "/meshes/uf850", ["meshes/uf850/LICENSE"]),
        *[
            ("share/" + package_name + "/meshes/uf850/" + part, glob(f"meshes/uf850/{part}/*.stl"))
            for part in ("visual", "collision")
        ],
        # the Dobot Nova 5's and CR5A's models (urdf/nova5.urdf.xacro, cr5a.urdf.xacro): DOBOT's meshes, their licence
        ("share/" + package_name + "/meshes/dobot", ["meshes/dobot/LICENSE"]),
        *[
            (
                "share/" + package_name + "/meshes/dobot/" + model,
                glob(f"meshes/dobot/{model}/*.stl"),
            )
            for model in ("nova5", "cr5a")
        ],
        # the Franka Emika Panda's model (urdf/panda.urdf.xacro): Franka's meshes (franka_description), their licence
        (
            "share/" + package_name + "/meshes/franka",
            ["meshes/franka/LICENSE", "meshes/franka/NOTICE"],
        ),
        *[
            (
                "share/" + package_name + "/meshes/franka/" + part,
                glob(f"meshes/franka/{part}/*.dae") + glob(f"meshes/franka/{part}/*.stl"),
            )
            for part in ("panda/visual", "panda/collision", "hand/visual", "hand/collision")
        ],
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Corentin Plumet",
    maintainer_email="corentin.plumet@forgis.com",
    description="The cell's robot model: a UR + the tool on its flange + tcp (URDF/xacro) and the robot's "
    "factory calibration; the other makes' (urdf/<type>.urdf.xacro, their makers' models).",
    license="Proprietary",
)
