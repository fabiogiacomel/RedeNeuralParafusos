import os
from glob import glob
from setuptools import setup, find_packages

package_name = "screw_disassembly_sim"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name] if os.path.exists("resource/" + package_name) else []),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "urdf"), glob("urdf/*")),
        (os.path.join("share", package_name, "worlds"), glob("worlds/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Fabio Giacomel",
    maintainer_email="fabio@example.com",
    description="Simulação Gazebo e MoveIt 2 para desaparafusamento autônomo com UR5e.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "disassembly_executor_node = screw_disassembly_sim.disassembly_executor_node:main",
        ],
    },
)
