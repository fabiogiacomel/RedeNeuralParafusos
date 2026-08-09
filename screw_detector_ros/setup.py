import os
from glob import glob
from setuptools import setup, find_packages

package_name = "screw_detector_ros"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name] if os.path.exists("resource/" + package_name) else []),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Fabio Giacomel",
    maintainer_email="fabio@example.com",
    description="ROS2 Lifecycle Node para detecção e pose 3D de parafusos em e-waste.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "screw_detector_node = screw_detector_ros.screw_detector_node:main",
        ],
    },
)
