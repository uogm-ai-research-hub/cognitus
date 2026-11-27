from glob import glob

from setuptools import setup

package_name = "cognitus_perception"

setup(
    name=package_name,
    version="4.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Erhan Arslan",
    maintainer_email="erhanarslan.cse@gmail.com",
    description="Depth-aware perception: RGB-D frames to typed, tracked scene graphs",
    license="MIT",
    tests_require=["pytest"],
    entry_points={"console_scripts": ["perception_node = cognitus_perception.perception_node:main",
                                    "registration_node = cognitus_perception.registration_node:main",
                                    "camera_supervisor = cognitus_perception.camera_supervisor:main"]},
)
