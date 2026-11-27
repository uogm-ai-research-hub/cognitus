from glob import glob

from setuptools import setup

package_name = "cognitus_motion"

setup(
    name=package_name,
    version="2.0.0",
    packages=[package_name, package_name + ".adapters"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/config/nav2", glob("config/nav2/*.yaml")),
        ("share/" + package_name + "/config/nav2/behavior_trees", glob("config/nav2/behavior_trees/*.xml")),
    ] + [("share/" + package_name + "/" + folder, glob(folder + "/*.yaml")) for folder in glob("config/robots/*")],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Erhan Arslan",
    maintainer_email="erhanarslan.cse@gmail.com",
    description="COGNITUS motion (stage 3): robot profiles, sensing, Nav2 per drive, collision monitor, governor, "
                "missions and exploring",
    license="MIT",
    tests_require=["pytest"],
    entry_points={"console_scripts": ["governor = cognitus_motion.governor_node:main",
                                      "motion_support = cognitus_motion.support_node:main"]},
)
