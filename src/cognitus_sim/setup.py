from glob import glob

from setuptools import setup

package_name = "cognitus_sim"

setup(
    name=package_name,
    version="1.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/scenarios", glob("scenarios/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Erhan Arslan",
    maintainer_email="erhanarslan.cse@gmail.com",
    description="Simulation: NYU Depth V2 raw converter, dataset player, scenarios, session recorder, offline replay",
    license="MIT",
    tests_require=["pytest"],
    entry_points={"console_scripts": ["dataset_player = cognitus_sim.player_node:main", "scenario_node = cognitus_sim.scenario_node:main", "recorder_node = cognitus_sim.recorder_node:main", "nyu_raw_convert = cognitus_sim.nyu_raw:main", "replay = cognitus_sim.replay:main"]},
)
