from glob import glob

from setuptools import setup

package_name = "cognitus_cognition"

setup(
    name=package_name,
    version="2.0.0",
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
    description="COGNITUS brain: scene memory, narration and grounded question answering over a local LLM",
    license="MIT",
    tests_require=["pytest"],
    entry_points={"console_scripts": ["brain_node = cognitus_cognition.brain_node:main"]},
)
