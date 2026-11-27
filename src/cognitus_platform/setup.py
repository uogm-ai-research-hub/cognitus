from setuptools import setup

package_name = "cognitus_platform"

setup(
    name=package_name,
    version="1.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Erhan Arslan",
    maintainer_email="erhanarslan.cse@gmail.com",
    description="Passive hardware discovery for COGNITUS and the sensor profile chosen from it",
    license="MIT",
    tests_require=["pytest"],
    entry_points={"console_scripts": ["platform_node = cognitus_platform.platform_node:main",
                                      "discover = cognitus_platform.discovery:main"]},
)
