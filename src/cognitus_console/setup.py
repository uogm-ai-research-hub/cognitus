import os

from setuptools import setup

package_name = "cognitus_console"


def web_files():
    """``web/**`` installed to ``share/cognitus_console/web``, directory by directory."""
    out = []
    for directory, _, files in sorted(os.walk("web")):
        if files:
            out.append((os.path.join("share", package_name, directory),
                        sorted(os.path.join(directory, f) for f in files)))
    return out


setup(
    name=package_name,
    version="1.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ] + web_files(),
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Erhan Arslan",
    maintainer_email="erhanarslan.cse@gmail.com",
    description="COGNITUS Console: the robot screen and video front end, fed by a session replay or the live stack",
    license="MIT",
    tests_require=["pytest"],
    entry_points={"console_scripts": ["console = cognitus_console.server:main",
                                      "console_live = cognitus_console.live_node:main"]},
)
