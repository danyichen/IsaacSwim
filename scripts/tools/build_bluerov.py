"""Download the pinned sources and build the BlueROV2 Heavy vehicle."""

import runpy

runpy.run_module("isaacswim.assets.bluerov.build", run_name="__main__")
