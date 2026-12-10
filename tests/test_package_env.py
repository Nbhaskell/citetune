import os

import citetune  # noqa: F401  (importing the package sets the environment)


def test_importing_the_package_turns_hub_kernels_off() -> None:
    assert os.environ["USE_HUB_KERNELS"] == "NO"
