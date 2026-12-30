# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""What the tests of a probe pool's journals run in spawned probe processes, a probe that
tries to read a file, as a real probe reads what it is given.

A spawned process imports this module by name.
"""

import os
import time

PATIENCE = 60.0  # seconds a probe waits for its test before it goes on by itself


def reads(path, started=None, go=None):
    """Try to read ``path`` and return this process's number. A refused read is the probe's
    own failure and it goes on, as a real probe turns it into a verdict. With ``started``
    the process first writes its number to that file, and with ``go`` it then waits until
    that file exists (``PATIENCE`` at most) before it reads."""
    if started is not None:
        with open(started + ".part", "w") as note:
            note.write(str(os.getpid()))
        os.replace(started + ".part", started)  # there with its content, or not there
    deadline = time.monotonic() + PATIENCE
    while go is not None and not os.path.exists(go) and time.monotonic() < deadline:
        time.sleep(0.02)
    try:
        with open(path):
            pass
    except OSError:
        pass
    return os.getpid()
