#!/usr/bin/env python3
"""Run upstream tests against their fixtures while keeping relative writes local."""

import os
import sys
from pathlib import Path

exe = Path(sys.argv[1]).resolve()
os.chdir(os.environ["PARE_TEST_CWD"])
os.execv(exe, [str(exe), *sys.argv[2:]])
