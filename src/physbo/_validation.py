# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2020- The University of Tokyo
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np


def validate_num_basis(num_basis):
    """Reject basis counts that are not positive integers."""
    if (
        isinstance(num_basis, (bool, np.bool_))
        or not isinstance(num_basis, (int, np.integer))
        or num_basis <= 0
    ):
        raise ValueError("num_basis must be a positive integer")
