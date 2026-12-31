# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Opt-in: run the garbage collector's full collections between requests instead of inside model calls.

CPython starts a full collection when enough objects have outlived the younger generations, which in a long request
happens inside a model call on every rank at about the same call, and the collection's host time delays that call.
With :data:`ENV` set, the start-up heap is frozen out of the collector's scans, automatic full collections stop, and
the worker runs one after each request instead. Younger generations are collected as before. Frozen start-up objects
are never collected, so a cycle among them that later becomes unreachable keeps its memory until the process exits.
"""

from __future__ import annotations

import gc
import logging
import os
import sys

# "1": as above. Unset or "0": the collector is left as configured. Any other value raises at start-up.
ENV = "ARCTIC_GC_BETWEEN_REQUESTS"
# A count of younger collections no request reaches, so the oldest generation is collected only by after_request.
_FULL_THRESHOLD = 1 << 30

logger = logging.getLogger(__name__)
_ON = False


def after_startup() -> None:
    """Applies the policy once the worker has built its model and engine."""
    global _ON
    value = os.environ.get(ENV, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{ENV} must be 0 or 1, not {value!r}")
    _ON = value == "1"
    if not _ON:
        return
    gc.collect()
    gc.freeze()
    young, middle, _ = gc.get_threshold()
    gc.set_threshold(young, middle, _FULL_THRESHOLD)
    if sys.version_info >= (3, 14):  # the incremental collector ignores the third threshold
        logger.warning("%s: this interpreter still runs full collections inside calls", ENV)
    logger.info("%s: froze %d start-up objects; full collections run after each request", ENV, gc.get_freeze_count())


def after_request() -> None:
    """One full collection between requests, when the policy is on."""
    if _ON:
        gc.collect()
