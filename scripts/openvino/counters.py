#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Read isolated GenAI logs on stdin and tabulate per-request draft counters by batch."""

import csv
import re
import sys


def counters(log: str):
    for batch, block in enumerate(re.split(r"(?m)^Generated tokens: ", log)[1:], 1):
        for item in re.split(r"(?m)^REQUEST_ID: ", block)[1:]:
            proposed = re.search(r"Generated tokens by draft model: (\d+)", item)
            rate = re.search(r"Accepted token rate, %: ([\d.]+)", item)
            if proposed is None or rate is None:
                raise ValueError(f"Missing counters in batch {batch}")
            count = int(proposed[1])
            # GenAI logs a rounded percentage. Reconstruct the nearest integer.
            accepted = round(count * float(rate[1]) / 100)
            yield batch, int(block.split()[0]), int(item.split()[0]), count, accepted


if __name__ == "__main__":
    rows = list(counters(sys.stdin.read()))
    if not rows:
        sys.exit("No GenAI draft counters found. Launch with OPENVINO_LOG_LEVEL=2 and finish a request.")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("batch", "batch_output", "request_id", "proposed", "accepted_estimate"))
    writer.writerows(rows)
