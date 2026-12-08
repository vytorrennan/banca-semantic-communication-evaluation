"""Profile process isolation. A timeout or adapter crash stops the run.

Each finished record is appended to the rows file and made durable before the
progress file names it, so a run cut off at any point resumes after the last record
the progress file names.
"""

import os
import sys

from .core import canonical, load_json
from .experiment import run_profile


def main():
    request = load_json(sys.argv[1])
    with open(sys.argv[2], "ab") as rows, open(request["progress"], "ab") as progress:

        def emit(modality, sample_id, batch):
            rows.write(b"".join(canonical(row) + b"\n" for row in batch))
            rows.flush()
            os.fsync(rows.fileno())
            entry = {"modality": modality, "sample": sample_id, "end": rows.tell()}
            progress.write(canonical(entry) + b"\n")
            progress.flush()
            os.fsync(progress.fileno())

        run_profile(request, emit)


if __name__ == "__main__":
    main()
