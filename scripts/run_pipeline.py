"""Run the whole pipeline: download, build, train, score."""

import _path  # noqa: F401
import build_data
import score
import train

if __name__ == "__main__":
    for number, step in enumerate((build_data, train, score), start=1):
        print(f"[{number}/3] {step.__doc__.split(':', 1)[1].strip()}", flush=True)
        step.main()
