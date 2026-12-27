"""Test CPU volontaire, borné et sans écriture disque/réseau."""
from __future__ import annotations
import argparse
import multiprocessing as mp
import time


def _work(seconds):
    end = time.monotonic()+seconds
    x = 2
    while time.monotonic() < end:
        for _ in range(1000):
            x = (x*13+7) % 104729


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seconds", type=int, default=15, choices=range(1, 21))
    p.add_argument("--workers", type=int, default=2, choices=range(1, 13))
    args = p.parse_args()
    ctx = mp.get_context("spawn")
    jobs = [ctx.Process(target=_work,args=(args.seconds,)) for _ in range(args.workers)]
    for job in jobs:
        job.start()
    try:
        for job in jobs:
            job.join(timeout=args.seconds+5)
    finally:
        for job in jobs:
            if job.is_alive():
                job.terminate()
            job.join()


if __name__ == "__main__":
    mp.freeze_support()
    main()
