import sys
import os
import mmap
import numpy as np
import multiprocessing as mp


def process_range(args):
    filepath, offset, length = args
    with open(filepath, "rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        raw = mm[offset:offset + length]
        mm.close()
    arr = np.frombuffer(raw, dtype=">u4")
    return int(arr.sum(dtype=np.uint64)), int(arr.min()), int(arr.max())


def build_tasks(filepath, num_workers):
    file_size = os.path.getsize(filepath)
    if file_size == 0 or file_size % 4 != 0:
        raise ValueError(f"Invalid file size: {file_size} (must be a non-zero multiple of 4)")

    total_elems = file_size // 4
    base = total_elems // num_workers
    remainder = total_elems % num_workers

    tasks = []
    offset = 0
    for i in range(num_workers):
        elems = base + (1 if i < remainder else 0)
        if elems == 0:
            break
        tasks.append((filepath, offset, elems * 4))
        offset += elems * 4
    return tasks


def main():
    if len(sys.argv) != 2:
        print("Usage: python3 calc_data.py <path_to_file>", file=sys.stderr)
        sys.exit(1)

    filepath = sys.argv[1]
    num_workers = mp.cpu_count()
    tasks = build_tasks(filepath, num_workers)

    with mp.Pool(processes=num_workers) as pool:
        results = pool.map(process_range, tasks)

    total_sum = sum(r[0] for r in results)
    total_min = min(r[1] for r in results)
    total_max = max(r[2] for r in results)

    print(f"sum={total_sum}")
    print(f"min={total_min}")
    print(f"max={total_max}")


if __name__ == "__main__":
    main()
