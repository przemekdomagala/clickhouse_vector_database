#!/usr/bin/env python3
"""Write a small random dataset in the ~/ADB layout, for testing ./db off the course server.

Usage: make_fake_dataset.py <adb dir> [folder] [rows] [dim]   (default folder cohere-small-100k, 3000 x 32)

Creates <adb dir>/<folder>/ with train.csv, test.csv, ground_truth.csv (exact cosine, 100 neighbours),
inputs/vector.csv, pair.csv, set.csv and test_plan.txt with queries 1-12. Radii are chosen like the course
plan: ~50 neighbours in the sphere, the donut between the 20th and 60th neighbour.
"""
import math
import os
import random
import sys


def cos_dist(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return 1 - dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def vec_field(v):
    return '"[' + ", ".join(f"{x:.6f}" for x in v) + ']"'


def main():
    adb = sys.argv[1]
    folder = sys.argv[2] if len(sys.argv) > 2 else "cohere-small-100k"
    rows = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
    dim = int(sys.argv[4]) if len(sys.argv) > 4 else 32
    rnd = random.Random(42)
    # a few clusters so that neighbourhoods are not uniform
    centers = [[rnd.gauss(0, 1) for _ in range(dim)] for _ in range(8)]

    def sample():
        c = rnd.choice(centers)
        return [round(x + rnd.gauss(0, 0.6), 6) for x in c]

    train = [sample() for _ in range(rows)]
    test = [sample() for _ in range(50)]
    path = os.path.join(adb, folder)
    os.makedirs(os.path.join(path, "inputs"), exist_ok=True)
    with open(os.path.join(path, "train.csv"), "w") as f:
        f.write("id,vector\n")
        for i, v in enumerate(train):
            f.write(f"{i},{vec_field(v)}\n")
    with open(os.path.join(path, "test.csv"), "w") as f:
        f.write("id,vector\n")
        for i, v in enumerate(test):
            f.write(f"{i},{vec_field(v)}\n")
    with open(os.path.join(path, "ground_truth.csv"), "w") as f:
        f.write("query_id,rank,neighbor_id,distance\n")
        for qi, q in enumerate(test):
            ranked = sorted((cos_dist(q, v), i) for i, v in enumerate(train))[:100]
            for rank, (d, i) in enumerate(ranked):
                f.write(f"{qi},{rank},{i},{d:.6f}\n")

    def write(name, vecs):
        with open(os.path.join(path, "inputs", name), "w") as f:
            for v in vecs:
                f.write(",".join(f"{x:.6f}" for x in v) + "\n")

    def noisy():
        return [round(x + rnd.gauss(0, 0.05), 6) for x in rnd.choice(train)]

    vector, pair, vset = [noisy()], [noisy(), noisy()], [noisy() for _ in range(5)]
    write("vector.csv", vector)
    write("pair.csv", pair)
    write("set.csv", vset)
    ds = sorted(cos_dist(vector[0], v) for v in train)
    r = (ds[49] + ds[50]) / 2
    r1, r2 = (ds[19] + ds[18]) / 2, (ds[59] + ds[60]) / 2
    with open(os.path.join(path, "test_plan.txt"), "w") as f:
        f.write(f"# fake plan for {folder}\n"
                "1  test.csv ground_truth.csv\n"
                "2  inputs/vector.csv 10\n"
                "3  inputs/set.csv 10\n"
                "4  inputs/set.csv 20\n"
                f"5  inputs/vector.csv {r:.6f}\n"
                f"6  inputs/set.csv {r:.6f}\n"
                f"7  inputs/vector.csv {r1:.6f} {r2:.6f}\n"
                f"8  inputs/set.csv {r:.6f}\n"
                "9  inputs/pair.csv\n"
                "10 100 109\n"
                "11 100 inputs/vector.csv 200   # k, vector, m\n"
                "12 inputs/set.csv 10\n")
    print(f"{path}: {rows} x {dim}, 50 test vectors")


if __name__ == "__main__":
    main()
