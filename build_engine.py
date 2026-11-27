#!/usr/bin/env python3
"""Build the Tema_Q-1 native int4 engine on Windows with MinGW-w64."""
import os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "temaq_engine.cpp")
OUT = os.path.join(HERE, "temaq_engine.dll")


def find_compiler():
    env = os.environ.get("CXX")
    if env:
        return env
    for cand in (r"C:\w64devkit\bin\g++.exe", "g++.exe", "g++"):
        p = shutil.which(cand) if not os.path.isabs(cand) else cand
        if p and os.path.exists(p):
            return p
    return None


def main():
    cxx = find_compiler()
    if not cxx:
        sys.exit("g++ not found. Install MinGW-w64 (e.g. w64devkit) and set CXX.")
    cmd = [cxx, "-O3", "-march=native", "-fopenmp", "-std=c++17", "-shared",
           SRC, "-o", OUT, "-static-libgcc", "-static-libstdc++"]
    if "--profile" in sys.argv:
        cmd.insert(1, "-DTEMAQ_PROFILE")
    print(" ".join(cmd))
    r = subprocess.run(cmd)
    if r.returncode != 0:
        sys.exit(r.returncode)
    print("built", OUT, os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main()
