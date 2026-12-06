#!/usr/bin/env python3
"""Monte Carlo distribution-fidelity acceptance test for the full Leviathan
spec verify (nongreedy-spec-decoding-spec.md, acceptance layer 1 — decisive).

Compiles the C++ harness test_spec_verify_montecarlo.cpp (which drives the REAL
verify_draft_logits from ink_serve.h — not a reimplementation) and runs its
scenario battery:
  - dense aligned/misaligned/sharp q rows vs one-hot legacy q
  - top_k/top_p truncation corners (off-support drafts must always reject)
  - exact theoretical telescoping identity (Leviathan output distribution == p)
  - two-position iterative chain joint histogram vs the p1 x p2 baseline

Usage:
    python3 engine/src/inkling2/test_spec_verify_montecarlo.py
Exit code 0 = every scenario converged to the target distribution within the
sampling-noise bound and far better than to the reference distributions.
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "test_spec_verify_montecarlo.cpp")


def build_and_run() -> int:
    with tempfile.TemporaryDirectory() as td:
        exe = os.path.join(td, "spec_verify_mc")
        cxx = os.environ.get("CXX", "clang++")
        engine_root = os.path.dirname(os.path.dirname(HERE))  # engine/
        compile_cmd = [
            cxx, "-O2", "-std=c++17",
            "-I", os.path.dirname(HERE),                     # engine/src — for "inkling2/ink_serve.h"
            "-I", HERE,                                      # engine/src/inkling2
            "-I", os.path.join(engine_root, "include"),      # strata/artifact/strata_reader.hpp
            "-I", os.path.join(engine_root, "third_party", "stb"),
            SRC, "-o", exe,
        ]
        r = subprocess.run(compile_cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print("compile FAILED:")
            print(r.stderr[-4000:])
            return 2
        r = subprocess.run([exe], capture_output=True, text=True)
        sys.stdout.write(r.stdout)
        if r.stderr:
            sys.stderr.write(r.stderr)
        return r.returncode


if __name__ == "__main__":
    raise SystemExit(build_and_run())
