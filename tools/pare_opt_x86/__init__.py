"""Layer 2B: proved x86-64 code for loops that rustc's own LLVM leaves scalar.

    kernels.py    the assembly texts inside llvm-plugin/evis/evis_seq_kernels.inc, and the tables for a set of bytes
    proofs.py     what every kernel computes, for all inputs: x86 semantics and two solvers
    planner.py    contracts and proofs of layer 1 -> x86_plan.json
    bench_x86.py  Train and Val-1, native LLVM against native LLVM plus the plan
"""
