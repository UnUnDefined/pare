"""Clamped fixed-point loops over pixels and samples, as AVX2 kernels with 16-bit lanes.

    refit      formulas, how to read them out of a contract, and how to compute them in 16 bits
    codegen    from the 16-bit form to a kernel in assembly
    proofs     that kernel and formula agree, by Bitwuzla and Z3, and that the instructions mean what we say
    planner    the plan for `llvm-plugin/evis/evis_vec_pixel.cpp`: formula -> proved kernel
    bench      wall clock, pinned, over link orders
"""
