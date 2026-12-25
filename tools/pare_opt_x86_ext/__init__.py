"""Layer 2B, second set: loops whose turns do not depend on each other run several turns at once, proved for each loop.

    kernels.py      the plugin llvm-plugin/evis/evis_vec_symbolic.cpp: building it, reading its surveys, writing plans
    turns.py        what the plugin says that one turn of a loop does, as formulas for both solvers and for contracts
    proofs.py       a block of machine code does W turns; the conditions in front of it are enough; the copy kernel
    planner.py      contracts of layer 1 and a survey -> a plan. A loop gets in only with every proof
    meaning.py      the formulas of the instructions in the blocks against this processor and against Anthropic's x86-model
    bench_ext.py    Train and Val-1, native LLVM against native LLVM plus the plan
    micro.py        every kernel family by itself, and what was measured before the 64-bit mixers were turned down
    crate_tests.py  the crates' own test suites with the planned loops, or with every loop that can be proved
"""
