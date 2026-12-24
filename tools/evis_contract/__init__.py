"""Facts about a region contract that need no solver, and which engines are worth asking about it.

    types.py        the frozen records
    blackboard.py   build_blackboard(contract) -> FactBlackboard, no solver
    router.py       route(blackboard) -> RoutePlan, no solver
    fp_lemmas.py    one way to write floating-point operations that are equal
    summaries.py    callees and inner loops before the regions that run them

Nothing is imported here, so that importing one of them does not load the others.
"""
