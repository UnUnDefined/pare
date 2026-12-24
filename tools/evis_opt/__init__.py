"""From proved candidates to one signed plan.

    types.py         what an engine hands over: OptCandidate with its CostVector and LoopFacts
    arbiter.py       five profitability gates, one winner per loop, and the reasons of every decision
    plan_schema.py   the file that libevis.so reads, `evis.plan.v1`: canonical text, digests, checks
    adapters.py      the plans of the six older planners as candidates
"""
