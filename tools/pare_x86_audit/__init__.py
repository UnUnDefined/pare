"""Audits that tie Layer 1 contracts to finished x86-64 code and to the formal x86 model.

  binary_check         a RegionContract against the compiled bytes of its function: by running both, and
                       for functions without loops by proof
  isa_x86model_check   every entry of pare_contract/isa.py against x86-model and the processor
  precondition_audit   which hypotheses of a machine-code theorem a contract already proves

Nothing here is part of a build, and nothing in the build trusts it.
"""
