"""The live dual-AnTT archive remains the authority for x86-64."""

from pathlib import Path
import sys
import tempfile

import iced_x86 as iced

from .base import ArchSpec, ISABackend, VerifiedLeaf

# The existing archive and its dependencies also run as standalone tools.
_tools = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, _tools)
try:
    import pare_cert_archive as archive
finally:
    sys.path.remove(_tools)


def disassemble(code):
    instructions = tuple(iced.Decoder(64, code))
    boundaries = {i.ip for i in instructions}
    branches = (iced.FlowControl.CONDITIONAL_BRANCH, iced.FlowControl.UNCONDITIONAL_BRANCH)
    if (
        not instructions
        or instructions[-1].next_ip != len(code)
        or not any(i.mnemonic == iced.Mnemonic.RET for i in instructions)
        or any(
            i.is_invalid or (i.flow_control in branches and i.near_branch_target not in boundaries)
            for i in instructions
        )
    ):
        raise ValueError("invalid x86-64 leaf or branch target")
    return instructions


class X86AnTT(ISABackend):
    spec = ArchSpec("x86_64-unknown-linux-gnu", "dual_antt_axioms_none", 62, "per archive leaf")

    def supported_certs(self):
        return tuple(archive.checked())

    def verify_semantics(self, cert_key):
        c = archive.checked().get(cert_key)
        if not c:
            raise ValueError(f"unknown x86-64 certificate {cert_key}")
        code = bytes.fromhex(c["bytes_hex"])
        disassemble(code)
        return VerifiedLeaf(
            self.spec,
            cert_key,
            archive.symbol(c),
            c["abi_sig"],
            code,
            c["bytes_sha256"],
            self.proof_backend,
            axioms="none",
            bridge_sha256=c["bridge_sha256"],
            antt_sha256=c["antt_sha256"],
            antt_core_sha256=c["antt_core_sha256"],
        )

    def audit_elf_bytes(self, binary_bytes, cert_keys):
        certs = archive.checked()
        keys = tuple(cert_keys)
        if not keys or len(set(keys)) != len(keys) or set(keys) - certs.keys():
            raise ValueError("invalid x86-64 certificate set")
        for k in keys:
            disassemble(bytes.fromhex(certs[k]["bytes_hex"]))
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "linked.elf"
            binary.write_bytes(binary_bytes)
            evidence = archive.audit(binary, {k: certs[k] for k in keys})
        if evidence.keys() != set(keys):
            raise ValueError("missing Pare symbol")
        return evidence
