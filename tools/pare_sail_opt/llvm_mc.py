"""In-process LLVM-23 cross-compiler, MC assembler validator, and disassembler.

Uses rustc's bundled libLLVM.so.23.1 directly via ctypes (no external llc or
llvm-mc binary required) so every cross-compiled Train-50 module and every
rewritten AArch64 / RISC-V machine-code block is validated against the exact
matching LLVM-23 backend and MCAsmParser.
"""

from __future__ import annotations

import ctypes
import glob
import os
import re
import struct
import subprocess
from typing import Callable, Sequence

from .spec import MCValidationResult, TargetConfig


_c_void_p = ctypes.c_void_p
_c_char_p = ctypes.c_char_p
_c_size_t = ctypes.c_size_t
_c_int = ctypes.c_int
_c_uint64 = ctypes.c_uint64

_DIAG_CB = ctypes.CFUNCTYPE(None, _c_void_p, _c_void_p)
_SYMBOL_CB = ctypes.CFUNCTYPE(_c_char_p, _c_void_p, _c_uint64, ctypes.POINTER(_c_uint64), _c_uint64, ctypes.POINTER(_c_char_p))

_LLVM_SINGLETON: ctypes.CDLL | None = None
_LLVM_LIB_PATH: str | None = None


def find_libllvm() -> str:
    """Locate rustc's bundled libLLVM.so."""
    global _LLVM_LIB_PATH
    if _LLVM_LIB_PATH is not None:
        return _LLVM_LIB_PATH
    env_override = os.environ.get("PARE_LIBLLVM")
    if env_override and os.path.exists(env_override):
        _LLVM_LIB_PATH = env_override
        return env_override
    sysroot = subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip()
    candidates = sorted(glob.glob(os.path.join(sysroot, "lib", "libLLVM.so*")))
    if not candidates:
        candidates = sorted(glob.glob(os.path.join(sysroot, "lib", "libLLVM-*.so*")))
    if not candidates:
        raise FileNotFoundError(f"Could not locate libLLVM in rustc sysroot {sysroot}")
    _LLVM_LIB_PATH = candidates[0]
    return _LLVM_LIB_PATH


def get_llvm() -> ctypes.CDLL:
    """Load and initialize libLLVM-23 for AArch64, RISC-V, and X86 targets."""
    global _LLVM_SINGLETON
    if _LLVM_SINGLETON is not None:
        return _LLVM_SINGLETON

    lib_path = find_libllvm()
    llvm = ctypes.CDLL(lib_path)

    for target in ("AArch64", "RISCV", "X86"):
        for part in (
            "TargetInfo",
            "Target",
            "TargetMC",
            "AsmPrinter",
            "AsmParser",
            "Disassembler",
        ):
            sym = f"LLVMInitialize{target}{part}"
            fn = getattr(llvm, sym, None)
            if fn is not None:
                fn.restype = None
                fn.argtypes = []
                fn()

    llvm.LLVMContextCreate.restype = _c_void_p
    llvm.LLVMContextDispose.argtypes = [_c_void_p]
    llvm.LLVMContextSetDiagnosticHandler.argtypes = [_c_void_p, _DIAG_CB, _c_void_p]
    llvm.LLVMGetDiagInfoDescription.argtypes = [_c_void_p]
    llvm.LLVMGetDiagInfoDescription.restype = _c_void_p
    llvm.LLVMGetDiagInfoSeverity.argtypes = [_c_void_p]
    llvm.LLVMGetDiagInfoSeverity.restype = _c_int

    llvm.LLVMCreateMemoryBufferWithMemoryRangeCopy.argtypes = [_c_char_p, _c_size_t, _c_char_p]
    llvm.LLVMCreateMemoryBufferWithMemoryRangeCopy.restype = _c_void_p
    llvm.LLVMParseIRInContext.argtypes = [
        _c_void_p,
        _c_void_p,
        ctypes.POINTER(_c_void_p),
        ctypes.POINTER(_c_char_p),
    ]
    llvm.LLVMParseIRInContext.restype = _c_int

    llvm.LLVMGetTargetFromTriple.argtypes = [
        _c_char_p,
        ctypes.POINTER(_c_void_p),
        ctypes.POINTER(_c_char_p),
    ]
    llvm.LLVMGetTargetFromTriple.restype = _c_int
    llvm.LLVMCreateTargetMachine.argtypes = [
        _c_void_p,
        _c_char_p,
        _c_char_p,
        _c_char_p,
        _c_int,
        _c_int,
        _c_int,
    ]
    llvm.LLVMCreateTargetMachine.restype = _c_void_p
    llvm.LLVMDisposeTargetMachine.argtypes = [_c_void_p]

    llvm.LLVMModuleCreateWithNameInContext.argtypes = [_c_char_p, _c_void_p]
    llvm.LLVMModuleCreateWithNameInContext.restype = _c_void_p
    llvm.LLVMDisposeModule.argtypes = [_c_void_p]
    llvm.LLVMSetTarget.argtypes = [_c_void_p, _c_char_p]
    llvm.LLVMSetDataLayout.argtypes = [_c_void_p, _c_char_p]
    llvm.LLVMSetModuleInlineAsm2.argtypes = [_c_void_p, _c_char_p, _c_size_t]

    llvm.LLVMCreateTargetDataLayout.argtypes = [_c_void_p]
    llvm.LLVMCreateTargetDataLayout.restype = _c_void_p
    llvm.LLVMCopyStringRepOfTargetData.argtypes = [_c_void_p]
    llvm.LLVMCopyStringRepOfTargetData.restype = _c_void_p
    llvm.LLVMDisposeTargetData.argtypes = [_c_void_p]

    llvm.LLVMTargetMachineEmitToMemoryBuffer.argtypes = [
        _c_void_p,
        _c_void_p,
        _c_int,
        ctypes.POINTER(_c_char_p),
        ctypes.POINTER(_c_void_p),
    ]
    llvm.LLVMTargetMachineEmitToMemoryBuffer.restype = _c_int

    llvm.LLVMGetBufferStart.argtypes = [_c_void_p]
    llvm.LLVMGetBufferStart.restype = _c_void_p
    llvm.LLVMGetBufferSize.argtypes = [_c_void_p]
    llvm.LLVMGetBufferSize.restype = _c_size_t
    llvm.LLVMDisposeMemoryBuffer.argtypes = [_c_void_p]
    llvm.LLVMDisposeMessage.argtypes = [_c_void_p]

    llvm.LLVMCreateDisasmCPUFeatures.argtypes = [
        _c_char_p,
        _c_char_p,
        _c_char_p,
        _c_void_p,
        _c_int,
        _c_void_p,
        _c_void_p,
    ]
    llvm.LLVMCreateDisasmCPUFeatures.restype = _c_void_p
    llvm.LLVMDisasmDispose.argtypes = [_c_void_p]
    llvm.LLVMDisasmInstruction.argtypes = [
        _c_void_p,
        ctypes.c_void_p,
        _c_uint64,
        _c_uint64,
        ctypes.c_char_p,
        _c_size_t,
    ]
    llvm.LLVMDisasmInstruction.restype = _c_size_t

    _LLVM_SINGLETON = llvm
    return llvm


def _make_target_machine(
    llvm: ctypes.CDLL, config: TargetConfig, opt_level: int = 3
) -> int:
    tgt = _c_void_p()
    err = _c_char_p()
    rc = llvm.LLVMGetTargetFromTriple(
        config.triple.encode("utf-8"), ctypes.byref(tgt), ctypes.byref(err)
    )
    if rc != 0:
        msg = err.value.decode("utf-8", errors="replace") if err.value else "unknown triple"
        if err.value:
            llvm.LLVMDisposeMessage(err)
        raise RuntimeError(f"LLVMGetTargetFromTriple({config.triple}): {msg}")
    # reloc=2 (PIC), codeModel=0 (Default)
    tm = llvm.LLVMCreateTargetMachine(
        tgt,
        config.triple.encode("utf-8"),
        config.cpu.encode("utf-8"),
        config.mattr.encode("utf-8"),
        opt_level,
        2,
        0,
    )
    if not tm:
        raise RuntimeError(f"LLVMCreateTargetMachine failed for {config}")
    return tm


def _extract_elf64_text(elf_bytes: bytes) -> bytes:
    """Extract raw .text section bytes from a 64-bit little-endian ELF object."""
    if len(elf_bytes) < 64 or elf_bytes[:4] != b"\x7fELF" or elf_bytes[4] != 2:
        return b""
    e_shoff = struct.unpack_from("<Q", elf_bytes, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", elf_bytes, 58)
    if e_shoff == 0 or e_shnum == 0 or e_shstrndx >= e_shnum:
        return b""
    shstr_hdr = e_shoff + e_shstrndx * e_shentsize
    if shstr_hdr + 64 > len(elf_bytes):
        return b""
    shstr_off = struct.unpack_from("<Q", elf_bytes, shstr_hdr + 24)[0]
    shstr_size = struct.unpack_from("<Q", elf_bytes, shstr_hdr + 32)[0]
    shstrtab = elf_bytes[shstr_off : shstr_off + shstr_size]

    for idx in range(e_shnum):
        off = e_shoff + idx * e_shentsize
        if off + 64 > len(elf_bytes):
            break
        sh_name = struct.unpack_from("<I", elf_bytes, off)[0]
        end = shstrtab.find(b"\x00", sh_name)
        name = shstrtab[sh_name : end if end != -1 else len(shstrtab)]
        if name == b".text":
            sec_off = struct.unpack_from("<Q", elf_bytes, off + 24)[0]
            sec_size = struct.unpack_from("<Q", elf_bytes, off + 32)[0]
            return elf_bytes[sec_off : sec_off + sec_size]
    return b""


def _strip_target_attrs(ir_text: str) -> str:
    """Strip host-specific target datalayout/triple/cpu/features for cross-codegen."""
    ir_text = re.sub(r'^target datalayout = ".*"\n', "", ir_text, flags=re.M)
    ir_text = re.sub(r'^target triple = ".*"\n', "", ir_text, flags=re.M)
    ir_text = re.sub(r'"target-cpu"="[^"]*"\s*', "", ir_text)
    ir_text = re.sub(r'"target-features"="[^"]*"\s*', "", ir_text)
    ir_text = re.sub(r'"tune-cpu"="[^"]*"\s*', "", ir_text)
    return ir_text


def compile_ir_to_asm(
    ir_text: str, config: TargetConfig, opt_level: int = 3
) -> str:
    """Cross-compile LLVM IR (.ll) to target assembly using LLVM-23."""
    llvm = get_llvm()
    clean_ir = _strip_target_attrs(ir_text).encode("utf-8")
    ctx = llvm.LLVMContextCreate()
    try:
        buf = llvm.LLVMCreateMemoryBufferWithMemoryRangeCopy(
            clean_ir, len(clean_ir), b"module.ll"
        )
        mod = _c_void_p()
        err = _c_char_p()
        rc = llvm.LLVMParseIRInContext(ctx, buf, ctypes.byref(mod), ctypes.byref(err))
        if rc != 0:
            msg = err.value.decode("utf-8", errors="replace") if err.value else "IR parse error"
            if err.value:
                llvm.LLVMDisposeMessage(err)
            raise RuntimeError(f"LLVMParseIRInContext failed: {msg}")
        tm = _make_target_machine(llvm, config, opt_level=opt_level)
        try:
            llvm.LLVMSetTarget(mod, config.triple.encode("utf-8"))
            td = llvm.LLVMCreateTargetDataLayout(tm)
            dl_ptr = llvm.LLVMCopyStringRepOfTargetData(td)
            dl_bytes = ctypes.cast(dl_ptr, _c_char_p).value
            llvm.LLVMSetDataLayout(mod, dl_bytes)
            llvm.LLVMDisposeMessage(dl_ptr)
            llvm.LLVMDisposeTargetData(td)

            out_buf = _c_void_p()
            err2 = _c_char_p()
            # 0 = LLVMAssemblyFile
            rc2 = llvm.LLVMTargetMachineEmitToMemoryBuffer(
                tm, mod, 0, ctypes.byref(err2), ctypes.byref(out_buf)
            )
            if rc2 != 0:
                msg = err2.value.decode("utf-8", errors="replace") if err2.value else "emit error"
                if err2.value:
                    llvm.LLVMDisposeMessage(err2)
                raise RuntimeError(f"LLVMTargetMachineEmitToMemoryBuffer failed: {msg}")
            start = llvm.LLVMGetBufferStart(out_buf)
            size = llvm.LLVMGetBufferSize(out_buf)
            asm = ctypes.string_at(start, size).decode("utf-8", errors="replace")
            llvm.LLVMDisposeMemoryBuffer(out_buf)
            return asm
        finally:
            llvm.LLVMDisposeTargetMachine(tm)
            llvm.LLVMDisposeModule(mod)
    finally:
        llvm.LLVMContextDispose(ctx)


def validate_asm(
    asm_lines: Sequence[str],
    config: TargetConfig,
    wrap_fn: Callable[[Sequence[str]], str] | None = None,
) -> MCValidationResult:
    """Assemble target assembly with LLVM-23 MC and return exact .text bytes."""
    if not asm_lines:
        return MCValidationResult(ok=True, elf_size=0, text_size=0, text_bytes=b"")

    llvm = get_llvm()
    if wrap_fn is not None:
        src = wrap_fn(asm_lines)
    else:
        src = ".text\n" + "\n".join(f"\t{line}" for line in asm_lines) + "\n"

    ctx = llvm.LLVMContextCreate()
    diags: list[tuple[int, str]] = []

    @_DIAG_CB
    def _on_diag(di, _):
        sev = llvm.LLVMGetDiagInfoSeverity(di)
        desc_ptr = llvm.LLVMGetDiagInfoDescription(di)
        msg = (
            ctypes.cast(desc_ptr, _c_char_p).value.decode("utf-8", errors="replace")
            if desc_ptr
            else ""
        )
        if desc_ptr:
            llvm.LLVMDisposeMessage(desc_ptr)
        diags.append((sev, msg))

    llvm.LLVMContextSetDiagnosticHandler(ctx, _on_diag, None)
    try:
        mod = llvm.LLVMModuleCreateWithNameInContext(b"pare_mc_validate", ctx)
        tm = _make_target_machine(llvm, config, opt_level=2)
        try:
            llvm.LLVMSetTarget(mod, config.triple.encode("utf-8"))
            raw_b = src.encode("utf-8")
            llvm.LLVMSetModuleInlineAsm2(mod, raw_b, len(raw_b))
            out_buf = _c_void_p()
            err = _c_char_p()
            # 1 = LLVMObjectFile
            rc = llvm.LLVMTargetMachineEmitToMemoryBuffer(
                tm, mod, 1, ctypes.byref(err), ctypes.byref(out_buf)
            )
            # Severity 0 == LLVMDS_Error
            errors = [m.strip() for sev, m in diags if sev == 0]
            if rc != 0 or errors:
                err_msg = "; ".join(errors)
                if not err_msg and err.value:
                    err_msg = err.value.decode("utf-8", errors="replace")
                if err.value:
                    llvm.LLVMDisposeMessage(err)
                if out_buf.value:
                    llvm.LLVMDisposeMemoryBuffer(out_buf)
                return MCValidationResult(ok=False, error=err_msg or "MC assembly failed")

            start = llvm.LLVMGetBufferStart(out_buf)
            size = llvm.LLVMGetBufferSize(out_buf)
            elf_bytes = ctypes.string_at(start, size)
            llvm.LLVMDisposeMemoryBuffer(out_buf)
            text_bytes = _extract_elf64_text(elf_bytes)
            return MCValidationResult(
                ok=True,
                elf_size=size,
                text_size=len(text_bytes),
                text_bytes=text_bytes,
            )
        finally:
            llvm.LLVMDisposeTargetMachine(tm)
            llvm.LLVMDisposeModule(mod)
    finally:
        llvm.LLVMContextDispose(ctx)


def disassemble_bytes(code: bytes, config: TargetConfig) -> list[str]:
    """Disassemble machine code bytes with LLVM-23 MCDisassembler."""
    if not code:
        return []
    llvm = get_llvm()
    dc = llvm.LLVMCreateDisasmCPUFeatures(
        config.triple.encode("utf-8"),
        config.cpu.encode("utf-8"),
        config.mattr.encode("utf-8"),
        None,
        0,
        None,
        None,
    )
    if not dc:
        raise RuntimeError(f"LLVMCreateDisasmCPUFeatures failed for {config}")
    try:
        out: list[str] = []
        buf = ctypes.create_string_buffer(code)
        out_str = ctypes.create_string_buffer(256)
        offset = 0
        total = len(code)
        while offset < total:
            ptr = ctypes.addressof(buf) + offset
            n = llvm.LLVMDisasmInstruction(
                dc, ptr, total - offset, offset, out_str, len(out_str)
            )
            if n == 0:
                raise RuntimeError(
                    f"LLVMDisasmInstruction failed at offset {offset} for {config.triple}"
                )
            out.append(out_str.value.decode("utf-8", errors="replace").strip())
            offset += n
        return out
    finally:
        llvm.LLVMDisasmDispose(dc)
