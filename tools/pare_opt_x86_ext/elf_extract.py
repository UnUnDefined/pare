"""In-process x86-64 ELF64 `.o` extractor, RIP-relative `.rodata*` relocator, and canonical constant packer.

Replaces the per-function `ld -T one.ld` + `objcopy -O binary` subprocess loop in `machine.compiled` and the
per-subfamily `*_proofs.compiled` helpers with a single in-process parse of `k.o` using only Python's `struct`
module and `iced_x86`.

Soundness contract:
- Produces bytes 100% bit-for-bit identical to `strip_unreferenced_rodata(ld_objcopy(k.o)[fn])` for every
  function whose `.rela.text.<fn>` relocations are purely `R_X86_64_PC32` read-only `.rodata*` constant loads.
- On ANY unexpected ELF structure, non-`R_X86_64_PC32` relocation (e.g. `PLT32` external call, `GOTPCREL*`,
  absolute `32`/`32S`), non-`.rodata*` target, relocated `.rodata*` section (e.g. jump table), RIP-relative
  `LEA`/write, alignment violation, control-flow anomaly, or post-patch decode mismatch, falls back immediately
  and transparently to the exact reference `ld` + `objcopy` + `strip_unreferenced_rodata` path.
- Controlled by `EVIS_ELF_EXTRACT` (default `1` = enabled; `0` = always use reference `ld` + `objcopy` path)
  and `EVIS_ELF_PRUNE_IR` (default `1` = prune unreferenced non-target `define` bodies before `opt`/`llc`;
  `0` = compile full `.ll` module).
"""
from __future__ import annotations

import os
import re
import struct
import tempfile
from pathlib import Path

import iced_x86 as iced

# ELF64 constants (System V AMD64 ABI)
_ELF_MAGIC = b"\x7fELF"
_ELFCLASS64 = 2
_ELFDATA2LSB = 1
_EV_CURRENT = 1
_ET_REL = 1
_EM_X86_64 = 62

_SHT_PROGBITS = 1
_SHT_SYMTAB = 2
_SHT_STRTAB = 3
_SHT_RELA = 4
_SHT_REL = 9

_SHF_WRITE = 0x1
_SHF_ALLOC = 0x2
_SHF_MERGE = 0x10

_SHN_UNDEF = 0
_SHN_LORESERVE = 0xFF00

_STT_NOTYPE = 0
_STT_OBJECT = 1
_STT_SECTION = 3

_R_X86_64_PC32 = 2

# Instruction classification (kept in exact lockstep with machine.strip_unreferenced_rodata)
_M = iced.Mnemonic
_OK = iced.OpKind
_FLOW = iced.FlowControl
_INFO = iced.InstructionInfoFactory()
_PURE_READ = (iced.OpAccess.READ, iced.OpAccess.COND_READ)
_ALIGNED_LOADS = frozenset((_M.MOVDQA, _M.VMOVDQA, _M.MOVAPS, _M.VMOVAPS, _M.MOVAPD, _M.VMOVAPD))
_UNALIGNED_LEGACY_16 = frozenset((_M.MOVDQU, _M.MOVUPS, _M.MOVUPD, _M.LDDQU))

_ONE_LD_TMPL = "SECTIONS { .text 0 : SUBALIGN(32) { *(.text.%s) *(.rodata*) } /DISCARD/ : { *(*) } }"
_DEFINE_HEAD_RE = re.compile(r"^define\b[^@\n]*@([A-Za-z0-9_.$]+)\(")
_GLOBAL_DEF_RE = re.compile(r"^@([A-Za-z0-9_.$]+)\s*=", re.M)
_AT_IDENT_RE = re.compile(r"@([A-Za-z0-9_.$]+)\b")


def use_in_process() -> bool:
    """True unless `EVIS_ELF_EXTRACT` is explicitly turned off (`0`/`false`/`no`/`off`)."""
    return os.environ.get("EVIS_ELF_EXTRACT", "1").strip().lower() not in ("0", "false", "no", "off")


def use_ir_pruning() -> bool:
    """True unless `EVIS_ELF_PRUNE_IR` is explicitly turned off (`0`/`false`/`no`/`off`)."""
    return os.environ.get("EVIS_ELF_PRUNE_IR", "1").strip().lower() not in ("0", "false", "no", "off")


def cache_salt() -> bytes:
    """Disk-cache salt differentiating `EVIS_ELF_EXTRACT=1` (hashed with this module) from `=0` reference mode."""
    if not use_in_process():
        return b"elf_extract=0"
    prune = b"1" if use_ir_pruning() else b"0"
    return b"elf_extract=1;prune=" + prune + b";" + Path(__file__).read_bytes()


def _cstr(blob: bytes, offset: int) -> str:
    if offset < 0 or offset >= len(blob):
        return ""
    end = blob.find(b"\x00", offset)
    if end < 0:
        end = len(blob)
    return blob[offset:end].decode("utf-8", errors="replace")


class _Section:
    __slots__ = ("index", "name", "sh_type", "sh_flags", "sh_offset", "sh_size", "sh_link", "sh_info", "sh_addralign", "sh_entsize", "data")

    def __init__(self, index, name, sh_type, sh_flags, sh_offset, sh_size, sh_link, sh_info, sh_addralign, sh_entsize, data):
        self.index = index
        self.name = name
        self.sh_type = sh_type
        self.sh_flags = sh_flags
        self.sh_offset = sh_offset
        self.sh_size = sh_size
        self.sh_link = sh_link
        self.sh_info = sh_info
        self.sh_addralign = sh_addralign
        self.sh_entsize = sh_entsize
        self.data = data


class Elf64Object:
    """Parsed read-only view of a single x86-64 relocatable ELF64 `.o` file."""

    __slots__ = ("sections", "syms", "text_by_fn", "fn_entry_ok", "rela_by_target", "rel_targets", "relocated_sections")

    def __init__(self, sections, syms, text_by_fn, fn_entry_ok, rela_by_target, rel_targets, relocated_sections):
        self.sections = sections
        self.syms = syms
        self.text_by_fn = text_by_fn
        self.fn_entry_ok = fn_entry_ok
        self.rela_by_target = rela_by_target
        self.rel_targets = rel_targets
        self.relocated_sections = relocated_sections

    @classmethod
    def from_bytes(cls, data: bytes) -> "Elf64Object | None":
        """Parse an x86-64 little-endian ET_REL ELF64 object. Returns None on any unsupported structure."""
        n = len(data)
        if n < 64 or data[:4] != _ELF_MAGIC:
            return None
        if data[4] != _ELFCLASS64 or data[5] != _ELFDATA2LSB or data[6] != _EV_CURRENT:
            return None
        e_type, e_machine, _e_version = struct.unpack_from("<HHI", data, 16)
        if e_type != _ET_REL or e_machine != _EM_X86_64:
            return None
        (e_shoff,) = struct.unpack_from("<Q", data, 40)
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
        if e_shoff == 0 or e_shentsize < 64 or e_shnum == 0 or e_shstrndx >= e_shnum:
            return None
        if e_shoff + e_shnum * e_shentsize > n:
            return None

        raw_shdrs = [struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * e_shentsize) for i in range(e_shnum)]
        shstr_hdr = raw_shdrs[e_shstrndx]
        if shstr_hdr[1] != _SHT_STRTAB or shstr_hdr[4] + shstr_hdr[5] > n:
            return None
        shstr = data[shstr_hdr[4]:shstr_hdr[4] + shstr_hdr[5]]

        sections = []
        symtab_indices = []
        for idx, hdr in enumerate(raw_shdrs):
            sh_name, sh_type, sh_flags, _sh_addr, sh_offset, sh_size, sh_link, sh_info, sh_addralign, sh_entsize = hdr
            name = _cstr(shstr, sh_name)
            if sh_type == 8:  # SHT_NOBITS
                sdata = b""
            else:
                if sh_offset + sh_size > n:
                    return None
                sdata = data[sh_offset:sh_offset + sh_size]
            sec = _Section(idx, name, sh_type, sh_flags, sh_offset, sh_size, sh_link, sh_info, sh_addralign, sh_entsize, sdata)
            sections.append(sec)
            if sh_type == _SHT_SYMTAB:
                symtab_indices.append(idx)

        if len(symtab_indices) != 1:
            return None
        symtab = sections[symtab_indices[0]]
        if symtab.sh_entsize < 24 or symtab.sh_size % symtab.sh_entsize != 0:
            return None
        if not (0 <= symtab.sh_link < len(sections)) or sections[symtab.sh_link].sh_type != _SHT_STRTAB:
            return None
        strtab = sections[symtab.sh_link].data

        syms = []
        sdata = symtab.data
        entsz = symtab.sh_entsize
        for off in range(0, len(sdata), entsz):
            st_name, st_info, _st_other, st_shndx, st_value, _st_size = struct.unpack_from("<IBBHQQ", sdata, off)
            syms.append((_cstr(strtab, st_name), st_info >> 4, st_info & 0xF, st_shndx, st_value))

        # Index `.text.<fn>` sections uniquely
        text_counts: dict[str, int] = {}
        text_by_fn: dict[str, int] = {}
        for sec in sections:
            if sec.name.startswith(".text."):
                fn = sec.name[6:]
                text_counts[fn] = text_counts.get(fn, 0) + 1
                text_by_fn[fn] = sec.index
        for fn, cnt in text_counts.items():
            if cnt != 1:
                text_by_fn.pop(fn, None)

        # Verify which `.text.<fn>` have their symbol `<fn>` at offset 0 inside that section
        fn_entry_ok: set[str] = set()
        for sym_name, _bind, _stype, st_shndx, st_value in syms:
            if st_value == 0 and text_by_fn.get(sym_name) == st_shndx:
                fn_entry_ok.add(sym_name)

        # Index RELA / REL sections by target section index
        rela_by_target: dict[int, list[_Section]] = {}
        rel_targets: set[int] = set()
        relocated_sections: set[int] = set()
        for sec in sections:
            if sec.sh_type == _SHT_RELA:
                if sec.sh_link != symtab.index or sec.sh_entsize < 24 or sec.sh_size % sec.sh_entsize != 0:
                    return None
                rela_by_target.setdefault(sec.sh_info, []).append(sec)
                relocated_sections.add(sec.sh_info)
            elif sec.sh_type == _SHT_REL:
                rel_targets.add(sec.sh_info)
                relocated_sections.add(sec.sh_info)

        return cls(sections, syms, text_by_fn, fn_entry_ok, rela_by_target, rel_targets, relocated_sections)

    def extract_function(self, fn_name: str) -> bytes | None:
        """Extract and canonicalize `fn_name` directly from this `.o` file, or return None to fall back."""
        if fn_name not in self.fn_entry_ok:
            return None
        text_idx = self.text_by_fn.get(fn_name)
        if text_idx is None or text_idx in self.rel_targets:
            return None
        tsec = self.sections[text_idx]
        if tsec.sh_type != _SHT_PROGBITS or not (tsec.sh_flags & _SHF_ALLOC) or tsec.sh_size <= 0:
            return None
        raw_text = tsec.data
        n_text = len(raw_text)

        # 1. Validate EVERY relocation targeting `.text.<fn_name>`
        relocs_by_offset: dict[int, tuple[_Section, int, int]] = {}
        n_syms = len(self.syms)
        n_secs = len(self.sections)
        for rsec in self.rela_by_target.get(text_idx, ()):
            rdata = rsec.data
            rents = rsec.sh_entsize
            for off in range(0, len(rdata), rents):
                r_offset, r_info, r_addend = struct.unpack_from("<QQq", rdata, off)
                r_type = r_info & 0xFFFFFFFF
                if r_type != _R_X86_64_PC32:
                    return None
                r_sym = r_info >> 32
                if r_sym >= n_syms:
                    return None
                _sname, _bind, stype, shndx, sval = self.syms[r_sym]
                if stype not in (_STT_NOTYPE, _STT_OBJECT, _STT_SECTION):
                    return None
                if shndx == _SHN_UNDEF or shndx >= _SHN_LORESERVE or shndx >= n_secs:
                    return None
                if shndx in self.relocated_sections:
                    return None
                ro_sec = self.sections[shndx]
                if not ro_sec.name.startswith(".rodata"):
                    return None
                if ro_sec.sh_type != _SHT_PROGBITS or not (ro_sec.sh_flags & _SHF_ALLOC) or (ro_sec.sh_flags & _SHF_WRITE):
                    return None
                if r_offset + 4 > n_text or r_offset in relocs_by_offset:
                    return None
                relocs_by_offset[r_offset] = (ro_sec, sval, r_addend)

        # 2. Walk reachable instructions from IP 0 (exact mirror of machine.strip_unreferenced_rodata)
        insns: dict[int, tuple[iced.Instruction, iced.ConstantOffsets]] = {}
        work = [0]
        has_return = False
        while work:
            ip = work.pop()
            if ip in insns:
                continue
            if not (0 <= ip < n_text):
                return None
            dec = iced.Decoder(64, raw_text[ip:min(n_text, ip + 15)], ip=ip)
            ins = dec.decode()
            if ins.is_invalid or ins.len <= 0 or ip + ins.len > n_text:
                return None
            insns[ip] = (ins, dec.get_constant_offsets(ins))
            if len(insns) > 5000:
                return None
            fc = ins.flow_control
            if fc == _FLOW.RETURN:
                has_return = True
            elif fc == _FLOW.NEXT:
                work.append(ins.next_ip)
            elif fc == _FLOW.UNCONDITIONAL_BRANCH:
                if ins.op0_kind != _OK.NEAR_BRANCH64:
                    return None
                target = ins.near_branch_target
                if target <= 0 or target >= n_text:
                    return None
                work.append(target)
            elif fc == _FLOW.CONDITIONAL_BRANCH:
                if ins.op0_kind != _OK.NEAR_BRANCH64:
                    return None
                target = ins.near_branch_target
                if target <= 0 or target >= n_text:
                    return None
                work.append(target)
                work.append(ins.next_ip)
            else:
                return None

        if not has_return or not insns:
            return None
        ordered = sorted(insns.values(), key=lambda p: p[0].ip)
        for (a, _), (b, _) in zip(ordered, ordered[1:]):
            if a.next_ip > b.ip:
                return None
        code_end = ordered[-1][0].next_ip

        # 3. Match every RIP-relative memory operand 1-to-1 with a validated `.rodata*` relocation
        refs = []
        matched = 0
        for ins, offsets in ordered:
            if not (ins.is_ip_rel_memory_operand or ins.memory_base in (iced.Register.RIP, iced.Register.EIP)):
                continue
            if not ins.is_ip_rel_memory_operand or ins.memory_base != iced.Register.RIP:
                return None
            if ins.mnemonic == _M.LEA or ins.is_vsib or ins.memory_index != iced.Register.NONE or ins.segment_prefix != iced.Register.NONE:
                return None
            if ins.encoding not in (iced.EncodingKind.VEX, iced.EncodingKind.LEGACY):
                return None
            mems = _INFO.info(ins).used_memory()
            if len(mems) != 1 or mems[0].access not in _PURE_READ:
                return None
            size = iced.MemorySizeExt.size(ins.memory_size)
            if size not in (1, 2, 4, 8, 16, 32):
                return None
            if not offsets.has_displacement or offsets.displacement_size != 4:
                return None
            disp_pos = ins.ip + offsets.displacement_offset
            if disp_pos < ins.ip or disp_pos + 4 > ins.next_ip:
                return None
            rel = relocs_by_offset.get(disp_pos)
            if rel is None:
                return None
            ro_sec, sval, r_addend = rel
            # x86-64 R_X86_64_PC32: disp32 = S + A - P, effective addr = next_ip + disp32 = S + A + (next_ip - P)
            ro_off = sval + r_addend + (ins.next_ip - disp_pos)
            if ro_off < 0 or ro_off + size > len(ro_sec.data):
                return None
            if ins.mnemonic in _ALIGNED_LOADS:
                req_align = size
            elif ins.encoding == iced.EncodingKind.LEGACY and size == 16 and ins.mnemonic not in _UNALIGNED_LEGACY_16:
                req_align = 16
            else:
                req_align = 1
            if req_align > 1:
                if ro_off % req_align != 0:
                    return None
                if (ro_sec.sh_flags & _SHF_MERGE) and ro_sec.sh_addralign < req_align:
                    return None
            matched += 1
            refs.append((ins, disp_pos, size, ro_sec.data[ro_off:ro_off + size]))

        # Bijection guard: EVERY relocation in `.rela.text.<fn>` must be accounted for
        if matched != len(relocs_by_offset):
            return None

        if not refs:
            return raw_text[:code_end]

        # 4. Pack referenced constants in first-seen IP order at 32-byte alignment, patching `disp32`
        rodata_base = (code_end + 31) & ~31
        out = bytearray(raw_text[:code_end])
        slots: dict[bytes, int] = {}
        for ins, disp_pos, _size, cdata in refs:
            at = slots.get(cdata)
            if at is None:
                pad = (-len(out)) & 31
                if pad:
                    out.extend(b"\x00" * pad)
                at = len(out)
                slots[cdata] = at
                out.extend(cdata)
            new_disp = at - ins.next_ip
            if not (-0x80000000 <= new_disp <= 0x7FFFFFFF):
                return None
            struct.pack_into("<i", out, disp_pos, new_disp)
        result = bytes(out)

        # 5. Post-patch decode self-check (exact mirror of machine.strip_unreferenced_rodata)
        for ins, _disp_pos, size, cdata in refs:
            chk = iced.Decoder(64, result[ins.ip:min(len(result), ins.ip + 15)], ip=ins.ip).decode()
            if chk.is_invalid or chk.code != ins.code or chk.len != ins.len or not chk.is_ip_rel_memory_operand:
                return None
            at = chk.ip_rel_memory_address
            if at < rodata_base or at + size > len(result) or result[at:at + size] != cdata:
                return None
        return result


def prune_ir_for_names(ll_bytes: bytes, wanted: set[str]) -> bytes | None:
    """Drop unreferenced `define @other(...) { ... }` blocks from LLVM textual IR to avoid compiling IR-only
    functions (`pare_*_enter_*`, `pare_*_page_*`, `pare_*_done_*`) and non-requested blocks.

    Returns pruned bytes if strictly smaller and safe, or None if pruning is skipped (nothing to drop,
    inter-function references to dropped definitions, module globals referenced by targets, or unexpected syntax).
    """
    if not wanted:
        return None
    try:
        text = ll_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return None
    lines = text.splitlines(keepends=True)
    # Split into header/other chunks and top-level `define ... { ... }` chunks
    chunks: list[tuple[str | None, str]] = []  # (fn_name or None, chunk_text)
    buf: list[str] = []
    cur_fn: str | None = None
    all_defs: set[str] = set()
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if cur_fn is None and line.startswith("define "):
            m = _DEFINE_HEAD_RE.match(line)
            if m is None:
                return None
            if buf:
                chunks.append((None, "".join(buf)))
                buf = []
            cur_fn = m.group(1)
            all_defs.add(cur_fn)
            fn_lines = [line]
            i += 1
            closed = False
            while i < n:
                fn_lines.append(lines[i])
                if lines[i].startswith("}"):
                    closed = True
                    i += 1
                    break
                i += 1
            if not closed:
                return None
            chunks.append((cur_fn, "".join(fn_lines)))
            cur_fn = None
        else:
            buf.append(line)
            i += 1
    if buf:
        chunks.append((None, "".join(buf)))

    if not (wanted <= all_defs):
        return None
    dropped = all_defs - wanted
    if not dropped:
        return None

    # Conservative safety: if any kept chunk (header/globals or wanted fn) mentions any dropped function, skip pruning.
    # Also if module defines globals AND a wanted function references a global (e.g. LEA lookup table in compact/four),
    # skip pruning up front so fallback `ld` sees identical `.rodata*` in a single `opt`/`llc` pass.
    module_globals = set(_GLOBAL_DEF_RE.findall(text))
    kept_parts: list[str] = []
    for fn_name, chunk in chunks:
        if fn_name is not None and fn_name not in wanted:
            continue
        refs = set(_AT_IDENT_RE.findall(chunk))
        if refs & dropped:
            return None
        if fn_name is not None and module_globals and (refs & module_globals):
            return None
        kept_parts.append(chunk)

    return "".join(kept_parts).encode("utf-8")


def _extract_one_ld_objcopy(obj_path: Path, fn_name: str, work_dir: Path, run_cmd, strip_fn) -> bytes:
    """Reference `ld` + `objcopy` + `strip_unreferenced_rodata` path for a single function."""
    (work_dir / "one.ld").write_text(_ONE_LD_TMPL % fn_name)
    run_cmd("ld", "--unresolved-symbols=ignore-all", "-T", work_dir / "one.ld", "-e", fn_name, obj_path, "-o", work_dir / "k.elf")
    run_cmd("objcopy", "-O", "binary", "--only-section=.text", work_dir / "k.elf", work_dir / "k.bin")
    return strip_fn((work_dir / "k.bin").read_bytes())


def extract_from_object(
    obj_path: Path,
    names: list[str],
    *,
    run_cmd,
    strip_fn,
    work_dir: Path | None = None,
    use_elf: bool | None = None,
    stats: dict | None = None,
) -> dict[str, bytes]:
    """Extract canonicalized machine code for every function in `names` from `obj_path` (`k.o`)."""
    if not names:
        return {}
    if use_elf is None:
        use_elf = use_in_process()
    obj_path = Path(obj_path)
    out: dict[str, bytes] = {}
    fallback: list[str] = []

    if use_elf:
        elf_obj = Elf64Object.from_bytes(obj_path.read_bytes())
        if elf_obj is not None:
            for n in names:
                code = elf_obj.extract_function(n)
                if code is not None:
                    out[n] = code
                else:
                    fallback.append(n)
        else:
            fallback = list(names)
    else:
        fallback = list(names)

    if stats is not None:
        stats["extracted"] = stats.get("extracted", 0) + len(out)
        stats["fallback"] = stats.get("fallback", 0) + len(fallback)

    if fallback:
        if work_dir is not None:
            for n in fallback:
                out[n] = _extract_one_ld_objcopy(obj_path, n, work_dir, run_cmd, strip_fn)
        else:
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                for n in fallback:
                    out[n] = _extract_one_ld_objcopy(obj_path, n, td_p, run_cmd, strip_fn)
    return out


def _opt_and_llc(ll_path: Path, bc_path: Path, obj_path: Path, llvm_dir: Path, pic: bool, run_cmd) -> None:
    run_cmd(llvm_dir / "opt", "-passes=default<O3>", ll_path, "-o", bc_path)
    llc_cmd = [llvm_dir / "llc", "-O3"]
    if pic:
        llc_cmd.append("-relocation-model=pic")
    llc_cmd.extend(["-function-sections", "-filetype=obj", bc_path, "-o", obj_path])
    run_cmd(*llc_cmd)


def compile_ll_to_blocks(
    ll_source: Path | bytes,
    names: list[str],
    *,
    llvm_dir: Path,
    run_cmd,
    strip_fn,
    pic: bool = False,
    use_elf: bool | None = None,
    prune_ir: bool | None = None,
    stats: dict | None = None,
) -> dict[str, bytes]:
    """Compile an LLVM IR module (path or bytes) once with `opt` + `llc` and extract all `names` in-process."""
    if not names:
        return {}
    if use_elf is None:
        use_elf = use_in_process()
    if prune_ir is None:
        prune_ir = use_elf and use_ir_pruning()

    unique_names = list(dict.fromkeys(names))
    full_bytes = ll_source if isinstance(ll_source, (bytes, bytearray)) else Path(ll_source).read_bytes()

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        pruned_bytes = prune_ir_for_names(bytes(full_bytes), set(unique_names)) if prune_ir else None
        if pruned_bytes is not None:
            ll_path = d / "pruned.ll"
            ll_path.write_bytes(pruned_bytes)
            if stats is not None:
                stats["pruned"] = stats.get("pruned", 0) + 1
        elif isinstance(ll_source, (bytes, bytearray)):
            ll_path = d / "k.ll"
            ll_path.write_bytes(full_bytes)
        else:
            ll_path = Path(ll_source)

        obj_path = d / "k.o"
        _opt_and_llc(ll_path, d / "k.bc", obj_path, llvm_dir, pic, run_cmd)

        if not use_elf:
            return extract_from_object(obj_path, unique_names, run_cmd=run_cmd, strip_fn=strip_fn, work_dir=d, use_elf=False, stats=stats)

        elf_obj = Elf64Object.from_bytes(obj_path.read_bytes())
        out: dict[str, bytes] = {}
        fallback: list[str] = []
        if elf_obj is not None:
            for n in unique_names:
                code = elf_obj.extract_function(n)
                if code is not None:
                    out[n] = code
                else:
                    fallback.append(n)
        else:
            fallback = list(unique_names)

        if stats is not None:
            stats["extracted"] = stats.get("extracted", 0) + len(out)
            stats["fallback"] = stats.get("fallback", 0) + len(fallback)

        if fallback:
            # If we pruned the IR, a fallback function that returns raw unstripped `.rodata*` must be linked from the
            # unpruned `.o` to preserve 100% byte-for-byte identity with the reference path.
            fb_obj = obj_path
            if pruned_bytes is not None:
                full_ll = Path(ll_source) if not isinstance(ll_source, (bytes, bytearray)) else (d / "full.ll")
                if isinstance(ll_source, (bytes, bytearray)):
                    full_ll.write_bytes(full_bytes)
                fb_obj = d / "full.o"
                _opt_and_llc(full_ll, d / "full.bc", fb_obj, llvm_dir, pic, run_cmd)
                if stats is not None:
                    stats["prune_recompiles"] = stats.get("prune_recompiles", 0) + 1
            for n in fallback:
                out[n] = _extract_one_ld_objcopy(fb_obj, n, d, run_cmd, strip_fn)
        return out
