"""Where the shared caches are, whether they are on, the key that signs them, and which solvers their answers come from.

    EVIS_PROOF_CACHE       another directory than ~/.cache/evis-proof-cache. "0", "off", "none" or nothing at all: no cache
    EVIS_NO_PROOF_CACHE=1  no cache, whatever else is set
    EVIS_CACHE_KEY         another key file than ~/.config/evis/cache.key. $PARE_CONTRACT_CACHE_KEY is taken if this one is not set
"""
import functools
import hashlib
import json
import os
import re
import secrets
import shutil
import stat
import subprocess
from pathlib import Path

OFF, ON = ("", "0", "off", "none"), ("1", "on")
KEY_BYTES = 32


class CacheKeyError(OSError):
    """There is no key that could be trusted. A cache without one is not used."""


def _named():
    return os.environ.get("EVIS_PROOF_CACHE")


def enabled():
    return os.environ.get("EVIS_NO_PROOF_CACHE") != "1" and (_named() is None or _named().strip().lower() not in OFF)


def cache_root():
    """The directory of all shared caches. Also says where it would be if they are off."""
    name = (_named() or "").strip()
    return Path.home() / ".cache/evis-proof-cache" if name.lower() in OFF + ON else Path(name).expanduser().absolute()


def key_file():
    name = os.environ.get("EVIS_CACHE_KEY") or os.environ.get("PARE_CONTRACT_CACHE_KEY")
    return Path(name).expanduser() if name else Path.home() / ".config/evis/cache.key"


def hmac_key():
    """32 random bytes that only this user can read, made when they are first needed. Processes that start at the same time get the same ones."""
    f = key_file()
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        mine = f.with_name(f".{f.name}.{os.getpid()}.{secrets.token_hex(4)}")
        try:
            with open(os.open(mine, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
                out.write(secrets.token_bytes(KEY_BYTES))
                out.flush()
                os.fsync(out.fileno())  # or a machine that stops now leaves an empty key behind, and then there is no cache until somebody looks
            os.link(mine, f)  # fails if there is one by now. So a key never changes, and nobody sees half of one
        except FileExistsError:
            pass
        finally:
            mine.unlink(missing_ok=True)
    with open(f, "rb") as given:
        about = os.fstat(given.fileno())
        key = given.read()
    if about.st_uid != os.getuid() or stat.S_IMODE(about.st_mode) & 0o077:
        raise CacheKeyError(f"{f} has to belong to this user, and nobody else may read it (chmod 600)")
    if len(key) < KEY_BYTES:
        raise CacheKeyError(f"{f} has {len(key)} bytes, {KEY_BYTES} are needed. Without the file a new key is made, and what was kept under the old one is not believed any more")
    return key


@functools.lru_cache(None)
def _solvers():
    import bitwuzla
    import z3
    try:
        from pare_contract.proof_cache import GATE_VERSION
    except ImportError:  # used without the rest of the tools
        GATE_VERSION = None
    return {"z3": z3.get_full_version(), "bitwuzla": f"{bitwuzla.version()} {bitwuzla.git_id()}", "gate": GATE_VERSION}


def second_solver_mode():
    """Configured 2nd-solver routing mode: 'auto' (default), 'yices2', 'z3', or 'lee'."""
    mode = (os.environ.get("EVIS_SECOND_SOLVER") or "auto").strip().lower()
    return mode if mode in ("auto", "yices2", "z3", "lee") else "auto"


def lee_sat_mode():
    """Configured Lee-SAT (`pare-bv-sat`) mode: 'auto' (default), '1', or '0'."""
    raw = (os.environ.get("EVIS_LEE_SAT") or "auto").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return "0"
    if raw in ("1", "on", "true", "yes"):
        return "1"
    return "auto"


def bitwuzla_sat_mode():
    """Configured Bitwuzla SAT backend mode: 'auto' (default), 'cadical', 'kissat', or 'cms'."""
    mode = (os.environ.get("EVIS_BZ_SAT_SOLVER") or "auto").strip().lower()
    return mode if mode in ("auto", "cadical", "kissat", "cms") else "auto"


def yices_delegate_mode():
    """Configured Yices2 SAT delegate override: 'auto' (default, disjoint from Bitwuzla), 'kissat', 'cadical', 'cryptominisat', or 'native'."""
    mode = (os.environ.get("EVIS_YICES_DELEGATE") or "auto").strip().lower()
    return mode if mode in ("auto", "kissat", "cadical", "cryptominisat", "native") else "auto"


def ackermann_lee_mode():
    """Configured Layer-1 Ackermannizer mode: 'auto' (default), '1', or '0'."""
    raw = (os.environ.get("EVIS_ACKERMANN_LEE") or "auto").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return "0"
    if raw in ("1", "on", "true", "yes"):
        return "1"
    return "auto"


def ackermann_verify_mode():
    """Configured Layer-1 Ackermannizer verification mode: 'auto' (default), 'orig', or 'ack'."""
    raw = (os.environ.get("EVIS_ACKERMANN_VERIFY") or "auto").strip().lower()
    return raw if raw in ("auto", "orig", "ack") else "auto"


def ackermann_order_mode():
    """Configured Layer-1 Ackermannizer Session routing order: 'second' (default), 'after_kept', or 'first'."""
    raw = (os.environ.get("EVIS_ACKERMANN_ORDER") or "second").strip().lower()
    return raw if raw in ("after_kept", "second", "first") else "second"


def sat_biclique_mode():
    """Configured SAT biclique byte-class synthesis mode: 'auto' (default), '1', or '0'."""
    raw = (os.environ.get("EVIS_SAT_BICLIQUE") or "auto").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return "0"
    if raw in ("1", "on", "true", "yes"):
        return "1"
    return "auto"


@functools.lru_cache(None)
def bitwuzla_sat_backends():
    """SAT backends compiled into the imported Bitwuzla build."""
    import bitwuzla
    found = []
    for name in ("cadical", "kissat", "cms"):
        opts = bitwuzla.Options()
        try:
            opts.set(bitwuzla.Option.SAT_SOLVER, name)
            found.append(name)
        except (bitwuzla.BitwuzlaException, ValueError, RuntimeError):
            pass
    return tuple(found)


def yices2_binary():
    """Locate an installed `yices-smt2` binary (EVIS_YICES_BIN, PATH, or ~/.cache/evis-solvers/yices2)."""
    env_bin = (os.environ.get("EVIS_YICES_BIN") or "").strip()
    if env_bin:
        p = Path(env_bin).expanduser()
        return str(p) if p.is_file() and os.access(p, os.X_OK) else None
    found = shutil.which("yices-smt2")
    if found:
        return found
    root = Path.home() / ".cache/evis-solvers/yices2"
    if root.is_dir():
        cands = sorted(root.glob("*/bin/yices-smt2"), reverse=True)
        for cand in cands:
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
        direct = root / "bin/yices-smt2"
        if direct.is_file() and os.access(direct, os.X_OK):
            return str(direct)
    return None


@functools.lru_cache(16)
def _yices2_version_for(binary_path):
    """Exact Yices2 version + revision string for `binary_path`, or None if unusable."""
    try:
        r = subprocess.run([binary_path, "--version"], capture_output=True, text=True, timeout=5)
        if r.returncode != 0:
            return None
        lines = [line.strip() for line in (r.stdout + "\n" + r.stderr).splitlines() if line.strip()]
        ver = next((l for l in lines if l.startswith("Yices ")), None)
        rev = next((l.split(":", 1)[1].strip()[:12] for l in lines if l.startswith("Revision:")), "")
        return f"{ver} {rev}".strip() if ver else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def yices2_version():
    """Exact Yices2 version string if installed and runnable, else None."""
    binary = yices2_binary()
    return _yices2_version_for(binary) if binary else None


def lee_sat_binary():
    """Locate an installed `pare-bv-sat` binary (EVIS_PARE_BV_SAT, PATH, or ~/.cache/evis-solvers/pare-bv-sat)."""
    env_bin = (os.environ.get("EVIS_PARE_BV_SAT") or "").strip()
    if env_bin:
        p = Path(env_bin).expanduser()
        return str(p) if p.is_file() and os.access(p, os.X_OK) else None
    found = shutil.which("pare-bv-sat")
    if found:
        return found
    root = Path.home() / ".cache/evis-solvers/pare-bv-sat"
    if root.is_dir():
        direct = root / "bin/pare-bv-sat"
        if direct.is_file() and os.access(direct, os.X_OK):
            return str(direct)
        for cand in sorted(root.glob("*/bin/pare-bv-sat"), reverse=True):
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
    return None


@functools.lru_cache(16)
def _lee_sat_version_for(binary_path, mtime_ns, size):
    """Exact `pare-bv-sat` identity string (git rev + binary sha256 prefix) for `binary_path`."""
    try:
        p = Path(binary_path)
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        digest = h.hexdigest()
        rev = ""
        ver_file = p.parent.parent / "VERSION"
        if ver_file.is_file():
            meta = {}
            for line in ver_file.read_text(errors="replace").splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    meta[k.strip()] = v.strip()
            if meta.get("sha256") == digest and meta.get("git_short"):
                rev = meta["git_short"]
        return f"pare-bv-sat {rev} {digest[:12]}".strip() if rev else f"pare-bv-sat {digest[:12]}"
    except (OSError, ValueError):
        return None


def lee_sat_version():
    """Exact `pare-bv-sat` identity string if installed and executable, else None."""
    binary = lee_sat_binary()
    if not binary:
        return None
    try:
        st = os.stat(binary)
    except OSError:
        return None
    return _lee_sat_version_for(binary, st.st_mtime_ns, st.st_size)


def _runtime_solver_meta():
    """Deterministic active solver backend metadata (disjoint SAT backends + Yices2 + pare-bv-sat + Ackermann + biclique)."""
    meta = {}
    mode = second_solver_mode()
    if mode not in ("z3", "lee"):
        yv = yices2_version()
        if yv:
            meta["yices2"] = f"{mode}:{yv}"
            dmode = yices_delegate_mode()
            if dmode != "auto":
                meta["yices_delegate"] = dmode
    lmode = lee_sat_mode()
    lv = lee_sat_version() if lmode != "0" else None
    if lv and mode in ("auto", "lee"):
        meta["pare_bv_sat"] = f"{lmode}:{lv}"
    if lv:
        ack_lee = ackermann_lee_mode()
        if ack_lee == "0":
            meta["ackermann"] = "0"
        else:
            ack_verify = ackermann_verify_mode()
            ack_order = ackermann_order_mode()
            if ack_verify != "auto" or ack_order != "second":
                meta["ackermann"] = f"verify={ack_verify},order={ack_order}"
    if sat_biclique_mode() == "0":
        meta["sat_biclique"] = "0"
    bz_mode = bitwuzla_sat_mode()
    backends = bitwuzla_sat_backends()
    if bz_mode != "cadical" and (bz_mode != "auto" or any(b in backends for b in ("kissat", "cms"))):
        meta["bz_sat"] = f"{bz_mode}:{','.join(backends)}"
    return meta


def solver_fingerprint(extra=None):
    """Names both solvers to the exact build, what counts as proved, and whatever else the caller says about how he asks (JSON values).
    An answer is only found again under the same fingerprint."""
    return json.dumps({**_solvers(), **_runtime_solver_meta(), "options": extra or {}}, sort_keys=True, separators=(",", ":"), allow_nan=False)
