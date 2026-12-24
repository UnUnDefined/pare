"""The plan that libevis.so reads: `evis.plan.v1`, section 4.1 of the C++ blueprint. `evis_plan.cpp` checks the same digests.

    canonical_json   one text for one value: sorted keys, no spaces, ASCII. `evis::canonicalJson` writes the same bytes
    entry            "sha256" is over the canonical text of everything else in the entry, nested values included
    plan             "plan_sha256" is over both kernel digests and the "sha256" of every entry, in the order of SECTIONS

Python and LLVM print most JSON alike, but not all of it, so a plan may not contain what they print differently:
  * numbers with a fraction or an exponent. Python writes the shortest text (0.1), LLVM 17 digits (0.10000000000000001)
  * integers outside of int64 and uint64. LLVM turns them into doubles
  * half of a surrogate pair. LLVM replaces it with U+FFFD
  * the same key twice in one object
Every one of these is an error here, when a plan is written and when it is read.

These digests find damage and edits. They are no signature: whoever can edit a plan can also compute new digests. `plan_hmac` is one,
with a key that only the user can read. It is kept next to the plan, in evis_plan.proofs.json, because the plan's own keys are fixed.
"""
import hashlib
import hmac
import json
import os
import re
import tempfile
from pathlib import Path

SCHEMA, VERSION = "evis.plan.v1", 1
SECTIONS = ("stage0_clang_guards", "stage1_hints", "pixel_kernels", "stage2_lowering", "stage3_anti_slp")
TIE_BREAK = ("seq_crc_fold", "seq_crc32c", "seq_limbs", "seq_adler4", "seq_hex_decode", "seq_hex_encode", "vec_pixel", "vec_lanes", "vec_copy",
             "seq_parser_bits", "seq_parser_run", "seq_scan", "seq_vec_prefix")
HOOKS = ("optimizer_early", "vectorizer_start")
# Kinds of the C++ dispatcher that the tie-break list does not name. They rank behind all that are named. The list itself stays as it is: it stands in every plan,
# and the plugin compares it word for word.
UNNAMED = {"seq_crc32c_step", "seq_subset_scan", "seq_varint_decode"}
KINDS = {"vec": {"vec_lanes", "vec_copy", "vec_pixel"}, "seq": {k for k in TIE_BREAK if k.startswith("seq_")} | UNNAMED}
PARSER_VARIANTS = 4  # so many `seq_parser_run` entries may share a loop, if they read the same byte
KEY_ENV, KEY_FILE = "EVIS_CACHE_KEY", ".config/evis/cache.key"
_HEX = re.compile(r"[0-9a-f]{64}\Z")


class PlanError(ValueError):
    """This is no plan that anybody may act on."""


def arbiter_block():
    """The "arbiter" part. No digest covers it, so `verify_plan` accepts these words and no others."""
    return {"policy": "exclusive_per_loop", "tie_break": list(TIE_BREAK)}


# -- one text for one value -------------------------------------------------------------------------------------------------

def _portable(x, at="$"):
    """Raises if Python and LLVM would write this value differently."""
    if x is None or x is True or x is False:
        return
    if type(x) is int:
        if not -2**63 <= x < 2**64:
            raise PlanError(f"{at}: an integer that does not fit into 64 bits")
    elif type(x) is str:
        if any("\ud800" <= c <= "\udfff" for c in x):
            raise PlanError(f"{at}: half of a surrogate pair")
    elif type(x) is list:
        for i, y in enumerate(x):
            _portable(y, f"{at}[{i}]")
    elif type(x) is dict:
        for k, y in x.items():
            if type(k) is not str:
                raise PlanError(f"{at}: a key that is no text")
            _portable(k, f"{at} key")
            _portable(y, f"{at}.{k}")
    else:
        raise PlanError(f"{at}: {type(x).__name__} has no text that both sides agree on")


def canonical_json(obj, skip_top_key="sha256"):
    """The bytes that `evis::canonicalJson` writes, as ASCII text. Only the outermost object loses the key `skip_top_key`."""
    cleaned = {k: v for k, v in obj.items() if k != skip_top_key} if type(obj) is dict else obj
    _portable(cleaned)
    return json.dumps(cleaned, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_hex(text):
    return hashlib.sha256(text.encode() if isinstance(text, str) else text).hexdigest()


def entry_sha256(entry):
    return sha256_hex(canonical_json(entry))


def plan_sha256(vec_source, seq_kernels, entry_digests):
    return sha256_hex(f"{vec_source}\n{seq_kernels}\n" + "".join(d + "\n" for d in entry_digests))


def entries_of(plan):
    """[(section, place in it, entry)] in the order in which they are digested"""
    return [(s, i, e) for s in SECTIONS for i, e in enumerate(plan[s])]


# -- writing ------------------------------------------------------------------------------------------------------------------

def seal(entry):
    if not isinstance(entry.get("proof"), str) or not entry["proof"].strip():
        raise PlanError(f"no proof: {entry.get('id') or entry.get('formula')}")
    return {**{k: v for k, v in entry.items() if k != "sha256"}, "sha256": entry_sha256(entry)}


def build_plan(sections, vec_source, seq_kernels):
    """A sealed plan. `sections`: section name -> entries without digests. Raises `PlanError` rather than writing one that would be refused."""
    if extra := set(sections) - set(SECTIONS):
        raise PlanError(f"no such section: {sorted(extra)}")
    done = {s: [seal(e) for e in sections.get(s, ())] for s in SECTIONS}
    plan = {"schema": SCHEMA, "version": VERSION, "digests": {"vec_source": vec_source, "seq_kernels": seq_kernels, "plan_sha256": ""}, "arbiter": arbiter_block(), **done}
    plan["digests"]["plan_sha256"] = plan_sha256(vec_source, seq_kernels, [e["sha256"] for _, _, e in entries_of(plan)])
    ok, problems = verify_plan(plan)
    if not ok:
        raise PlanError("; ".join(problems[:5]))
    return plan


def write_text(path, text):
    """Whole or not at all: a compiler that reads the file at this moment sees the old one or the new one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def write_plan(path, plan):
    ok, problems = verify_plan(plan)
    if not ok:
        raise PlanError("; ".join(problems[:5]))
    write_text(path, json.dumps(plan, indent=1) + "\n")


# -- reading ------------------------------------------------------------------------------------------------------------------

_HASH, _TEXT, _ANY_TEXT, _INT = "64 hex digits", "text", "text, maybe empty", "an integer"
FIELDS = {
    "stage0_clang_guards": {"id": _TEXT, "module_sha256": _HASH, "function": _TEXT, "header": _INT, "draft_sha256": _HASH, "noalias": list},
    "stage1_hints": {"id": _TEXT, "module": _TEXT, "function": _TEXT, "hook": HOOKS, "ir_sha256": _HASH, "blocks": _INT, "hints": list},
    "pixel_kernels": {"formula": _TEXT, "asm": _TEXT, "min": _INT},
    "stage2_lowering": {"id": _TEXT, "engine": tuple(KINDS), "kind": _TEXT, "function": _TEXT, "region": _TEXT, "hook": HOOKS, "ir_sha256": _HASH, "header": _INT,
                        "priority": _INT, "params": dict},
    "stage3_anti_slp": {"id": _TEXT, "function": _TEXT, "hook": HOOKS, "ir_sha256": _ANY_TEXT, "header": _INT, "widths": list, "mode": _TEXT},
}


def _fits(value, want):
    if want is _HASH:
        return isinstance(value, str) and bool(_HEX.match(value))
    if want is _TEXT:
        return isinstance(value, str) and bool(value.strip())
    if want is _ANY_TEXT:
        return isinstance(value, str)
    if want is _INT:
        return type(value) is int
    if isinstance(want, tuple):
        return isinstance(value, str) and value in want
    return type(value) is want


def _bad_params(kind, p):
    """`badParams` in evis_plan.cpp: what the plan has to say about a loop of the two kinds that came last"""
    words = lambda k: type(p.get(k)) is list and all(type(x) is str for x in p[k])  # noqa: E731
    if kind not in ("seq_subset_scan", "seq_varint_decode"):
        return None
    if not words("loads") or len(p["loads"]) != 1:
        return "params: loads is not one load"
    if not _fits(p.get("min"), _INT) or p["min"] < 1:
        return "params: min is less than 1"
    if kind == "seq_varint_decode":
        fine = _fits(p.get("sink"), _TEXT) and _fits(p.get("width"), _INT) and _fits(p.get("kernel"), _HASH)
        return None if fine else "params: sink, width or the hash of the kernel is missing"
    if not _fits(p.get("set"), _HASH) or not _fits(p.get("class"), _TEXT) or not words("tables"):
        return "params: set, class or tables is missing"
    if p.get("copy") not in ("none", "copy1", "widen1to4"):
        return "params: no such way to copy"
    return "params: the kernel that widens has no name" if p["copy"] == "widen1to4" and not _fits(p.get("widen"), _TEXT) else None


def _entry_problems(section, e):
    if type(e) is not dict:
        return ["not an object"]
    out = [f"{k} is not {want if isinstance(want, str) else want.__name__ if isinstance(want, type) else 'one of ' + ', '.join(want)}" if k in e else f"{k} is missing"
           for k, want in FIELDS[section].items() if not _fits(e.get(k), want)]
    if not _fits(e.get("proof"), _TEXT):
        out.append("no proof")
    if not _fits(e.get("sha256"), _HASH):
        out.append("no sha256")
    else:
        try:
            if entry_sha256(e) != e["sha256"]:
                out.append("sha256 does not match: the entry was changed")
        except PlanError as why:
            out.append(str(why))
    if section == "stage2_lowering" and not out and e["kind"] not in KINDS[e["engine"]]:
        out.append(f"engine {e['engine']} has no kind {e['kind']}")
    if section == "stage2_lowering" and not out and (why := _bad_params(e["kind"], e["params"])):
        out.append(why)
    if section == "stage1_hints" and not out and not (e["hints"] and all(type(h) is dict and _fits(h.get("id"), _TEXT) and _fits(h.get("kind"), _TEXT) and type(h.get("block")) is int for h in e["hints"])):
        out.append("a hint without id, kind or block")
    return out


def verify_plan(plan):
    """(whether the plan may be used, everything that is wrong with it). Never raises. One problem anywhere spoils the whole plan."""
    if type(plan) is not dict:
        return False, ["the plan is not an object"]
    out = []
    want = {"schema", "version", "digests", "arbiter", *SECTIONS}
    if missing := sorted(want - set(plan)):
        out.append(f"missing: {', '.join(missing)}")
    if extra := sorted(map(str, set(plan) - want)):
        out.append(f"unknown, and covered by no digest: {', '.join(extra)}")
    if plan.get("schema") != SCHEMA:
        out.append(f"schema is not {SCHEMA}")
    if type(plan.get("version")) is not int or plan["version"] != VERSION:
        out.append(f"version is not {VERSION}")
    if plan.get("arbiter") != arbiter_block():
        out.append("arbiter: not the policy of this version, and no digest covers it")
    digests = plan.get("digests")
    if type(digests) is not dict or set(digests) != {"vec_source", "seq_kernels", "plan_sha256"} or not all(_fits(d, _HASH) for d in digests.values()):
        out.append("digests: vec_source, seq_kernels and plan_sha256 have to be 64 hex digits each")
        digests = None
    whole = True
    for s in SECTIONS:
        if type(plan.get(s)) is not list:
            out.append(f"{s} is not a list")
            whole = False
            continue
        seen = set()
        for i, e in enumerate(plan[s]):
            name = f"{s}[{i}]" + (f" {e['id']}" if type(e) is dict and isinstance(e.get("id"), str) else "")
            out += [f"{name}: {why}" for why in _entry_problems(s, e)]
            whole = whole and type(e) is dict and isinstance(e.get("sha256"), str)
            if type(e) is dict and isinstance(e.get("id"), str):
                if e["id"] in seen:
                    out.append(f"{name}: this id is used twice")
                seen.add(e["id"])
    if whole and digests:
        if plan_sha256(digests["vec_source"], digests["seq_kernels"], [e["sha256"] for _, _, e in entries_of(plan)]) != digests["plan_sha256"]:
            out.append("plan_sha256 does not match: an entry, their order or a kernel digest was changed")
    return not out, out


def _once(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise PlanError("the same key twice in one object")
    return out


def _no_number(text):
    raise PlanError(f"{text}: not a JSON number")


def parse_plan(text):
    """The object in a plan file, checked for what a dict could no longer show. `verify_plan` has to follow."""
    try:
        return json.loads(text, object_pairs_hook=_once, parse_constant=_no_number)
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as e:
        raise PlanError(f"not JSON: {e}") from e


def read_plan(path):
    """A plan that was verified. Raises `PlanError` or `OSError`."""
    plan = parse_plan(Path(path).read_bytes())
    ok, problems = verify_plan(plan)
    if not ok:
        raise PlanError("; ".join(problems[:5]))
    return plan


def crowded(plan):
    """The loops of a verified plan that have more entries than the plugin accepts, with their entry ids. The plugin does not refuse such
    a plan. It keeps the entry with the highest priority. A plan of the arbiter has none of them."""
    loops = {}
    for e in plan["stage2_lowering"]:
        loops.setdefault((e["function"], e["hook"], e["header"]), []).append(e)
    fine = lambda es: len(es) == 1 or (len(es) <= PARSER_VARIANTS and all(e["kind"] == "seq_parser_run" for e in es)  # noqa: E731
                                       and len({canonical_json(e["params"].get("loads")) for e in es}) == 1)
    return {k: [e["id"] for e in es] for k, es in loops.items() if not fine(es)}


# -- a signature ----------------------------------------------------------------------------------------------------------------

def read_key(path=None):
    """The user's key, or None if there is none. A key that others can read is an error. This never makes one: tools/evis_cache does."""
    path = Path(path or os.environ.get(KEY_ENV) or Path.home() / KEY_FILE)
    try:
        if path.stat().st_mode & 0o077:
            raise PlanError(f"{path} can be read by others")
        key = path.read_bytes()
    except FileNotFoundError:
        return None
    if len(key) < 32:
        raise PlanError(f"{path} is too short for a key")
    return key


def plan_hmac(plan, key):
    """Over the whole plan, so also over what `plan_sha256` leaves out."""
    return hmac.new(key, canonical_json(plan, skip_top_key=None).encode(), hashlib.sha256).hexdigest()


def check_hmac(plan, key, mac):
    try:
        return isinstance(mac, str) and hmac.compare_digest(plan_hmac(plan, key).encode(), mac.encode())
    except PlanError:
        return False
