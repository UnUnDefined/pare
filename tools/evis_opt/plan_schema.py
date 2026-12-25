"""The plan that libevis.so reads: `evis.plan.v1`, section 4.1 of the C++ blueprint. `evis_plan.cpp` checks the same digests.

    canonical_json   one text for one value: sorted keys, no spaces, ASCII. `evis::canonicalJson` writes the same bytes
    entry            "sha256" is over the canonical text of everything else in the entry, nested values included
    plan             "plan_sha256" is over both kernel digests and the "sha256" of every entry, in the order of SECTIONS

Python and LLVM print most JSON alike, but not all of it, so a plan may not contain what they print differently:
  * numbers with a fraction or an exponent. Python writes the shortest text (0.1), LLVM 17 digits (0.10000000000000001)
  * integers outside of int64 and uint64. LLVM turns them into doubles
  * half of a surrogate pair. LLVM replaces it with U+FFFD
  * the same key twice in one object
The structural checks run on both read and write. Reading also checks guard parameters and hint operations against the rules in
`evis_plan.cpp`. The arbiter can round-trip a version candidate with no loop or guard data. The planner requires complete hints.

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
UNNAMED = {"seq_crc32c_step", "seq_subset_scan", "seq_varint_decode", "seq_bitbuf_refill", "seq_bitclosed"}
KINDS = {"vec": {"vec_lanes", "vec_copy", "vec_pixel"}, "seq": {k for k in TIE_BREAK if k.startswith("seq_")} | UNNAMED}
PARSER_VARIANTS = 4  # so many `seq_parser_run` entries may share a loop, if they read the same byte
KEY_ENV, KEY_FILE = "EVIS_CACHE_KEY", ".config/evis/cache.key"
PIXEL_MIN = 16  # kPixelMin
DEEPEST = 64  # brackets inside of each other, as in `Strict::value`
_HEX = re.compile(r"[0-9a-f]{64}\Z")


class PlanError(ValueError):
    """This is no plan that anybody may act on."""


def arbiter_block():
    """The "arbiter" part. No digest covers it, so `verify_plan` accepts these words and no others."""
    return {"policy": "exclusive_per_loop", "tie_break": list(TIE_BREAK)}


# -- one text for one value -------------------------------------------------------------------------------------------------

def _portable(x, at="$", deep=0):
    """Raises if Python and LLVM would write this value differently."""
    if deep > DEEPEST:
        raise PlanError(f"{at[:80]}: nested too deeply")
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
            _portable(y, f"{at}[{i}]", deep + 1)
    elif type(x) is dict:
        for k, y in x.items():
            if type(k) is not str:
                raise PlanError(f"{at}: a key that is no text")
            _portable(k, f"{at} key")
            _portable(y, f"{at}.{k}", deep + 1)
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
    if type(entry) is not dict:
        raise PlanError(f"an entry that is no object: {entry!r:.80}")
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
        return type(value) is int and -2**63 <= value < 2**63  # `getAsInteger` has no more, though a plan may have uint64 elsewhere
    if isinstance(want, tuple):
        return isinstance(value, str) and value in want
    return type(value) is want


def _bad_params(kind, p):
    """`badParams` in evis_plan.cpp: what the plan has to say about a loop of the three kinds that came last"""
    words = lambda k: type(p.get(k)) is list and all(type(x) is str for x in p[k])  # noqa: E731
    if kind not in ("seq_subset_scan", "seq_varint_decode", "seq_bitbuf_refill"):
        return None
    loads = 2 if kind == "seq_bitbuf_refill" and p.get("form") == "msb_skew" else 1  # there a turn reads two bytes
    if not words("loads") or len(p["loads"]) != loads:
        return "params: loads is not one load" if loads == 1 else "params: loads is not two loads"
    if not _fits(p.get("min"), _INT) or p["min"] < 1:
        return "params: min is less than 1"
    if kind == "seq_varint_decode":
        fine = _fits(p.get("sink"), _TEXT) and _fits(p.get("width"), _INT) and _fits(p.get("kernel"), _HASH)
        return None if fine else "params: sink, width or the hash of the kernel is missing"
    if kind == "seq_bitbuf_refill":
        if p.get("form") not in ("msb", "msb_top", "lsb", "msb_skew"):
            return "params: no such form of a bit buffer"
        if p.get("goal") not in ("fixed", "value", "left"):
            return "params: no such goal"
        return None if _fits(p.get("offset"), _INT) and _fits(p.get("kernel"), _HASH) else "params: offset or the hash of the kernel is missing"
    if not _fits(p.get("set"), _HASH) or not _fits(p.get("class"), _TEXT) or not words("tables"):
        return "params: set, class or tables is missing"
    if p.get("copy") not in ("none", "copy1", "widen1to4"):
        return "params: no such way to copy"
    return "params: the kernel that widens has no name" if p["copy"] == "widen1to4" and not _fits(p.get("widen"), _TEXT) else None


# -- hints: whatever stands in a plan, every operation has to be defined for all inputs -------------------------------------------

_SAME = ("add", "sub", "mul", "and", "or", "xor", "umin", "umax", "smin", "smax", "shl", "lshr", "udiv", "urem")  # two operands as wide as the result
_TESTS = ("eq", "ult", "ule", "slt", "sle")
_OPERANDS = {"const": 0, "arg": 0, "value": 0, **dict.fromkeys((*_SAME, *_TESTS), 2), **dict.fromkeys(("zext", "sext", "trunc", "not"), 1), "ite": 3}


def _inside(x, end=1 << 31):
    return type(x) is int and 0 <= x < end


def _number(text, width):
    """A number written as text, if it has no more than so many bits. Else None"""
    return int(text) if isinstance(text, str) and re.fullmatch(r"[0-9]{1,40}", text) and not int(text) >> width else None


def _op_problem(o, blocks, before):
    """What is wrong with one operation, or None. Then it is added to `before` as (name, width, value of a constant)."""
    if type(o) is not dict or not isinstance(o.get("op"), str) or o["op"] not in _OPERANDS or not _inside(o.get("w"), 65) or not o["w"]:
        return "an operation without a known name and a width from 1 to 64"
    name, w, value = o["op"], o["w"], None
    if name == "const":
        value = _number(o.get("v"), w)
        if value is None:
            return f"a constant that is no number of {w} bits"
    elif not _OPERANDS[name]:
        if not _inside(o.get("at")) or name == "value" and not _inside(o.get("block"), blocks):
            return f"{name} without its place"
    else:
        a = o.get("a")
        if type(a) is not list or len(a) != _OPERANDS[name] or not all(_inside(x, len(before)) for x in a):
            return f"{name} needs {_OPERANDS[name]} operands from in front of it"
        of, last = [before[x][1] for x in a], before[a[-1]]
        if not (of == [w, w] if name in _SAME else w == 1 and of[0] == of[1] if name in _TESTS else of[0] < w if name in ("zext", "sext") else of[0] > w if name == "trunc"
                else of == [w] if name == "not" else of == [1, w, w]):
            return f"{name} of {of} bits cannot have {w}"
        if name in ("shl", "lshr") and (last[0] != "const" or last[2] >= w) or name in ("udiv", "urem") and (last[0] != "const" or not last[2]):
            return f"{name} by something for which it has no meaning"
    before.append((name, w, value))
    return None


def _table_problem(h, blocks):
    of, values = [], h.get("values")
    if not _inside(h.get("at")) or not _inside(h.get("w"), 65) or not h["w"]:
        return "no place and width"
    if why := _op_problem(h.get("of"), blocks, of):
        return why
    if of[0][0] not in ("arg", "value") or of[0][1] > 8:
        return "its number is no value of 8 bits or less"
    return None if type(values) is list and len(values) == 1 << of[0][1] and all(_number(v, h["w"]) is not None for v in values) else f"it needs {1 << of[0][1]} values of {h['w']} bits"


def _version_problem(h, blocks, compact):
    ways, guard, ops = h.get("ways"), h.get("guard"), []
    if type(ways) is not list or not ways or not all(type(x) is dict and _inside(x.get("block"), blocks) and _inside(x.get("to"), blocks) and isinstance(x.get("tests"), str) for x in ways):
        return "ways without block, to and tests"
    if len({(x["block"], x["to"]) for x in ways}) != len(ways):
        return "a way that is closed twice"
    if type(guard) is not list or not 1 <= len(guard) <= 200:
        return "a guard of 1 to 200 operations is missing"
    if compact and all(type(x) is list for x in guard):
        return None  # positional operations in intermediate hints, never in a plugin plan
    for x in guard:
        if why := _op_problem(x, blocks, ops):
            return f"guard: {why}"
    if "first" in h and (not _inside(h["first"], len(ops)) or ops[h["first"]][1] != 1):
        return "first is no test in the guard"
    return None if ops[-1][1] == 1 else "the guard does not end with a test"


def hint_problem(h, blocks, closed, *, compact=False):
    """What is wrong with one hint for a function of so many blocks, or None. `closed`: the ways that hints before this one have closed. This one adds its own."""
    if type(h) is not dict:
        return "not an object"
    kind, block = h.get("kind"), h.get("block")
    if not _fits(h.get("id"), _TEXT) or not isinstance(kind, str) or not isinstance(h.get("tests"), str) or type(h.get("requires")) is not list:
        return "id, kind, tests or requires is missing"
    if not _inside(block, blocks):
        return f"block {block!r} of {blocks}"
    if h["requires"] != (["guard"] if kind == "version" else []):
        return f"requires {h['requires']!r}"
    if (kind == "version" or "loop" in h) and not (type(h.get("loop")) is dict and _inside(h["loop"].get("header"), blocks) and _inside(h["loop"].get("depth")) and h["loop"]["depth"]):
        return "loop without header and depth"
    if kind == "edge":
        if not _inside(h.get("to"), blocks):
            return f"to {h.get('to')!r} of {blocks}"
        if (block, h["to"]) in closed:
            return "a way that is closed twice"
        closed.add((block, h["to"]))
        return None
    if kind == "bit":
        return None if _inside(h.get("at")) and type(h.get("value")) is bool else "no place and value"
    if kind == "table":
        return _table_problem(h, blocks)
    if kind == "version":
        return _version_problem(h, blocks, compact)
    return f"no such kind: {kind}"


# -- entries ----------------------------------------------------------------------------------------------------------------------

def _guards_refused(e):
    a = e["noalias"]
    return [] if all(map(_inside, a)) and len(set(a)) == len(a) else ["noalias is not a list of parameters"]


def _hints_problems(e):
    if not all(type(h) is dict and _fits(h.get("id"), _TEXT) and _fits(h.get("kind"), _TEXT) and type(h.get("block")) is int for h in e["hints"]):
        return ["a hint without id, kind or block"]
    return [] if e["hints"] else ["no hints"]


def _hints_refused(e):
    if not _inside(e["blocks"]) or not e["blocks"]:
        return ["blocks is not the number of blocks of a function"]
    out, closed = [], set()
    for h in e["hints"]:
        # A bare arbiter candidate has no payload. Once any version field is present, validate the entire operation.
        if (h["kind"] == "version" and not {"loop", "ways", "guard", "first"}.intersection(h)
                and _inside(h["block"], e["blocks"]) and isinstance(h.get("tests"), str) and h.get("requires") == ["guard"]):
            continue
        if why := hint_problem(h, e["blocks"], closed):
            out.append(f"hint {h['id']}: {why}")
    return out


def _pixel_problems(e):
    return [] if e["min"] >= PIXEL_MIN else [f"min is less than {PIXEL_MIN}"]


def _lowering_problems(e):
    if e["kind"] not in KINDS[e["engine"]]:
        return [f"engine {e['engine']} has no kind {e['kind']}"]
    return [why] if (why := _bad_params(e["kind"], e["params"])) else []


def _slp_problems(e):
    out, widths = [], e["widths"]
    if e["ir_sha256"] and not _fits(e["ir_sha256"], _HASH):
        out.append("ir_sha256 is neither empty nor 64 hex digits")
    if not all(type(w) is int and w in (32, 64) for w in widths) or len(set(widths)) != len(widths):
        return [*out, "widths is not made of 32 and 64"]
    if e["mode"] != (mode := "_".join(["suppress", *map(str, sorted(widths))]) if widths else "nothing"):
        out.append(f"mode does not go with widths, that would be {mode}")
    return out


# What a section asks for besides the FIELDS, once these are right
FURTHER = {"stage1_hints": _hints_problems, "pixel_kernels": _pixel_problems, "stage2_lowering": _lowering_problems, "stage3_anti_slp": _slp_problems}
# What evis_plan.cpp asks for on top of that. Tests write plans that break these rules, to see what the plugin does with them, so only `refused` and `read_plan` look
REFUSED = {"stage0_clang_guards": _guards_refused, "stage1_hints": _hints_refused}


def _entry_problems(section, e):
    if type(e) is not dict:
        return ["not an object"]
    out = [f"{k} is not {want if isinstance(want, str) else want.__name__ if isinstance(want, type) else 'one of ' + ', '.join(want)}" if k in e else f"{k} is missing"
           for k, want in FIELDS[section].items() if not _fits(e.get(k), want)]
    out += [f"{k} belongs to {other}" for k in e if isinstance(k, str) and k not in FIELDS[section] for other in [next((s for s in SECTIONS if k in FIELDS[s]), None)] if other]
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
    return out or FURTHER.get(section, lambda e: [])(e)


def verify_plan(plan):
    """(whether the plan may be used, everything that is wrong with it). Never raises. One problem anywhere spoils the whole plan."""
    if type(plan) is not dict:
        return False, ["the plan is not an object"]
    level = [plan]
    for _ in range(DEEPEST + 1):
        if not level:
            break
        level = [y for x in level if type(x) in (dict, list) for y in (x.values() if type(x) is dict else x)]
    if level:
        return False, ["nested too deeply"]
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
        seen, formulas = set(), set()
        for i, e in enumerate(plan[s]):
            name = f"{s}[{i}]" + (f" {e['id']}" if type(e) is dict and isinstance(e.get("id"), str) else "")
            out += [f"{name}: {why}" for why in _entry_problems(s, e)]
            whole = whole and type(e) is dict and _fits(e.get("sha256"), _HASH)
            if type(e) is dict and isinstance(e.get("id"), str):
                if e["id"] in seen:
                    out.append(f"{name}: this id is used twice")
                seen.add(e["id"])
            if s == "pixel_kernels" and type(e) is dict and isinstance(e.get("formula"), str):
                if e["formula"] in formulas:
                    out.append(f"{name}: a second kernel for the same formula")
                formulas.add(e["formula"])
    if whole and digests:
        if plan_sha256(digests["vec_source"], digests["seq_kernels"], [e["sha256"] for _, _, e in entries_of(plan)]) != digests["plan_sha256"]:
            out.append("plan_sha256 does not match: an entry, their order or a kernel digest was changed")
    return not out, out


def refused(plan):
    """What the plugin does not like about a plan that is right for `verify_plan`: single hints and parameters. It then takes nothing of the whole plan."""
    return [f"{s}[{i}] {e['id']}: {why}" for s, look in REFUSED.items() for i, e in enumerate(plan[s]) for why in look(e)]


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
        # As text: from bytes Python would also guess UTF-16 and UTF-32, which the plugin does not read
        return json.loads(text if isinstance(text, str) else bytes(text).decode("utf-8"), object_pairs_hook=_once, parse_constant=_no_number)
    except PlanError:
        raise
    except (ValueError, RecursionError) as e:  # also a number of more than 4300 digits
        raise PlanError(f"not JSON: {e}") from e


def read_plan(path):
    """A plan that was verified. Raises `PlanError` or `OSError`."""
    try:
        plan = parse_plan(Path(path).read_bytes())
    except PlanError as why:
        raise PlanError(f"{path}: {why}") from why
    if problems := verify_plan(plan)[1] or refused(plan):
        raise PlanError(f"{path}: {'; '.join(problems[:5])}{f' and {len(problems) - 5} more' if len(problems) > 5 else ''}")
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
