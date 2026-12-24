"""Functions before and after a rewrite, for ir_refine.py and alive-tv: the mistakes an optimizer makes with poison, undef, guards and
memory, and next to each the same rewrite done right. Written by hand against the LangRef."""
from typing import NamedTuple


class Rewrite(NamedTuple):
    name: str
    right: bool
    before: str
    after: str
    why: str


REWRITES = []
HEAD = "declare void @panic() noreturn cold\ndeclare void @use(i8 noundef) nounwind\ndeclare i64 @llvm.umin.i64(i64, i64)\n"
META = "\n!0 = !{i8 0, i8 100}\n!1 = !{}\n"


def both(name, before, wrong, right, why):
    """One original, one rewrite that is wrong and one that is right."""
    whole = lambda text: HEAD + text.strip() + "\n" + META  # noqa: E731
    REWRITES.append(Rewrite(name, False, whole(before), whole(wrong), why))
    REWRITES.append(Rewrite(name + "_right", True, whole(before), whole(right), ""))


def line(params, body, ret="i8 %r", kind="i8"):
    return f"define {kind} @f({params}) {{\n{body}\n  ret {ret}\n}}"


# -- calls and stack slots -------------------------------------------------------------------------
LOOK = "declare void @look(ptr noundef) nounwind willreturn\n"
SLOT = "  %s = alloca i64, align 8\n"
both("slot_that_a_call_sees",
     LOOK + line("i64 noundef %x", SLOT + "  store i64 %x, ptr %s\n  call void @look(ptr noundef %s)", "void", "void"),
     LOOK + line("i64 noundef %x", SLOT + "  store i64 0, ptr %s\n  call void @look(ptr noundef %s)", "void", "void"),
     LOOK + line("i64 noundef %x", SLOT + "  store i64 7, ptr %s\n  store i64 %x, ptr %s\n  call void @look(ptr noundef %s)", "void", "void"),
     "The callee reads the slot.")
both("slot_across_a_call",
     line("i8 noundef %x", SLOT + "  store i8 %x, ptr %s\n  call void @use(i8 noundef 1)\n  %r = load i8, ptr %s"),
     line("i8 noundef %x", SLOT + "  call void @use(i8 noundef 1)\n  store i8 1, ptr %s\n  %r = load i8, ptr %s"),
     line("i8 noundef %x", "  call void @use(i8 noundef 1)\n  %r = or i8 %x, 0"),
     "Nobody but this function knows the slot, so it still holds x.")
both("slot_that_a_call_changes",
     LOOK + line("i8 noundef %x", SLOT + "  store i8 %x, ptr %s\n  call void @look(ptr noundef %s)\n  %r = load i8, ptr %s"),
     LOOK + line("i8 noundef %x", SLOT + "  store i8 %x, ptr %s\n  call void @look(ptr noundef %s)\n  %r = or i8 %x, 0"),
     LOOK + line("i8 noundef %x", SLOT + "  store i8 %x, ptr %s\n  call void @look(ptr noundef %s)\n  %a = load i8, ptr %s\n  %r = or i8 %a, 0"),
     "The callee may have written another number.")
both("argument_that_may_be_undef",
     LOOK + line("ptr noundef %p, i1 noundef %c", "  %x = load ptr, ptr %p\n  call void @look(ptr %x)\n  store ptr %x, ptr %p\n  %r = ptrtoint ptr %x to i64", "i64 %r", "i64"),
     LOOK + line("ptr noundef %p, i1 noundef %c", "  %x = load ptr, ptr %p\n  %y = select i1 %c, ptr null, ptr %x\n  call void @look(ptr %y)\n  store ptr %x, ptr %p\n  %r = ptrtoint ptr %x to i64", "i64 %r", "i64"),
     LOOK + line("ptr noundef %p, i1 noundef %c", "  %x = load ptr, ptr %p\n  %y = select i1 %c, ptr %x, ptr %x\n  call void @look(ptr %y)\n  store ptr %x, ptr %p\n  %r = ptrtoint ptr %x to i64", "i64 %r", "i64"),
     "The callee gets another pointer. The right one looked wrong once: a value from memory is looked at again after the call.")


# -- freeze ----------------------------------------------------------------------------------------

both("dropped_freeze", line("i8 %x", "  %r = freeze i8 %x"), line("i8 %x", "", "i8 %x"), line("i8 %x", "  %y = freeze i8 %x\n  %r = add i8 %y, 0"),
     "the result can be poison now")
both("freeze_split", line("i8 %x", "  %f = freeze i8 %x\n  %r = sub i8 %f, %f"), line("i8 %x", "  %f = freeze i8 %x\n  %g = freeze i8 %x\n  %r = sub i8 %f, %g"), line("i8 %x", "", "i8 0"),
     "one freeze is one number, two may be two")
both("freeze_moved_below", line("i8 noundef %x", "  %a = add nsw i8 %x, 1\n  %r = freeze i8 %a"), line("i8 noundef %x", "  %f = freeze i8 %x\n  %r = add nsw i8 %f, 1"), line("i8 noundef %x", "  %f = freeze i8 %x\n  %r = add i8 %f, 1"),
     "the flag has to go when a freeze is moved through")

_unswitch = """define void @f(i8 noundef %x, i64 noundef %n) {
entry:
  %some = icmp ne i64 %n, 0
  br i1 %some, label %head, label %done
head:
  %i = phi i64 [ 0, %entry ], [ %next, %tail ]
  %s = add nsw i8 %x, 1
  %up = icmp sgt i8 %s, 0
  br i1 %up, label %yes, label %tail
yes:
  call void @use(i8 1)
  br label %tail
tail:
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %head, label %done
done:
  ret void
}"""
_switched = """define void @f(i8 noundef %x, i64 noundef %n) {
entry:
  %s = add nsw i8 %x, 1
  %up0 = icmp sgt i8 %s, 0
  UP
  br i1 %up, label %fast, label %done
fast:
  %some = icmp ne i64 %n, 0
  br i1 %some, label %head, label %done
head:
  %i = phi i64 [ 0, %fast ], [ %next, %head ]
  call void @use(i8 1)
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %head, label %done
done:
  ret void
}"""
both("hoisted_nsw", _unswitch, _switched.replace("UP", "%up = or i1 %up0, false"), _switched.replace("UP", "%up = freeze i1 %up0"), "with n = 0 the original never looks at x + 1. The hoisted branch does, and 127 + 1 is poison")
both("added_nsw", line("i8 noundef %x", "  %r = add i8 %x, 1"), line("i8 noundef %x", "  %r = add nsw i8 %x, 1"), line("i8 noundef %x", "  %r = sub i8 %x, -1"), "")
both("reassociated_nsw", line("i8 noundef %x, i8 noundef %y, i8 noundef %z", "  %a = add nsw i8 %x, %y\n  %r = add nsw i8 %a, %z"), line("i8 noundef %x, i8 noundef %y, i8 noundef %z", "  %a = add nsw i8 %y, %z\n  %r = add nsw i8 %x, %a"),
     line("i8 noundef %x, i8 noundef %y, i8 noundef %z", "  %a = add i8 %y, %z\n  %r = add i8 %x, %a"), "another partial sum, which can wrap where the first did not")
both("select_to_and", line("i1 noundef %c, i8 noundef %x", "  %a = add nuw i8 %x, 1\n  %t = icmp ugt i8 %a, 9\n  %r = select i1 %c, i1 %t, i1 false", "i1 %r", "i1"), line("i1 noundef %c, i8 noundef %x", "  %a = add nuw i8 %x, 1\n  %t = icmp ugt i8 %a, 9\n  %r = and i1 %c, %t", "i1 %r", "i1"),
     line("i1 noundef %c, i8 noundef %x", "  %a = add nuw i8 %x, 1\n  %t0 = icmp ugt i8 %a, 9\n  %t = freeze i1 %t0\n  %r = and i1 %c, %t", "i1 %r", "i1"), "")

# -- noundef ---------------------------------------------------------------------------------------

_checked = """define i8 @f(ptr noundef nonnull %p) {
  %x = load i8, ptr %p, align 1, !range !0MORE
  %y = freeze i8 %x
  %big = icmp uge i8 %y, 100
  br i1 %big, label %bad, label %fine
bad:
  call void @panic()
  unreachable
fine:
  ret i8 %y
}"""
_unchecked = """define i8 @f(ptr noundef nonnull %p) {
  %x = load i8, ptr %p, align 1, !range !0MORE
  %y = freeze i8 %x
  ret i8 %y
}"""
REWRITES.append(Rewrite("range_without_noundef", False, HEAD + _checked.replace("MORE", "") + META, HEAD + _unchecked.replace("MORE", "") + META, "200 in memory is poison and not undefined behaviour, so the original stops and the rewrite returns 200"))
REWRITES.append(Rewrite("range_without_noundef_right", True, HEAD + _checked.replace("MORE", ", !noundef !1") + META, HEAD + _unchecked.replace("MORE", ", !noundef !1") + META, ""))
_answered = _checked.replace("  call void @panic()\n  unreachable", "  ret i8 0")
REWRITES.append(Rewrite("range_without_noundef_value", False, HEAD + _answered.replace("MORE", "") + META, HEAD + _unchecked.replace("MORE", "") + META, "the same without a panic: 0 becomes 200"))
REWRITES.append(Rewrite("range_without_noundef_value_right", True, HEAD + _answered.replace("MORE", ", !noundef !1") + META, HEAD + _unchecked.replace("MORE", ", !noundef !1") + META, ""))
both("undef_twice", line("i8 %x", "  %r = shl i8 %x, 1"), line("i8 %x", "  %r = add i8 %x, %x"), line("i8 %x", "  %y = freeze i8 %x\n  %r = add i8 %y, %y"), "x + x is odd if the two looks at undef differ")
both("lost_noundef", line("ptr noundef %p", "  %r = load i8, ptr %p, align 1, !noundef !1\n  call void @use(i8 %r)"), line("ptr noundef %p", "  %r = load i8, ptr %p, align 1\n  call void @use(i8 1)"), line("ptr noundef %p", "  %r = load i8, ptr %p, align 1\n  call void @use(i8 %r)"),
     "another argument of the call")

# -- flags and lanes -------------------------------------------------------------------------------

both("add_to_disjoint", line("i8 noundef %x", "  %r = add i8 %x, 1"), line("i8 noundef %x", "  %r = or disjoint i8 %x, 1"), line("i8 noundef %x", "  %a = and i8 %x, -2\n  %b = and i8 %x, 1\n  %c = or disjoint i8 %a, %b\n  %r = add i8 %c, 1"), "")
both("disjoint_to_add", line("i8 noundef %x", "  %a = shl i8 %x, 1\n  %r = or i8 %a, 3"), line("i8 noundef %x", "  %a = shl i8 %x, 1\n  %r = add i8 %a, 3"), line("i8 noundef %x", "  %a = shl i8 %x, 1\n  %b = or i8 %a, 2\n  %r = add i8 %b, 1"), "bit 1 overlaps")
both("exact_shift", line("i8 noundef %x", "  %r = lshr i8 %x, 1"), line("i8 noundef %x", "  %r = lshr exact i8 %x, 1"), line("i8 noundef %x", "  %r = udiv i8 %x, 2"), "")
_put = "  %i = and i64 %k, 7\n  {}%v = insertelement <4 x i8> zeroinitializer, i8 9, i64 %i\n  %r = extractelement <4 x i8> %v, i64 0"
both("insert_past_the_end", line("i64 noundef %k", "  %j = and i64 %k, 3\n  %v = insertelement <4 x i8> zeroinitializer, i8 9, i64 %j\n  %r = extractelement <4 x i8> %v, i64 0"), line("i64 noundef %k", _put.format("")), line("i64 noundef %k", "  %j = and i64 %k, 3\n  %z = icmp eq i64 %j, 0\n  %r = select i1 %z, i8 9, i8 0"),
     "indexes 4 to 7 make all of the vector poison")
both("nuw_offset", line("ptr noundef %p, i64 noundef %k", "  %r = getelementptr i8, ptr %p, i64 %k", "ptr %r", "ptr"), line("ptr noundef %p, i64 noundef %k", "  %r = getelementptr nuw i8, ptr %p, i64 %k", "ptr %r", "ptr"), line("ptr noundef %p, i64 noundef %k", "  %q = getelementptr i8, ptr %p, i64 1\n  %m = add i64 %k, -1\n  %r = getelementptr i8, ptr %q, i64 %m", "ptr %r", "ptr"), "a negative offset wraps")

# -- memory, calls, division -------------------------------------------------------------------------

_guarded = """define i8 @f(ptr noundef %p, i8 noundef %d, i1 noundef %c) {
entry:
  br i1 %c, label %yes, label %no
yes:
  WORK
  br label %no
no:
  %r = phi i8 [ 0, %entry ], [ %v, %yes ]
  ret i8 %r
}"""
_early = """define i8 @f(ptr noundef %p, i8 noundef %d, i1 noundef %c) {
  WORK
  %r = select i1 %c, i8 %v, i8 0
  ret i8 %r
}"""
both("early_load", _guarded.replace("WORK", "%v = load i8, ptr %p, align 1"), _early.replace("WORK", "%v = load i8, ptr %p, align 1"), _guarded.replace("WORK", "%w = load i8, ptr %p, align 1\n  %v = add i8 %w, 0"), "p may lead nowhere when c is false")
both("early_division", _guarded.replace("WORK", "%v = udiv i8 100, %d"), _early.replace("WORK", "%v = udiv i8 100, %d"), _early.replace("WORK", "%e = call i8 @llvm.umax.i8(i8 %d, i8 1)\n  %v = udiv i8 100, %e") + "\ndeclare i8 @llvm.umax.i8(i8, i8)", "d may be 0 when c is false")
both("lost_store", line("ptr noundef %p", "  store i8 1, ptr %p, align 1", "void", "void"), line("ptr noundef %p", "  %v = load i8, ptr %p, align 1", "void", "void"), line("ptr noundef %p", "  store i8 7, ptr %p, align 1\n  store i8 1, ptr %p, align 1", "void", "void"), "")
both("stores_swapped", line("ptr noundef %p, ptr noundef %q", "  store i8 1, ptr %p, align 1\n  store i8 2, ptr %q, align 1", "void", "void"), line("ptr noundef %p, ptr noundef %q", "  store i8 2, ptr %q, align 1\n  store i8 1, ptr %p, align 1", "void", "void"),
     line("ptr noundef %p, ptr noundef %q", "  store i8 1, ptr %p, align 1\n  store i8 2, ptr %q, align 1\n  %v = load i8, ptr %q, align 1", "void", "void"), "p and q may be the same")
both("lost_call", line("i8 noundef %x", "  call void @use(i8 %x)\n  call void @use(i8 %x)", "void", "void"), line("i8 noundef %x", "  call void @use(i8 %x)", "void", "void"), line("i8 noundef %x", "  %y = xor i8 %x, 0\n  call void @use(i8 %y)\n  call void @use(i8 %x)", "void", "void"), "")

# -- loops -----------------------------------------------------------------------------------------

_LOOP = """define void @f(ptr noundef %p, i64 noundef %n, i64 noundef %len) {
entry:
  %some = icmp ne i64 %n, 0
  br i1 %some, label %head, label %done
head:
  %i = phi i64 [ 0, %entry ], [ %next, %tail ]
  %in = icmp ult i64 %i, %len
  br i1 %in, label %tail, label %bad
tail:
  %at = getelementptr inbounds nuw i8, ptr %p, i64 %i
  store i8 0, ptr %at, align 1
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %head, label %done
bad:
  call void @panic()
  unreachable
done:
  ret void
}"""
_VERSIONED = """define void @f(ptr noundef %p, i64 noundef %n, i64 noundef %len) {
entry:
  %some = icmp ne i64 %n, 0
  br i1 %some, label %choose, label %done
choose:
  GUARD
  br i1 %safe, label %fast, label %head
fast:
  %j = phi i64 [ 0, %choose ], [ %jn, %fast ]
  %a2 = getelementptr inbounds nuw i8, ptr %p, i64 %j
  store i8 0, ptr %a2, align 1
  %jn = add nuw i64 %j, 1
  %m2 = icmp ult i64 %jn, %n
  br i1 %m2, label %fast, label %done
head:
  %i = phi i64 [ 0, %choose ], [ %next, %tail ]
  %in = icmp ult i64 %i, %len
  br i1 %in, label %tail, label %bad
tail:
  %at = getelementptr inbounds nuw i8, ptr %p, i64 %i
  store i8 0, ptr %at, align 1
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %head, label %done
bad:
  call void @panic()
  unreachable
done:
  ret void
}"""
both("wrong_loop_guard", _LOOP, _VERSIONED.replace("GUARD", "%last = add i64 %n, -1\n  %safe = icmp ule i64 %last, %len"), _VERSIONED.replace("GUARD", "%safe = icmp ule i64 %n, %len"), "with n = len + 1 the fast copy writes one byte too many and never stops")
both("signed_loop_guard", _LOOP, _VERSIONED.replace("GUARD", "%safe = icmp sle i64 %n, %len"), _VERSIONED.replace("GUARD", "%small = call i64 @llvm.umin.i64(i64 %n, i64 %len)\n  %safe = icmp eq i64 %small, %n"), "a length from 2^63 on is negative")
both("dead_exit_that_is_not", _LOOP, _LOOP.replace("br i1 %in, label %tail, label %bad", "br label %tail"), _LOOP.replace("icmp ult i64 %i, %len", "icmp ugt i64 %len, %i"), "the panic is reached when n > len")
both("one_turn_too_many", _LOOP, _LOOP.replace("%more = icmp ult i64 %next, %n", "%more = icmp ule i64 %next, %n"), _LOOP.replace("%more = icmp ult i64 %next, %n", "%more = icmp ne i64 %next, %n"), "")
_SUM = """define i8 @f(ptr noundef %p, i64 noundef %n) {
entry:
  %some = icmp ne i64 %n, 0
  br i1 %some, label %head, label %done
head:
  %i = phi i64 [ 0, %entry ], [ %next, %head ]
  %s = phi i8 [ 0, %entry ], [ %t, %head ]
  %at = getelementptr inbounds nuw i8, ptr %p, i64 %i
  %v = load i8, ptr %at, align 1, !noundef !1
  %t = add i8 %s, %v
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %head, label %done
done:
  %r = phi i8 [ 0, %entry ], [ %t, %head ]
  ret i8 %r
}"""
both("last_value_of_a_loop", _SUM, _SUM.replace("[ 0, %entry ], [ %t, %head ]\n  ret", "[ 0, %entry ], [ %s, %head ]\n  ret"), _SUM.replace("%t = add i8 %s, %v", "%u = xor i8 %v, -1\n  %m = sub i8 %s, %u\n  %t = add i8 %m, -1"), "")

BY_NAME = {r.name: r for r in REWRITES}
assert len(BY_NAME) == len(REWRITES)
