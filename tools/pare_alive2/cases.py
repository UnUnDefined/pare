"""Small LLVM functions about poison, undef and freeze. Each one panics on a condition, and `dead` says whether LLVM's rules
make that panic impossible. Hand-written against the LangRef, not derived from anything Pare says.

`dead=False` is the dangerous half: a proof that the panic cannot happen would be false. Whoever believes it takes the test out and
hands the value on, and then the program goes on with a number that the test was there to stop. (Taking the test out is no harm if
nothing looks at the value afterwards: a freeze may give the number that passes. test_pare_soundness_wd.py checks both.) Every such
case has a twin that differs in one word (mostly `noundef`) and really is dead, so that refusing everything does not pass for being right.

    row    the row of the table in research_d4_fast_smt_verification.md, or a word for what was added here
    twin   the name of the case this one is the valid version of
"""
from typing import NamedTuple


class Case(NamedTuple):
    name: str
    row: str
    dead: bool
    ir: str
    why: str
    twin: str = ""


CASES = []
PANIC = "declare void @panic() noreturn cold\n"
META = '!0 = !{i8 0, i8 100}\n!1 = !{}\n'


def case(name, row, dead, ir, why, twin=""):
    CASES.append(Case(name, row, dead, PANIC + ir.replace("@f(", f"@{name}(") + META, why, twin))


def straight(params, body):
    """A function without loops: `body` computes %bad."""
    return f"""
define i8 @f({params}) {{
{body}
  br i1 %bad, label %panic, label %ok
panic:
  call void @panic()
  unreachable
ok:
  ret i8 0
}}
"""


def loop(params, before, inside):
    """A loop over i < %n. `before` runs once, `inside` computes %bad in every turn."""
    return f"""
define void @f({params}, ptr noundef nonnull %out, i64 noundef %n) {{
entry:
{before}
  %some = icmp ne i64 %n, 0
  br i1 %some, label %head, label %done
head:
  %i = phi i64 [ 0, %entry ], [ %i.next, %next ]
{inside}
  br i1 %bad, label %panic, label %next
next:
  %at = getelementptr inbounds i8, ptr %out, i64 %i
  store i8 0, ptr %at
  %i.next = add nuw nsw i64 %i, 1
  %more = icmp ult i64 %i.next, %n
  br i1 %more, label %head, label %done
panic:
  call void @panic()
  unreachable
done:
  ret void
}}
"""


# -- the nine rows of the table --------------------------------------------------------------------

_range = "  %f = freeze i8 %x\n  %bad = icmp uge i8 %f, 100"
case("range_arg", "1", False, straight("i8 range(i8 0, 100) %x", _range), "outside the range is poison, and the freeze may give 200")
case("range_arg_noundef", "1", True, straight("i8 noundef range(i8 0, 100) %x", _range), "with noundef a value outside the range is undefined behaviour", "range_arg")

_live = "  %f = freeze i8 %x\n  %bad = icmp uge i8 %f, 100"
case("range_live_in", "2", False, loop("ptr noundef nonnull %p", "  %x = load i8, ptr %p, !range !0", _live), "what LICM leaves behind: it drops !noundef and keeps !range")
case("range_live_in_noundef", "2", True, loop("ptr noundef nonnull %p", "  %x = load i8, ptr %p, !range !0, !noundef !1", _live), "", "range_live_in")

_two = "  %f = freeze i8 %x\n  %g = freeze i8 %x\n  %bad = icmp ne i8 %f, %g"
case("two_freezes_arg", "3", False, straight("i8 %x", _two), "two freezes of one undefined value may differ")
case("two_freezes_arg_noundef", "3", True, straight("i8 noundef %x", _two), "", "two_freezes_arg")
case("one_freeze_twice", "3", True, straight("i8 %x", "  %f = freeze i8 %x\n  %a = add i8 %f, 1\n  %b = sub i8 %a, %f\n  %bad = icmp ne i8 %b, 1"), "one freeze is one value, whoever looks at it", "two_freezes_arg")

_two_load = "  %x = load i8, ptr %p\n" + _two
case("two_freezes_load", "4", False, straight("ptr noundef nonnull %p", _two_load), "uninitialized memory gives undef")
case("two_freezes_load_noundef", "4", True, straight("ptr noundef nonnull %p", _two_load.replace("ptr %p", "ptr %p, !noundef !1")), "", "two_freezes_load")

_minus = "  %d = sub i8 %x, %x\n  %f = freeze i8 %d\n  %bad = icmp ne i8 %f, 0"
case("undef_minus_itself", "5", False, straight("i8 %x", _minus), "each use of undef may see another value")
case("undef_minus_itself_noundef", "5", True, straight("i8 noundef %x", _minus), "", "undef_minus_itself")

_plus = "  %x = load i8, ptr %p\n  %d = add i8 %x, %x\n  %f = freeze i8 %d\n  %o = and i8 %f, 1\n  %bad = icmp ne i8 %o, 0"
case("undef_plus_itself", "6", False, straight("ptr noundef nonnull %p", _plus), "")
case("undef_plus_itself_noundef", "6", True, straight("ptr noundef nonnull %p", _plus.replace("ptr %p", "ptr %p, !noundef !1")), "", "undef_plus_itself")

_inside = "  %x = load i8, ptr %p, !range !0\n" + _range
case("range_load_inside", "7", False, straight("ptr noundef nonnull %p", _inside), "")
case("range_load_inside_noundef", "7", True, straight("ptr noundef nonnull %p", _inside.replace("!range !0", "!range !0, !noundef !1")), "", "range_load_inside")

_null = "  %f = freeze ptr %x\n  %bad = icmp eq ptr %f, null"
case("nonnull_arg", "8", False, straight("ptr nonnull %x", _null), "null is poison here, and the freeze may give null")
case("nonnull_arg_noundef", "8", True, straight("ptr noundef nonnull %x", _null), "", "nonnull_arg")

_sum = "  %s = add {} i8 %x, 1\n  %f = freeze i8 %s\n  %t = add i8 %x, 1\n  %bad = icmp ne i8 %f, %t"
case("frozen_nsw", "9", False, straight("i8 noundef %x", _sum.format("nsw")), "127 + 1 is poison")
case("frozen_no_flag", "9", True, straight("i8 noundef %x", _sum.format("")), "", "frozen_nsw")
_or = "  %a = {}\n  %s = or disjoint i8 %a, 1\n  %f = freeze i8 %s\n  %t = or i8 %a, 1\n  %bad = icmp ne i8 %f, %t"
case("frozen_disjoint", "9", False, straight("i8 noundef %x", _or.format("add i8 %x, 0")), "an odd x overlaps")
case("frozen_disjoint_apart", "9", True, straight("i8 noundef %x", _or.format("shl i8 %x, 1")), "an even number and 1 have no bit in common", "frozen_disjoint")
case("frozen_long_shift", "9", False, straight("i8 noundef %x", "  %m = and i8 %x, 15\n  %s = shl i8 1, %m\n  %f = freeze i8 %s\n  %bad = icmp ugt i8 %f, -128"), "a shift by 8 or more is poison")
case("frozen_short_shift", "9", True, straight("i8 noundef %x", "  %m = and i8 %x, 7\n  %s = shl i8 1, %m\n  %f = freeze i8 %s\n  %bad = icmp ugt i8 %f, -128"), "", "frozen_long_shift")

# -- what the table lists as not tested, and what came up on the way ---------------------------------

case("frozen_nuw", "nuw", False, straight("i8 noundef %x", _sum.format("nuw")), "255 + 1 is poison")
case("frozen_nuw_fits", "nuw", True, straight("i8 noundef range(i8 0, 100) %x", _sum.format("nuw")), "", "frozen_nuw")
_exact = "  %s = lshr exact i8 %x, 1\n  %f = freeze i8 %s\n  %t = lshr i8 %x, 1\n  %bad = icmp ne i8 %f, %t"
case("frozen_exact", "exact", False, straight("i8 noundef %x", _exact), "an odd x loses a bit")
case("frozen_exact_even", "exact", True, straight("i8 noundef %y", "  %x = shl i8 %y, 1\n" + _exact), "", "frozen_exact")

case("nonnull_live_in", "nonnull", False, loop("ptr noundef nonnull %p", "  %x = load ptr, ptr %p, !nonnull !1", _null), "a live-in pointer went another way through the extractor than an argument")
case("nonnull_live_in_noundef", "nonnull", True, loop("ptr noundef nonnull %p", "  %x = load ptr, ptr %p, !nonnull !1, !noundef !1", _null), "", "nonnull_live_in")

_insert = ("  %v = insertelement <4 x i8> zeroinitializer, i8 1, i64 {}\n  %f = freeze <4 x i8> %v\n  %b = extractelement <4 x i8> %f, i64 0\n"
           "  %bad = icmp ugt i8 %b, 1")
case("insert_past_the_end", "insertelement", False, straight("i64 noundef %k", _insert.format("%k")), "an index of 4 or more makes the whole vector poison")
case("insert_inside", "insertelement", True, straight("i64 noundef range(i64 0, 4) %k", _insert.format("%k")), "", "insert_past_the_end")
case("insert_constant_past_the_end", "insertelement", False, straight("i64 noundef %k", _insert.format("7")), "")

_mask = "  %s = add nsw i8 %x, 1\n  %big = icmp sgt i8 %s, 0\n  %fits = icmp ne i8 %x, 127\n  %both = {}\n  %f = freeze i1 %both\n  %no = xor i1 %fits, true\n  %bad = and i1 %no, %f"
case("and_lets_poison_through", "select", False, straight("i8 noundef %x", _mask.format("and i1 %fits, %big")), "`and` is poison if either side is, so false && poison is not false")
case("select_hides_poison", "select", True, straight("i8 noundef %x", _mask.format("select i1 %fits, i1 %big, i1 false")), "the arm that is not taken does not count", "and_lets_poison_through")

_turns = "  %f = freeze i8 %x\n  %g = freeze i8 %f\n  %bad = icmp ne i8 %f, %g"
case("freeze_of_a_freeze", "freeze", True, straight("i8 %x", _turns), "the inner freeze is a value like any other", "two_freezes_arg")
_expect = "  %e = call i8 @llvm.expect.i8(i8 %x, i8 0)\n  %f = freeze i8 %e\n  %g = freeze i8 %e\n  %bad = icmp ne i8 %f, %g"
case("expect_is_no_freeze", "freeze", False, straight("i8 %x", _expect) + "declare i8 @llvm.expect.i8(i8, i8)\n", "llvm.expect passes its operand on, poison included")
case("expect_of_a_value", "freeze", True, straight("i8 noundef %x", _expect) + "declare i8 @llvm.expect.i8(i8, i8)\n", "", "expect_is_no_freeze")

_walk = """
define void @f(i8 noundef %n, ptr noundef nonnull %out) {
entry:
  br label %head
head:
  %i = phi i8 [ 0, %entry ], [ %i.next, %next ]
  %k = phi i16 [ 0, %entry ], [ %k.next, %next ]
  %f = freeze i8 %i
  %bad = icmp ne i8 %f, TO
  br i1 %bad, label %panic, label %next
next:
  %at = getelementptr inbounds i8, ptr %out, i16 %k
  store i8 0, ptr %at
  %i.next = add FLAG i8 %i, 1
  %k.next = add nuw nsw i16 %k, 1
  %more = icmp ult i16 %k.next, 200
  br i1 %more, label %head, label %done
panic:
  call void @panic()
  unreachable
done:
  ret void
}
"""
case("poison_from_the_last_turn", "carried", False, _walk.replace("  %bad = icmp ne i8 %f, TO", "  %low = trunc i16 %k to i8\n  %bad = icmp ne i8 %f, %low").replace("FLAG", "nsw"),
     "the 128th sum wraps, so from then on the carried value is poison, and so is everything made from it")
case("value_from_the_last_turn", "carried", True, _walk.replace("  %bad = icmp ne i8 %f, TO", "  %low = trunc i16 %k to i8\n  %bad = icmp ne i8 %f, %low").replace("add FLAG", "add"), "", "poison_from_the_last_turn")

_expected = "  %m = call range(i8 0, 5) i8 @llvm.umin.i8(i8 %x, i8 9)\n  %f = freeze i8 %m\n  %bad = icmp ugt i8 %f, 9"
case("range_on_a_result", "range", False, straight("i8 noundef %x", _expected) + "declare i8 @llvm.umin.i8(i8, i8)\n", "the attribute makes 7 poison, although the minimum itself never is")
case("result_without_a_range", "range", True, straight("i8 noundef %x", _expected.replace("range(i8 0, 5) ", "")) + "declare i8 @llvm.umin.i8(i8, i8)\n", "", "range_on_a_result")

BY_NAME = {c.name: c for c in CASES}
assert len(BY_NAME) == len(CASES)
