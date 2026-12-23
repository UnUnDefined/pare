// vector_ops.cpp - vector and floating-point operations, lane by lane.

#include "contract_internal.h"

#include "llvm/IR/IntrinsicsX86.h"

namespace pare {

// Vector operations, lane by lane. What works on 128-bit halves does the same in each half. Checked against the
// processor in tools/test_pare_contract_cpp_ext.py.
bool Extractor::evalVector(const CallInst &C, Intrinsic::ID ID, ArrayRef<Nodes> A, Nodes &Out) {
  const Nodes &X = A[0], &Y = A[A.size() > 1 ? 1 : 0];
  const unsigned W = G[X[0]].W;
  const size_t N = X.size(), Half = std::max(1u, 128 / W);
  auto K = [&](unsigned Bits, uint64_t V) { return G.cst(Bits, V); };
  auto Zx = [&](int V, unsigned Bits) { return G.mk("zext", Bits, {V}); };
  auto Sx = [&](int V, unsigned Bits) { return G.mk("sext", Bits, {V}); };
  auto Low = [&](int V, unsigned Bits) { return G.mk("trunc", Bits, {V}); };
  auto Two = [&](const char *Op, int P, int Q) { return G.mk(Op, G[P].W, {P, Q}); };
  auto Top = [&](int V) { return G.mk("slt", 1, {V, K(G[V].W, 0)}); };
  auto Each = [&](auto Fn) {
    for (size_t J = 0; J < N; ++J)
      Out.push_back(Fn(J));
    return true;
  };
  auto Reduce = [&](const char *Op) {
    int R = X[0];
    for (int V : ArrayRef<int>(X).drop_front())
      R = Two(Op, R, V);
    Out.push_back(R);
    return true;
  };
  // The lane that the low bits of Index select, of 2^n lanes.
  auto Pick = [&](ArrayRef<int> Lanes, int Index) {
    unsigned Bits = Log2_64(Lanes.size()), Total = W * unsigned(Lanes.size()), IW = G[Index].W;
    if (G.isConst(Index))
      return Lanes[G[Index].V.extractBitsAsZExtValue(Bits, 0)];
    int At = resize(Two("and", Index, K(IW, Lanes.size() - 1)), Total);
    return Low(Two("lshr", pack(Lanes), Two("shl", At, K(Total, Log2_32(W)))), W);
  };
  // Shifts by the width or more leave zeros, or copies of the sign. In LLVM's own shifts that would be poison.
  auto Shift = [&](StringRef Op, int V, int Count) {
    unsigned CW = G[Count].W;
    if (Op == "ashr") {
      int Most = K(CW, W - 1);
      int By = !G.isConst(Count) ? Two("umin", Count, Most) : G[Count].V.ult(W) ? Count : Most;
      return Two("ashr", V, resize(By, W));
    }
    if (G.isConst(Count))
      return G[Count].V.ult(W) ? Two(Op.data(), V, resize(Count, W)) : K(W, 0);
    return G.ite(G.mk("ult", 1, {Count, K(CW, W)}), Two(Op.data(), V, resize(Count, W)), K(W, 0));
  };
  auto ByCount = [&](const char *Op) { // one count for all lanes, in the low 64 bits of a register
    int Count = pack(ArrayRef<int>(Y).take_front(64 / W));
    return Each([&](size_t J) { return Shift(Op, X[J], Count); });
  };
  auto ByImmediate = [&](const char *Op) { return Each([&](size_t J) { return Shift(Op, X[J], Y[0]); }); };
  auto ByLane = [&](const char *Op) { return Each([&](size_t J) { return Shift(Op, X[J], Y[J]); }); };
  auto Narrow = [&](bool Signed) { // saturate signed numbers to half the width, first X then Y
    APInt Lo = Signed ? APInt::getSignedMinValue(W / 2).sext(W) : APInt(W, 0);
    APInt Hi = Signed ? APInt::getSignedMaxValue(W / 2).sext(W) : APInt::getMaxValue(W / 2).zext(W);
    for (size_t B = 0; B < N; B += Half)
      for (const Nodes *From : {&X, &Y})
        for (size_t J = B; J < B + Half; ++J)
          Out.push_back(Low(Two("smin", Two("smax", (*From)[J], G.cst(Lo)), G.cst(Hi)), W / 2));
    return true;
  };
  auto MulHigh = [&](const char *Ext) {
    return Each([&](size_t J) {
      int P = Two("mul", G.mk(Ext, 2 * W, {X[J]}), G.mk(Ext, 2 * W, {Y[J]}));
      return Low(Two("lshr", P, K(2 * W, W)), W);
    });
  };
  auto Carryless = [&](int P, int Q) { // 64 by 64 bits, 128 bits
    if (G.isConst(P))
      std::swap(P, Q);
    int Wide = Zx(P, 128), R = K(128, 0);
    for (unsigned I = 0; I < 64; ++I) {
      if (G.isConst(Q) && !G[Q].V[I])
        continue;
      int T = Two("shl", Wide, K(128, I));
      if (!G.isConst(Q))
        T = G.ite(Low(Two("lshr", Q, K(64, I)), 1), T, K(128, 0));
      R = G.isConst(R) && G[R].V.isZero() ? T : Two("xor", R, T);
    }
    Out.append(unpack(R, 64));
  };
  auto Test = [&](bool Inverted) { // are X and Y, or not X and Y, zero?
    int R = G.tru();
    for (size_t J = 0; J < N; ++J)
      R = G.land(R, G.mk("eq", 1, {Two("and", Inverted ? G.mk("not", W, {X[J]}) : X[J], Y[J]), K(W, 0)}));
    return R;
  };
  switch (ID) {
  case Intrinsic::vector_reduce_add: return Reduce("add");
  case Intrinsic::vector_reduce_mul: return Reduce("mul");
  case Intrinsic::vector_reduce_and: return Reduce("and");
  case Intrinsic::vector_reduce_or: return Reduce("or");
  case Intrinsic::vector_reduce_xor: return Reduce("xor");
  case Intrinsic::vector_reduce_smax: return Reduce("smax");
  case Intrinsic::vector_reduce_smin: return Reduce("smin");
  case Intrinsic::vector_reduce_umax: return Reduce("umax");
  case Intrinsic::vector_reduce_umin: return Reduce("umin");
  case Intrinsic::x86_sse2_pmovmskb_128:
  case Intrinsic::x86_avx2_pmovmskb:
  case Intrinsic::x86_sse_movmsk_ps:
  case Intrinsic::x86_sse2_movmsk_pd:
  case Intrinsic::x86_avx_movmsk_ps_256:
  case Intrinsic::x86_avx_movmsk_pd_256: {
    Nodes Bits;
    for (int V : X)
      Bits.push_back(Low(Two("lshr", V, K(W, W - 1)), 1));
    Out.push_back(resize(pack(Bits), C.getType()->getIntegerBitWidth()));
    return true;
  }
  case Intrinsic::x86_ssse3_pshuf_b_128:
  case Intrinsic::x86_avx2_pshuf_b:
    return Each([&](size_t J) {
      return G.ite(Top(Y[J]), K(8, 0), Pick(ArrayRef<int>(X).slice(J / 16 * 16, 16), Y[J]));
    });
  case Intrinsic::x86_avx2_permd:
  case Intrinsic::x86_avx2_permps:
    return Each([&](size_t J) { return Pick(X, Y[J]); });
  case Intrinsic::x86_avx_vpermilvar_ps:
  case Intrinsic::x86_avx_vpermilvar_ps_256:
    return Each([&](size_t J) { return Pick(ArrayRef<int>(X).slice(J / 4 * 4, 4), Y[J]); });
  case Intrinsic::x86_avx_vpermilvar_pd: // bit 1 of the control, not bit 0
  case Intrinsic::x86_avx_vpermilvar_pd_256:
    return Each([&](size_t J) { return Pick(ArrayRef<int>(X).slice(J / 2 * 2, 2), Two("lshr", Y[J], K(64, 1))); });
  case Intrinsic::x86_sse41_pblendvb:
  case Intrinsic::x86_avx2_pblendvb:
  case Intrinsic::x86_sse41_blendvps:
  case Intrinsic::x86_sse41_blendvpd:
  case Intrinsic::x86_avx_blendv_ps_256:
  case Intrinsic::x86_avx_blendv_pd_256:
    return Each([&](size_t J) { return G.ite(Top(A[2][J]), Y[J], X[J]); });
  case Intrinsic::x86_pclmulqdq:
  case Intrinsic::x86_pclmulqdq_256: {
    uint64_t Which = cast<ConstantInt>(C.getArgOperand(2))->getZExtValue();
    for (size_t B = 0; B < N; B += 2)
      Carryless(X[B + (Which & 1)], Y[B + (Which >> 4 & 1)]);
    return true;
  }
  case Intrinsic::x86_sse2_psad_bw:
  case Intrinsic::x86_avx2_psad_bw:
    for (size_t B = 0; B < N; B += 8) {
      int Sum = K(16, 0);
      for (size_t J = B; J < B + 8; ++J)
        Sum = Two("add", Zx(Two("sub", Two("umax", X[J], Y[J]), Two("umin", X[J], Y[J])), 16), Sum);
      Out.push_back(Zx(Sum, 64));
    }
    return true;
  case Intrinsic::x86_ssse3_pmadd_ub_sw_128: // the first operand is unsigned, the second is not
  case Intrinsic::x86_avx2_pmadd_ub_sw:
    for (size_t J = 0; J < N; J += 2)
      Out.push_back(Two("sadd_sat", Two("mul", Zx(X[J], 16), Sx(Y[J], 16)), Two("mul", Zx(X[J + 1], 16), Sx(Y[J + 1], 16))));
    return true;
  case Intrinsic::x86_sse2_pmadd_wd:
  case Intrinsic::x86_avx2_pmadd_wd:
    for (size_t J = 0; J < N; J += 2)
      Out.push_back(Two("add", Two("mul", Sx(X[J], 32), Sx(Y[J], 32)), Two("mul", Sx(X[J + 1], 32), Sx(Y[J + 1], 32))));
    return true;
  case Intrinsic::x86_sse2_pmulh_w:
  case Intrinsic::x86_avx2_pmulh_w: return MulHigh("sext");
  case Intrinsic::x86_sse2_pmulhu_w:
  case Intrinsic::x86_avx2_pmulhu_w: return MulHigh("zext");
  case Intrinsic::x86_ssse3_pmul_hr_sw_128:
  case Intrinsic::x86_avx2_pmul_hr_sw:
    return Each([&](size_t J) {
      int P = Two("lshr", Two("mul", Sx(X[J], 32), Sx(Y[J], 32)), K(32, 14));
      return Low(Two("lshr", Two("add", P, K(32, 1)), K(32, 1)), 16);
    });
  case Intrinsic::x86_sse2_pavg_b:
  case Intrinsic::x86_sse2_pavg_w:
  case Intrinsic::x86_avx2_pavg_b:
  case Intrinsic::x86_avx2_pavg_w:
    return Each([&](size_t J) {
      int Sum = Two("add", Two("add", Zx(X[J], 2 * W), Zx(Y[J], 2 * W)), K(2 * W, 1));
      return Low(Two("lshr", Sum, K(2 * W, 1)), W);
    });
  case Intrinsic::x86_sse2_packsswb_128:
  case Intrinsic::x86_sse2_packssdw_128:
  case Intrinsic::x86_avx2_packsswb:
  case Intrinsic::x86_avx2_packssdw: return Narrow(true);
  case Intrinsic::x86_sse2_packuswb_128:
  case Intrinsic::x86_sse41_packusdw:
  case Intrinsic::x86_avx2_packuswb:
  case Intrinsic::x86_avx2_packusdw: return Narrow(false);
  case Intrinsic::x86_ssse3_psign_b_128:
  case Intrinsic::x86_ssse3_psign_w_128:
  case Intrinsic::x86_ssse3_psign_d_128:
  case Intrinsic::x86_avx2_psign_b:
  case Intrinsic::x86_avx2_psign_w:
  case Intrinsic::x86_avx2_psign_d:
    return Each([&](size_t J) {
      int Zero = K(W, 0);
      return G.ite(Top(Y[J]), Two("sub", Zero, X[J]), G.ite(G.mk("eq", 1, {Y[J], Zero}), Zero, X[J]));
    });
  case Intrinsic::x86_sse2_pslli_w:
  case Intrinsic::x86_sse2_pslli_d:
  case Intrinsic::x86_sse2_pslli_q:
  case Intrinsic::x86_avx2_pslli_w:
  case Intrinsic::x86_avx2_pslli_d:
  case Intrinsic::x86_avx2_pslli_q: return ByImmediate("shl");
  case Intrinsic::x86_sse2_psrli_w:
  case Intrinsic::x86_sse2_psrli_d:
  case Intrinsic::x86_sse2_psrli_q:
  case Intrinsic::x86_avx2_psrli_w:
  case Intrinsic::x86_avx2_psrli_d:
  case Intrinsic::x86_avx2_psrli_q: return ByImmediate("lshr");
  case Intrinsic::x86_sse2_psrai_w:
  case Intrinsic::x86_sse2_psrai_d:
  case Intrinsic::x86_avx2_psrai_w:
  case Intrinsic::x86_avx2_psrai_d: return ByImmediate("ashr");
  case Intrinsic::x86_sse2_psll_w:
  case Intrinsic::x86_sse2_psll_d:
  case Intrinsic::x86_sse2_psll_q:
  case Intrinsic::x86_avx2_psll_w:
  case Intrinsic::x86_avx2_psll_d:
  case Intrinsic::x86_avx2_psll_q: return ByCount("shl");
  case Intrinsic::x86_sse2_psrl_w:
  case Intrinsic::x86_sse2_psrl_d:
  case Intrinsic::x86_sse2_psrl_q:
  case Intrinsic::x86_avx2_psrl_w:
  case Intrinsic::x86_avx2_psrl_d:
  case Intrinsic::x86_avx2_psrl_q: return ByCount("lshr");
  case Intrinsic::x86_sse2_psra_w:
  case Intrinsic::x86_sse2_psra_d:
  case Intrinsic::x86_avx2_psra_w:
  case Intrinsic::x86_avx2_psra_d: return ByCount("ashr");
  case Intrinsic::x86_avx2_psllv_d:
  case Intrinsic::x86_avx2_psllv_d_256:
  case Intrinsic::x86_avx2_psllv_q:
  case Intrinsic::x86_avx2_psllv_q_256: return ByLane("shl");
  case Intrinsic::x86_avx2_psrlv_d:
  case Intrinsic::x86_avx2_psrlv_d_256:
  case Intrinsic::x86_avx2_psrlv_q:
  case Intrinsic::x86_avx2_psrlv_q_256: return ByLane("lshr");
  case Intrinsic::x86_avx2_psrav_d:
  case Intrinsic::x86_avx2_psrav_d_256: return ByLane("ashr");
  case Intrinsic::x86_sse41_ptestz:
  case Intrinsic::x86_avx_ptestz_256:
    Out.push_back(Zx(Test(false), 32));
    return true;
  case Intrinsic::x86_sse41_ptestc:
  case Intrinsic::x86_avx_ptestc_256:
    Out.push_back(Zx(Test(true), 32));
    return true;
  case Intrinsic::x86_sse41_ptestnzc:
  case Intrinsic::x86_avx_ptestnzc_256:
    Out.push_back(Zx(G.land(G.lnot(Test(false)), G.lnot(Test(true))), 32));
    return true;
  default:
    return false;
  }
}

// Floating-point intrinsics, lane by lane. Nothing is computed here, not even on constants.
bool Extractor::evalIeee(const CallInst &C, Intrinsic::ID ID, ArrayRef<Nodes> A, Nodes &Out) {
  const char *Op = ieeeIntrinsic(ID);
  const unsigned Fl = Ieee | fastMath(C);
  SmallVector<unsigned, 8> W;
  if (!widths(C.getType(), W))
    return false;
  switch (ID) {
  case Intrinsic::vector_reduce_fadd: // from the start value on, one lane after the other. With `reassoc` LLVM may
  case Intrinsic::vector_reduce_fmul: // do it in another order, and the flag says so on each term.
    Out.push_back(A[0][0]);
    for (int X : A[1])
      Out[0] = G.mk(Op, W[0], {Out[0], X}, Fl);
    return true;
  case Intrinsic::vector_reduce_fmin:
  case Intrinsic::vector_reduce_fmax:
  case Intrinsic::vector_reduce_fminimum:
  case Intrinsic::vector_reduce_fmaximum:
    Out.push_back(A[0][0]);
    for (int X : ArrayRef<int>(A[0]).drop_front())
      Out[0] = G.mk(Op, W[0], {Out[0], X}, Fl);
    return true;
  case Intrinsic::x86_sse_max_ps:
  case Intrinsic::x86_sse2_max_pd:
  case Intrinsic::x86_avx_max_ps_256:
  case Intrinsic::x86_avx_max_pd_256:
  case Intrinsic::x86_sse_min_ps:
  case Intrinsic::x86_sse2_min_pd:
  case Intrinsic::x86_avx_min_ps_256:
  case Intrinsic::x86_avx_min_pd_256: { // the second operand if one is a NaN or both are zero
    auto Pred = StringRef(Op) == "max" ? CmpInst::FCMP_OGT : CmpInst::FCMP_OLT;
    for (size_t J = 0; J < A[0].size(); ++J)
      Out.push_back(G.ite(G.mk("fcmp", 1, {A[0][J], A[1][J]}, Ieee, int(Pred)), A[0][J], A[1][J]));
    return true;
  }
  default:
    for (size_t J = 0; J < W.size(); ++J) {
      SmallVector<int, 3> X;
      for (const Nodes &Y : A)
        X.push_back(Y[J]);
      Out.push_back(G.mk(Op, W[J], X, Fl));
    }
    return true;
  }
}

} // namespace pare
