// json_emit.cpp - the contract as JSON. docs/layer1_region_contract_report.md describes the format.

#include "ir_lift.h"

#include "llvm/Support/Path.h"
#include "llvm/Analysis/CaptureTracking.h"
#include "llvm/Analysis/MemoryBuiltins.h"
#include "llvm/Analysis/MemorySSA.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Demangle/Demangle.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Dominators.h"

namespace pare {

std::string Extractor::blockName(const BasicBlock *B, int Id) {
  return B->hasName() ? B->getName().str() : ("#" + Twine(Id)).str();
}

// Always there on a floating-point operation: an empty list means exactly what IEEE-754 says.
void Extractor::fastMathList(Json &J, unsigned Flags) {
  static const std::pair<unsigned, const char *> Names[] = {{Reassoc, "reassoc"}, {NNaN, "nnan"}, {NInf, "ninf"}, {NSZ, "nsz"},
                                                            {ARcp, "arcp"}, {Contract, "contract"}, {AFn, "afn"}};
  J.attributeArray("fmf", [&] {
    for (auto &[Bit, Name] : Names)
      if (Flags & Bit)
        J.value(Name);
  });
}

void Extractor::writeNodes(Json &J) {
  static const std::pair<unsigned, const char *> Names[] = {
      {NUW, "nuw"}, {NSW, "nsw"}, {Exact, "exact"}, {Disjoint, "disjoint"},
      {NNeg, "nneg"}, {SameSign, "samesign"}, {InBounds, "inbounds"}, {MaybeUndef, "maybe_undef"}};
  constexpr unsigned Plain = NUW | NSW | Exact | Disjoint | NNeg | SameSign | InBounds | MaybeUndef;
  constexpr unsigned Float = Ieee | NNaN | NInf | NSZ | ARcp | Contract | AFn | Reassoc;
  J.attributeArray("nodes", [&] {
    for (const Node &X : G.N) // this and the roles are most of the output
      J.object([&] {
        const OpName Op = X.Op;
        char *P = J.open(192);
        auto Text = [&](auto &Literal) {
          std::memcpy(P, Literal, sizeof(Literal) - 1);
          P += sizeof(Literal) - 1;
        };
        Text("\"op\":\"");
        P = Op.write(P);
        Text("\",\"w\":");
        P = Json::digits(P, X.W);
        if (!X.A.empty()) {
          Text(",\"a\":[");
          for (int A : X.A) {
            P = Json::digits(P, A);
            *P++ = ',';
          }
          P[-1] = ']';
        }
        J.close(P);
        if (Op == "const") {
          J.raw(",\"v\":\"");
          if (X.V.getActiveBits() < 64)
            J.number(int64_t(X.V.getZExtValue()));
          else
            J.raw(toString(X.V, 10, false));
          J.raw('"');
        }
        if (Op == "fcmp")
          J.attribute("pred", CmpInst::getPredicateName(CmpInst::Predicate(X.Aux)));
        else if (X.Aux >= 0)
          J.attribute("x", X.Aux);
        if (X.Flags & Float)
          fastMathList(J, X.Flags);
        if (X.Flags & Plain)
          J.attributeArray("f", [&] {
            for (auto &[Bit, Name] : Names)
              if (X.Flags & Bit)
                J.value(Name);
          });
      });
  });
}

void Extractor::optNode(Json &J, StringRef Key, int N) {
  if (N >= 0)
    J.attribute(Key, N);
  else
    J.attribute(Key, nullptr);
}

// Where V is made: the number of the block and of the instruction in it. The same in all regions of the function.
void Extractor::place(Json &J, StringRef Key, const Value *V) {
  if (auto *I = dyn_cast<Instruction>(V))
    J.attributeArray(Key, [&] {
      J.value(BlockId.lookup(I->getParent()));
      J.value(int64_t(std::distance(I->getParent()->begin(), I->getIterator())));
    });
}

// A pointer that breaks `nonnull` or `align` is poison, no more. Only with noundef is it known to keep them.
void Extractor::pointerAttributes(Json &J, const Value *V, bool Holds) {
  if (!V->getType()->isPointerTy())
    return;
  if (!Holds) // whoever says so leaves out writeRange as well
    J.attribute("noundef", neverPoison(*this, V));
  Holds &= wellDefined(V);
  const bool Promise = isa<Argument, LoadInst, CallBase>(V);
  bool CanBeNull = true, CanBeFreed = true;
  uint64_t D = V->getPointerDereferenceableBytes(DL, CanBeNull, &CanBeFreed);
  if ((Promise && !Holds) || (CanBeFreed && (L || Seg || !Calls.empty()))) // it is about the start of the function, and the region starts later
    D = 0;
  D = std::min<uint64_t>(D, INT64_MAX);
  J.attribute("dereferenceable", int64_t(CanBeNull ? 0 : D));
  J.attribute("dereferenceable_or_null", int64_t(CanBeNull ? D : 0));
  J.attribute("can_be_freed", V->canBeFreed()); // LLVM itself takes dereferenceable to hold in the whole function anyway
  J.attribute("align", Promise && !Holds ? int64_t(1) : int64_t(V->getPointerAlignment(DL).value()));
  bool NoAlias = false, NonNull = false, ReadOnly = false, WriteOnly = false;
  if (auto *A = dyn_cast<Argument>(V)) {
    NoAlias = A->hasNoAliasAttr();
    NonNull = A->hasNonNullAttr(/*AllowUndefOrPoison=*/true); // see Holds
    ReadOnly = A->onlyReadsMemory();
    WriteOnly = A->hasAttribute(Attribute::WriteOnly);
  } else if (auto *C = dyn_cast<CallBase>(V)) {
    NoAlias = C->returnDoesNotAlias();
    NonNull = C->isReturnNonNull();
  } else if (auto *I = dyn_cast<LoadInst>(V)) {
    NonNull = I->hasMetadata(LLVMContext::MD_nonnull);
  }
  NonNull = (NonNull && Holds) || (Seg && isa<AllocaInst>(V));
  J.attribute("noalias", NoAlias); // whole-function scope, never from !noalias metadata
  J.attribute("nonnull", NonNull);
  J.attribute("readonly", ReadOnly);
  J.attribute("writeonly", WriteOnly);
}

const char *Extractor::valueKind(const Value *V) {
  return !V                       ? "unknown"
         : isa<Argument>(V)       ? "argument"
         : isa<AllocaInst>(V)     ? "alloca"
         : isa<GlobalVariable>(V) ? "global"
         : isa<Constant>(V)       ? "constant"
         : isa<CallBase>(V)       ? "call"
         : isa<LoadInst>(V)       ? "load"
         : isa<PHINode>(V)        ? "phi"
                                  : "instruction";
}

int Extractor::object(const Value *V) {
  if (!V)
    return -1;
  for (size_t I = 0; I < Objects.size(); ++I)
    if (Objects[I] == V)
      return int(I);
  Objects.push_back(V);
  return int(Objects.size()) - 1;
}

void Extractor::writeGlobals(Json &J) {
  J.attributeArray("globals", [&] {
    for (const GlobalInfo *X : Globals)
      J.json(X->Json);
  });
}

void Extractor::writeObjects(Json &J) {
  J.attributeArray("objects", [&] {
    for (size_t I = 0; I < Objects.size(); ++I)
      J.object([&] {
        const Value *V = Objects[I];
        J.attribute("kind", valueKind(V));
        J.attribute("identified", isIdentifiedObject(V));
        if (Seg) { // the argument of the region
          auto It = find_if(Inputs, [&](auto &X) { return X.first == V; });
          if (It != Inputs.end())
            J.attribute("arg", int64_t(It - Inputs.begin()));
        } else if (auto *A = dyn_cast<Argument>(V))
          J.attribute("arg", int64_t(A->getArgNo()));
        if (auto *GV = dyn_cast<GlobalValue>(V))
          J.attribute("global", global(GV));
        if (isa<AllocaInst>(V)) {
          uint64_t Size = 0;
          if (getObjectSize(V, Size, DL, &AM.getResult<TargetLibraryAnalysis>(F)))
            J.attribute("size", int64_t(Size));
          J.attribute("escapes", PointerMayBeCaptured(V, /*ReturnCaptures=*/true));
          for (size_t K = 0; K < Opaque.size(); ++K)
            if (Opaque[K].second == V) {
              J.attribute("opaque", int64_t(K));
              break;
            }
        }
        pointerAttributes(J, V);
      });
  });
}

// One entry per scalar component, see argumentIndex.
void Extractor::writeArguments(Json &J) {
  J.attributeArray("args", [&] {
    for (const Argument &A : F.args()) {
      SmallVector<unsigned, 2> W;
      if (!widths(A.getType(), W))
        W.assign(1, 0);
      for (unsigned X : W)
        J.object([&] {
          J.attribute("w", int64_t(X));
          J.attribute("ptr", A.getType()->isPointerTy());
          if (A.getType()->isPointerTy())
            pointerAttributes(J, &A);
          else
            J.attribute("nonnull", false);
          if (W.size() == 1)
            writeRange(J, &A);
          else
            J.attribute("noundef", neverPoison(*this, &A));
        });
    }
  });
}

void Extractor::writeFunction(Json &J) {
  J.attributeObject("function", [&] {
    J.attribute("complete", FunctionOk);
    if (!FunctionOk) {
      J.attribute("reason", FunctionFail);
      return;
    }
    optNode(J, "enter", Enter);
    writeArguments(J);
    J.attributeArray("effects", [&] {
      for (const OuterEffect &X : OuterEffects)
        J.object([&] {
          J.attribute("kind", X.Kind);
          J.attribute("ord", X.Ord);
          J.attribute("guard", X.Guard);
          if (StringRef(X.Kind) == "call") {
            auto *C = cast<CallInst>(X.I);
            J.attribute("callee", C->getCalledFunction() ? C->getCalledFunction()->getName() : "<indirect>");
            J.attribute("noreturn", C->doesNotReturn());
            return;
          }
          J.attribute("addr", X.Addr);
          J.attribute("value", X.Val);
          if (StringRef(X.Kind) == "load")
            J.attribute("noundef", neverPoison(*this, X.I));
          J.attribute("bytes", int64_t(X.Bytes));
          J.attribute("object", object(X.Object));
          optNode(J, "object_offset", X.ObjectOffset);
        });
    });
    J.attributeArray("ends", [&] {
      for (const End &X : Ends)
        J.object([&] {
          J.attribute("kind", X.Kind);
          J.attribute("guard", X.Guard);
          if (StringRef(X.Kind) == "return")
            J.attributeArray("values", [&] {
              for (int N : X.N)
                J.value(N);
            });
          else
            J.attribute("callee", X.Callee);
        });
    });
  });
}

// Also says whether the value is one at all. No "noundef" means the same as false.
void Extractor::writeRange(Json &J, const Value *V) {
  J.attribute("noundef", neverPoison(*this, V));
  std::optional<ConstantRange> R = rangeOf(V);
  if (!R && L && V->getType()->isPointerTy() && isGuaranteedNotToBeUndefOrPoison(V)) { // not null, for readers that only look here
    auto *A = dyn_cast<Argument>(V);
    auto *C = dyn_cast<CallBase>(V);
    auto *I = dyn_cast<LoadInst>(V);
    if (A ? A->hasNonNullAttr(/*AllowUndefOrPoison=*/true) : C ? C->isReturnNonNull() : I && I->hasMetadata(LLVMContext::MD_nonnull))
      R = ConstantRange(APInt(64, 1), APInt(64, 0));
  }
  if (R && !R->isFullSet() && !R->isEmptySet())
    J.attributeArray("range", [&] {
      J.value(toString(R->getLower(), 10, false));
      J.value(toString(R->getUpper(), 10, false));
    });
}

const char *Extractor::levelName(OptimizationLevel Level) {
  return Level == OptimizationLevel::O1   ? "1"
         : Level == OptimizationLevel::O2 ? "2"
         : Level == OptimizationLevel::O3 ? "3"
                                          : "other";
}

// Inline chain of an instruction, innermost first: file:line:column<file:line:column<...
std::string Extractor::chain(const DILocation *D) {
  std::string S;
  for (; D; D = D->getInlinedAt()) {
    if (!S.empty())
      S += "<";
    S += (sys::path::filename(D->getFilename()) + ":" + Twine(D->getLine()) + ":" + Twine(D->getColumn())).str();
  }
  return S;
}

Json Extractor::json(StringRef Id, unsigned Index, OptimizationLevel Level, bool Complete, bool OnDemand) {
  Json J(Complete ? 4096 + 64 * G.N.size() + 32 * Insts.size() + 1024 * Effects.size() : 1024); // about what most take
  J.object([&] {
    J.attribute("schema", "pare.region_contract.v2");
    J.attribute("kind", L ? "loop" : Seg ? "straight_block" : LI.empty() ? "acyclic_function" : "function");
    J.attribute("contract_complete", Complete);
    if (Ctx) {
      J.attribute("region_mode", Skip.empty() ? "full" : "guarded_fast_path");
      J.attribute("has_fallback_exit", !Skip.empty());
    }
    if (!Skip.empty())
      writeFallback(J);
    J.attributeObject("metadata", [&] {
      J.raw(Info.Names);
      J.attribute("region_id", Id);
      J.attribute("hook", Ctx && Ctx->AtOnce ? "optimizer_early" : "vectorizer_start");
      if (OnDemand)
        J.attribute("on_demand", true); // written because another region refers to it
      J.attribute("opt_level", levelName(Level));
      J.attribute("optsize", F.hasFnAttribute(Attribute::OptimizeForSize) || F.hasFnAttribute(Attribute::MinSize));
      const BasicBlock *H = L ? L->getHeader() : Seg ? Seg->Pieces[0].B : &F.getEntryBlock();
      J.attribute("header", blockName(H, BlockId.lookup(H)));
      J.attribute("header_block", BlockId.lookup(H));
      J.attribute("blocks", int64_t(L ? L->getNumBlocks() : Seg ? Seg->Pieces.size() : F.size()));
      J.attribute("instructions", int64_t(Insts.size()));
      std::string Source;
      if (L) {
        J.attribute("loop_index", int64_t(Index));
        J.attribute("depth", int64_t(L->getLoopDepth()));
        J.attribute("innermost", L->isInnermost());
        J.attribute("loop_simplify_form", L->isLoopSimplifyForm());
        J.attribute("rotated", L->isRotatedForm());
        if (const Loop *Up = L->getParentLoop())
          J.attribute("parent_header", BlockId.lookup(Up->getHeader()));
        if (DebugLoc D = L->getStartLoc())
          Source = (D->getFilename() + ":" + Twine(D.getLine())).str();
      } else if (Seg) {
        J.attribute("loop_depth", int64_t(Seg->Around ? Seg->Around->getLoopDepth() : 0)); // of the loops around it
        place(J, "starts_at", Seg->Pieces[0].First);
        J.attribute("follows_loop", Seg->AfterLoop);
        J.attribute("leads_to_loop", Seg->BeforeLoop);
        for (const Instruction *I : Insts)
          if (const DILocation *D = I->getDebugLoc().get(); D && D->getLine()) {
            Source = (D->getFilename() + ":" + Twine(D->getLine())).str();
            break;
          }
      } else if (const DISubprogram *D = F.getSubprogram()) {
        Source = (D->getFilename() + ":" + Twine(D->getLine())).str();
      }
      if (!Source.empty())
        J.attribute("source", Source);
      J.attributeArray("inlined_inner_loops", [&] {
        for (auto &[B, T] : Inlined)
          J.object([&] {
            J.attribute("header", blockName(B, BlockId.lookup(B)));
            J.attribute("trip", int64_t(T));
          });
      });
      if (Ctx)
        J.attributeArray("inlined_calls", [&] {
          for (const InlinedCall &X : InlinedCalls)
            J.object([&] {
              J.attribute("inst", X.Inst);
              J.attribute("callee", X.X->Fn->getName());
              J.attribute("instructions", int64_t(X.X->Own));
              J.attribute("depth", int64_t(X.Depth));
            });
        });
      if (Complete) {
        J.key("target");
        J.raw(Info.Target.Json);
      }
      if (Complete && sink().Undef) {
        J.attribute("has_undef", hasUndef());
        J.attribute("undef_decides", UndefDecides); // not only a start value nobody reads or a result
      }
      if (Complete && sink().Float)
        J.attribute("has_float", any_of(G.N, [](const Node &X) { return (X.Flags & Ieee) != 0; }));
      if (sink().Locs) {
        StringSet<> Seen;
        J.attributeArray("locs", [&] {
          for (const Instruction *I : Insts)
            if (std::string C = chain(I->getDebugLoc().get()); !C.empty() && Seen.insert(C).second)
              J.value(C);
        });
      }
    });
    if (!Complete) {
      writeUnaccounted(J);
      return;
    }
    if (L)
      writeLoop(J);
    else if (Seg)
      writeInputs(J);
    else
      writeArguments(J);
    writeEffects(J);
    writeExits(J);
    if (sink().FunctionMode && !Seg)
      writeFunction(J);
    J.attributeObject("body", [&] {
      if (L) {
        J.attributeArray("phis", [&] {
          for (const Phi &P : Phis)
            J.object([&] {
              J.attribute("node", P.Node);
              J.attribute("ptr", P.P->getType()->isPointerTy());
              J.attribute("noundef", neverPoison(*this, P.P));
              if (sink().Blocks)
                place(J, "made_at", P.P);
              J.attribute("init", P.Init);
              J.attribute("next", P.Next);
              if (unsigned Fl = sink().Float ? fastMath(*P.P) : 0)
                fastMathList(J, Fl);
              if (P.Step >= 0)
                J.attributeObject("affine", [&] {
                  J.attribute("start", P.Start);
                  J.attribute("step", P.Step);
                  J.attribute("source", P.Source);
                  J.attribute("nuw", P.NUW); // the SCEV flags, a hint
                  J.attribute("nsw", P.NSW);
                });
              else
                J.attribute("affine", nullptr);
            });
        });
        J.attribute("backedge", Backedge);
      }
      auto Pairs = [&](StringRef Key, const std::vector<std::pair<int, int>> &V) {
        J.attributeArray(Key, [&] {
          for (auto &[A, B] : V)
            J.array([&] {
              J.value(A);
              J.value(B);
            });
        });
      };
      Pairs("no_poison_facts", Facts);
      Pairs("assumes", Assumes);
      J.attributeArray("entry_conditions", [&] {
        for (int C : EntryConds)
          J.value(C);
      });
      J.attributeArray("opaque", [&] {
        for (auto &[K, V] : Opaque)
          J.value(K);
      });
      writeNodes(J);
    });
    writeObjects(J);
    writeGlobals(J);
    writeUnaccounted(J);
  });
  return J;
}

void Extractor::reasons(Json &J, StringRef Key, const std::vector<std::pair<int, Reason>> &List) {
  J.attributeArray(Key, [&] {
    for (auto &[I, R] : List)
      J.object([&] {
        J.attribute("inst", I);
        J.attribute("reason", R.Code);
        J.attribute("detail", R.Detail);
      });
  });
}

void Extractor::writeLoop(Json &J) {
  DominatorTree &DT = AM.getResult<DominatorTreeAnalysis>(F);
  J.attributeArray("live_ins", [&] {
    for (const LiveIn &X : LiveIns)
      J.object([&] {
        J.attribute("node", X.Node);
        J.attribute("kind", X.PhiEntry ? "phi_entry" : valueKind(X.V));
        J.attribute("ptr", X.V->getType()->isPointerTy());
        if (X.V->hasName())
          J.attribute("name", X.V->getName());
        if (auto *A = dyn_cast<Argument>(X.V))
          J.attribute("arg", int64_t(A->getArgNo()));
        if (sink().Blocks)
          place(J, "made_at", X.V);
        optNode(J, "def", X.Def);
        auto *I = dyn_cast<Instruction>(X.V);
        J.attribute("dominates_header", X.PhiEntry || !I || DT.dominates(I, L->getHeader()));
        writeRange(J, X.V);
        pointerAttributes(J, X.V);
      });
  });

  J.attributeObject("trip", [&] {
    J.attribute("trip_kind", Bounded ? "counted" : "transition_only"); // counts with a condition stay listed
    // "counted" bounds the turns; a turn also has to end, which nested loops may not.
    J.attribute("trip_bounded", Bounded);
    optNode(J, "exact", Btc);
    optNode(J, "symbolic_max", SymMax);
    if (ConstMax.empty())
      J.attribute("constant_max", nullptr);
    else
      J.attribute("constant_max", ConstMax);
    if (!BtcText.empty())
      J.attribute("text", BtcText);
    J.attributeArray("counted_exits", [&] {
      for (const Counted &C : CountedExits)
        J.object([&] {
          J.attribute("block", BlockId.lookup(C.B));
          J.attribute("count", C.Count);
          J.attribute("exact", C.Exact);
          J.attribute("source", C.Source);
          optNode(J, "requires", C.Requires);
        });
    });
  });
  J.attributeArray("direct_live_outs", [&] {
    for (auto &[I, N] : DirectOuts)
      J.array([&] {
        for (int X : N)
          J.value(X);
      });
  });
  if (sink().Blocks)
    J.attributeArray("live_outs_made_at", [&] { // of the values listed there, in the same order
      for (auto &[I, N] : DirectOuts)
        J.array([&] {
          J.value(BlockId.lookup(I->getParent()));
          J.value(int64_t(std::distance(I->getParent()->begin(), I->getIterator())));
        });
    });
}

void Extractor::writeLoopCall(Json &J, const LoopCall &C) {
  auto List = [&](StringRef Key, ArrayRef<int> V) {
    J.attributeArray(Key, [&] {
      for (int X : V)
        J.value(X);
    });
  };
  if (C.Fn) {
    J.attribute("callee", C.Fn->Id);
    J.attribute("callee_bounded", C.Fn->Bounded);
    J.attribute("can_panic", C.Fn->CanPanic);
    J.attributeArray("arg_objects", [&] { // per argument of the function: what it points into, -1 if unknown
      for (const Value *V : C.ArgObjects)
        J.value(object(V));
    });
  } else {
    J.attribute("child", C.Child->Id);
    J.attribute("child_bounded", C.Child->Bounded);
  }
  List("args", C.Args);           // values of the child's live_ins or of the function's args, in order
  List("selectors", C.Selectors); // the child leaves by its first exit whose selector is set, else by the last
  List("exits", C.Conds);         // condition here for each exit of the child, in order
  if (C.Fn) // a function comes back by its first exit, and panics by the second if there is one
    List("returns", C.Returns);
  else
    J.attributeArray("outs", [&] { // value here, term of the child it stands for (as of the child's last turn)
      for (auto &[Here, There] : C.Outs)
        J.array([&] {
          J.value(Here);
          J.value(There);
        });
    });
  auto Memory = [&](StringRef Key, ArrayRef<const Value *> V) { // -1: anything
    J.attributeArray(Key, [&] {
      for (const Value *X : V)
        J.value(object(X));
    });
  };
  Memory("reads", C.Reads);
  Memory("writes", C.Writes);
}

void Extractor::writeEffects(Json &J) {
  MemorySSA *MSSA = nullptr;
  int FirstStore = INT_MAX;
  bool AnyLoad = false;
  for (const Effect &E : Effects) {
    if (E.Store)
      FirstStore = std::min(FirstStore, E.Ord);
    else
      AnyLoad |= StringRef(E.Kind) != "lut";
  }
  if (L && AnyLoad && FirstStore != INT_MAX)
    MSSA = &AM.getResult<MemorySSAAnalysis>(F).getMSSA();

  J.attributeArray("effects", [&] {
    for (const Effect &E : Effects)
      J.object([&] {
        StringRef Op = E.Op;
        J.attribute("kind", Op);
        J.attribute("ord", E.Ord);
        J.attribute("block", E.Block);
        J.attribute("inst", E.Inst);
        J.attribute("guard", E.Guard);
        J.attribute("volatile", false);
        J.attribute("atomic", false);
        J.attribute("per_iteration_noalias_metadata", E.ScopedNoAlias);
        if (!E.Store || E.Call >= 0) { // about what it gives: the value of a load, all results of a call
          bool Loads = Op == "load" || Op == "lut"; // a call can load too, to copy or to compare, and may meet anything then
          bool Known = E.I && (Loads ? isa<LoadInst>(E.I) : isa<CallBase>(E.I) && (E.Call < 0 || Calls[size_t(E.Call)].Fn));
          J.attribute("noundef", Known && neverPoison(*this, E.I));
        }
        if (E.Call >= 0)
          return writeLoopCall(J, Calls[size_t(E.Call)]);
        bool Plain = Op == "load" || Op == "store", Compare = Op == "mem_compare";
        if (Plain) {
          J.attribute("addr", E.Addr);
          J.attribute("value", E.Val);
          J.attribute("bytes", int64_t(E.Bytes));
          J.attribute("align", int64_t(E.Align));
          if (E.Nontemporal)
            J.attribute("nontemporal", true);
        } else {
          J.attribute(E.Store ? "dst" : Compare ? "lhs" : "ptr", E.Addr);
          if (E.Two)
            J.attribute(Compare ? "rhs" : "src", E.Source2.Addr);
          if (Op == "bulk_fill" || Op == "mem_find")
            J.attribute("val", E.Val);
          J.attribute("len", E.Len);
          if (E.Store)
            J.attribute("align", int64_t(E.Align));
          if (E.Store && E.Two)
            J.attribute("src_align", int64_t(E.SourceAlign));
          if (Compare)
            J.attribute("ordered", E.Signed);
          if (!E.Store)
            J.attribute("value", E.Result);
        }
        J.attribute("object", object(E.Object));
        optNode(J, "object_offset", E.ObjectOffset);
        J.attribute("global", E.Global);
        if (E.Two) {
          J.attribute("second_object", object(E.Source2.Object));
          optNode(J, "second_object_offset", E.Source2.ObjectOffset);
          J.attribute("second_global", E.Source2.Global);
        }
        if (!E.Store)
          J.attribute("load_after_store", FirstStore < E.Ord);
        if (MSSA && Op == "load" && !E.InnerCopy)
          if (auto *A = dyn_cast_or_null<MemoryUse>(MSSA->getMemoryAccess(E.I))) {
            // Advisory: MemorySSA may use scoped metadata, so consumers must rely on `ord`.
            const MemoryAccess *D = A->getDefiningAccess();
            J.attribute("mssa_hint", MSSA->isLiveOnEntryDef(D) || !L->contains(D->getBlock()) ? "outside"
                                     : isa<MemoryPhi>(D)                                      ? "carried_or_merge"
                                                                                              : "same_iteration_store");
          }
      });
  });

  J.attributeObject("footprint", [&] {
    J.attributeArray("ranges", [&] {
      for (const Effect &E : Effects)
        J.object([&] {
          if (E.Call >= 0) {
            J.attribute("kind", "child");
            J.attribute("extent_proved", false);
            return;
          }
          writeStream(J, E);
          if (E.Two)
            J.attributeObject("second", [&] { writeStream(J, E.Source2); });
        });
    });
    J.attributeArray("dependences", [&] {
      for (const Dep &D : Deps)
        J.object([&] {
          J.attribute("store_object", object(D.A));
          J.attribute("other_object", object(D.B));
          J.attribute("relation", D.Relation);
          J.attribute("obligation", StringRef(D.Relation) == "no_alias" ? "none" : "prove_disjoint_or_keep_order");
          J.attribute("per_iter_noalias_ignored", D.Scoped);
          auto List = [&](StringRef K, ArrayRef<int> V) {
            J.attributeArray(K, [&] {
              for (int X : V)
                J.value(X);
            });
          };
          List("stores", D.EA);
          List("others", D.EB);
        });
    });
  });
}

void Extractor::writeStream(Json &J, const Stream &S) {
  StringRef Kind = S.Kind;
  bool Counted = !L || Bounded;
  J.attribute("kind", Kind);
  J.attribute("source", S.Source);
  J.attribute("is_affine", S.Stride >= 0);
  // Can the bytes touched by the whole region be named before it runs (in an acyclic region: from
  // base and bound)? Otherwise this record says something about single accesses only.
  J.attribute("extent_proved", Kind == "affine" ? Counted
                                                : Kind != "monotonic_cursor" && Kind != "in_object" && Kind != "opaque_addr");
  optNode(J, "base", S.Base);
  optNode(J, "start", S.Start);
  optNode(J, "stride", S.Stride);
  if (S.Start >= 0 && G.isConst(S.Start))
    J.attribute("start_bytes", G[S.Start].V.getSExtValue());
  if (S.Stride >= 0 && G.isConst(S.Stride) && G[S.Stride].W == 64)
    J.attribute("stride_bytes", G[S.Stride].V.getSExtValue());
  optNode(J, "lo", S.Lo);
  optNode(J, "hi", S.Hi);
  if (S.RangeHi) {
    J.attribute("offset_lo", int64_t(S.RangeLo));
    J.attribute("offset_hi", int64_t(S.RangeHi));
  }
  if (Kind == "bounded_symbolic") {
    J.attribute("index", S.Index);
    J.attribute("scale", int64_t(S.Scale));
    J.attribute("bound", S.Bound);
    J.attribute("inclusive", S.Inclusive);
  }
  if (Kind == "monotonic_cursor") {
    J.attribute("cursor_phi", S.Cursor);
    J.attribute("scale", int64_t(S.Scale));
    J.attribute("max_advance", int64_t(S.Advance));
  }
  if (!S.Text.empty())
    J.attribute("text", S.Text);
}

void Extractor::writeExits(Json &J) {
  J.attributeArray("exits", [&] {
    for (size_t I = 0; I < Exits.size(); ++I)
      J.object([&] {
        const ExitEdge &X = Exits[I];
        bool Never = X.Thrown || (X.To && Cold.contains(X.To));
        // A panic inside a called function gets a block number of its own: it is no edge of this function.
        J.attribute("from_block", X.Thrown ? int(F.size() + I) : BlockId.lookup(X.From));
        if (X.To)
          J.attribute("to_block", BlockId.lookup(X.To));
        else
          J.attribute("to_block", nullptr);
        J.attribute("target_kind", Never ? "noreturn_panic" : comesBack(X) ? "return" : Skip.contains(X.To) ? "fallback" : "normal");
        if (Never) {
          Panic P = X.Thrown ? Panic{X.Callee, X.Acts} : panic(X.To);
          J.attribute("noreturn_callee", P.Callee);
          J.attribute("effects_on_the_way", P.Effects || (P.Never && !steady())); // see `terminator`
        }
        if (X.Thrown)
          J.attribute("in_call", InstId.lookup(X.Thrown));
        J.attribute("cond", X.Cond);
        J.attribute("ord", X.Ord);
        J.attributeArray("effects_before", [&] {
          for (size_t K = 0; K < Effects.size(); ++K)
            if (Effects[K].Ord < X.Ord)
              J.value(int64_t(K));
        });
        if (Seg && comesBack(X)) { // the first value says where it goes on, then come the outputs
          J.attribute("continuation", X.Goes);
          J.attributeArray("absent", [&] {
            for (int I : X.Absent)
              J.value(I);
          });
        }
        if (comesBack(X))
          J.attributeArray("values", [&] {
            for (int N : X.Values)
              J.value(N);
          });
        else
          J.attributeArray("live_outs", [&] {
            for (const ExitValue &V : ExitValues)
              if (V.Exit == int(I))
                J.array([&] {
                  for (int N : V.N)
                    J.value(N);
                });
          });
      });
  });
  if (!L)
    J.attributeArray("returns", [&] {
      for (size_t I = 0; I < Exits.size(); ++I)
        if (comesBack(Exits[I]))
          J.value(int64_t(I));
    });

  J.attributeObject("accounting", [&] {
    J.attribute("instructions", int64_t(Insts.size()));
    J.attributeArray("roles", [&] {
      for (size_t I = 0; I < Insts.size(); ++I)
        J.array([&] {
          J.raw('"');
          J.raw(Insts[I]->getOpcodeName());
          J.raw('"');
          if (Role[I])
            J.value(Role[I]);
          else
            J.value(nullptr);
          for (int N : RoleNodes[I])
            J.value(N);
        });
    });
  });
}

} // namespace pare
