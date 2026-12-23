// straight_blocks.cpp - the code between loops, PARE_CONTRACT_BLOCKS=1.

#include "contract_internal.h"

#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/IR/Dominators.h"

namespace pare {

// Why I cannot be part of a segment.
Reason Extractor::obstacle(const Instruction &I) {
  if (auto *C = dyn_cast<CallBase>(&I); C && Ctx && ordinary(*C, TLI)) {
    Callee *X;
    bool Inline;
    return plan(*C, X, Inline);
  }
  if (I.isTerminator() && !isa<UncondBrInst, CondBrInst, SwitchInst, ReturnInst>(I))
    return {"unsupported_terminator", I.getOpcodeName()};
  return classify(I, TLI);
}

// Splits what is in no loop of its own, and in no loop that has a contract, into segments. Refused instructions
// turned out to have no terms after all.
std::vector<Segment> Extractor::segments(const SmallPtrSetImpl<const Loop *> &Covered, const SmallPtrSetImpl<const Instruction *> &Refused) {
  findCold(F, Cold);
  std::vector<Segment> Out;
  DenseMap<const BasicBlock *, int> EndsIn; // the segment that the terminator of the block is part of, or -1
  ReversePostOrderTraversal<const Function *> Order(&F);
  SmallPtrSet<const BasicBlock *, 32> Live(Order.begin(), Order.end());
  for (const BasicBlock *B : Order) {
    Loop *Y = LI.getLoopFor(B);
    bool Skipped = Cold.contains(B) || (Y && Y->isInnermost());
    for (const Loop *X = Y; X; X = X->getParentLoop())
      Skipped |= Covered.contains(X);
    if (Skipped)
      continue;
    auto Deeper = [&](const BasicBlock *X) { return LI.getLoopFor(X) != Y && (!Y || Y->contains(X)); };
    int S = -2;
    for (const BasicBlock *P : predecessors(B))
      if (Live.contains(P)) {
        auto It = EndsIn.find(P);
        int From = It == EndsIn.end() ? -1 : It->second;
        S = S == -2 || S == From ? From : -1;
      }
    auto Open = [&](const Instruction *First) {
      Out.emplace_back();
      Out.back().Around = Y;
      Out.back().Pieces.push_back({B, First, nullptr});
      Out.back().At[B] = 0;
      S = int(Out.size()) - 1;
    };
    if (S >= 0 && Out[size_t(S)].Around == Y && Out[size_t(S)].Size + B->size() <= MaxInstructions) {
      Segment &X = Out[size_t(S)];
      X.At[B] = unsigned(X.Pieces.size());
      X.Pieces.push_back({B, &B->front(), nullptr});
    } else { // the values of phis are inputs
      const BasicBlock::const_iterator Start = B->getFirstNonPHIIt();
      Open(&*Start);
      Out.back().AfterLoop = any_of(predecessors(B), Deeper);
    }
    EndsIn[B] = -1;
    for (const Instruction *I = Out[size_t(S)].Pieces.back().First; I; I = I->getNextNode()) {
      if (isSlot(*I))
        continue;
      if (!Refused.contains(I) && !obstacle(*I).Code) {
        ++Out[size_t(S)].Size;
        if (I->isTerminator()) {
          EndsIn[B] = S;
          Out[size_t(S)].BeforeLoop |= any_of(successors(B), Deeper);
        }
        continue;
      }
      Out[size_t(S)].Pieces.back().Stop = I;
      if (I->isTerminator())
        break;
      Open(I->getNextNode());
    }
  }
  llvm::erase_if(Out, [](const Segment &X) { return X.Size < std::max(1u, sink().BlockSize); });
  return Out;
}

bool Extractor::runSegment() {
  std::vector<const BasicBlock *> Blocks;
  for (const Piece &P : Seg->Pieces)
    Blocks.push_back(P.B);
  Reached.insert(Blocks.begin(), Blocks.end());
  std::vector<Returned> None;
  if (!evalBody(Blocks, G.tru(), None) || !handOver())
    return false;
  termFacts(Uses);
  return true;
}

bool Extractor::handOver() {
  const DominatorTree &DT = AM.getResult<DominatorTreeAnalysis>(F);
  std::vector<SmallPtrSet<const BasicBlock *, 16>> Later; // for each way: the blocks that can still run from the start
  std::vector<Nodes> Returned(Exits.size());
  for (size_t I = 0; I < Exits.size(); ++I) {
    ExitEdge &X = Exits[I];
    if (!comesBack(X))
      continue;
    std::swap(Returned[I], X.Values);
    auto It = find_if(Ways, [&](const Way &W) { return W.To == X.To && W.Stop == X.Stop; });
    X.Goes = int(It - Ways.begin());
    if (It != Ways.end())
      continue;
    Ways.push_back({X.To, X.Stop});
    Later.emplace_back();
    SmallVector<const BasicBlock *, 16> Work;
    auto Add = [&](const BasicBlock *B) {
      if (Later.back().insert(B).second)
        Work.push_back(B);
    };
    if (X.To)
      Add(X.To);
    else if (X.Stop)
      for (const BasicBlock *B : successors(X.Stop->getParent()))
        Add(B);
    while (!Work.empty())
      for (const BasicBlock *B : successors(Work.pop_back_val()))
        Add(B);
  }
  if (Ways.empty()) {
    reject("no_exit", "");
    return false;
  }
  // One row per slot, one column per exit. An empty cell: absent.
  std::vector<std::vector<int>> Table;
  auto Column = [&](const Slot &S) -> std::vector<int> & {
    Slots.push_back(S);
    return Table.emplace_back(Exits.size(), -1);
  };
  for (size_t I = 0; I < Exits.size(); ++I)
    if (Table.empty() && !Returned[I].empty())
      for (unsigned C = 0; C < Returned[I].size(); ++C)
        Column({"return", nullptr, C, G[Returned[I][C]].W});
  for (size_t I = 0; I < Exits.size(); ++I)
    for (size_t C = 0; C < Returned[I].size(); ++C)
      Table[C][I] = Returned[I][C];
  for (size_t K = 0; K < Ways.size(); ++K) {
    if (!Ways[K].To)
      continue;
    for (const PHINode &P : Ways[K].To->phis()) {
      size_t First = Table.size();
      SmallVector<unsigned, 2> W;
      if (!widths(P.getType(), W)) {
        reject(typeReason(P.getType()), "phi after the region");
        return false;
      }
      for (unsigned C = 0; C < W.size(); ++C)
        Column({"phi", &P, C, W[C]});
      for (size_t I = 0; I < Exits.size(); ++I) {
        Nodes N;
        if (Exits[I].Goes != int(K))
          continue;
        if (!operand(P.getIncomingValueForBlock(Exits[I].From), Body, N))
          return false;
        for (size_t C = 0; C < N.size(); ++C)
          Table[First + C][I] = N[C];
      }
    }
  }
  for (const Instruction *V : Insts) {
    SmallVector<std::pair<const BasicBlock *, const Instruction *>, 4> Uses; // where it is still needed
    bool PanicOnly = true;
    for (const Use &U : V->uses()) {
      const auto *J = cast<Instruction>(U.getUser());
      const BasicBlock *At = J->getParent();
      if (auto *P = dyn_cast<PHINode>(J)) { // needed at the end of the block before
        At = P->getIncomingBlock(U);
        J = At->getTerminator();
      }
      if (inside(J))
        continue;
      Uses.push_back({At, J});
      PanicOnly &= Cold.contains(At);
    }
    if (Uses.empty())
      continue;
    Nodes N = Body.Map.lookup(V);
    SmallVector<size_t, 4> Where;
    for (size_t I = 0; I < Exits.size(); ++I) {
      const ExitEdge &X = Exits[I];
      if (X.Goes < 0 || !DT.dominates(V->getParent(), X.From))
        continue;
      if (any_of(Uses, [&](auto &U) {
            return Later[size_t(X.Goes)].contains(U.first) || (X.Stop && X.Stop->getParent() == U.first && !U.second->comesBefore(X.Stop));
          }))
        Where.push_back(I);
    }
    if (Where.empty())
      continue;
    for (unsigned C = 0; C < N.size(); ++C) {
      auto &Row = Column({"value", V, C, G[N[C]].W, PanicOnly});
      for (size_t I : Where)
        Row[I] = N[C];
    }
  }
  for (size_t I = 0; I < Exits.size(); ++I) {
    ExitEdge &X = Exits[I];
    if (X.Goes < 0)
      continue;
    X.Values.push_back(G.cst(32, uint64_t(X.Goes)));
    for (size_t K = 0; K < Slots.size(); ++K) {
      if (Table[K][I] < 0)
        X.Absent.push_back(int(K) + 1);
      X.Values.push_back(Table[K][I] < 0 ? undefined(Slots[K].W, false) : Table[K][I]);
    }
  }
  return true;
}

// The arguments of a segment, and what it hands over.
void Extractor::writeInputs(json::OStream &J) {
  J.attributeArray("args", [&] {
    for (auto &[V, C] : Inputs)
      J.object([&, V = V, C = C] {
        SmallVector<unsigned, 2> W;
        widths(V->getType(), W);
        bool Ptr = V->getType()->isPointerTy();
        J.attribute("w", int64_t(W[C]));
        J.attribute("ptr", Ptr);
        J.attribute("kind", valueKind(V));
        J.attribute("component", int64_t(C));
        if (auto *A = dyn_cast<Argument>(V))
          J.attribute("arg", int64_t(A->getArgNo()));
        place(J, "made_at", V);
        // A promise about a loaded value that is broken gives poison and not undefined behaviour, so it is only passed
        // on if poison is ruled out too.
        auto *I = dyn_cast<Instruction>(V);
        bool Holds = !I || I->hasMetadata(LLVMContext::MD_noundef);
        if (Ptr)
          pointerAttributes(J, V, Holds);
        else
          J.attribute("nonnull", false);
        if (W.size() == 1 && Holds)
          writeRange(J, V);
      });
  });
  J.attributeArray("continuations", [&] {
    for (const Way &W : Ways)
      J.object([&] {
        J.attribute("kind", W.To ? "edge" : W.Stop ? "stop" : "return");
        if (W.To) {
          J.attribute("to_block", BlockId.lookup(W.To));
          J.attribute("loop_header", LI.isLoopHeader(W.To));
        }
        if (W.Stop) {
          place(J, "before", W.Stop);
          J.attribute("opcode", W.Stop->getOpcodeName());
        }
      });
  });
  J.attributeArray("outputs", [&] {
    for (const Slot &S : Slots)
      J.object([&] {
        J.attribute("kind", S.Kind);
        J.attribute("w", int64_t(S.W));
        J.attribute("component", int64_t(S.Comp));
        if (!S.V)
          return;
        J.attribute("ptr", S.V->getType()->isPointerTy());
        place(J, "made_at", S.V);
        J.attribute("panic_only", S.PanicOnly);
      });
  });
}

} // namespace pare
