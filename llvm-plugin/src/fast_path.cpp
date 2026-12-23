// fast_path.cpp - the second contract of a region that some calls keep from having one: up to the first of them.

#include "contract_internal.h"

#include "llvm/ADT/PostOrderIterator.h"

namespace pare {

// Blocks that only skipped ones lead to are skipped too.
void Extractor::spread() {
  SmallVector<const BasicBlock *, 32> Order;
  if (L) {
    Order.append(rpo(L).begin(), rpo(L).end());
  } else {
    ReversePostOrderTraversal<const Function *> Rpo(&F);
    Order.append(Rpo.begin(), Rpo.end());
  }
  SmallPtrSet<const BasicBlock *, 32> Before;
  for (const BasicBlock *B : Order) {
    bool Any = false, All = true;
    for (const BasicBlock *P : predecessors(B))
      if (Before.contains(P)) { // an edge back says nothing about how B is reached first
        Any = true;
        All &= Skip.contains(P);
      }
    if (Any && All)
      Skip.insert(B);
    Before.insert(B);
  }
  UsesInner = true;
  for (const BasicBlock *B : Order)
    if (Skip.contains(B))
      Skipped.push_back(B);
}

// The fast path must come to an end of its own, and there must be a way off it.
bool Extractor::fallback() {
  for (const BasicBlock *B : Skipped)
    for (const Instruction &I : *B)
      account(&I, "fallback_path");
  if (Skip.empty() || any_of(Exits, [&](const ExitEdge &X) { return X.To && Skip.contains(X.To); }))
    return true;
  reject("no_fallback", "");
  return false;
}

// The part of the region that the contract does not describe, and how it is left for it.
// The region is only what happens until one of these exits is taken. There a call would come that has no
// contract, and nothing is said about what it does.
void Extractor::writeFallback(Json &J) {
  auto Each = [&](auto Get) {
    for (size_t I = 0; I < Exits.size(); ++I)
      if (Exits[I].To && Skip.contains(Exits[I].To))
        J.value(Get(int64_t(I)));
  };
  J.attributeArray("fallback_guard", [&] { Each([&](int64_t I) { return int64_t(Exits[size_t(I)].Cond); }); });
  J.attributeObject("fallback", [&] {
    J.attributeArray("exits", [&] { Each([](int64_t I) { return I; }); });
    reasons(J, "instead_of", Blockers);
  });
}

// If calls are all that keeps E from describing its region: the same region up to the first of them.
std::unique_ptr<Extractor> withoutCalls(const Extractor &E) {
  if (!E.Ctx || !E.OnlyCalls)
    return nullptr;
  auto Fast = std::make_unique<Extractor>(E.F, E.L, E.AM, E.LI, E.Children, E.Common, E.Ctx);
  Fast->Skip.insert(E.Blocked.begin(), E.Blocked.end());
  Fast->Blockers = E.Unaccounted;
  return Fast->run() ? std::move(Fast) : nullptr;
}

} // namespace pare
