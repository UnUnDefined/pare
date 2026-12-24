// shared.cpp - what the regions of a function, or of a module, have in common, and constant tables.

#include "contract_internal.h"

#include "llvm/Demangle/Demangle.h"
#include "llvm/Support/SwapByteOrder.h"

namespace pare {

FunctionInfo::FunctionInfo(const Function &F) : Target(targetInfo(F)) {
  BlockId.reserve(unsigned(F.size()));
  for (const BasicBlock &B : F)
    BlockId[&B] = int(BlockId.size());
  findCold(F, Cold);
  Json J(512);
  J.attribute("module", F.getParent()->getModuleIdentifier());
  J.attribute("function", F.getName());
  J.attribute("demangled", demangle(F.getName().str()));
  Names = J.text().str();
}

const BitVector &FunctionInfo::reach(const BasicBlock &B, bool Itself) {
  const Function &F = *B.getParent();
  const unsigned Blocks = F.getMaxBlockNumber();
  if (Next.empty()) { // the edges in one row: large functions ask for hundreds of sets
    From.resize(Blocks);
    After.resize(Blocks);
    Next.resize(Blocks);
    for (const BasicBlock &X : F) {
      Next[X.getNumber()].first = unsigned(Edges.size());
      for (const BasicBlock *S : successors(&X))
        Edges.push_back(S->getNumber());
      Next[X.getNumber()].second = unsigned(Edges.size());
    }
  }
  BitVector &Known = (Itself ? From : After)[B.getNumber()];
  if (!Known.empty())
    return Known;
  BitVector Seen(Blocks);
  SmallVector<unsigned, 64> Work;
  auto Leave = [&](unsigned X) {
    for (unsigned I = Next[X].first, E = Next[X].second; I != E; ++I)
      if (!Seen.test(Edges[I])) {
        Seen.set(Edges[I]);
        Work.push_back(Edges[I]);
      }
  };
  if (Itself)
    Seen.set(B.getNumber());
  Leave(B.getNumber());
  while (!Work.empty()) {
    const unsigned X = Work.pop_back_val();
    if (From[X].empty())
      Leave(X);
    else
      Seen |= From[X];
  }
  return Known = std::move(Seen);
}

// Returns false for undef, poison, padding we do not know, and relocated pointers.
bool constantBytes(const Constant *C, const DataLayout &DL, std::string &Out, uint64_t At, uint64_t End) {
  Type *T = C->getType();
  uint64_t Size = DL.getTypeStoreSize(T).getFixedValue();
  if (At + Size > End)
    return false;
  if (C->isNullValue()) {
    std::fill_n(Out.begin() + At, Size, '\0');
    return true;
  }
  auto PutInt = [&](const APInt &V) {
    if (V.getBitWidth() % 8)
      return false;
    for (uint64_t I = 0; I < Size; ++I)
      Out[At + I] = char(V.extractBitsAsZExtValue(8, unsigned(I * 8)));
    return true;
  };
  if (auto *CI = dyn_cast<ConstantInt>(C); CI && T->isIntegerTy())
    return PutInt(CI->getValue());
  if (auto *CF = dyn_cast<ConstantFP>(C); CF && T->isFloatingPointTy() && Size * 8 == T->getPrimitiveSizeInBits())
    return PutInt(CF->getValueAPF().bitcastToAPInt());
  if (auto *CD = dyn_cast<ConstantDataSequential>(C)) {
    uint64_t Step = DL.getTypeAllocSize(CD->getElementType()).getFixedValue();
    if (sys::IsLittleEndianHost && DL.isLittleEndian() && CD->getElementByteSize() == Step && CD->getRawDataValues().size() == Size) { // as it is in memory
      copy(CD->getRawDataValues(), Out.begin() + long(At));
      return true;
    }
    for (unsigned I = 0, E = CD->getNumElements(); I != E; ++I)
      if (!constantBytes(CD->getElementAsConstant(I), DL, Out, At + I * Step, End))
        return false;
    return true;
  }
  if (auto *CA = dyn_cast<ConstantArray>(C)) {
    uint64_t Step = DL.getTypeAllocSize(CA->getType()->getElementType()).getFixedValue();
    for (unsigned I = 0, E = CA->getNumOperands(); I != E; ++I)
      if (!constantBytes(CA->getOperand(I), DL, Out, At + I * Step, End))
        return false;
    return true;
  }
  if (auto *CS = dyn_cast<ConstantStruct>(C)) {
    const StructLayout *SL = DL.getStructLayout(CS->getType());
    uint64_t Covered = 0;
    for (unsigned I = 0, E = CS->getNumOperands(); I != E; ++I) {
      uint64_t Off = SL->getElementOffset(I).getFixedValue();
      if (Off != Covered) // padding has no defined value
        return false;
      if (!constantBytes(CS->getOperand(I), DL, Out, At + Off, End))
        return false;
      Covered = Off + DL.getTypeStoreSize(CS->getOperand(I)->getType()).getFixedValue();
    }
    return Covered == SL->getSizeInBytes().getFixedValue();
  }
  return false;
}

GlobalInfo Shared::describe(const GlobalValue *GV, const DataLayout &DL) {
  GlobalInfo Info;
  Info.G = GV;
  Info.Interposable = GV->isInterposable();
  Info.ThreadLocal = GV->isThreadLocal();
  if (auto *V = dyn_cast<GlobalVariable>(GV)) {
    Info.Variable = true;
    Info.Constant = V->isConstant();
    Info.ExternInit = V->isExternallyInitialized();
    Info.Definitive = V->hasDefinitiveInitializer();
    if (V->getValueType()->isSized())
      Info.Size = DL.getTypeAllocSize(V->getValueType()).getFixedValue();
    Info.Immutable = Info.Constant && Info.Definitive && !Info.ExternInit && !Info.Interposable && !Info.ThreadLocal;
    if (Info.Immutable && Info.Size && Info.Size <= (1u << 20)) {
      std::string B(Info.Size, '\0');
      uint64_t Store = DL.getTypeStoreSize(V->getValueType()).getFixedValue();
      if (Store == Info.Size && constantBytes(V->getInitializer(), DL, B, 0, Info.Size)) {
        Info.HasBytes = true;
        Info.Bytes = std::move(B);
      }
    }
  }
  Json J(512 + 2 * Info.Bytes.size());
  J.object([&] {
    J.attribute("name", GV->getName());
    J.attribute("variable", Info.Variable);
    J.attribute("global_mutable", Info.Variable && !Info.Constant);
    J.attribute("interposable", Info.Interposable);
    J.attribute("externally_initialized", Info.ExternInit);
    J.attribute("definitive_initializer", Info.Definitive);
    J.attribute("thread_local", Info.ThreadLocal);
    J.attribute("immutable", Info.Immutable);
    J.attribute("size", int64_t(Info.Size));
    if (Info.HasBytes) {
      J.key("bytes");
      J.hex(Info.Bytes);
    } else {
      J.attribute("bytes", nullptr);
    }
  });
  Info.Json = J.text().str();
  return Info;
}

} // namespace pare
