// classify.cpp - which instructions cannot be modelled, decided from opcodes, types and Intrinsic::ID only, and the target.

#include "contract_internal.h"

#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsX86.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"

namespace pare {

const TargetInfo &targetInfo(const Function &F) {
  static std::mutex Lock;
  static StringMap<TargetInfo> Cache;
  std::string Cpu = F.getFnAttribute("target-cpu").getValueAsString().str();
  std::string Attr = F.getFnAttribute("target-features").getValueAsString().str();
  const Triple &T = F.getParent()->getTargetTriple();
  std::lock_guard<std::mutex> G(Lock);
  auto [It, New] = Cache.try_emplace(T.str() + "|" + Cpu + "|" + Attr);
  if (New) {
    It->second.Cpu = Cpu;
    It->second.Attr = Attr;
    std::string Err;
    if (const Target *Tgt = TargetRegistry::lookupTarget(T, Err)) {
      std::unique_ptr<MCSubtargetInfo> STI(Tgt->createMCSubtargetInfo(T, Cpu, Attr));
      if (STI)
        for (const SubtargetFeatureKV *KV : STI->getEnabledProcessorFeatures())
          It->second.Enabled.push_back(KV->key());
    }
    Json J(2048);
    J.object([&] {
      J.attribute("triple", T.str());
      J.attribute("cpu", Cpu);
      J.attribute("features_attribute", Attr);
      J.attributeArray("enabled", [&] {
        for (const std::string &S : It->second.Enabled)
          J.value(S);
      });
    });
    It->second.Json = J.text().str();
  }
  return It->second;
}

// half, float or double. The formats of other processors and x87 numbers are not described.
bool ieee(const Type *T) { return T->isHalfTy() || T->isFloatTy() || T->isDoubleTy(); }

// A fixed-width vector that is spread into its lanes. Scalable vectors, pointer lanes and anything wider than
// MaxLaneBits stay "vectorish" and are declined.
bool laneable(const Type *T) {
  auto *V = dyn_cast<FixedVectorType>(T);
  if (!V || !(V->getElementType()->isIntegerTy() || ieee(V->getElementType())))
    return false;
  return uint64_t(V->getNumElements()) * V->getElementType()->getPrimitiveSizeInBits().getFixedValue() <= MaxLaneBits;
}
bool vectorish(const Type *T) { return T->isVectorTy() && !laneable(T); }
bool tooWideForMemory(const Type *T) { return laneable(T) && T->getPrimitiveSizeInBits().getFixedValue() > MaxBits; }

// The operator that stands for a floating-point intrinsic with one exact result (up to the choice of a NaN, and of
// a zero where LLVM leaves that open), or null. log, exp, sin and pow have none: LLVM does not say how good they are.
const char *ieeeIntrinsic(Intrinsic::ID ID) {
  switch (ID) {
  case Intrinsic::fma: return "fma";
  case Intrinsic::fmuladd: return "fmuladd"; // rounded once or twice, as the code generator likes
  case Intrinsic::fabs: return "fabs";
  case Intrinsic::copysign: return "copysign";
  case Intrinsic::sqrt: return "sqrt";
  case Intrinsic::minnum: return "minnum";
  case Intrinsic::maxnum: return "maxnum";
  case Intrinsic::minimum: return "minimum";
  case Intrinsic::maximum: return "maximum";
  case Intrinsic::minimumnum: return "minimumnum";
  case Intrinsic::maximumnum: return "maximumnum";
  case Intrinsic::floor: return "ffloor";
  case Intrinsic::ceil: return "fceil";
  case Intrinsic::trunc: return "ftrunc";
  case Intrinsic::round: return "fround"; // half away from zero
  case Intrinsic::roundeven:
  case Intrinsic::rint:      // these two follow the rounding mode, which is to nearest even in all code that is
  case Intrinsic::nearbyint: // not marked strictfp. They differ in the exceptions they raise, which nobody can see.
    return "froundeven";
  case Intrinsic::fptosi_sat: return "fptosi_sat";
  case Intrinsic::fptoui_sat: return "fptoui_sat";
  case Intrinsic::vector_reduce_fadd: return "fadd";
  case Intrinsic::vector_reduce_fmul: return "fmul";
  case Intrinsic::vector_reduce_fmin: return "minnum";
  case Intrinsic::vector_reduce_fmax: return "maxnum";
  case Intrinsic::vector_reduce_fminimum: return "minimum";
  case Intrinsic::vector_reduce_fmaximum: return "maximum";
  case Intrinsic::x86_sse_max_ps:
  case Intrinsic::x86_sse2_max_pd:
  case Intrinsic::x86_avx_max_ps_256:
  case Intrinsic::x86_avx_max_pd_256: return "max"; // these are no operators of the contract but a comparison
  case Intrinsic::x86_sse_min_ps:                   // and a choice, see evalIeee
  case Intrinsic::x86_sse2_min_pd:
  case Intrinsic::x86_avx_min_ps_256:
  case Intrinsic::x86_avx_min_pd_256: return "min";
  default: return nullptr;
  }
}

// The operator of a floating-point instruction, or null.
const char *ieeeOpcode(unsigned Opcode) {
  switch (Opcode) {
  case Instruction::FNeg: return "fneg";
  case Instruction::FAdd: return "fadd";
  case Instruction::FSub: return "fsub";
  case Instruction::FMul: return "fmul";
  case Instruction::FDiv: return "fdiv";
  case Instruction::FRem: return "frem";
  case Instruction::FCmp: return "fcmp";
  case Instruction::FPToUI: return "fptoui";
  case Instruction::FPToSI: return "fptosi";
  case Instruction::UIToFP: return "uitofp";
  case Instruction::SIToFP: return "sitofp";
  case Instruction::FPTrunc: return "fptrunc";
  case Instruction::FPExt: return "fpext";
  default: return nullptr;
  }
}

// May the floating-point arithmetic of I be written as terms? Only between types that are described, and only where
// the processor is in the state LLVM assumes by default: rounding to nearest even, subnormal numbers as they are.
bool plainIeee(const Instruction &I) {
  if (!sink().Float)
    return false;
  const Function &F = *I.getFunction();
  auto Fits = [&](const Type *T) {
    if (T->isVectorTy() ? !laneable(T) : !(T->isIntegerTy() || ieee(T)))
      return false;
    const Type *E = T->getScalarType();
    return !ieee(E) || F.getDenormalMode(E->getFltSemantics()) == DenormalMode::getIEEE();
  };
  if (F.hasFnAttribute(Attribute::StrictFP) || !Fits(I.getType()))
    return false;
  auto *C = dyn_cast<CallBase>(&I);
  return all_of(C ? C->args() : I.operands(), [&](const Use &U) { return Fits(U->getType()); });
}

// Operations on whole vectors that are written out lane by lane, in the operators every reader knows. One entry here
// needs one in evalVector.
bool vectorIntrinsic(Intrinsic::ID ID) {
  switch (ID) {
  case Intrinsic::vector_reduce_add:
  case Intrinsic::vector_reduce_mul:
  case Intrinsic::vector_reduce_and:
  case Intrinsic::vector_reduce_or:
  case Intrinsic::vector_reduce_xor:
  case Intrinsic::vector_reduce_smax:
  case Intrinsic::vector_reduce_smin:
  case Intrinsic::vector_reduce_umax:
  case Intrinsic::vector_reduce_umin:
  case Intrinsic::x86_sse2_pmovmskb_128:
  case Intrinsic::x86_avx2_pmovmskb:
  case Intrinsic::x86_sse_movmsk_ps:
  case Intrinsic::x86_sse2_movmsk_pd:
  case Intrinsic::x86_avx_movmsk_ps_256:
  case Intrinsic::x86_avx_movmsk_pd_256:
  case Intrinsic::x86_ssse3_pshuf_b_128:
  case Intrinsic::x86_avx2_pshuf_b:
  case Intrinsic::x86_avx2_permd:
  case Intrinsic::x86_avx2_permps:
  case Intrinsic::x86_avx_vpermilvar_ps:
  case Intrinsic::x86_avx_vpermilvar_ps_256:
  case Intrinsic::x86_avx_vpermilvar_pd:
  case Intrinsic::x86_avx_vpermilvar_pd_256:
  case Intrinsic::x86_sse41_pblendvb:
  case Intrinsic::x86_avx2_pblendvb:
  case Intrinsic::x86_sse41_blendvps:
  case Intrinsic::x86_sse41_blendvpd:
  case Intrinsic::x86_avx_blendv_ps_256:
  case Intrinsic::x86_avx_blendv_pd_256:
  case Intrinsic::x86_pclmulqdq:
  case Intrinsic::x86_pclmulqdq_256:
  case Intrinsic::x86_sse2_psad_bw:
  case Intrinsic::x86_avx2_psad_bw:
  case Intrinsic::x86_ssse3_pmadd_ub_sw_128:
  case Intrinsic::x86_avx2_pmadd_ub_sw:
  case Intrinsic::x86_sse2_pmadd_wd:
  case Intrinsic::x86_avx2_pmadd_wd:
  case Intrinsic::x86_sse2_pmulh_w:
  case Intrinsic::x86_avx2_pmulh_w:
  case Intrinsic::x86_sse2_pmulhu_w:
  case Intrinsic::x86_avx2_pmulhu_w:
  case Intrinsic::x86_ssse3_pmul_hr_sw_128:
  case Intrinsic::x86_avx2_pmul_hr_sw:
  case Intrinsic::x86_sse2_pavg_b:
  case Intrinsic::x86_sse2_pavg_w:
  case Intrinsic::x86_avx2_pavg_b:
  case Intrinsic::x86_avx2_pavg_w:
  case Intrinsic::x86_sse2_packsswb_128:
  case Intrinsic::x86_sse2_packssdw_128:
  case Intrinsic::x86_avx2_packsswb:
  case Intrinsic::x86_avx2_packssdw:
  case Intrinsic::x86_sse2_packuswb_128:
  case Intrinsic::x86_sse41_packusdw:
  case Intrinsic::x86_avx2_packuswb:
  case Intrinsic::x86_avx2_packusdw:
  case Intrinsic::x86_ssse3_psign_b_128:
  case Intrinsic::x86_ssse3_psign_w_128:
  case Intrinsic::x86_ssse3_psign_d_128:
  case Intrinsic::x86_avx2_psign_b:
  case Intrinsic::x86_avx2_psign_w:
  case Intrinsic::x86_avx2_psign_d:
  case Intrinsic::x86_sse2_pslli_w:
  case Intrinsic::x86_sse2_pslli_d:
  case Intrinsic::x86_sse2_pslli_q:
  case Intrinsic::x86_avx2_pslli_w:
  case Intrinsic::x86_avx2_pslli_d:
  case Intrinsic::x86_avx2_pslli_q:
  case Intrinsic::x86_sse2_psrli_w:
  case Intrinsic::x86_sse2_psrli_d:
  case Intrinsic::x86_sse2_psrli_q:
  case Intrinsic::x86_avx2_psrli_w:
  case Intrinsic::x86_avx2_psrli_d:
  case Intrinsic::x86_avx2_psrli_q:
  case Intrinsic::x86_sse2_psrai_w:
  case Intrinsic::x86_sse2_psrai_d:
  case Intrinsic::x86_avx2_psrai_w:
  case Intrinsic::x86_avx2_psrai_d:
  case Intrinsic::x86_sse2_psll_w:
  case Intrinsic::x86_sse2_psll_d:
  case Intrinsic::x86_sse2_psll_q:
  case Intrinsic::x86_avx2_psll_w:
  case Intrinsic::x86_avx2_psll_d:
  case Intrinsic::x86_avx2_psll_q:
  case Intrinsic::x86_sse2_psrl_w:
  case Intrinsic::x86_sse2_psrl_d:
  case Intrinsic::x86_sse2_psrl_q:
  case Intrinsic::x86_avx2_psrl_w:
  case Intrinsic::x86_avx2_psrl_d:
  case Intrinsic::x86_avx2_psrl_q:
  case Intrinsic::x86_sse2_psra_w:
  case Intrinsic::x86_sse2_psra_d:
  case Intrinsic::x86_avx2_psra_w:
  case Intrinsic::x86_avx2_psra_d:
  case Intrinsic::x86_avx2_psllv_d:
  case Intrinsic::x86_avx2_psllv_d_256:
  case Intrinsic::x86_avx2_psllv_q:
  case Intrinsic::x86_avx2_psllv_q_256:
  case Intrinsic::x86_avx2_psrlv_d:
  case Intrinsic::x86_avx2_psrlv_d_256:
  case Intrinsic::x86_avx2_psrlv_q:
  case Intrinsic::x86_avx2_psrlv_q_256:
  case Intrinsic::x86_avx2_psrav_d:
  case Intrinsic::x86_avx2_psrav_d_256:
  case Intrinsic::x86_sse41_ptestz:
  case Intrinsic::x86_sse41_ptestc:
  case Intrinsic::x86_sse41_ptestnzc:
  case Intrinsic::x86_avx_ptestz_256:
  case Intrinsic::x86_avx_ptestc_256:
  case Intrinsic::x86_avx_ptestnzc_256:
    return true;
  default:
    return false;
  }
}
// The unaligned loads that _mm_lddqu_si128 and _mm256_lddqu_si256 turn into. Loads like any other.
bool vectorLoad(Intrinsic::ID ID) { return ID == Intrinsic::x86_sse3_ldu_dq || ID == Intrinsic::x86_avx_ldu_dq_256; }

// bcmp, memcmp and memchr of the C library. The name alone proves nothing: the module must only
// declare the function, with the right type, and the call must not be marked nobuiltin.
std::optional<LibFunc> memoryLibcall(const CallBase &C, const TargetLibraryInfo &TLI) {
  LibFunc LF;
  const Function *Callee = C.getCalledFunction();
  if (!Callee || !isa<CallInst>(C) || !Callee->isDeclaration() || !Callee->hasExternalLinkage() || C.isNoBuiltin() ||
      C.hasOperandBundles() || C.getCallingConv() != Callee->getCallingConv() ||
      C.getFunctionType() != Callee->getFunctionType() || !TLI.getLibFunc(C, LF) || !TLI.has(LF))
    return std::nullopt;
  if (LF == LibFunc_bcmp || LF == LibFunc_memcmp || LF == LibFunc_memchr)
    return LF;
  return std::nullopt;
}

// llvm.is.constant of a number that is already there. LLVM decides by the same test (LowerConstantIntrinsics), and a number
// stays one until then.
bool manifest(const CallBase &C) {
  auto *K = dyn_cast<Constant>(C.getArgOperand(0));
  return K && K->isManifestConstant();
}

Reason classifyCall(const CallBase &C, const TargetLibraryInfo &TLI) {
  if (C.isInlineAsm())
    return {"inline_asm", ""};
  const Function *Callee = C.getCalledFunction();
  if (!isa<CallInst>(C))
    return {"unsupported_call", (Twine("invoke ") + (Callee ? Callee->getName() : "<indirect>")).str()};
  if (!Callee)
    return {"unsupported_call", "<indirect>"};
  // getIntrinsicID() is NotIntrinsic for any ordinary function, whatever its name contains.
  Intrinsic::ID ID = Callee->getIntrinsicID();
  switch (ID) {
  case Intrinsic::not_intrinsic:
    if (memoryLibcall(C, TLI))
      return {};
    return {"unsupported_call", Callee->getName().str()};
  case Intrinsic::assume:
  case Intrinsic::lifetime_start:
  case Intrinsic::lifetime_end:
  case Intrinsic::experimental_noalias_scope_decl:
  case Intrinsic::dbg_declare:
  case Intrinsic::dbg_value:
  case Intrinsic::dbg_label:
  case Intrinsic::dbg_assign:
  case Intrinsic::donothing:
  case Intrinsic::prefetch:
  case Intrinsic::var_annotation:
    return {};
  case Intrinsic::umin:
  case Intrinsic::umax:
  case Intrinsic::smin:
  case Intrinsic::smax:
  case Intrinsic::abs:
  case Intrinsic::ctpop:
  case Intrinsic::ctlz:
  case Intrinsic::cttz:
  case Intrinsic::bswap:
  case Intrinsic::bitreverse:
  case Intrinsic::fshl:
  case Intrinsic::fshr:
  case Intrinsic::uadd_sat:
  case Intrinsic::usub_sat:
  case Intrinsic::sadd_sat:
  case Intrinsic::ssub_sat:
  case Intrinsic::ushl_sat:
  case Intrinsic::sshl_sat:
  case Intrinsic::uadd_with_overflow:
  case Intrinsic::usub_with_overflow:
  case Intrinsic::umul_with_overflow:
  case Intrinsic::sadd_with_overflow:
  case Intrinsic::ssub_with_overflow:
  case Intrinsic::smul_with_overflow:
  case Intrinsic::ucmp:
  case Intrinsic::scmp:
  case Intrinsic::expect:
  case Intrinsic::expect_with_probability:
  case Intrinsic::annotation:
    if (vectorish(C.getArgOperand(0)->getType()))
      return {"vector_op", Callee->getName().str()};
    return {};
  case Intrinsic::is_constant: // see evalCall: the answer is known, or an open bit
    if (manifest(C) || sink().Undef)
      return {};
    return {"unsupported_call", Callee->getName().str()};
  case Intrinsic::ptr_annotation:
  case Intrinsic::launder_invariant_group:
  case Intrinsic::strip_invariant_group:
    if (vectorish(C.getType()))
      return {"vector_op", Callee->getName().str()};
    return {};
  case Intrinsic::x86_sse42_crc32_32_8:
  case Intrinsic::x86_sse42_crc32_32_16:
  case Intrinsic::x86_sse42_crc32_32_32:
  case Intrinsic::x86_sse42_crc32_64_64:
  case Intrinsic::x86_addcarry_32:
  case Intrinsic::x86_addcarry_64:
  case Intrinsic::x86_subborrow_32:
  case Intrinsic::x86_subborrow_64:
    return {};
  case Intrinsic::memcpy:
  case Intrinsic::memcpy_inline:
  case Intrinsic::memmove:
  case Intrinsic::memset:
  case Intrinsic::memset_inline:
    if (cast<MemIntrinsic>(C).isVolatile())
      return {"volatile_mem", Callee->getName().str()};
    if (cast<MemIntrinsic>(C).getDestAddressSpace() ||
        (isa<MemTransferInst>(C) && cast<MemTransferInst>(C).getSourceAddressSpace()))
      return {"address_space", Callee->getName().str()};
    return {};
  default:
    break;
  }
  if (vectorIntrinsic(ID) && !vectorish(C.getType()) && none_of(C.args(), [](const Use &A) { return vectorish(A->getType()); }))
    return {};
  if (vectorLoad(ID) && C.getArgOperand(0)->getType()->getPointerAddressSpace() == 0)
    return {};
  if (ieeeIntrinsic(ID) && plainIeee(C))
    return {};
  for (const Value *A : C.args())
    if (A->getType()->isVectorTy())
      return {"vector_op", Callee->getName().str()};
  if (C.getType()->isVectorTy())
    return {"vector_op", Callee->getName().str()};
  if (C.getType()->isFPOrFPVectorTy())
    return {"float_op", Callee->getName().str()};
  return {"unsupported_call", Callee->getName().str()};
}

Reason classify(const Instruction &I, const TargetLibraryInfo &TLI) {
  switch (I.getOpcode()) {
  case Instruction::Fence:
  case Instruction::AtomicCmpXchg:
  case Instruction::AtomicRMW:
    return {"atomic_mem", I.getOpcodeName()};
  case Instruction::Invoke:
  case Instruction::CallBr:
  case Instruction::Call:
    return classifyCall(cast<CallBase>(I), TLI);
  case Instruction::IndirectBr:
    return {"indirect_branch", ""};
  case Instruction::LandingPad:
  case Instruction::CatchPad:
  case Instruction::CleanupPad:
  case Instruction::CatchSwitch:
  case Instruction::CatchRet:
  case Instruction::CleanupRet:
  case Instruction::Resume:
    return {"eh_pad", I.getOpcodeName()};
  case Instruction::Alloca:
    return {"alloca_in_loop", ""};
  case Instruction::VAArg:
    return {"unsupported_op", I.getOpcodeName()};
  case Instruction::ExtractElement:
    if (!isa<ConstantInt>(I.getOperand(1)) && tooWideForMemory(I.getOperand(0)->getType()))
      return {"vector_op", "extractelement with a variable index"};
    break;
  case Instruction::GetElementPtr:
  case Instruction::PtrToInt:
  case Instruction::PtrToAddr:
  case Instruction::IntToPtr:
    if (I.getType()->isVectorTy() || I.getOperand(0)->getType()->isVectorTy())
      return {"vector_op", I.getOpcodeName()};
    break;
  case Instruction::FNeg:
  case Instruction::FAdd:
  case Instruction::FSub:
  case Instruction::FMul:
  case Instruction::FDiv:
  case Instruction::FRem:
  case Instruction::FCmp:
  case Instruction::FPToUI:
  case Instruction::FPToSI:
  case Instruction::UIToFP:
  case Instruction::SIToFP:
  case Instruction::FPTrunc:
  case Instruction::FPExt:
    if (plainIeee(I))
      return {};
    if (I.getOperand(0)->getType()->isVectorTy())
      return {"vector_op", I.getOpcodeName()};
    return {"float_op", I.getOpcodeName()};
  case Instruction::Load:
    if (cast<LoadInst>(I).isAtomic())
      return {"atomic_mem", "load"};
    if (cast<LoadInst>(I).isVolatile())
      return {"volatile_mem", "load"};
    if (tooWideForMemory(I.getType()))
      return {"vector_op", "load"};
    break;
  case Instruction::Store:
    if (cast<StoreInst>(I).isAtomic())
      return {"atomic_mem", "store"};
    if (cast<StoreInst>(I).isVolatile())
      return {"volatile_mem", "store"};
    if (tooWideForMemory(I.getOperand(0)->getType()))
      return {"vector_op", "store"};
    break;
  default:
    break;
  }
  if (vectorish(I.getType()))
    return {"vector_op", I.getOpcodeName()};
  for (const Value *O : I.operands())
    if (vectorish(O->getType()))
      return {"vector_op", I.getOpcodeName()};
  return {};
}

} // namespace pare
