// evis_seq_byterun.h - Engine B: runs of bytes on which a loop only moves on, or copies them. Everything that does not depend on who found the run.
//
// Three recognizers of this engine find such runs, each by rules of its own that are not the same and stay where they are: `Turn` in evis_seq_lower.cpp
// (seq_scan), `Walk` and `Model` in evis_seq_parsers.cpp (seq_parser_run), `Probe` in evis_seq_subset_scan.cpp (seq_subset_scan). What they find is the
// same thing: a set of bytes, and by how much a turn on any of them moves every header phi. They write it down as a ByteRunSpec. From there on it is this
// file: classes of bytes and their tables, the kernels as text and as calls, turns that are copied in front, the test of the length, the way back to
// the kernel, and what becomes a function of its own.
//
// Only the .cpp files of this engine include it. The assembly itself is in evis_seq_kernels.inc, and nothing here changes a letter of it.
#ifndef EVIS_SEQ_BYTERUN_H
#define EVIS_SEQ_BYTERUN_H

#include "evis_seq.h"

#include <bitset>

namespace evis::seq::detail {

using ByteSet = std::bitset<256>;

// -- classes of bytes ---------------------------------------------------------------------------------------------------

// A text that turns the block in ymm0 into eax = the bytes that stop a run, one bit each, and ZF = there are none.
struct ClassRow {
  llvm::StringRef Name, Asm, Clobber; // Clobber: the vector registers that it changes
  unsigned Tables;                    // rows of 16 bytes that it wants, in both lanes of ymm3 and up
};

// The function or the text around a class: kScan, or kRun, which has its loop on a cache line. seq_scan has the first, and no proof for `nib` in it.
enum class SearchText : uint8_t { Scan, Run };

llvm::ArrayRef<ClassRow> byteClasses(SearchText T = SearchText::Run);                       // in the order of evis_seq_kernels.inc, `nib` last
const ClassRow *byteClass(llvm::StringRef Name, SearchText T = SearchText::Run);            // null if there is none
bool classSkips(const ClassRow &R, llvm::ArrayRef<std::string> Tables, unsigned Byte);      // as the kernel computes it
bool classFits(const ClassRow &R, llvm::ArrayRef<std::string> Tables);                      // so many rows, and what the text takes for granted is in them

// -- what a run is ------------------------------------------------------------------------------------------------------

enum class CopyMode : uint8_t { None, Copy1, Widen1to4 };
enum class ReenterMode : uint8_t { Never, Paid, Credit };           // Paid: after a run of at least `Long` bytes. Credit: see CreditRule
enum class EntryOrder : uint8_t { LengthFirst, PeelFirst, EveryTurn }; // LengthFirst with PeelTurns: the length, the copies, and what is left of the length
enum class Placement : uint8_t { Inline, KernelFar, RegionFar };    // RegionFar: all that stands behind the gate

// Whether it is worth while to come back to the gate, decided while the program runs. Between two visits the loop always makes `AgainTurns` turns of its own.
//
// If only the byte decides whether a turn can be skipped, a loop starts with a credit of `First` bytes. Each visit costs `Ask` of them and earns the bytes that it
// skipped, up to `Cap`. Once the credit is below zero the loop goes back to its original code for good, and pays nothing more: such a text is full of bytes that matter.
//
// If the state of the loop decides as well (AsksState), a visit that skipped nothing says little about the text: there may be no kernel for this state, and the next
// one has a thousand bytes to skip. So such a loop never gives up. A visit that skipped fewer than `Ask` bytes makes it wait, for one round of copies at first (1 turn
// for a single-block loop, 4 for a multi-block loop) and for twice as many rounds each time, and one that skipped enough makes it forget that. Then the visits that were
// for nothing are no more than the logarithm of the turns, and what a run loses in front of it is no more than what the loop has waited already. `First` and `Cap` say
// nothing there.
//
// Both only choose between two ways that do the same, so no proof is about them, and their numbers may wrap around.
struct CreditRule {
  int64_t First = 8, Ask = 8, Cap = 64;
};

struct ByteRunSpec {
  ByteSet Set; // nothing is known here about a turn on any other byte
  const ClassRow *Class = nullptr;
  llvm::SmallVector<std::string, 6> Tables;
  SearchText Text = SearchText::Run;
  Steps Moves; // every header phi, and what one turn on a byte of the set adds to it
  CopyMode Copy = CopyMode::None;
  bool AsksState = false; // whether a turn can be skipped depends on more than its byte: on a header phi, or on what is in memory
  bool GoesOn = false; // a byte that is not in the set may be followed by another turn. In a search it never is
  ReenterMode Reenter = ReenterMode::Never;
  CreditRule Credit;
  bool HasCredit = false; // the plan speaks of a credit, which is worth nothing in a loop that never goes on
  EntryOrder Entry = EntryOrder::LengthFirst;
  Placement Place = Placement::RegionFar;
  unsigned PeelTurns = 0, AgainTurns = 0; // turns as before in front of the gate, and on the way back to it: with Credit, and where a TurnGate stands
  int64_t MinTurns = 16;                  // that have to be left at the gate
  int64_t Alone = 48;                     // the same if nothing could be peeled, for a loop with a TurnGate
  int64_t Long = 16;
};

// Class, Tables and Set, from "class" and "tables" of an entry. False, and Why, if there is no such class or the rows do not fit it.
bool readClass(const LoweringEntry &E, ByteRunSpec &R, std::string &Why);

// Credit and HasCredit, from "first", "ask" and "cap" of an entry. If none of them is there the loop comes back as it did before there was a credit, if at
// all. False, and Why, if they make no sense.
bool readCredit(const LoweringEntry &E, ByteRunSpec &R, std::string &Why);

// -- kernels ------------------------------------------------------------------------------------------------------------

constexpr int64_t kCopyMin = 4;                // the kernels that copy want at least so many bytes
constexpr int64_t kCopyMax = int64_t(1) << 57; // no program can have read more in a row, and four times as much does not wrap. SPACE in proofs.py

// A register that a class wants to hold something. Known: the 16 bytes in both of its lanes, and then V may be null. Else V is a <32 x i8>.
struct TableRow {
  llvm::Value *V;
  std::string Known;
};
llvm::SmallVector<TableRow, 6> knownRows(llvm::ArrayRef<std::string> Tables);
llvm::Constant *inBothLanes(llvm::IRBuilder<> &B, llvm::StringRef Row);

// The proved texts as functions of their own. Around them is only what a call needs: rows that are known now come from behind the code, others in ymm0 and
// up, and all general registers but the result are given back.
std::string searchBody(SearchText T, const ClassRow &C, llvm::ArrayRef<TableRow> Rows);
std::string searchBodyWithRowsInMemory(const ClassRow &C); // i64 (ptr from, i64 turns, ptr rows), kScan, one row of 32 bytes for each register
std::string copyBody();
llvm::Function *widenKernel(llvm::Module &M); // void (ptr to, ptr from, i64 k): 8 to 32 bits, in LLVM IR

// Assembly in line that is marked as touching memory, so that nothing moves across it.
llvm::CallInst *emitAssembly(llvm::IRBuilder<> &B, llvm::StringRef Text, llvm::Type *Result, llvm::ArrayRef<llvm::Value *> Args, llvm::StringRef Constraints);
// k <= Turns, the number of bytes from From on that do not stop the run. Far: a call of searchBody, else the text in line.
llvm::CallInst *emitSearch(llvm::IRBuilder<> &B, SearchText T, const ClassRow &C, llvm::ArrayRef<TableRow> Rows, llvm::Value *From, llvm::Value *Turns, bool Far);
void emitCopy(llvm::IRBuilder<> &B, llvm::Value *To, llvm::Value *From, llvm::Value *Count, bool Far); // Count >= kCopyMin

// Tables of 256 entries that only the program knows. Do those at Base have the values that Want gives? Entries without one may be anything.
llvm::Value *emitTableHolds(llvm::IRBuilder<> &B, llvm::Value *Base, llvm::function_ref<std::optional<uint8_t>(unsigned)> Want);
// The first and the fifth row of class `full` for "stops", where a byte runs on if its entry is `Want` and it is not in `Never`.
std::pair<llvm::Value *, llvm::Value *> emitRowsOf(llvm::IRBuilder<> &B, llvm::Value *Table, llvm::Value *Want, const ByteSet &Never);

// -- where it stands ----------------------------------------------------------------------------------------------------

// Whether kernels stand in functions of their own: the function has several loops, which should stay close together. Asked before anything is changed.
bool keepsKernelsFar(const llvm::Function &F, const llvm::LoopInfo &LI);

// LLVM instructions in one turn, at most
uint64_t turnSize(const llvm::Loop &L);

// So many turns can be copied: what is asked for, or 0 if a turn is too long or may not be copied. Asked before anything is changed.
unsigned copies(const llvm::Loop &L, int64_t Turns);

// Moves blocks behind a gate into a function of their own. Whoever runs through the function around it on a short input should not pay for the
// vector registers, tables and saved registers of a kernel that it never reaches. `Blocks` are entered at the first one only and left for one block
// only. If LLVM cannot do it they stay where they are, and are as right there. `By` is for the message if the IR is broken.
void moveOut(llvm::Function &F, llvm::ArrayRef<llvm::BasicBlock *> Blocks, llvm::StringRef Suffix, llvm::StringRef By, bool Cold = true);

// -- the rewrites. The loop is marked as lowered by the caller, for he still has a LoopInfo that knows it -----------------

struct ByteRunSite {
  llvm::Loop &L;
  const llvm::DominatorTree &DT;
  const llvm::LoopInfo &LI;
  llvm::DebugLoc Where;
  const Counted &Turns;       // how many turns no counter ends
  const Lin &From;            // the address of the byte that the next turn reads
  const Lin *To = nullptr;    // where a turn copies it
  const Lin *Table = nullptr; // the loop asks these 256 entries, and the set is right if each of its bytes has `Entry` there
  uint8_t Entry = 0;
};

// One run in front of the loop, or of each of its turns: seq_scan and seq_subset_scan.
void emitByteRun(const ByteRunSpec &R, const ByteRunSite &S);

// One to four runs behind one gate that stands behind copies of the first turns: seq_parser_run. The front end knows what has to hold in front of a run, and what
// else a run does.
//   Enough(i, G, n)               in the block of the gate: whether run i has n turns left, as far as that can be told without a load
//   Emit(i, G, Fast, No, Far)     run i from Fast on. Whoever may not run goes to No and has changed nothing. Returns the last block, which has no
//                                 terminator yet, and the number of turns that are done there. Far: the kernels are to be called
struct RunEnd {
  llvm::BasicBlock *End;
  llvm::Value *Turns;
};
void emitGatedRuns(llvm::Function &F, llvm::Loop &L, const llvm::DominatorTree &DT, const llvm::LoopInfo &LI, const llvm::DebugLoc &Where, llvm::ArrayRef<ByteRunSpec> Runs,
                   llvm::function_ref<llvm::Value *(size_t, LoopGuard::TurnGate &, int64_t)> Enough,
                   llvm::function_ref<RunEnd(size_t, LoopGuard::TurnGate &, llvm::BasicBlock *, llvm::BasicBlock *, bool)> Emit);

} // namespace evis::seq::detail

#endif // EVIS_SEQ_BYTERUN_H
