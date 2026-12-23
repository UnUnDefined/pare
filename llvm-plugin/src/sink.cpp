// sink.cpp - the output file: one append-only file per process, one JSON value per line, closed by a summary line.

#include "contract_internal.h"

#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include <fcntl.h>
#include <unistd.h>
#include <cstdlib>

namespace pare {

Sink::Sink() {
  if (const char *D = std::getenv("PARE_CONTRACT_OUT"))
    Dir = D;
  if (const char *M = std::getenv("PARE_CONTRACT_FUNCTION"))
    FunctionMode = StringRef(M) == "1";
  if (const char *M = std::getenv("PARE_CONTRACT_TEXT"))
    Text = StringRef(M) == "1";
  if (const char *M = std::getenv("PARE_CONTRACT_LOCS"))
    Locs = StringRef(M) == "1";
  if (const char *M = std::getenv("PARE_CONTRACT_CALLS"))
    Calls = StringRef(M) == "1";
  if (const char *M = std::getenv("PARE_CONTRACT_UNDEF"))
    Undef = StringRef(M) == "1";
  if (const char *M = std::getenv("PARE_CONTRACT_FLOAT"))
    Float = StringRef(M) == "1";
  if (const char *M = std::getenv("PARE_CONTRACT_BLOCKS"))
    Blocks = StringRef(M) == "1";
  if (const char *M = std::getenv("PARE_CONTRACT_BLOCKS_MIN"))
    if (StringRef(M).getAsInteger(10, BlockSize))
      BlockSize = MinBlock;
  if (const char *M = std::getenv("PARE_CONTRACT_ACYCLIC"))
    if (StringRef(M).getAsInteger(10, Acyclic))
      Acyclic = 0;
  if (const char *M = std::getenv("PARE_CONTRACT_HOT"); M && enabled()) {
    auto Names = MemoryBuffer::getFile(M, /*IsText=*/true);
    if (!Names) {
      errs() << "pare_contract: cannot read " << M << "\n";
      return;
    }
    SmallVector<StringRef, 0> Lines;
    (*Names)->getBuffer().split(Lines, '\n', -1, /*KeepEmpty=*/false);
    for (StringRef L : Lines)
      Hot.insert(L.trim());
  }
}

void Sink::flushLocked() {
  if (Fd < 0) {
    timespec T;
    clock_gettime(CLOCK_REALTIME, &T);
    std::string Path = Dir + "/contracts-" + std::to_string(::getpid()) + "-" +
                       std::to_string(uint64_t(T.tv_sec) * 1000000000u + uint64_t(T.tv_nsec)) + ".jsonl";
    Fd = ::open(Path.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0644);
    if (Fd < 0) {
      if (!WriteFailed)
        errs() << "pare_contract: cannot create " << Path << "\n";
      WriteFailed = true;
    }
  }
  const char *P = Buffer.data();
  size_t Left = Buffer.size();
  while (Fd >= 0 && Left) {
    ssize_t N = ::write(Fd, P, Left);
    if (N <= 0) {
      errs() << "pare_contract: write failed, contracts are incomplete\n";
      WriteFailed = true;
      break;
    }
    P += N;
    Left -= size_t(N);
  }
  Buffer.clear();
}

void Sink::line(StringRef S) {
  constexpr size_t Full = 1u << 20;
  std::lock_guard<std::mutex> G(Lock);
  if (Buffer.capacity() < Full)
    Buffer.reserve(Full + Full / 8);
  Buffer.append(S.data(), S.size());
  Buffer.push_back('\n');
  if (Buffer.size() > Full)
    flushLocked();
}

Sink::~Sink() {
  if (!enabled() || !Functions || WriteFailed) // without a summary line, readers refuse the file
    return;
  std::string S;
  raw_string_ostream OS(S);
  json::OStream J(OS);
  J.object([&] {
    J.attribute("schema", "pare.process_summary.v1");
    J.attribute("module", json::fixUTF8(Module));
    J.attribute("functions", int64_t(Functions));
    J.attribute("skipped_available_externally", int64_t(Skipped));
    J.attribute("functions_with_loops", int64_t(WithLoops));
    J.attribute("loops", int64_t(Loops));
    J.attribute("innermost", int64_t(Innermost));
    J.attribute("complete", int64_t(Complete));
    J.attribute("acyclic", int64_t(AcyclicSeen));
    J.attribute("acyclic_complete", int64_t(AcyclicComplete));
    if (Calls) {
      J.attribute("guarded", int64_t(Guarded));
      J.attribute("acyclic_guarded", int64_t(AcyclicGuarded));
      J.attribute("whole", int64_t(Whole)); // functions with loops, as one region
      J.attribute("whole_complete", int64_t(WholeComplete));
      J.attribute("whole_guarded", int64_t(WholeGuarded));
      J.attribute("on_demand", int64_t(OnDemand)); // written only because a caller refers to them
    }
    if (Blocks) {
      J.attribute("straight_blocks", int64_t(BlocksSeen));
      J.attribute("straight_blocks_complete", int64_t(BlocksComplete));
    }
  });
  line(S);
  std::lock_guard<std::mutex> G(Lock);
  flushLocked();
  if (Fd >= 0)
    ::close(Fd);
}

Sink &sink() {
  static Sink S;
  return S;
}

} // namespace pare
