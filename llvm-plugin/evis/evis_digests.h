// evis_digests.h - what a plan has to name to be believed by this very plugin. FROZEN (Wave E.0).
//
// The first three are defined in a file of a few lines that build_evis.sh writes into target/evis/obj/gen/evis_digests.cpp. No other
// file gets a hash on its command line, so an edit of one engine compiles that engine and those few lines.
#ifndef EVIS_DIGESTS_H
#define EVIS_DIGESTS_H

#include <string>

namespace evis {

// digests.vec_source of a plan: the sources that decide what a vector block of Engine A does. 64 hex digits, the SHA-256 of one line
// "<name> <sha256 of the file>\n" for each of evis_vec.h, evis_vec.cpp, evis_vec_symbolic.cpp, evis_vec_pixel.cpp, evis_common.h and
// evis_loop_utils.cpp, in this order. A file that is missing has the word absent in place of its hash.
const char *evisVecSourceKey();

// digests.seq_kernels of a plan: the SHA-256 of the bytes of evis_seq_kernels.inc followed by "ir-2". The number after "ir-" stands for
// the kernels that are written in LLVM IR (hex, adler4, crc32c, crc_fold, rows, bits). The assembly is covered by its text, those are not:
// whoever changes what one of them computes has to raise SEQ_IR in build_evis.sh.
const char *evisSeqKernelDigest();

// Everything this library was built from: sources, flags, compiler and LLVM. The same text as in libevis.so.key.
const char *evisPluginBuildId();

// The "kernels" field of the plans that the old plugins read, for EVIS_LEGACY_ENV=1. Defined in evis_seq.cpp.
//   Lower:   sha256(kScan, then name ":" text of each of kClasses, then kMulAcc)
//   Parsers: sha256(kRun, kParserCopy, kClass_nib, "ir-1", then name ":" text of each of kClasses)
// There is none for pare_x86_ext: its plans name the hash of pare_x86_ext.cpp itself, which is not in this library. PlanLoader
// refuses them.
std::string legacySeqLowerDigest();
std::string legacySeqParsersDigest();

} // namespace evis

#endif // EVIS_DIGESTS_H
