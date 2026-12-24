// ir_lift.h - when a value may be undef or poison, for the two files that have to say so.

#pragma once

#include "contract_internal.h"

namespace pare {

// Written as "maybe_undef", and always next to "inbounds": no rule of a reader says when either holds on this operator, so
// all of them, old ones too, take the term for one that may have no value. See Extractor::evalInst on freeze.
constexpr unsigned MaybeUndef = 1u << 15;

// Is V never undef and never poison, whenever it is computed? What goes round in a loop is, if it starts that way and no step
// can spoil it. This is about LLVM's value and not about its term.
bool neverPoison(const Extractor &X, const Value *V);

} // namespace pare
