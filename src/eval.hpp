#pragma once

#include "position.hpp"

namespace chess {

void init_eval();

// Returns static evaluation in centipawns from side-to-move perspective.
int evaluate(const Position& pos);

// Simple material value (centipawns) for move ordering and delta pruning.
int piece_value(PieceType pt);

} // namespace chess
