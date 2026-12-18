#pragma once

#include "position.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace chess {

constexpr int INF = 32000;
constexpr int MATE_SCORE = 30000;
constexpr int MAX_PLY = 128;
constexpr int MATE_BOUND = MATE_SCORE - 256;

enum TTBound : std::uint8_t {
    TT_NONE  = 0,
    TT_EXACT = 1,
    TT_LOWER = 2, // beta cutoff (fail-high)
    TT_UPPER = 3  // alpha (fail-low)
};

struct TTEntry {
    std::uint64_t key = 0;
    std::int16_t score = 0;
    std::uint16_t best_move = 0;
    std::int8_t depth = -1;
    std::uint8_t flags = 0; // lower 2 bits: bound, upper 6 bits: age
    std::uint16_t padding = 0;

    TTBound bound() const { return static_cast<TTBound>(flags & 0x3U); }
    std::uint8_t age() const { return static_cast<std::uint8_t>(flags >> 2); }
};

static_assert(sizeof(TTEntry) == 16, "TTEntry should be 16 bytes");

inline int score_to_tt(int score, int ply) {
    if (score > MATE_BOUND) return score + ply;
    if (score < -MATE_BOUND) return score - ply;
    return score;
}

inline int score_from_tt(int score, int ply) {
    if (score > MATE_BOUND) return score - ply;
    if (score < -MATE_BOUND) return score + ply;
    return score;
}

class TranspositionTable {
public:
    explicit TranspositionTable(std::size_t size_mb = 64);

    void resize(std::size_t size_mb);
    void clear();
    void new_search() { age_ = static_cast<std::uint8_t>((age_ + 1) & 0x3FU); }

    bool probe(std::uint64_t key, TTEntry& out) const;
    void store(std::uint64_t key, int score, Move best_move, int depth, TTBound bound, int ply);

    int hashfull() const;

private:
    std::vector<TTEntry> table_;
    std::size_t mask_ = 0;
    std::uint8_t age_ = 0;
};

} // namespace chess
