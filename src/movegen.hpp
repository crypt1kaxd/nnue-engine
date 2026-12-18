#pragma once

#include "position.hpp"

#include <array>
#include <cstddef>

namespace chess {

class MoveList {
public:
    static constexpr std::size_t MAX_MOVES = 256;

    void clear() { count_ = 0; }
    void push(Move m) { moves_[count_++] = m; }

    std::size_t size() const { return count_; }
    bool empty() const { return count_ == 0; }

    Move operator[](std::size_t i) const { return moves_[i]; }
    const Move* begin() const { return moves_.data(); }
    const Move* end() const { return moves_.data() + count_; }

private:
    std::array<Move, MAX_MOVES> moves_{};
    std::size_t count_ = 0;
};

void generate_legal(const Position& pos, MoveList& list);

} // namespace chess
