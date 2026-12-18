#include "tt.hpp"

#include <algorithm>
#include <bit>

namespace chess {

TranspositionTable::TranspositionTable(std::size_t size_mb) {
    resize(size_mb);
}

void TranspositionTable::resize(std::size_t size_mb) {
    size_mb = std::clamp<std::size_t>(size_mb, 1, 1024);
    std::size_t bytes = size_mb * 1024ULL * 1024ULL;
    std::size_t entries = std::bit_floor(bytes / sizeof(TTEntry));
    if (entries < 1024) entries = 1024;
    table_.assign(entries, TTEntry{});
    mask_ = entries - 1;
    age_ = 0;
}

void TranspositionTable::clear() {
    std::fill(table_.begin(), table_.end(), TTEntry{});
    age_ = 0;
}

bool TranspositionTable::probe(std::uint64_t key, TTEntry& out) const {
    const TTEntry& entry = table_[key & mask_];
    if (entry.key == key && entry.bound() != TT_NONE) {
        out = entry;
        return true;
    }
    return false;
}

void TranspositionTable::store(std::uint64_t key, int score, Move best_move,
                               int depth, TTBound bound, int ply) {
    TTEntry& entry = table_[key & mask_];
    bool same_key = (entry.key == key);
    bool empty = (entry.bound() == TT_NONE);
    bool old_age = (entry.age() != age_);

    if (empty || same_key || old_age || depth >= entry.depth || bound == TT_EXACT) {
        // Keep existing best move on same key if new move is null
        std::uint16_t move_raw = best_move.raw();
        if (same_key && move_raw == 0) {
            move_raw = entry.best_move;
        }
        // Avoid overwriting a deeper exact entry of the same key with a shallower non-exact entry
        if (same_key && !old_age && bound != TT_EXACT && entry.bound() == TT_EXACT && depth < entry.depth) {
            return;
        }
        entry.key = key;
        entry.score = static_cast<std::int16_t>(score_to_tt(score, ply));
        entry.best_move = move_raw;
        entry.depth = static_cast<std::int8_t>(std::clamp(depth, -128, 127));
        entry.flags = static_cast<std::uint8_t>((bound & 0x3U) | ((age_ & 0x3FU) << 2));
    }
}

int TranspositionTable::hashfull() const {
    std::size_t sample = std::min<std::size_t>(1000, table_.size());
    std::size_t used = 0;
    for (std::size_t i = 0; i < sample; ++i) {
        if (table_[i].bound() != TT_NONE && table_[i].age() == age_) {
            ++used;
        }
    }
    return static_cast<int>((used * 1000) / sample);
}

} // namespace chess
