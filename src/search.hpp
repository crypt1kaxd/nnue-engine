#pragma once

#include "position.hpp"
#include "tt.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <vector>

namespace chess {

struct SearchLimits {
    int depth = -1;                  // > 0 to limit depth
    std::uint64_t nodes = 0;         // > 0 to limit nodes
    std::int64_t movetime = -1;      // >= 0 fixed time per move (ms)
    std::int64_t time[COLOR_NB] = {-1, -1}; // wtime, btime (ms)
    std::int64_t inc[COLOR_NB] = {0, 0};    // winc, binc (ms)
    int movestogo = 0;
    bool infinite = false;
};

struct SearchInfo {
    int depth = 0;
    int seldepth = 0;
    int score = 0;
    std::uint64_t nodes = 0;
    std::uint64_t elapsed_ms = 0;
    int hashfull = 0;
    std::vector<Move> pv;
};

struct SearchResult {
    Move best_move;
    int score = 0;
    int depth = 0;
    std::uint64_t nodes = 0;
    std::uint64_t elapsed_ms = 0;
    std::vector<Move> pv;
};

class Searcher {
public:
    using InfoCallback = std::function<void(const SearchInfo&)>;
    using PollStopCallback = std::function<bool()>;

    explicit Searcher(std::size_t tt_size_mb = 64);

    void clear_tt() { tt_.clear(); }
    void resize_tt(std::size_t size_mb) { tt_.resize(size_mb); }
    void new_game();

    void request_stop() { stopped_ = true; }

    SearchResult search(Position& pos,
                        const std::vector<std::uint64_t>& game_history,
                        const SearchLimits& limits,
                        const InfoCallback& on_info = nullptr,
                        const PollStopCallback& poll_stop = nullptr);

private:
    int negamax(Position& pos, int depth, int alpha, int beta, int ply, bool allow_null);
    int qsearch(Position& pos, int alpha, int beta, int ply);

    int score_move(const Position& pos, Move m, Move tt_move, int ply) const;
    int score_capture(const Position& pos, Move m) const;
    bool is_repetition(const Position& pos) const;
    void check_limits();
    std::uint64_t elapsed_ms() const;

    TranspositionTable tt_;

    // Search history / repetition detection
    std::vector<std::uint64_t> hash_history_;
    int rep_floor_ = 0;

    // Move ordering heuristics
    std::array<std::array<Move, 2>, MAX_PLY + 1> killers_{};
    std::array<std::array<std::array<int, SQ_NB>, SQ_NB>, COLOR_NB> history_{};

    // Triangular PV table
    std::array<std::array<Move, MAX_PLY + 1>, MAX_PLY + 1> pv_table_{};
    std::array<int, MAX_PLY + 1> pv_len_{};

    // Search control state
    SearchLimits limits_{};
    PollStopCallback poll_stop_{};
    std::chrono::steady_clock::time_point start_time_{};
    std::int64_t soft_limit_ms_ = -1;
    std::int64_t hard_limit_ms_ = -1;
    std::uint64_t nodes_ = 0;
    int seldepth_ = 0;
    int root_depth_ = 0;
    bool stopped_ = false;
};

} // namespace chess
