#include "search.hpp"

#include "eval.hpp"
#include "movegen.hpp"

#include <algorithm>
#include <array>

namespace chess {

namespace {

constexpr int SCORE_TT_MOVE   = 100'000'000;
constexpr int SCORE_PROMO_CAP =  10'000'000;
constexpr int SCORE_CAPTURE   =   1'000'000;
constexpr int SCORE_PROMO_Q   =   1'050'000;
constexpr int SCORE_PROMO     =     900'000;
constexpr int SCORE_KILLER_1  =     800'000;
constexpr int SCORE_KILLER_2  =     700'000;
constexpr int MAX_HISTORY     =     500'000;

constexpr std::array<int, PIECE_TYPE_NB> MVV_LVA_VAL = { 1, 2, 3, 4, 5, 6 };

constexpr int DELTA_MARGIN = 200;

void update_history(int& entry, int depth) {
    int bonus = std::min(depth * depth * 16, 4096);
    entry += bonus - (entry * bonus) / MAX_HISTORY;
}

} // namespace

Searcher::Searcher(std::size_t tt_size_mb) : tt_(tt_size_mb) {
    init_eval();
    new_game();
}

void Searcher::new_game() {
    tt_.clear();
    for (auto& k : killers_) k.fill(Move{});
    for (auto& c : history_)
        for (auto& f : c)
            f.fill(0);
}

std::uint64_t Searcher::elapsed_ms() const {
    auto now = std::chrono::steady_clock::now();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time_).count());
}

void Searcher::check_limits() {
    if (stopped_) return;

    if (limits_.nodes > 0 && nodes_ >= limits_.nodes) {
        stopped_ = true;
        return;
    }

    if (hard_limit_ms_ >= 0 && static_cast<std::int64_t>(elapsed_ms()) >= hard_limit_ms_) {
        stopped_ = true;
        return;
    }

    if (poll_stop_ && poll_stop_()) {
        stopped_ = true;
    }
}

bool Searcher::is_repetition(const Position& pos) const {
    int len = static_cast<int>(hash_history_.size());
    if (len < 3) return false;

    int idx = len - 1;
    int hm_floor = idx - pos.halfmove_clock();
    int floor = std::max({0, rep_floor_, hm_floor});
    std::uint64_t key = pos.hash();

    for (int i = idx - 2; i >= floor; i -= 2) {
        if (hash_history_[static_cast<std::size_t>(i)] == key) {
            return true;
        }
    }
    return false;
}

int Searcher::score_capture(const Position& pos, Move m) const {
    PieceType victim = m.is_en_passant() ? PAWN : piece_type(pos.piece_on(m.to()));
    PieceType attacker = piece_type(pos.piece_on(m.from()));
    return MVV_LVA_VAL[victim] * 16 - MVV_LVA_VAL[attacker];
}

int Searcher::score_move(const Position& pos, Move m, Move tt_move, int ply) const {
    if (m == tt_move) return SCORE_TT_MOVE;

    if (m.is_promotion()) {
        int pval = static_cast<int>(m.promo_piece_type());
        if (m.is_capture()) {
            return SCORE_PROMO_CAP + pval * 100 + score_capture(pos, m);
        }
        return (m.promo_piece_type() == QUEEN ? SCORE_PROMO_Q : SCORE_PROMO) + pval;
    }

    if (m.is_capture()) {
        return SCORE_CAPTURE + score_capture(pos, m);
    }

    if (ply < MAX_PLY) {
        if (m == killers_[ply][0]) return SCORE_KILLER_1;
        if (m == killers_[ply][1]) return SCORE_KILLER_2;
    }

    return history_[pos.side_to_move()][m.from()][m.to()];
}

int Searcher::qsearch(Position& pos, int alpha, int beta, int ply) {
    ++nodes_;
    if ((nodes_ & 2047ULL) == 0) {
        check_limits();
    }
    if (stopped_) return 0;

    if (ply > seldepth_) seldepth_ = ply;

    if (ply >= MAX_PLY - 1) {
        return evaluate(pos);
    }

    bool in_check = pos.in_check(pos.side_to_move());
    int best_score = -INF;

    if (!in_check) {
        int stand_pat = evaluate(pos);
        if (stand_pat >= beta) {
            return stand_pat;
        }
        best_score = stand_pat;
        if (stand_pat > alpha) {
            alpha = stand_pat;
        }
    }

    MoveList all_moves;
    generate_legal(pos, all_moves);

    if (in_check && all_moves.empty()) {
        return -MATE_SCORE + ply;
    }

    // Filter moves: all evasions if in check, otherwise captures + queen promotions
    std::array<Move, MoveList::MAX_MOVES> moves{};
    std::array<int, MoveList::MAX_MOVES> scores{};
    int count = 0;

    for (const Move& m : all_moves) {
        if (!in_check) {
            bool is_qpromo = m.is_promotion() && m.promo_piece_type() == QUEEN;
            if (!m.is_capture() && !is_qpromo) {
                continue;
            }
            // Delta pruning for non-promotion captures
            if (m.is_capture() && !m.is_promotion()) {
                PieceType victim = m.is_en_passant() ? PAWN : piece_type(pos.piece_on(m.to()));
                if (best_score + piece_value(victim) + DELTA_MARGIN < alpha) {
                    continue;
                }
            }
        }
        moves[count] = m;
        scores[count] = m.is_capture() || m.is_promotion()
            ? score_move(pos, m, Move{}, ply)
            : 0;
        ++count;
    }

    for (int i = 0; i < count; ++i) {
        // Selection sort: pick best remaining move
        int best_idx = i;
        for (int j = i + 1; j < count; ++j) {
            if (scores[j] > scores[best_idx]) {
                best_idx = j;
            }
        }
        if (best_idx != i) {
            std::swap(moves[i], moves[best_idx]);
            std::swap(scores[i], scores[best_idx]);
        }

        Move m = moves[i];
        Undo undo;
        pos.make_move(m, undo);
        int score = -qsearch(pos, -beta, -alpha, ply + 1);
        pos.unmake_move(m, undo);

        if (stopped_) return 0;

        if (score > best_score) {
            best_score = score;
            if (score > alpha) {
                alpha = score;
                if (score >= beta) {
                    return score;
                }
            }
        }
    }

    return best_score;
}

int Searcher::negamax(Position& pos, int depth, int alpha, int beta, int ply, bool allow_null) {
    pv_len_[ply] = 0;

    if (ply > seldepth_) seldepth_ = ply;

    bool is_root = (ply == 0);
    bool is_pv = (beta - alpha > 1);
    bool in_check = pos.in_check(pos.side_to_move());

    if (!is_root) {
        // 50-move draw check (checkmate takes precedence)
        if (pos.halfmove_clock() >= 100) {
            if (!in_check) return 0;
            MoveList tmp;
            generate_legal(pos, tmp);
            return tmp.empty() ? (-MATE_SCORE + ply) : 0;
        }

        // Repetition draw check
        if (is_repetition(pos)) {
            return 0;
        }

        // Mate distance pruning
        alpha = std::max(alpha, -MATE_SCORE + ply);
        beta  = std::min(beta,   MATE_SCORE - ply - 1);
        if (alpha >= beta) {
            return alpha;
        }

        if (ply >= MAX_PLY - 1) {
            return evaluate(pos);
        }
    }

    // Check extension (capped to prevent runaway extension trees)
    if (in_check && ply < MAX_PLY - 2 && ply < root_depth_ * 2 + 6) {
        ++depth;
    }

    if (depth <= 0) {
        return qsearch(pos, alpha, beta, ply);
    }

    ++nodes_;
    if ((nodes_ & 2047ULL) == 0) {
        check_limits();
    }
    if (stopped_) return 0;

    int orig_alpha = alpha;

    // Transposition table probe
    TTEntry tt_entry{};
    Move tt_move{};
    if (tt_.probe(pos.hash(), tt_entry)) {
        tt_move = Move{};
        // Reconstruct Move from raw bits by matching in legal move list during scoring
        std::uint16_t raw = tt_entry.best_move;
        if (raw != 0) {
            tt_move = Move(
                static_cast<Square>(raw & 0x3FU),
                static_cast<Square>((raw >> 6) & 0x3FU),
                static_cast<MoveFlag>((raw >> 12) & 0xFU));
        }

        if (!is_root && !is_pv && tt_entry.depth >= depth) {
            int tt_score = score_from_tt(tt_entry.score, ply);
            TTBound b = tt_entry.bound();
            if (b == TT_EXACT) return tt_score;
            if (b == TT_LOWER && tt_score >= beta) return tt_score;
            if (b == TT_UPPER && tt_score <= alpha) return tt_score;
        }
    }

    // Null move pruning (with safeguards for zugzwang and mate scores)
    if (allow_null &&
        !is_root &&
        !is_pv &&
        !in_check &&
        depth >= 3 &&
        beta < MATE_BOUND &&
        alpha > -MATE_BOUND &&
        pos.has_non_pawn_material(pos.side_to_move()) &&
        evaluate(pos) >= beta) {
        int R = 2 + (depth >= 6 ? 1 : 0);
        int saved_floor = rep_floor_;
        Undo undo;
        pos.make_null_move(undo);
        hash_history_.push_back(pos.hash());
        rep_floor_ = static_cast<int>(hash_history_.size()) - 1;

        int null_score = -negamax(pos, depth - 1 - R, -beta, -beta + 1, ply + 1, false);

        hash_history_.pop_back();
        pos.unmake_null_move(undo);
        rep_floor_ = saved_floor;

        if (stopped_) return 0;

        if (null_score >= beta) {
            // Never return an unverified mate score from null move pruning
            return (null_score >= MATE_BOUND) ? beta : null_score;
        }
    }

    MoveList list;
    generate_legal(pos, list);

    if (list.empty()) {
        return in_check ? (-MATE_SCORE + ply) : 0;
    }

    // Score all legal moves
    std::array<Move, MoveList::MAX_MOVES> moves{};
    std::array<int, MoveList::MAX_MOVES> scores{};
    const int count = static_cast<int>(list.size());

    for (int i = 0; i < count; ++i) {
        moves[i] = list[i];
        scores[i] = score_move(pos, list[i], tt_move, ply);
    }

    Move best_move{};
    int best_score = -INF;
    const Color us = pos.side_to_move();

    for (int i = 0; i < count; ++i) {
        // Selection sort: pick highest-scoring move among [i, count)
        int best_idx = i;
        for (int j = i + 1; j < count; ++j) {
            if (scores[j] > scores[best_idx]) {
                best_idx = j;
            }
        }
        if (best_idx != i) {
            std::swap(moves[i], moves[best_idx]);
            std::swap(scores[i], scores[best_idx]);
        }

        Move m = moves[i];
        int move_score_hint = scores[i];
        bool is_tactical = m.is_capture() || m.is_promotion();

        Undo undo;
        pos.make_move(m, undo);
        bool gives_check = pos.in_check(pos.side_to_move());
        hash_history_.push_back(pos.hash());

        int score = 0;
        if (i == 0) {
            score = -negamax(pos, depth - 1, -beta, -alpha, ply + 1, true);
        } else {
            // Late move reductions (LMR) with safeguards
            int r = 0;
            if (depth >= 3 &&
                i >= 3 &&
                !in_check &&
                !gives_check &&
                !is_tactical &&
                move_score_hint < SCORE_KILLER_2 &&
                alpha > -MATE_BOUND &&
                beta < MATE_BOUND) {
                r = 1;
                if (i >= 10 && depth >= 6) ++r;
                if (!is_pv && i >= 6 && depth >= 4) ++r;
                r = std::min(r, depth - 2);
            }

            // Principal variation search (zero window first)
            score = -negamax(pos, depth - 1 - r, -alpha - 1, -alpha, ply + 1, true);

            if (r > 0 && score > alpha && !stopped_) {
                score = -negamax(pos, depth - 1, -alpha - 1, -alpha, ply + 1, true);
            }

            if (score > alpha && score < beta && !stopped_) {
                score = -negamax(pos, depth - 1, -beta, -alpha, ply + 1, true);
            }
        }

        hash_history_.pop_back();
        pos.unmake_move(m, undo);

        if (stopped_) return 0;

        if (score > best_score) {
            best_score = score;
            best_move = m;

            if (score > alpha) {
                alpha = score;

                // Update triangular PV table
                if (ply + 1 < MAX_PLY) {
                    pv_table_[ply][0] = m;
                    int child_len = pv_len_[ply + 1];
                    std::copy_n(pv_table_[ply + 1].begin(), child_len, pv_table_[ply].begin() + 1);
                    pv_len_[ply] = child_len + 1;
                }

                if (score >= beta) {
                    if (!is_tactical && ply < MAX_PLY) {
                        if (killers_[ply][0] != m) {
                            killers_[ply][1] = killers_[ply][0];
                            killers_[ply][0] = m;
                        }
                        update_history(history_[us][m.from()][m.to()], depth);
                    }
                    break;
                }
            }
        }
    }

    // Store result in transposition table
    TTBound bound = TT_EXACT;
    if (best_score >= beta) {
        bound = TT_LOWER;
    } else if (best_score <= orig_alpha) {
        bound = TT_UPPER;
    }
    tt_.store(pos.hash(), best_score, best_move, depth, bound, ply);

    return best_score;
}

SearchResult Searcher::search(Position& pos,
                              const std::vector<std::uint64_t>& game_history,
                              const SearchLimits& limits,
                              const InfoCallback& on_info,
                              const PollStopCallback& poll_stop) {
    limits_ = limits;
    poll_stop_ = poll_stop;
    start_time_ = std::chrono::steady_clock::now();
    nodes_ = 0;
    stopped_ = false;
    rep_floor_ = 0;

    // Prepare position hash history
    hash_history_ = game_history;
    if (hash_history_.empty() || hash_history_.back() != pos.hash()) {
        hash_history_.push_back(pos.hash());
    }

    // Age history table and clear killers for new search
    for (auto& k : killers_) k.fill(Move{});
    for (auto& c : history_)
        for (auto& f : c)
            for (int& h : f)
                h /= 2;

    tt_.new_search();

    // Compute time limits
    soft_limit_ms_ = -1;
    hard_limit_ms_ = -1;
    if (limits_.movetime >= 0) {
        std::int64_t mt = limits_.movetime;
        if (mt > 20) mt -= 5;
        soft_limit_ms_ = mt;
        hard_limit_ms_ = mt;
    } else if (!limits_.infinite && limits_.time[pos.side_to_move()] >= 0) {
        std::int64_t my_time = limits_.time[pos.side_to_move()];
        std::int64_t my_inc  = limits_.inc[pos.side_to_move()];
        std::int64_t reserve = (my_time > 100) ? 50 : my_time / 2;
        std::int64_t alloc = (limits_.movestogo > 0)
            ? my_time / (limits_.movestogo + 1) + (my_inc * 3) / 4
            : my_time / 25 + (my_inc * 3) / 4;
        alloc = std::clamp<std::int64_t>(alloc, 10, std::max<std::int64_t>(10, my_time - reserve));
        soft_limit_ms_ = std::max<std::int64_t>(10, (alloc * 65) / 100);
        hard_limit_ms_ = std::clamp<std::int64_t>(alloc * 2, 10, std::max<std::int64_t>(10, my_time - reserve));
    }

    int max_depth = (limits_.depth > 0) ? std::min(limits_.depth, MAX_PLY - 1) : (MAX_PLY - 1);

    SearchResult result;
    MoveList root_moves;
    generate_legal(pos, root_moves);
    if (root_moves.empty()) {
        result.elapsed_ms = elapsed_ms();
        return result;
    }
    result.best_move = root_moves[0];
    result.pv = {root_moves[0]};

    int prev_score = 0;

    // Iterative deepening
    for (int d = 1; d <= max_depth; ++d) {
        root_depth_ = d;
        seldepth_ = 0;

        int alpha = -INF;
        int beta = INF;
        int delta = 50;

        // Aspiration window for deeper searches
        if (d >= 5 && std::abs(prev_score) < MATE_BOUND) {
            alpha = std::max(-INF, prev_score - delta);
            beta  = std::min( INF, prev_score + delta);
        }

        int score = 0;
        while (true) {
            score = negamax(pos, d, alpha, beta, 0, true);
            if (stopped_) break;

            if (score <= alpha) {
                alpha = (delta >= 400) ? -INF : std::max(-INF, score - delta);
                delta *= 2;
            } else if (score >= beta) {
                beta = (delta >= 400) ? INF : std::min(INF, score + delta);
                delta *= 2;
            } else {
                break;
            }
        }

        if (stopped_) break;

        prev_score = score;
        result.depth = d;
        result.score = score;
        result.nodes = nodes_;
        result.elapsed_ms = elapsed_ms();

        if (pv_len_[0] > 0) {
            result.best_move = pv_table_[0][0];
            result.pv.assign(pv_table_[0].begin(), pv_table_[0].begin() + pv_len_[0]);
        }

        if (on_info) {
            SearchInfo info;
            info.depth = d;
            info.seldepth = seldepth_;
            info.score = score;
            info.nodes = nodes_;
            info.elapsed_ms = result.elapsed_ms;
            info.hashfull = tt_.hashfull();
            info.pv = result.pv;
            on_info(info);
        }

        // Stop starting a new iteration if soft time limit is reached
        if (soft_limit_ms_ >= 0 && static_cast<std::int64_t>(result.elapsed_ms) >= soft_limit_ms_) {
            break;
        }
    }

    result.nodes = nodes_;
    result.elapsed_ms = elapsed_ms();
    return result;
}

} // namespace chess
