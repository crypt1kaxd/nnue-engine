#include "datagen.hpp"

#include "bitboard.hpp"
#include "eval.hpp"
#include "movegen.hpp"
#include "search.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace chess::datagen {

namespace {

constexpr int MAX_GAME_PLIES = 400;
constexpr int SKIP_OPENING_SEARCHED_PLIES = 8;
constexpr int DIVERGE_SEARCHED_PLIES = 10;
constexpr int NOISE_WINDOW_CP = 30;
constexpr int NOISE_AMPLITUDE_CP = 20;

constexpr int RESIGN_SCORE_CP = 1000;
constexpr int RESIGN_CONSEC_PLIES = 4;

constexpr int DRAW_MIN_FULLMOVE = 40;
constexpr int DRAW_SCORE_CP = 5;
constexpr int DRAW_CONSEC_PLIES = 20;

constexpr std::uint64_t REPORT_EVERY_GAMES = 100;
constexpr std::size_t DATAGEN_TT_MB = 16;
constexpr std::size_t MERGE_BUFFER_BYTES = 1024ULL * 1024ULL;

// Deterministic 64-bit PRNG (SplitMix64) so identical seeds produce identical files.
struct Rng {
    std::uint64_t state;

    explicit Rng(std::uint64_t seed) : state(seed) {}

    std::uint64_t next() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    // Uniform integer in [0, bound) without modulo bias.
    std::uint64_t next_bound(std::uint64_t bound) {
        std::uint64_t threshold = (0ULL - bound) % bound;
        while (true) {
            std::uint64_t r = next();
            if (r >= threshold) return r % bound;
        }
    }

    // Uniform integer in [-amp, +amp].
    int next_signed(int amp) {
        return static_cast<int>(next_bound(static_cast<std::uint64_t>(2 * amp + 1))) - amp;
    }
};

std::uint64_t derive_thread_seed(std::uint64_t base_seed, std::size_t thread_idx, std::size_t num_threads) {
    // Preserve exact Stage 3 output when running single-threaded.
    if (num_threads == 1) {
        return base_seed;
    }
    std::uint64_t mixed = base_seed ^ ((static_cast<std::uint64_t>(thread_idx) + 1ULL) * 0x9E3779B97F4A7C15ULL);
    Rng mixer(mixed);
    return mixer.next();
}

char piece_to_char(Piece p) {
    constexpr std::string_view chars = "PNBRQKpnbrqk";
    return (p < PIECE_NB) ? chars[p] : '.';
}

bool is_threefold_repetition(const Position& pos, const std::vector<std::uint64_t>& history) {
    int len = static_cast<int>(history.size());
    if (len < 5) return false;

    int idx = len - 1;
    int floor = std::max(0, idx - pos.halfmove_clock());
    std::uint64_t key = pos.hash();
    int count = 1;

    for (int i = idx - 2; i >= floor; i -= 2) {
        if (history[static_cast<std::size_t>(i)] == key) {
            if (++count >= 3) return true;
        }
    }
    return false;
}

Move pick_divergent_move(Position& pos,
                         const std::vector<std::uint64_t>& history,
                         const MoveList& legal,
                         Searcher& searcher,
                         std::uint64_t nodes,
                         Move best_move,
                         int best_score,
                         Rng& rng) {
    // Do not deviate from forced mates or when only one move is legal.
    if (legal.size() <= 1 || std::abs(best_score) > MATE_BOUND) {
        return best_move;
    }

    // Evaluate each legal move with a shallow deterministic probe to find near-best options.
    SearchLimits probe_limits;
    probe_limits.depth = 2;
    probe_limits.nodes = std::max<std::uint64_t>(100ULL, nodes / 4ULL);

    Move chosen = best_move;
    int best_noisy = best_score + rng.next_signed(NOISE_AMPLITUDE_CP);

    std::vector<std::uint64_t> child_hist = history;
    child_hist.push_back(0); // placeholder for child hash

    for (const Move& m : legal) {
        if (m == best_move) continue;

        Undo undo;
        pos.make_move(m, undo);
        child_hist.back() = pos.hash();

        SearchResult res = searcher.search(pos, child_hist, probe_limits);
        // Negate child score back to current side-to-move perspective.
        int move_score = -res.score;

        pos.unmake_move(m, undo);

        if (std::abs(move_score) > MATE_BOUND) continue;
        if (move_score < best_score - NOISE_WINDOW_CP) continue;

        int noisy = move_score + rng.next_signed(NOISE_AMPLITUDE_CP);
        if (noisy > best_noisy) {
            best_noisy = noisy;
            chosen = m;
        }
    }

    return chosen;
}

void print_progress(std::uint64_t games_done,
                    std::uint64_t total_games,
                    std::uint64_t positions_saved,
                    std::uint64_t wins,
                    std::uint64_t draws,
                    std::uint64_t losses,
                    std::uint64_t total_plies,
                    double elapsed_sec) {
    double gps = (elapsed_sec > 0.0) ? (static_cast<double>(games_done) / elapsed_sec) : 0.0;
    double avg_len = (games_done > 0)
        ? (static_cast<double>(total_plies) / static_cast<double>(games_done))
        : 0.0;

    std::cout << "games " << games_done << "/" << total_games
              << " | positions " << positions_saved
              << " | " << std::fixed << std::setprecision(2) << gps << " games/s"
              << " | W/D/L " << wins << "/" << draws << "/" << losses
              << " | avg_len " << std::setprecision(1) << avg_len << " plies"
              << std::defaultfloat << "\n" << std::flush;
}

struct SharedProgress {
    std::atomic<std::uint64_t> games_done{0};
    std::atomic<std::uint64_t> positions_saved{0};
    std::atomic<std::uint64_t> wins{0};
    std::atomic<std::uint64_t> draws{0};
    std::atomic<std::uint64_t> losses{0};
    std::atomic<std::uint64_t> total_plies{0};
    std::atomic<std::size_t> workers_finished{0};
};

struct WorkerStats {
    std::uint64_t positions_saved = 0;
    std::uint64_t wins = 0;
    std::uint64_t draws = 0;
    std::uint64_t losses = 0;
    std::uint64_t total_plies = 0;
    bool ok = true;
    std::string error;
};

struct PendingSample {
    Position pos;
    int white_score;
};

void run_worker(std::uint64_t games_to_play,
                std::uint64_t nodes,
                std::uint64_t thread_seed,
                int random_plies,
                const std::string& shard_path,
                SharedProgress& progress,
                WorkerStats& stats) {
    struct FinishGuard {
        std::atomic<std::size_t>& count;
        ~FinishGuard() { count.fetch_add(1, std::memory_order_release); }
    } finish_guard{progress.workers_finished};

    std::ofstream out(shard_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        stats.ok = false;
        stats.error = "Failed to open shard file: " + shard_path;
        return;
    }

    // Each thread owns its own Position, Searcher, transposition table, and RNG.
    Searcher searcher(DATAGEN_TT_MB);
    Rng rng(thread_seed);

    std::vector<PendingSample> game_samples;
    std::vector<std::uint64_t> history;
    game_samples.reserve(MAX_GAME_PLIES);
    history.reserve(MAX_GAME_PLIES + 64);

    SearchLimits fixed_limits;
    fixed_limits.nodes = nodes;

    for (std::uint64_t g = 0; g < games_to_play; ++g) {
        Position pos;
        MoveList legal;

        // Play random_plies uniformly random legal moves; retry if game ends early.
        while (true) {
            pos.set_fen(STARTPOS_FEN);
            history.clear();
            history.push_back(pos.hash());

            bool ended_early = false;
            for (int rp = 0; rp < random_plies; ++rp) {
                generate_legal(pos, legal);
                if (legal.empty() || pos.halfmove_clock() >= 100 || is_threefold_repetition(pos, history)) {
                    ended_early = true;
                    break;
                }
                std::size_t idx = static_cast<std::size_t>(rng.next_bound(legal.size()));
                Undo undo;
                pos.make_move(legal[idx], undo);
                history.push_back(pos.hash());
            }

            if (!ended_early) {
                generate_legal(pos, legal);
                if (!legal.empty() && pos.halfmove_clock() < 100 && !is_threefold_repetition(pos, history)) {
                    break;
                }
            }
        }

        searcher.new_game();
        game_samples.clear();

        int game_result = 0; // +1 White win, 0 draw, -1 Black win
        int white_win_plies = 0;
        int black_win_plies = 0;
        int draw_plies = 0;
        int total_game_plies = random_plies;
        int searched_ply = 0;

        while (true) {
            generate_legal(pos, legal);
            bool in_check = pos.in_check(pos.side_to_move());

            // Check normal game terminations (checkmate takes precedence over 50-move).
            if (legal.empty()) {
                game_result = in_check
                    ? (pos.side_to_move() == WHITE ? -1 : 1)
                    : 0;
                break;
            }
            if (pos.halfmove_clock() >= 100 || is_threefold_repetition(pos, history)) {
                game_result = 0;
                break;
            }
            if (total_game_plies >= MAX_GAME_PLIES) {
                game_result = 0;
                break;
            }

            SearchResult sr = searcher.search(pos, history, fixed_limits);
            Move best_move = sr.best_move;
            int white_score = (pos.side_to_move() == WHITE) ? sr.score : -sr.score;

            // Record quiet positions after the opening skip window.
            if (searched_ply >= SKIP_OPENING_SEARCHED_PLIES &&
                !in_check &&
                !best_move.is_capture()) {
                game_samples.push_back(PendingSample{pos, white_score});
            }

            // Adjudication: resign if |score| > 1000cp for 4 consecutive plies.
            if (white_score > RESIGN_SCORE_CP) {
                ++white_win_plies;
                black_win_plies = 0;
                draw_plies = 0;
            } else if (white_score < -RESIGN_SCORE_CP) {
                ++black_win_plies;
                white_win_plies = 0;
                draw_plies = 0;
            } else {
                white_win_plies = 0;
                black_win_plies = 0;
            }

            if (white_win_plies >= RESIGN_CONSEC_PLIES) {
                game_result = 1;
                break;
            }
            if (black_win_plies >= RESIGN_CONSEC_PLIES) {
                game_result = -1;
                break;
            }

            // Adjudication: draw if |score| <= 5cp for 20 consecutive plies after move 40.
            if (pos.fullmove_number() >= DRAW_MIN_FULLMOVE && std::abs(white_score) <= DRAW_SCORE_CP) {
                if (++draw_plies >= DRAW_CONSEC_PLIES) {
                    game_result = 0;
                    break;
                }
            } else {
                draw_plies = 0;
            }

            // Add small score noise / near-best choice for the first 10 searched moves.
            Move move_to_play = best_move;
            if (searched_ply < DIVERGE_SEARCHED_PLIES) {
                move_to_play = pick_divergent_move(
                    pos, history, legal, searcher, nodes, best_move, sr.score, rng);
            }

            Undo undo;
            pos.make_move(move_to_play, undo);
            history.push_back(pos.hash());
            ++searched_ply;
            ++total_game_plies;
        }

        // Write all saved quiet samples from this game with the final game result.
        for (const PendingSample& s : game_samples) {
            DataRecord rec = encode_record(s.pos, s.white_score, game_result);
            out.write(reinterpret_cast<const char*>(&rec), sizeof(rec));
        }
        if (!out) {
            stats.ok = false;
            stats.error = "Write error while writing to shard: " + shard_path;
            return;
        }

        std::uint64_t saved = static_cast<std::uint64_t>(game_samples.size());
        std::uint64_t plies = static_cast<std::uint64_t>(total_game_plies);

        stats.positions_saved += saved;
        stats.total_plies += plies;
        if (game_result > 0) ++stats.wins;
        else if (game_result < 0) ++stats.losses;
        else ++stats.draws;

        progress.positions_saved.fetch_add(saved, std::memory_order_relaxed);
        progress.total_plies.fetch_add(plies, std::memory_order_relaxed);
        if (game_result > 0) progress.wins.fetch_add(1, std::memory_order_relaxed);
        else if (game_result < 0) progress.losses.fetch_add(1, std::memory_order_relaxed);
        else progress.draws.fetch_add(1, std::memory_order_relaxed);
        progress.games_done.fetch_add(1, std::memory_order_relaxed);
    }

    out.flush();
    if (!out) {
        stats.ok = false;
        stats.error = "Flush error on shard: " + shard_path;
    }
}

bool merge_shards(const std::string& out_path, const std::vector<std::string>& shard_paths) {
    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::cerr << "Failed to open output file for merge: " << out_path << "\n";
        return false;
    }

    std::vector<char> buffer(MERGE_BUFFER_BYTES);

    for (const std::string& shard : shard_paths) {
        std::ifstream in(shard, std::ios::binary);
        if (!in) {
            std::cerr << "Failed to open shard file for merge: " << shard << "\n";
            return false;
        }

        while (in) {
            in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
            std::streamsize got = in.gcount();
            if (got > 0) {
                out.write(buffer.data(), got);
                if (!out) {
                    std::cerr << "Write error while merging into: " << out_path << "\n";
                    return false;
                }
            }
        }
        if (in.bad()) {
            std::cerr << "Read error while merging shard: " << shard << "\n";
            return false;
        }
    }

    out.flush();
    if (!out) {
        std::cerr << "Flush error on merged output file: " << out_path << "\n";
        return false;
    }
    out.close();

    // Remove temporary shard files after successful merge.
    for (const std::string& shard : shard_paths) {
        std::error_code ec;
        std::filesystem::remove(shard, ec);
        if (ec) {
            std::cerr << "Warning: failed to remove shard " << shard << ": " << ec.message() << "\n";
        }
    }

    return true;
}

} // namespace

DataRecord encode_record(const Position& pos, int white_score, int white_result) {
    DataRecord rec{};

    for (int i = 0; i < 32; ++i) {
        std::uint8_t lo = static_cast<std::uint8_t>(pos.piece_on(static_cast<Square>(2 * i)));
        std::uint8_t hi = static_cast<std::uint8_t>(pos.piece_on(static_cast<Square>(2 * i + 1)));
        rec.board[i] = static_cast<std::uint8_t>((lo & 0x0FU) | ((hi & 0x0FU) << 4));
    }

    rec.flags = static_cast<std::uint8_t>(
        (static_cast<std::uint8_t>(pos.side_to_move()) & 0x01U) |
        ((pos.castling_rights() & 0x0FU) << 1));

    rec.ep_square = static_cast<std::uint8_t>(pos.ep_square());
    rec.halfmove_clock = static_cast<std::uint8_t>(std::clamp(pos.halfmove_clock(), 0, 255));
    rec.result = static_cast<std::int8_t>(std::clamp(white_result, -1, 1));
    rec.score = static_cast<std::int16_t>(std::clamp(white_score, -32767, 32767));
    rec.fullmove_number = static_cast<std::uint16_t>(std::clamp(pos.fullmove_number(), 1, 65535));

    return rec;
}

std::string decode_record_fen(const DataRecord& rec) {
    std::string out;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            int sq = (r << 3) | f;
            std::uint8_t byte = rec.board[sq >> 1];
            std::uint8_t nibble = (sq & 1) ? ((byte >> 4) & 0x0FU) : (byte & 0x0FU);
            Piece p = static_cast<Piece>(nibble);
            if (p >= PIECE_NB) {
                ++empty;
            } else {
                if (empty > 0) {
                    out.push_back(static_cast<char>('0' + empty));
                    empty = 0;
                }
                out.push_back(piece_to_char(p));
            }
        }
        if (empty > 0) {
            out.push_back(static_cast<char>('0' + empty));
        }
        if (r > 0) out.push_back('/');
    }

    out.push_back(' ');
    out.push_back((rec.flags & 0x01U) == 0 ? 'w' : 'b');
    out.push_back(' ');

    std::uint8_t castling = static_cast<std::uint8_t>((rec.flags >> 1) & 0x0FU);
    if (castling == 0) {
        out.push_back('-');
    } else {
        if (castling & WK_CASTLE) out.push_back('K');
        if (castling & WQ_CASTLE) out.push_back('Q');
        if (castling & BK_CASTLE) out.push_back('k');
        if (castling & BQ_CASTLE) out.push_back('q');
    }

    out.push_back(' ');
    out += (rec.ep_square < SQ_NB) ? square_to_string(static_cast<Square>(rec.ep_square)) : "-";
    out.push_back(' ');
    out += std::to_string(rec.halfmove_clock);
    out.push_back(' ');
    out += std::to_string(rec.fullmove_number);

    return out;
}

int run_datagen(const DatagenConfig& cfg) {
    if (cfg.games == 0 || cfg.nodes == 0 || cfg.out_path.empty() || cfg.random_plies < 0) {
        std::cerr << "Invalid datagen parameters.\n";
        return 1;
    }
    if (cfg.threads == 0) {
        std::cerr << "Invalid threads value: must be >= 1.\n";
        return 1;
    }

    // Initialize shared read-only lookup tables before spawning worker threads.
    init_bitboards();
    init_zobrist();
    init_eval();

    unsigned int hw_threads = std::thread::hardware_concurrency();
    std::size_t active_threads = static_cast<std::size_t>(std::min<std::uint64_t>(cfg.threads, cfg.games));

    std::cout << "datagen starting: games=" << cfg.games
              << " nodes=" << cfg.nodes
              << " seed=" << cfg.seed
              << " threads=" << active_threads;
    if (cfg.threads > cfg.games) {
        std::cout << " (clamped from " << cfg.threads << ")";
    }
    std::cout << " (hardware_concurrency=" << hw_threads << ")"
              << " random_plies=" << cfg.random_plies
              << " out=" << cfg.out_path << "\n" << std::flush;

    std::vector<std::string> shard_paths(active_threads);
    std::vector<WorkerStats> worker_stats(active_threads);
    std::vector<std::thread> workers;
    workers.reserve(active_threads);

    SharedProgress progress;
    auto t0 = std::chrono::steady_clock::now();

    std::uint64_t base_games = cfg.games / active_threads;
    std::uint64_t extra_games = cfg.games % active_threads;

    for (std::size_t i = 0; i < active_threads; ++i) {
        std::uint64_t my_games = base_games + (i < extra_games ? 1ULL : 0ULL);
        std::uint64_t my_seed = derive_thread_seed(cfg.seed, i, active_threads);
        shard_paths[i] = cfg.out_path + ".part" + std::to_string(i);

        workers.emplace_back(run_worker,
                             my_games,
                             cfg.nodes,
                             my_seed,
                             cfg.random_plies,
                             std::cref(shard_paths[i]),
                             std::ref(progress),
                             std::ref(worker_stats[i]));
    }

    // Monitor progress on main thread so workers only touch relaxed atomics.
    std::uint64_t next_report = REPORT_EVERY_GAMES;
    while (true) {
        std::uint64_t done = progress.games_done.load(std::memory_order_relaxed);
        if (done >= next_report && done < cfg.games) {
            auto now = std::chrono::steady_clock::now();
            double elapsed_sec = std::chrono::duration<double>(now - t0).count();
            print_progress(done,
                           cfg.games,
                           progress.positions_saved.load(std::memory_order_relaxed),
                           progress.wins.load(std::memory_order_relaxed),
                           progress.draws.load(std::memory_order_relaxed),
                           progress.losses.load(std::memory_order_relaxed),
                           progress.total_plies.load(std::memory_order_relaxed),
                           elapsed_sec);
            next_report = (done / REPORT_EVERY_GAMES + 1ULL) * REPORT_EVERY_GAMES;
        }
        if (done >= cfg.games ||
            progress.workers_finished.load(std::memory_order_acquire) >= active_threads) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    for (std::thread& t : workers) {
        t.join();
    }

    auto t1 = std::chrono::steady_clock::now();
    double elapsed_sec = std::chrono::duration<double>(t1 - t0).count();

    bool all_ok = true;
    std::uint64_t total_positions = 0;
    std::uint64_t total_wins = 0;
    std::uint64_t total_draws = 0;
    std::uint64_t total_losses = 0;
    std::uint64_t total_plies = 0;

    for (std::size_t i = 0; i < active_threads; ++i) {
        if (!worker_stats[i].ok) {
            std::cerr << "Worker " << i << " error: " << worker_stats[i].error << "\n";
            all_ok = false;
        }
        total_positions += worker_stats[i].positions_saved;
        total_wins += worker_stats[i].wins;
        total_draws += worker_stats[i].draws;
        total_losses += worker_stats[i].losses;
        total_plies += worker_stats[i].total_plies;
    }

    if (!all_ok) {
        return 1;
    }

    print_progress(cfg.games, cfg.games, total_positions,
                   total_wins, total_draws, total_losses, total_plies, elapsed_sec);

    if (!merge_shards(cfg.out_path, shard_paths)) {
        return 1;
    }

    return 0;
}

int run_dump(const std::string& path, std::uint64_t count) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "Failed to open input file: " << path << "\n";
        return 1;
    }

    DataRecord rec{};
    std::uint64_t idx = 0;
    Position verify_pos;

    while (idx < count && in.read(reinterpret_cast<char*>(&rec), sizeof(rec))) {
        std::string fen = decode_record_fen(rec);
        bool valid = verify_pos.set_fen(fen);

        std::cout << "[" << idx << "] " << fen
                  << " | score=" << rec.score
                  << " | result=" << static_cast<int>(rec.result);
        if (!valid) {
            std::cout << " | INVALID_FEN";
        }
        std::cout << "\n";
        ++idx;
    }

    std::cout << "Dumped " << idx << " record(s) from " << path << "\n";
    return 0;
}

} // namespace chess::datagen
