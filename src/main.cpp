#include "bitboard.hpp"
#include "datagen.hpp"
#include "movegen.hpp"
#include "position.hpp"
#include "uci.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

namespace {

using chess::MoveList;
using chess::Position;
using chess::Undo;

std::uint64_t perft(Position& pos, int depth) {
    if (depth == 0) return 1ULL;

    MoveList list;
    chess::generate_legal(pos, list);

    if (depth == 1) {
        return static_cast<std::uint64_t>(list.size());
    }

    std::uint64_t nodes = 0;
    for (const auto& m : list) {
        Undo undo;
        pos.make_move(m, undo);
        nodes += perft(pos, depth - 1);
        pos.unmake_move(m, undo);
    }
    return nodes;
}

std::uint64_t perft_verify(Position& pos, int depth, bool& ok) {
    if (pos.hash() != pos.compute_zobrist()) {
        std::cerr << "ERROR: Zobrist mismatch at FEN: " << pos.to_fen() << "\n";
        ok = false;
        return 0;
    }

    if (depth == 0) return 1ULL;

    MoveList list;
    chess::generate_legal(pos, list);

    std::uint64_t nodes = 0;
    const std::string fen_before = pos.to_fen();
    const std::uint64_t hash_before = pos.hash();

    for (const auto& m : list) {
        Undo undo;
        pos.make_move(m, undo);
        if (pos.hash() != pos.compute_zobrist()) {
            std::cerr << "ERROR: Incremental Zobrist mismatch after move " << m.to_string()
                      << " from FEN: " << fen_before << "\n";
            ok = false;
        }
        nodes += perft_verify(pos, depth - 1, ok);
        pos.unmake_move(m, undo);

        if (pos.hash() != hash_before || pos.to_fen() != fen_before) {
            std::cerr << "ERROR: State restore mismatch after unmake " << m.to_string()
                      << "\n  expected: " << fen_before
                      << "\n  got:      " << pos.to_fen() << "\n";
            ok = false;
        }
    }
    return nodes;
}

std::uint64_t perft_divide(Position& pos, int depth) {
    MoveList list;
    chess::generate_legal(pos, list);

    std::uint64_t total = 0;
    for (const auto& m : list) {
        std::uint64_t count = 1;
        if (depth > 1) {
            Undo undo;
            pos.make_move(m, undo);
            count = perft(pos, depth - 1);
            pos.unmake_move(m, undo);
        }
        std::cout << m.to_string() << ": " << count << "\n";
        total += count;
    }
    return total;
}

void print_usage(const char* prog) {
    std::cout << "Usage:\n"
              << "  " << prog << " [uci]\n"
              << "  " << prog << " perft <depth> [fen]\n"
              << "  " << prog << " perft --verify <depth> [fen]\n"
              << "  " << prog << " divide <depth> [fen]\n"
              << "  " << prog << " fen [fen]\n"
              << "  " << prog << " datagen games=<N> nodes=<N> seed=<N> out=<file> [threads=<N>] [random_plies=<N>]\n"
              << "  " << prog << " dump <file> <count>\n";
}

bool parse_u64(std::string_view s, std::uint64_t& out) {
    if (s.empty()) return false;
    std::uint64_t val = 0;
    for (char ch : s) {
        if (ch < '0' || ch > '9') return false;
        std::uint64_t digit = static_cast<std::uint64_t>(ch - '0');
        if (val > (UINT64_MAX - digit) / 10ULL) return false;
        val = val * 10ULL + digit;
    }
    out = val;
    return true;
}

bool parse_depth(const char* s, int& depth) {
    char* end = nullptr;
    long val = std::strtol(s, &end, 10);
    if (!s || *s == '\0' || (end && *end != '\0') || val < 0 || val > 12) {
        return false;
    }
    depth = static_cast<int>(val);
    return true;
}

} // namespace

int main(int argc, char* argv[]) {
    if (argc < 2) {
        chess::uci::loop();
        return 0;
    }

    std::string_view cmd = argv[1];
    if (cmd == "uci") {
        chess::uci::loop();
        return 0;
    }

    Position pos;

    if (cmd == "fen") {
        std::string_view fen = (argc >= 3) ? argv[2] : chess::STARTPOS_FEN;
        if (!pos.set_fen(fen)) {
            std::cerr << "Invalid FEN: " << fen << "\n";
            return 1;
        }
        std::cout << pos.pretty();
        return 0;
    }

    if (cmd == "perft" || cmd == "divide") {
        bool verify = false;
        int argi = 2;
        if (cmd == "perft" && argi < argc && std::string_view(argv[argi]) == "--verify") {
            verify = true;
            ++argi;
        }
        if (argi >= argc) {
            print_usage(argv[0]);
            return 1;
        }

        int depth = 0;
        if (!parse_depth(argv[argi], depth)) {
            std::cerr << "Invalid depth: " << argv[argi] << "\n";
            return 1;
        }
        ++argi;

        std::string_view fen = (argi < argc) ? argv[argi] : chess::STARTPOS_FEN;
        if (!pos.set_fen(fen)) {
            std::cerr << "Invalid FEN: " << fen << "\n";
            return 1;
        }

        auto t0 = std::chrono::steady_clock::now();
        bool ok = true;
        std::uint64_t nodes = 0;

        if (cmd == "divide") {
            nodes = (depth == 0) ? 1ULL : perft_divide(pos, depth);
            std::cout << "\n";
        } else if (verify) {
            nodes = perft_verify(pos, depth, ok);
        } else {
            nodes = perft(pos, depth);
        }

        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::uint64_t nps = (ms > 0.0)
            ? static_cast<std::uint64_t>(static_cast<double>(nodes) / (ms / 1000.0))
            : 0ULL;

        std::cout << "Nodes: " << nodes << "\n"
                  << "Time:  " << static_cast<std::uint64_t>(ms) << " ms\n"
                  << "NPS:   " << nps << "\n";

        if (verify) {
            std::cout << "Verify: " << (ok ? "PASS" : "FAIL") << "\n";
            return ok ? 0 : 1;
        }
        return 0;
    }

    if (cmd == "datagen") {
        chess::datagen::DatagenConfig cfg;
        bool has_games = false;
        bool has_nodes = false;
        bool has_seed = false;
        bool has_out = false;

        for (int i = 2; i < argc; ++i) {
            std::string_view arg = argv[i];
            std::size_t eq = arg.find('=');
            if (eq == std::string_view::npos) {
                std::cerr << "Invalid datagen argument (expected key=value): " << arg << "\n";
                return 1;
            }
            std::string_view key = arg.substr(0, eq);
            std::string_view val = arg.substr(eq + 1);

            if (key == "games") {
                if (!parse_u64(val, cfg.games)) {
                    std::cerr << "Invalid games value: " << val << "\n";
                    return 1;
                }
                has_games = true;
            } else if (key == "nodes") {
                if (!parse_u64(val, cfg.nodes)) {
                    std::cerr << "Invalid nodes value: " << val << "\n";
                    return 1;
                }
                has_nodes = true;
            } else if (key == "seed") {
                if (!parse_u64(val, cfg.seed)) {
                    std::cerr << "Invalid seed value: " << val << "\n";
                    return 1;
                }
                has_seed = true;
            } else if (key == "out") {
                cfg.out_path = std::string(val);
                has_out = !cfg.out_path.empty();
            } else if (key == "random_plies") {
                std::uint64_t rp = 0;
                if (!parse_u64(val, rp) || rp > 100) {
                    std::cerr << "Invalid random_plies value: " << val << "\n";
                    return 1;
                }
                cfg.random_plies = static_cast<int>(rp);
            } else if (key == "threads") {
                if (!parse_u64(val, cfg.threads) || cfg.threads == 0) {
                    std::cerr << "Invalid threads value (must be an integer >= 1): " << val << "\n";
                    return 1;
                }
            } else {
                std::cerr << "Unknown datagen argument: " << key << "\n";
                return 1;
            }
        }

        if (!has_games || !has_nodes || !has_seed || !has_out) {
            print_usage(argv[0]);
            return 1;
        }
        return chess::datagen::run_datagen(cfg);
    }

    if (cmd == "dump") {
        if (argc < 4) {
            print_usage(argv[0]);
            return 1;
        }
        std::uint64_t count = 0;
        if (!parse_u64(argv[3], count)) {
            std::cerr << "Invalid count: " << argv[3] << "\n";
            return 1;
        }
        return chess::datagen::run_dump(argv[2], count);
    }

    print_usage(argv[0]);
    return 1;
}
