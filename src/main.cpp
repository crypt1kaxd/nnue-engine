#include "bitboard.hpp"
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
              << "  " << prog << " fen [fen]\n";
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

    print_usage(argv[0]);
    return 1;
}
