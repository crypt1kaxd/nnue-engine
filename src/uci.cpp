#include "uci.hpp"

#include "eval.hpp"
#include "movegen.hpp"
#include "position.hpp"
#include "search.hpp"

#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace chess::uci {

namespace {

std::string format_score(int score) {
    if (score > MATE_BOUND) {
        int plies = MATE_SCORE - score;
        int moves = (plies + 1) / 2;
        return "mate " + std::to_string(moves);
    }
    if (score < -MATE_BOUND) {
        int plies = MATE_SCORE + score;
        int moves = -((plies + 1) / 2);
        return "mate " + std::to_string(moves);
    }
    return "cp " + std::to_string(score);
}

void print_info(const SearchInfo& info) {
    std::uint64_t nps = (info.elapsed_ms > 0)
        ? (info.nodes * 1000ULL) / info.elapsed_ms
        : info.nodes;

    std::cout << "info depth " << info.depth
              << " seldepth " << info.seldepth
              << " score " << format_score(info.score)
              << " nodes " << info.nodes
              << " nps " << nps
              << " time " << info.elapsed_ms
              << " hashfull " << info.hashfull;

    if (!info.pv.empty()) {
        std::cout << " pv";
        for (const Move& m : info.pv) {
            std::cout << ' ' << m.to_string();
        }
    }
    std::cout << '\n' << std::flush;
}

bool apply_uci_move(Position& pos, const std::string& move_str) {
    MoveList list;
    generate_legal(pos, list);
    for (const Move& m : list) {
        if (m.to_string() == move_str) {
            Undo undo;
            pos.make_move(m, undo);
            return true;
        }
    }
    return false;
}

void cmd_position(std::istringstream& iss, Position& pos, std::vector<std::uint64_t>& history) {
    std::string token;
    if (!(iss >> token)) return;

    Position next_pos;
    if (token == "startpos") {
        next_pos.set_fen(STARTPOS_FEN);
        iss >> token; // consume optional "moves"
    } else if (token == "fen") {
        std::string fen;
        while (iss >> token && token != "moves") {
            if (!fen.empty()) fen.push_back(' ');
            fen += token;
        }
        if (!next_pos.set_fen(fen)) {
            return;
        }
    } else {
        return;
    }

    pos = next_pos;
    history.clear();
    history.push_back(pos.hash());

    if (token == "moves") {
        while (iss >> token) {
            if (!apply_uci_move(pos, token)) {
                break;
            }
            history.push_back(pos.hash());
        }
    }
}

void cmd_setoption(std::istringstream& iss, Searcher& searcher) {
    std::string token, name, value;
    while (iss >> token) {
        if (token == "name") {
            name.clear();
            while (iss >> token && token != "value") {
                if (!name.empty()) name.push_back(' ');
                name += token;
            }
        }
        if (token == "value") {
            value.clear();
            while (iss >> token) {
                if (!value.empty()) value.push_back(' ');
                value += token;
            }
        }
    }

    if (name == "Hash" && !value.empty()) {
        try {
            std::size_t mb = static_cast<std::size_t>(std::stoul(value));
            searcher.resize_tt(mb);
        } catch (...) {
        }
    }
}

bool input_available() {
    if (std::cin.rdbuf()->in_avail() > 0) return true;
#ifdef _WIN32
    HANDLE h = GetStdHandle(STD_INPUT_HANDLE);
    if (h == INVALID_HANDLE_VALUE || h == nullptr) return false;
    DWORD type = GetFileType(h);
    if (type == FILE_TYPE_PIPE) {
        DWORD avail = 0;
        if (!PeekNamedPipe(h, nullptr, 0, nullptr, &avail, nullptr)) {
            return true; // Pipe closed / broken -> stop infinite search
        }
        return avail > 0;
    }
    if (type == FILE_TYPE_CHAR) {
        return WaitForSingleObject(h, 0) == WAIT_OBJECT_0;
    }
#endif
    return false;
}

void cmd_go(std::istringstream& iss,
            Position& pos,
            const std::vector<std::uint64_t>& history,
            Searcher& searcher,
            bool& quit_requested,
            std::vector<std::string>& pending_commands) {
    SearchLimits limits;
    bool has_limit = false;
    std::string token;

    while (iss >> token) {
        if (token == "depth" && (iss >> limits.depth)) {
            has_limit = true;
        } else if (token == "nodes" && (iss >> limits.nodes)) {
            has_limit = true;
        } else if (token == "movetime" && (iss >> limits.movetime)) {
            has_limit = true;
        } else if (token == "wtime" && (iss >> limits.time[WHITE])) {
            has_limit = true;
        } else if (token == "btime" && (iss >> limits.time[BLACK])) {
            has_limit = true;
        } else if (token == "winc") {
            iss >> limits.inc[WHITE];
        } else if (token == "binc") {
            iss >> limits.inc[BLACK];
        } else if (token == "movestogo") {
            iss >> limits.movestogo;
        } else if (token == "infinite") {
            limits.infinite = true;
            has_limit = true;
        }
    }

    if (!has_limit) {
        limits.infinite = true;
    }

    Searcher::PollStopCallback poll_stop;
    if (limits.infinite) {
        poll_stop = [&quit_requested, &pending_commands]() -> bool {
            if (!input_available()) return false;
            std::string line;
            if (!std::getline(std::cin, line)) {
                quit_requested = true;
                return true;
            }
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "stop") return true;
            if (line == "quit") {
                quit_requested = true;
                return true;
            }
            if (line == "isready") {
                std::cout << "readyok\n" << std::flush;
                return false;
            }
            if (!line.empty()) {
                pending_commands.push_back(line);
            }
            return false;
        };
    }

    SearchResult result = searcher.search(pos, history, limits, print_info, poll_stop);
    std::cout << "bestmove " << result.best_move.to_string() << '\n' << std::flush;
}

} // namespace

void loop() {
    init_eval();

    Position pos;
    pos.set_fen(STARTPOS_FEN);
    std::vector<std::uint64_t> history;
    history.push_back(pos.hash());

    Searcher searcher(64);
    bool quit_requested = false;
    std::vector<std::string> pending_commands;

    std::string line;
    while (!quit_requested) {
        if (!pending_commands.empty()) {
            line = pending_commands.front();
            pending_commands.erase(pending_commands.begin());
        } else if (!std::getline(std::cin, line)) {
            break;
        }

        if (!line.empty() && line.back() == '\r') line.pop_back();

        std::istringstream iss(line);
        std::string cmd;
        if (!(iss >> cmd)) continue;

        if (cmd == "uci") {
            std::cout << "id name ChessEngine\n"
                      << "id author Stage2\n"
                      << "option name Hash type spin default 64 min 1 max 1024\n"
                      << "uciok\n"
                      << std::flush;
        } else if (cmd == "isready") {
            std::cout << "readyok\n" << std::flush;
        } else if (cmd == "setoption") {
            cmd_setoption(iss, searcher);
        } else if (cmd == "ucinewgame") {
            searcher.new_game();
            pos.set_fen(STARTPOS_FEN);
            history.clear();
            history.push_back(pos.hash());
        } else if (cmd == "position") {
            cmd_position(iss, pos, history);
        } else if (cmd == "go") {
            cmd_go(iss, pos, history, searcher, quit_requested, pending_commands);
        } else if (cmd == "stop") {
            searcher.request_stop();
        } else if (cmd == "quit") {
            break;
        } else if (cmd == "d") {
            std::cout << pos.pretty() << std::flush;
        } else if (cmd == "eval") {
            std::cout << "eval: " << evaluate(pos) << " cp\n" << std::flush;
        }
    }
}

} // namespace chess::uci
