#pragma once

#include "position.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace chess::datagen {

// Compact 40-byte little-endian training record (no file header).
// See DATAGEN.md for the complete field-by-field specification.
struct DataRecord {
    std::uint8_t board[32]{};       // 64 squares packed as 4-bit nibbles (low=even, high=odd)
    std::uint8_t flags = 0;         // bit 0: side to move (0=W,1=B); bits 1..4: castling (KQkq)
    std::uint8_t ep_square = 64;    // 0..63 (A1..H8) or 64 (none)
    std::uint8_t halfmove_clock = 0;
    std::int8_t  result = 0;        // White's perspective: +1=W win, 0=draw, -1=B win
    std::int16_t score = 0;         // White's perspective, centipawns (LE)
    std::uint16_t fullmove_number = 1; // 1..65535 (LE)
};

static_assert(sizeof(DataRecord) == 40, "DataRecord must be exactly 40 bytes");

struct DatagenConfig {
    std::uint64_t games = 0;
    std::uint64_t nodes = 5000;
    std::uint64_t seed = 1;
    std::string out_path;
    int random_plies = 8;
    std::uint64_t threads = 1;
};

DataRecord encode_record(const Position& pos, int white_score, int white_result);
std::string decode_record_fen(const DataRecord& rec);

int run_datagen(const DatagenConfig& cfg);
int run_dump(const std::string& path, std::uint64_t count);

} // namespace chess::datagen
