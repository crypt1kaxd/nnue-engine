#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <string>
#include <string_view>

namespace chess {

using Bitboard = std::uint64_t;

enum Color : std::uint8_t {
    WHITE = 0,
    BLACK = 1,
    COLOR_NB = 2
};

constexpr Color operator~(Color c) {
    return static_cast<Color>(c ^ 1);
}

enum PieceType : std::uint8_t {
    PAWN = 0,
    KNIGHT = 1,
    BISHOP = 2,
    ROOK = 3,
    QUEEN = 4,
    KING = 5,
    PIECE_TYPE_NB = 6,
    NO_PIECE_TYPE = 7
};

enum Piece : std::uint8_t {
    W_PAWN = 0, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING,
    B_PAWN,     B_KNIGHT, B_BISHOP, B_ROOK, B_QUEEN, B_KING,
    PIECE_NB = 12,
    NO_PIECE = 12
};

constexpr Piece make_piece(Color c, PieceType pt) {
    return static_cast<Piece>(c * 6 + pt);
}

constexpr Color piece_color(Piece p) {
    return static_cast<Color>(p / 6);
}

constexpr PieceType piece_type(Piece p) {
    return static_cast<PieceType>(p % 6);
}

enum Square : std::uint8_t {
    A1 = 0, B1, C1, D1, E1, F1, G1, H1,
    A2,     B2, C2, D2, E2, F2, G2, H2,
    A3,     B3, C3, D3, E3, F3, G3, H3,
    A4,     B4, C4, D4, E4, F4, G4, H4,
    A5,     B5, C5, D5, E5, F5, G5, H5,
    A6,     B6, C6, D6, E6, F6, G6, H6,
    A7,     B7, C7, D7, E7, F7, G7, H7,
    A8,     B8, C8, D8, E8, F8, G8, H8,
    SQ_NB = 64,
    NO_SQ = 64
};

constexpr int file_of(Square s) { return static_cast<int>(s) & 7; }
constexpr int rank_of(Square s) { return static_cast<int>(s) >> 3; }
constexpr Square make_square(int file, int rank) {
    return static_cast<Square>((rank << 3) | file);
}
constexpr Bitboard sq_bb(Square s) { return 1ULL << static_cast<unsigned>(s); }

inline int popcount(Bitboard b) { return std::popcount(b); }
inline Square lsb(Bitboard b) { return static_cast<Square>(std::countr_zero(b)); }
inline Square pop_lsb(Bitboard& b) {
    Square s = lsb(b);
    b &= b - 1;
    return s;
}

inline Bitboard bswap64(Bitboard x) {
#if defined(_MSC_VER)
    return _byteswap_uint64(x);
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap64(x);
#else
    return ((x & 0x00000000000000FFULL) << 56) |
           ((x & 0x000000000000FF00ULL) << 40) |
           ((x & 0x0000000000FF0000ULL) << 24) |
           ((x & 0x00000000FF000000ULL) <<  8) |
           ((x & 0x000000FF00000000ULL) >>  8) |
           ((x & 0x0000FF0000000000ULL) >> 24) |
           ((x & 0x00FF000000000000ULL) >> 40) |
           ((x & 0xFF00000000000000ULL) >> 56);
#endif
}

constexpr Bitboard FILE_A = 0x0101010101010101ULL;
constexpr Bitboard FILE_H = 0x8080808080808080ULL;
constexpr Bitboard RANK_1 = 0x00000000000000FFULL;
constexpr Bitboard RANK_2 = 0x000000000000FF00ULL;
constexpr Bitboard RANK_3 = 0x0000000000FF0000ULL;
constexpr Bitboard RANK_4 = 0x00000000FF000000ULL;
constexpr Bitboard RANK_5 = 0x000000FF00000000ULL;
constexpr Bitboard RANK_6 = 0x0000FF0000000000ULL;
constexpr Bitboard RANK_7 = 0x00FF000000000000ULL;
constexpr Bitboard RANK_8 = 0xFF00000000000000ULL;

extern std::array<Bitboard, SQ_NB> KNIGHT_ATTACKS;
extern std::array<Bitboard, SQ_NB> KING_ATTACKS;
extern std::array<std::array<Bitboard, SQ_NB>, COLOR_NB> PAWN_ATTACKS;

extern std::array<Bitboard, SQ_NB> FILE_MASK;
extern std::array<Bitboard, SQ_NB> DIAG_MASK;
extern std::array<Bitboard, SQ_NB> ANTI_DIAG_MASK;
extern std::array<std::array<std::uint8_t, 64>, 8> RANK_ATTACKS;

extern std::array<std::array<Bitboard, SQ_NB>, SQ_NB> BETWEEN_BB;
extern std::array<std::array<Bitboard, SQ_NB>, SQ_NB> LINE_BB;

void init_bitboards();

inline Bitboard line_attacks(Square sq, Bitboard occ, Bitboard mask) {
    Bitboard s = sq_bb(sq);
    Bitboard o = occ & mask;
    Bitboard forward = o - 2ULL * s;
    Bitboard reverse = bswap64(bswap64(o) - 2ULL * bswap64(s));
    return (forward ^ reverse) & mask;
}

inline Bitboard rank_attacks(Square sq, Bitboard occ) {
    int r = rank_of(sq);
    int f = file_of(sq);
    unsigned occ6 = static_cast<unsigned>((occ >> (r * 8 + 1)) & 63ULL);
    return static_cast<Bitboard>(RANK_ATTACKS[f][occ6]) << (r * 8);
}

inline Bitboard knight_attacks(Square sq) { return KNIGHT_ATTACKS[sq]; }
inline Bitboard king_attacks(Square sq) { return KING_ATTACKS[sq]; }
inline Bitboard pawn_attacks(Color c, Square sq) { return PAWN_ATTACKS[c][sq]; }

inline Bitboard bishop_attacks(Square sq, Bitboard occ) {
    return line_attacks(sq, occ, DIAG_MASK[sq])
         | line_attacks(sq, occ, ANTI_DIAG_MASK[sq]);
}

inline Bitboard rook_attacks(Square sq, Bitboard occ) {
    return rank_attacks(sq, occ)
         | line_attacks(sq, occ, FILE_MASK[sq]);
}

inline Bitboard queen_attacks(Square sq, Bitboard occ) {
    return bishop_attacks(sq, occ) | rook_attacks(sq, occ);
}

std::string square_to_string(Square s);
Square parse_square(std::string_view sv);
std::string bitboard_to_string(Bitboard b);

} // namespace chess
