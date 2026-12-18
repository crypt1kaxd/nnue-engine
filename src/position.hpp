#pragma once

#include "bitboard.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace chess {

enum MoveFlag : std::uint8_t {
    QUIET        = 0,
    DOUBLE_PUSH  = 1,
    KING_CASTLE  = 2,
    QUEEN_CASTLE = 3,
    CAPTURE      = 4,
    EP_CAPTURE   = 5,
    PROMO_N      = 8,
    PROMO_B      = 9,
    PROMO_R      = 10,
    PROMO_Q      = 11,
    PROMO_CAP_N  = 12,
    PROMO_CAP_B  = 13,
    PROMO_CAP_R  = 14,
    PROMO_CAP_Q  = 15
};

enum CastlingRight : std::uint8_t {
    NO_CASTLE = 0,
    WK_CASTLE = 1 << 0,
    WQ_CASTLE = 1 << 1,
    BK_CASTLE = 1 << 2,
    BQ_CASTLE = 1 << 3
};

class Move {
public:
    constexpr Move() : data_(0) {}
    constexpr Move(Square from, Square to, MoveFlag flag = QUIET)
        : data_(static_cast<std::uint16_t>(
              static_cast<unsigned>(from) |
              (static_cast<unsigned>(to) << 6) |
              (static_cast<unsigned>(flag) << 12))) {}

    constexpr Square from() const { return static_cast<Square>(data_ & 0x3FU); }
    constexpr Square to() const { return static_cast<Square>((data_ >> 6) & 0x3FU); }
    constexpr MoveFlag flag() const { return static_cast<MoveFlag>((data_ >> 12) & 0xFU); }

    constexpr bool is_null() const { return data_ == 0; }
    constexpr bool is_capture() const { return (flag() & 4U) != 0; }
    constexpr bool is_promotion() const { return (flag() & 8U) != 0; }
    constexpr bool is_en_passant() const { return flag() == EP_CAPTURE; }
    constexpr bool is_double_push() const { return flag() == DOUBLE_PUSH; }
    constexpr bool is_castle() const {
        return flag() == KING_CASTLE || flag() == QUEEN_CASTLE;
    }
    constexpr PieceType promo_piece_type() const {
        return static_cast<PieceType>(KNIGHT + (flag() & 3U));
    }

    constexpr std::uint16_t raw() const { return data_; }
    constexpr bool operator==(const Move& o) const { return data_ == o.data_; }
    constexpr bool operator!=(const Move& o) const { return data_ != o.data_; }

    std::string to_string() const;

private:
    std::uint16_t data_;
};

struct Undo {
    Piece captured = NO_PIECE;
    std::uint8_t castling = 0;
    Square ep_square = NO_SQ;
    int halfmove_clock = 0;
    int fullmove_number = 1;
    std::uint64_t hash = 0;
};

constexpr std::string_view STARTPOS_FEN =
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

void init_zobrist();

class Position {
public:
    Position();

    bool set_fen(std::string_view fen);
    std::string to_fen() const;
    std::string pretty() const;

    Bitboard pieces(Piece p) const { return pieces_[p]; }
    Bitboard pieces(Color c, PieceType pt) const { return pieces_[make_piece(c, pt)]; }
    Bitboard occupancy(Color c) const { return occ_color_[c]; }
    Bitboard occupancy() const { return occ_all_; }
    Piece piece_on(Square s) const { return mailbox_[s]; }

    Color side_to_move() const { return side_to_move_; }
    std::uint8_t castling_rights() const { return castling_; }
    Square ep_square() const { return ep_square_; }
    int halfmove_clock() const { return halfmove_clock_; }
    int fullmove_number() const { return fullmove_number_; }
    std::uint64_t hash() const { return hash_; }

    Square king_square(Color c) const { return lsb(pieces(c, KING)); }

    bool is_attacked(Square sq, Color by) const;
    bool is_attacked(Square sq, Color by, Bitboard occ) const;
    Bitboard attackers_to(Square sq, Color by, Bitboard occ) const;
    bool in_check(Color c) const { return is_attacked(king_square(c), ~c); }
    bool has_non_pawn_material(Color c) const;

    void make_move(Move m, Undo& undo);
    void unmake_move(Move m, const Undo& undo);
    void make_null_move(Undo& undo);
    void unmake_null_move(const Undo& undo);

    std::uint64_t compute_zobrist() const;

private:
    void clear();
    void put_piece(Piece p, Square s);
    void remove_piece(Piece p, Square s);

    std::array<Bitboard, PIECE_NB> pieces_{};
    std::array<Bitboard, COLOR_NB> occ_color_{};
    Bitboard occ_all_ = 0;
    std::array<Piece, SQ_NB> mailbox_{};

    Color side_to_move_ = WHITE;
    std::uint8_t castling_ = 0;
    Square ep_square_ = NO_SQ;
    int halfmove_clock_ = 0;
    int fullmove_number_ = 1;
    std::uint64_t hash_ = 0;
};

} // namespace chess
