#include "position.hpp"

#include <cctype>
#include <iomanip>
#include <sstream>
#include <vector>

namespace chess {

namespace {

std::array<std::array<std::uint64_t, SQ_NB>, PIECE_NB> ZOBRIST_PIECE{};
std::array<std::uint64_t, 16> ZOBRIST_CASTLING{};
std::array<std::uint64_t, 8> ZOBRIST_EP_FILE{};
std::uint64_t ZOBRIST_SIDE = 0;

constexpr std::array<std::uint8_t, SQ_NB> make_castle_mask() {
    std::array<std::uint8_t, SQ_NB> m{};
    m.fill(0x0FU);
    m[A1] &= static_cast<std::uint8_t>(~WQ_CASTLE);
    m[E1] &= static_cast<std::uint8_t>(~(WK_CASTLE | WQ_CASTLE));
    m[H1] &= static_cast<std::uint8_t>(~WK_CASTLE);
    m[A8] &= static_cast<std::uint8_t>(~BQ_CASTLE);
    m[E8] &= static_cast<std::uint8_t>(~(BK_CASTLE | BQ_CASTLE));
    m[H8] &= static_cast<std::uint8_t>(~BK_CASTLE);
    return m;
}

constexpr std::array<std::uint8_t, SQ_NB> CASTLE_MASK = make_castle_mask();

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

char piece_to_char(Piece p) {
    constexpr std::string_view chars = "PNBRQKpnbrqk";
    return (p < PIECE_NB) ? chars[p] : '.';
}

Piece char_to_piece(char ch) {
    switch (ch) {
        case 'P': return W_PAWN;
        case 'N': return W_KNIGHT;
        case 'B': return W_BISHOP;
        case 'R': return W_ROOK;
        case 'Q': return W_QUEEN;
        case 'K': return W_KING;
        case 'p': return B_PAWN;
        case 'n': return B_KNIGHT;
        case 'b': return B_BISHOP;
        case 'r': return B_ROOK;
        case 'q': return B_QUEEN;
        case 'k': return B_KING;
        default:  return NO_PIECE;
    }
}

char promo_char(PieceType pt) {
    switch (pt) {
        case KNIGHT: return 'n';
        case BISHOP: return 'b';
        case ROOK:   return 'r';
        case QUEEN:  return 'q';
        default:     return '?';
    }
}

} // namespace

void init_zobrist() {
    static bool initialized = false;
    if (initialized) return;
    initialized = true;

    std::uint64_t seed = 0xC0FFEE1234567890ULL;
    for (int p = 0; p < PIECE_NB; ++p) {
        for (int s = 0; s < SQ_NB; ++s) {
            ZOBRIST_PIECE[p][s] = splitmix64(seed);
        }
    }
    for (int c = 0; c < 16; ++c) {
        ZOBRIST_CASTLING[c] = splitmix64(seed);
    }
    for (int f = 0; f < 8; ++f) {
        ZOBRIST_EP_FILE[f] = splitmix64(seed);
    }
    ZOBRIST_SIDE = splitmix64(seed);
}

std::string Move::to_string() const {
    if (is_null()) return "0000";
    std::string out = square_to_string(from()) + square_to_string(to());
    if (is_promotion()) {
        out.push_back(promo_char(promo_piece_type()));
    }
    return out;
}

Position::Position() {
    init_bitboards();
    init_zobrist();
    clear();
}

void Position::clear() {
    pieces_.fill(0);
    occ_color_.fill(0);
    occ_all_ = 0;
    mailbox_.fill(NO_PIECE);
    side_to_move_ = WHITE;
    castling_ = 0;
    ep_square_ = NO_SQ;
    halfmove_clock_ = 0;
    fullmove_number_ = 1;
    hash_ = 0;
}

void Position::put_piece(Piece p, Square s) {
    Bitboard b = sq_bb(s);
    pieces_[p] |= b;
    occ_color_[piece_color(p)] |= b;
    occ_all_ |= b;
    mailbox_[s] = p;
}

void Position::remove_piece(Piece p, Square s) {
    Bitboard b = sq_bb(s);
    pieces_[p] ^= b;
    occ_color_[piece_color(p)] ^= b;
    occ_all_ ^= b;
    mailbox_[s] = NO_PIECE;
}

bool Position::set_fen(std::string_view fen) {
    std::istringstream iss{std::string(fen)};
    std::string placement, stm, castle, ep;
    if (!(iss >> placement >> stm >> castle >> ep)) {
        return false;
    }

    int halfmove = 0;
    int fullmove = 1;
    if (iss >> halfmove) {
        if (halfmove < 0) return false;
        if (iss >> fullmove) {
            if (fullmove < 1) return false;
        }
    }

    Position next;
    int r = 7;
    int f = 0;
    for (char ch : placement) {
        if (ch == '/') {
            if (f != 8 || r == 0) return false;
            --r;
            f = 0;
        } else if (ch >= '1' && ch <= '8') {
            f += ch - '0';
            if (f > 8) return false;
        } else {
            Piece p = char_to_piece(ch);
            if (p == NO_PIECE || f >= 8) return false;
            next.put_piece(p, make_square(f, r));
            ++f;
        }
    }
    if (r != 0 || f != 8) return false;

    if (popcount(next.pieces(W_KING)) != 1 || popcount(next.pieces(B_KING)) != 1) {
        return false;
    }

    if (stm == "w") next.side_to_move_ = WHITE;
    else if (stm == "b") next.side_to_move_ = BLACK;
    else return false;

    if (castle != "-") {
        for (char ch : castle) {
            switch (ch) {
                case 'K': next.castling_ |= WK_CASTLE; break;
                case 'Q': next.castling_ |= WQ_CASTLE; break;
                case 'k': next.castling_ |= BK_CASTLE; break;
                case 'q': next.castling_ |= BQ_CASTLE; break;
                default:  return false;
            }
        }
    }

    if (ep != "-") {
        Square s = parse_square(ep);
        if (s == NO_SQ) return false;
        int ep_rank = rank_of(s);
        if (ep_rank != 2 && ep_rank != 5) return false;
        next.ep_square_ = s;
    }

    next.halfmove_clock_ = halfmove;
    next.fullmove_number_ = fullmove;
    next.hash_ = next.compute_zobrist();

    *this = next;
    return true;
}

std::string Position::to_fen() const {
    std::string out;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            Piece p = mailbox_[make_square(f, r)];
            if (p == NO_PIECE) {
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
    out.push_back(side_to_move_ == WHITE ? 'w' : 'b');
    out.push_back(' ');

    if (castling_ == 0) {
        out.push_back('-');
    } else {
        if (castling_ & WK_CASTLE) out.push_back('K');
        if (castling_ & WQ_CASTLE) out.push_back('Q');
        if (castling_ & BK_CASTLE) out.push_back('k');
        if (castling_ & BQ_CASTLE) out.push_back('q');
    }

    out.push_back(' ');
    out += square_to_string(ep_square_);
    out.push_back(' ');
    out += std::to_string(halfmove_clock_);
    out.push_back(' ');
    out += std::to_string(fullmove_number_);
    return out;
}

std::string Position::pretty() const {
    std::ostringstream oss;
    oss << "\n  +---+---+---+---+---+---+---+---+\n";
    for (int r = 7; r >= 0; --r) {
        oss << (r + 1) << " |";
        for (int f = 0; f < 8; ++f) {
            Piece p = mailbox_[make_square(f, r)];
            oss << ' ' << (p == NO_PIECE ? ' ' : piece_to_char(p)) << " |";
        }
        oss << "\n  +---+---+---+---+---+---+---+---+\n";
    }
    oss << "    a   b   c   d   e   f   g   h\n\n";
    oss << "FEN: " << to_fen() << "\n";
    oss << "Key: 0x" << std::hex << std::setw(16) << std::setfill('0') << hash_ << std::dec << "\n";
    return oss.str();
}

std::uint64_t Position::compute_zobrist() const {
    std::uint64_t h = 0;
    for (int s = 0; s < SQ_NB; ++s) {
        Piece p = mailbox_[s];
        if (p != NO_PIECE) {
            h ^= ZOBRIST_PIECE[p][s];
        }
    }
    h ^= ZOBRIST_CASTLING[castling_];
    if (ep_square_ != NO_SQ) {
        h ^= ZOBRIST_EP_FILE[file_of(ep_square_)];
    }
    if (side_to_move_ == BLACK) {
        h ^= ZOBRIST_SIDE;
    }
    return h;
}

bool Position::is_attacked(Square sq, Color by) const {
    return is_attacked(sq, by, occ_all_);
}

bool Position::is_attacked(Square sq, Color by, Bitboard occ) const {
    if (pawn_attacks(~by, sq) & pieces(by, PAWN)) return true;
    if (knight_attacks(sq) & pieces(by, KNIGHT)) return true;
    if (king_attacks(sq) & pieces(by, KING)) return true;
    if (bishop_attacks(sq, occ) & (pieces(by, BISHOP) | pieces(by, QUEEN))) return true;
    if (rook_attacks(sq, occ) & (pieces(by, ROOK) | pieces(by, QUEEN))) return true;
    return false;
}

Bitboard Position::attackers_to(Square sq, Color by, Bitboard occ) const {
    return (pawn_attacks(~by, sq) & pieces(by, PAWN))
         | (knight_attacks(sq) & pieces(by, KNIGHT))
         | (king_attacks(sq) & pieces(by, KING))
         | (bishop_attacks(sq, occ) & (pieces(by, BISHOP) | pieces(by, QUEEN)))
         | (rook_attacks(sq, occ) & (pieces(by, ROOK) | pieces(by, QUEEN)));
}

void Position::make_move(Move m, Undo& undo) {
    undo.captured = NO_PIECE;
    undo.castling = castling_;
    undo.ep_square = ep_square_;
    undo.halfmove_clock = halfmove_clock_;
    undo.fullmove_number = fullmove_number_;
    undo.hash = hash_;

    Square from = m.from();
    Square to = m.to();
    MoveFlag flag = m.flag();
    Color us = side_to_move_;
    Color them = ~us;
    Piece moved = mailbox_[from];

    // Remove old ep and castling hash contributions
    if (ep_square_ != NO_SQ) {
        hash_ ^= ZOBRIST_EP_FILE[file_of(ep_square_)];
        ep_square_ = NO_SQ;
    }
    hash_ ^= ZOBRIST_CASTLING[castling_];

    // Remove moving piece from origin
    remove_piece(moved, from);
    hash_ ^= ZOBRIST_PIECE[moved][from];

    // Handle captures
    if (flag == EP_CAPTURE) {
        Square cap_sq = (us == WHITE) ? static_cast<Square>(to - 8) : static_cast<Square>(to + 8);
        Piece cap = make_piece(them, PAWN);
        undo.captured = cap;
        remove_piece(cap, cap_sq);
        hash_ ^= ZOBRIST_PIECE[cap][cap_sq];
    } else if (m.is_capture()) {
        Piece cap = mailbox_[to];
        undo.captured = cap;
        remove_piece(cap, to);
        hash_ ^= ZOBRIST_PIECE[cap][to];
    }

    // Place moved or promoted piece on destination
    Piece placed = m.is_promotion() ? make_piece(us, m.promo_piece_type()) : moved;
    put_piece(placed, to);
    hash_ ^= ZOBRIST_PIECE[placed][to];

    // Handle castling rook move
    if (flag == KING_CASTLE) {
        Square r_from = (us == WHITE) ? H1 : H8;
        Square r_to   = (us == WHITE) ? F1 : F8;
        Piece rook = make_piece(us, ROOK);
        remove_piece(rook, r_from);
        put_piece(rook, r_to);
        hash_ ^= ZOBRIST_PIECE[rook][r_from] ^ ZOBRIST_PIECE[rook][r_to];
    } else if (flag == QUEEN_CASTLE) {
        Square r_from = (us == WHITE) ? A1 : A8;
        Square r_to   = (us == WHITE) ? D1 : D8;
        Piece rook = make_piece(us, ROOK);
        remove_piece(rook, r_from);
        put_piece(rook, r_to);
        hash_ ^= ZOBRIST_PIECE[rook][r_from] ^ ZOBRIST_PIECE[rook][r_to];
    } else if (flag == DOUBLE_PUSH) {
        ep_square_ = (us == WHITE) ? static_cast<Square>(from + 8) : static_cast<Square>(from - 8);
        hash_ ^= ZOBRIST_EP_FILE[file_of(ep_square_)];
    }

    // Update castling rights
    castling_ &= CASTLE_MASK[from] & CASTLE_MASK[to];
    hash_ ^= ZOBRIST_CASTLING[castling_];

    // Update clocks
    if (piece_type(moved) == PAWN || m.is_capture()) {
        halfmove_clock_ = 0;
    } else {
        ++halfmove_clock_;
    }
    if (us == BLACK) {
        ++fullmove_number_;
    }

    // Switch side to move
    side_to_move_ = them;
    hash_ ^= ZOBRIST_SIDE;
}

void Position::unmake_move(Move m, const Undo& undo) {
    Square from = m.from();
    Square to = m.to();
    MoveFlag flag = m.flag();
    Color us = ~side_to_move_;
    Color them = side_to_move_;

    side_to_move_ = us;
    castling_ = undo.castling;
    ep_square_ = undo.ep_square;
    halfmove_clock_ = undo.halfmove_clock;
    fullmove_number_ = undo.fullmove_number;
    hash_ = undo.hash;

    Piece placed = mailbox_[to];
    remove_piece(placed, to);
    Piece original = m.is_promotion() ? make_piece(us, PAWN) : placed;
    put_piece(original, from);

    if (flag == EP_CAPTURE) {
        Square cap_sq = (us == WHITE) ? static_cast<Square>(to - 8) : static_cast<Square>(to + 8);
        put_piece(make_piece(them, PAWN), cap_sq);
    } else if (undo.captured != NO_PIECE) {
        put_piece(undo.captured, to);
    }

    if (flag == KING_CASTLE) {
        Square r_from = (us == WHITE) ? H1 : H8;
        Square r_to   = (us == WHITE) ? F1 : F8;
        Piece rook = make_piece(us, ROOK);
        remove_piece(rook, r_to);
        put_piece(rook, r_from);
    } else if (flag == QUEEN_CASTLE) {
        Square r_from = (us == WHITE) ? A1 : A8;
        Square r_to   = (us == WHITE) ? D1 : D8;
        Piece rook = make_piece(us, ROOK);
        remove_piece(rook, r_to);
        put_piece(rook, r_from);
    }
}

bool Position::has_non_pawn_material(Color c) const {
    return (pieces(c, KNIGHT) | pieces(c, BISHOP) | pieces(c, ROOK) | pieces(c, QUEEN)) != 0;
}

void Position::make_null_move(Undo& undo) {
    undo.captured = NO_PIECE;
    undo.castling = castling_;
    undo.ep_square = ep_square_;
    undo.halfmove_clock = halfmove_clock_;
    undo.fullmove_number = fullmove_number_;
    undo.hash = hash_;

    if (ep_square_ != NO_SQ) {
        hash_ ^= ZOBRIST_EP_FILE[file_of(ep_square_)];
        ep_square_ = NO_SQ;
    }
    ++halfmove_clock_;
    if (side_to_move_ == BLACK) {
        ++fullmove_number_;
    }
    side_to_move_ = ~side_to_move_;
    hash_ ^= ZOBRIST_SIDE;
}

void Position::unmake_null_move(const Undo& undo) {
    side_to_move_ = ~side_to_move_;
    castling_ = undo.castling;
    ep_square_ = undo.ep_square;
    halfmove_clock_ = undo.halfmove_clock;
    fullmove_number_ = undo.fullmove_number;
    hash_ = undo.hash;
}

} // namespace chess
