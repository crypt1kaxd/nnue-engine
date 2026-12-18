#include "movegen.hpp"

namespace chess {

namespace {

inline void emit_promotions(MoveList& list, Square from, Square to, bool is_capture) {
    if (is_capture) {
        list.push(Move(from, to, PROMO_CAP_Q));
        list.push(Move(from, to, PROMO_CAP_R));
        list.push(Move(from, to, PROMO_CAP_B));
        list.push(Move(from, to, PROMO_CAP_N));
    } else {
        list.push(Move(from, to, PROMO_Q));
        list.push(Move(from, to, PROMO_R));
        list.push(Move(from, to, PROMO_B));
        list.push(Move(from, to, PROMO_N));
    }
}

template <Color Us>
void generate_pawns(const Position& pos, MoveList& list, Square ksq,
                    Bitboard checkers, Bitboard pinned, Bitboard target_mask) {
    constexpr Color Them = ~Us;
    constexpr int Push = (Us == WHITE) ? 8 : -8;
    constexpr int CapLeft = (Us == WHITE) ? 7 : -9;
    constexpr int CapRight = (Us == WHITE) ? 9 : -7;
    constexpr Bitboard PromoRank = (Us == WHITE) ? RANK_7 : RANK_2;
    constexpr Bitboard StartRank = (Us == WHITE) ? RANK_2 : RANK_7;
    constexpr Bitboard NotFileA = ~FILE_A;
    constexpr Bitboard NotFileH = ~FILE_H;

    auto shift_push = [](Bitboard b) -> Bitboard {
        return (Us == WHITE) ? (b << 8) : (b >> 8);
    };
    auto shift_cap_left = [](Bitboard b) -> Bitboard {
        return (Us == WHITE) ? ((b & NotFileA) << 7) : ((b & NotFileA) >> 9);
    };
    auto shift_cap_right = [](Bitboard b) -> Bitboard {
        return (Us == WHITE) ? ((b & NotFileH) << 9) : ((b & NotFileH) >> 7);
    };

    auto pin_ok = [&](Square from, Square to) -> bool {
        return !(pinned & sq_bb(from)) || (LINE_BB[ksq][from] & sq_bb(to));
    };

    Bitboard pawns = pos.pieces(Us, PAWN);
    Bitboard occ_all = pos.occupancy();
    Bitboard occ_them = pos.occupancy(Them);
    Bitboard empty = ~occ_all;

    // Single pushes
    Bitboard single_all = shift_push(pawns) & empty;
    Bitboard single_promo = single_all & (Us == WHITE ? RANK_8 : RANK_1) & target_mask;
    Bitboard single_quiet = single_all & ~(Us == WHITE ? RANK_8 : RANK_1) & target_mask;

    // Double pushes (from StartRank, both intermediate and dest empty)
    Bitboard double_mask = shift_push(shift_push(pawns & StartRank) & empty) & empty & target_mask;

    while (single_quiet) {
        Square to = pop_lsb(single_quiet);
        Square from = static_cast<Square>(to - Push);
        if (pin_ok(from, to)) list.push(Move(from, to, QUIET));
    }

    while (single_promo) {
        Square to = pop_lsb(single_promo);
        Square from = static_cast<Square>(to - Push);
        if (pin_ok(from, to)) emit_promotions(list, from, to, false);
    }

    while (double_mask) {
        Square to = pop_lsb(double_mask);
        Square from = static_cast<Square>(to - 2 * Push);
        if (pin_ok(from, to)) list.push(Move(from, to, DOUBLE_PUSH));
    }

    // Captures
    Bitboard cap_left = shift_cap_left(pawns) & occ_them & target_mask;
    Bitboard cap_right = shift_cap_right(pawns) & occ_them & target_mask;

    while (cap_left) {
        Square to = pop_lsb(cap_left);
        Square from = static_cast<Square>(to - CapLeft);
        if (pin_ok(from, to)) {
            if (sq_bb(from) & PromoRank) emit_promotions(list, from, to, true);
            else list.push(Move(from, to, CAPTURE));
        }
    }

    while (cap_right) {
        Square to = pop_lsb(cap_right);
        Square from = static_cast<Square>(to - CapRight);
        if (pin_ok(from, to)) {
            if (sq_bb(from) & PromoRank) emit_promotions(list, from, to, true);
            else list.push(Move(from, to, CAPTURE));
        }
    }

    // En passant
    Square ep = pos.ep_square();
    if (ep != NO_SQ) {
        Bitboard ep_attackers = pawn_attacks(Them, ep) & pawns;
        Square ep_cap = static_cast<Square>(ep - Push);
        Bitboard diag_sliders = pos.pieces(Them, BISHOP) | pos.pieces(Them, QUEEN);
        Bitboard orth_sliders = pos.pieces(Them, ROOK) | pos.pieces(Them, QUEEN);

        while (ep_attackers) {
            Square from = pop_lsb(ep_attackers);
            Bitboard occ_after = (occ_all ^ sq_bb(from) ^ sq_bb(ep_cap)) | sq_bb(ep);
            bool ok = !(bishop_attacks(ksq, occ_after) & diag_sliders)
                   && !(rook_attacks(ksq, occ_after) & orth_sliders);
            if (ok && checkers) {
                Bitboard rem_pawns = pos.pieces(Them, PAWN) ^ sq_bb(ep_cap);
                ok = !(pawn_attacks(Us, ksq) & rem_pawns)
                  && !(knight_attacks(ksq) & pos.pieces(Them, KNIGHT));
            }
            if (ok) list.push(Move(from, ep, EP_CAPTURE));
        }
    }
}

template <Color Us>
void generate_castling(const Position& pos, MoveList& list) {
    constexpr Color Them = ~Us;
    Bitboard occ = pos.occupancy();
    std::uint8_t rights = pos.castling_rights();

    if constexpr (Us == WHITE) {
        if ((rights & WK_CASTLE) &&
            !(occ & (sq_bb(F1) | sq_bb(G1))) &&
            !pos.is_attacked(F1, Them) &&
            !pos.is_attacked(G1, Them)) {
            list.push(Move(E1, G1, KING_CASTLE));
        }
        if ((rights & WQ_CASTLE) &&
            !(occ & (sq_bb(B1) | sq_bb(C1) | sq_bb(D1))) &&
            !pos.is_attacked(D1, Them) &&
            !pos.is_attacked(C1, Them)) {
            list.push(Move(E1, C1, QUEEN_CASTLE));
        }
    } else {
        if ((rights & BK_CASTLE) &&
            !(occ & (sq_bb(F8) | sq_bb(G8))) &&
            !pos.is_attacked(F8, Them) &&
            !pos.is_attacked(G8, Them)) {
            list.push(Move(E8, G8, KING_CASTLE));
        }
        if ((rights & BQ_CASTLE) &&
            !(occ & (sq_bb(B8) | sq_bb(C8) | sq_bb(D8))) &&
            !pos.is_attacked(D8, Them) &&
            !pos.is_attacked(C8, Them)) {
            list.push(Move(E8, C8, QUEEN_CASTLE));
        }
    }
}

template <Color Us>
void generate_legal_impl(const Position& pos, MoveList& list) {
    constexpr Color Them = ~Us;
    list.clear();

    Square ksq = pos.king_square(Us);
    Bitboard occ_all = pos.occupancy();
    Bitboard occ_us = pos.occupancy(Us);
    Bitboard occ_them = pos.occupancy(Them);
    Bitboard checkers = pos.attackers_to(ksq, Them, occ_all);

    // King moves (always checked with king removed from occupancy)
    Bitboard king_occ = occ_all ^ sq_bb(ksq);
    Bitboard king_targets = king_attacks(ksq) & ~occ_us;
    while (king_targets) {
        Square to = pop_lsb(king_targets);
        if (!pos.is_attacked(to, Them, king_occ)) {
            MoveFlag flag = (occ_them & sq_bb(to)) ? CAPTURE : QUIET;
            list.push(Move(ksq, to, flag));
        }
    }

    // Double check: only king moves are legal
    int num_checkers = popcount(checkers);
    if (num_checkers >= 2) {
        return;
    }

    // Compute pinned friendly pieces
    Bitboard pinned = 0;
    Bitboard pinners = ((pos.pieces(Them, BISHOP) | pos.pieces(Them, QUEEN)) & bishop_attacks(ksq, occ_them))
                     | ((pos.pieces(Them, ROOK)   | pos.pieces(Them, QUEEN)) & rook_attacks(ksq, occ_them));
    while (pinners) {
        Square s = pop_lsb(pinners);
        Bitboard between = BETWEEN_BB[ksq][s] & occ_us;
        if (popcount(between) == 1) {
            pinned |= between;
        }
    }

    Bitboard target_mask = ~occ_us;
    if (num_checkers == 1) {
        Square checker_sq = lsb(checkers);
        target_mask = sq_bb(checker_sq) | BETWEEN_BB[ksq][checker_sq];
    } else {
        generate_castling<Us>(pos, list);
    }

    // Pawns
    generate_pawns<Us>(pos, list, ksq, checkers, pinned, target_mask);

    // Knights (pinned knights can never move)
    Bitboard knights = pos.pieces(Us, KNIGHT) & ~pinned;
    while (knights) {
        Square from = pop_lsb(knights);
        Bitboard atk = knight_attacks(from) & target_mask;
        while (atk) {
            Square to = pop_lsb(atk);
            list.push(Move(from, to, (occ_them & sq_bb(to)) ? CAPTURE : QUIET));
        }
    }

    // Bishops + diagonal queens
    Bitboard bishops = pos.pieces(Us, BISHOP) | pos.pieces(Us, QUEEN);
    while (bishops) {
        Square from = pop_lsb(bishops);
        Bitboard atk = bishop_attacks(from, occ_all) & target_mask;
        if (pinned & sq_bb(from)) atk &= LINE_BB[ksq][from];
        while (atk) {
            Square to = pop_lsb(atk);
            list.push(Move(from, to, (occ_them & sq_bb(to)) ? CAPTURE : QUIET));
        }
    }

    // Rooks + orthogonal queens
    Bitboard rooks = pos.pieces(Us, ROOK) | pos.pieces(Us, QUEEN);
    while (rooks) {
        Square from = pop_lsb(rooks);
        Bitboard atk = rook_attacks(from, occ_all) & target_mask;
        if (pinned & sq_bb(from)) atk &= LINE_BB[ksq][from];
        while (atk) {
            Square to = pop_lsb(atk);
            list.push(Move(from, to, (occ_them & sq_bb(to)) ? CAPTURE : QUIET));
        }
    }
}

} // namespace

void generate_legal(const Position& pos, MoveList& list) {
    if (pos.side_to_move() == WHITE) {
        generate_legal_impl<WHITE>(pos, list);
    } else {
        generate_legal_impl<BLACK>(pos, list);
    }
}

} // namespace chess
