#include "bitboard.hpp"

#include <cstdlib>

namespace chess {

std::array<Bitboard, SQ_NB> KNIGHT_ATTACKS{};
std::array<Bitboard, SQ_NB> KING_ATTACKS{};
std::array<std::array<Bitboard, SQ_NB>, COLOR_NB> PAWN_ATTACKS{};

std::array<Bitboard, SQ_NB> FILE_MASK{};
std::array<Bitboard, SQ_NB> DIAG_MASK{};
std::array<Bitboard, SQ_NB> ANTI_DIAG_MASK{};
std::array<std::array<std::uint8_t, 64>, 8> RANK_ATTACKS{};

std::array<std::array<Bitboard, SQ_NB>, SQ_NB> BETWEEN_BB{};
std::array<std::array<Bitboard, SQ_NB>, SQ_NB> LINE_BB{};

void init_bitboards() {
    static bool initialized = false;
    if (initialized) return;
    initialized = true;

    constexpr int knight_df[8] = {-2, -2, -1, -1,  1,  1,  2,  2};
    constexpr int knight_dr[8] = {-1,  1, -2,  2, -2,  2, -1,  1};
    constexpr int king_df[8]   = {-1, -1, -1,  0,  0,  1,  1,  1};
    constexpr int king_dr[8]   = {-1,  0,  1, -1,  1, -1,  0,  1};

    for (int s = 0; s < SQ_NB; ++s) {
        Square sq = static_cast<Square>(s);
        int f = file_of(sq);
        int r = rank_of(sq);

        Bitboard kn = 0;
        for (int i = 0; i < 8; ++i) {
            int nf = f + knight_df[i];
            int nr = r + knight_dr[i];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8)
                kn |= sq_bb(make_square(nf, nr));
        }
        KNIGHT_ATTACKS[s] = kn;

        Bitboard kg = 0;
        for (int i = 0; i < 8; ++i) {
            int nf = f + king_df[i];
            int nr = r + king_dr[i];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8)
                kg |= sq_bb(make_square(nf, nr));
        }
        KING_ATTACKS[s] = kg;

        Bitboard wp = 0;
        if (r < 7) {
            if (f > 0) wp |= sq_bb(make_square(f - 1, r + 1));
            if (f < 7) wp |= sq_bb(make_square(f + 1, r + 1));
        }
        PAWN_ATTACKS[WHITE][s] = wp;

        Bitboard bp = 0;
        if (r > 0) {
            if (f > 0) bp |= sq_bb(make_square(f - 1, r - 1));
            if (f < 7) bp |= sq_bb(make_square(f + 1, r - 1));
        }
        PAWN_ATTACKS[BLACK][s] = bp;

        Bitboard file_m = 0, diag_m = 0, antidiag_m = 0;
        for (int t = 0; t < SQ_NB; ++t) {
            if (t == s) continue;
            int tf = file_of(static_cast<Square>(t));
            int tr = rank_of(static_cast<Square>(t));
            if (tf == f) file_m |= sq_bb(static_cast<Square>(t));
            if (tr - tf == r - f) diag_m |= sq_bb(static_cast<Square>(t));
            if (tr + tf == r + f) antidiag_m |= sq_bb(static_cast<Square>(t));
        }
        FILE_MASK[s] = file_m;
        DIAG_MASK[s] = diag_m;
        ANTI_DIAG_MASK[s] = antidiag_m;
    }

    for (int f = 0; f < 8; ++f) {
        for (unsigned occ6 = 0; occ6 < 64; ++occ6) {
            std::uint8_t atk = 0;
            for (int nf = f + 1; nf < 8; ++nf) {
                atk |= static_cast<std::uint8_t>(1U << nf);
                if (nf >= 1 && nf <= 6 && ((occ6 >> (nf - 1)) & 1U))
                    break;
            }
            for (int nf = f - 1; nf >= 0; --nf) {
                atk |= static_cast<std::uint8_t>(1U << nf);
                if (nf >= 1 && nf <= 6 && ((occ6 >> (nf - 1)) & 1U))
                    break;
            }
            RANK_ATTACKS[f][occ6] = atk;
        }
    }

    for (int a = 0; a < SQ_NB; ++a) {
        int af = file_of(static_cast<Square>(a));
        int ar = rank_of(static_cast<Square>(a));
        for (int b = 0; b < SQ_NB; ++b) {
            if (a == b) continue;
            int bf = file_of(static_cast<Square>(b));
            int br = rank_of(static_cast<Square>(b));
            int df = bf - af;
            int dr = br - ar;

            if (df != 0 && dr != 0 && std::abs(df) != std::abs(dr))
                continue;

            int sf = (df > 0) ? 1 : (df < 0 ? -1 : 0);
            int sr = (dr > 0) ? 1 : (dr < 0 ? -1 : 0);

            Bitboard between = 0;
            for (int cf = af + sf, cr = ar + sr; cf != bf || cr != br; cf += sf, cr += sr) {
                between |= sq_bb(make_square(cf, cr));
            }
            BETWEEN_BB[a][b] = between;

            Bitboard line = sq_bb(static_cast<Square>(a));
            for (int cf = af + sf, cr = ar + sr; cf >= 0 && cf < 8 && cr >= 0 && cr < 8; cf += sf, cr += sr)
                line |= sq_bb(make_square(cf, cr));
            for (int cf = af - sf, cr = ar - sr; cf >= 0 && cf < 8 && cr >= 0 && cr < 8; cf -= sf, cr -= sr)
                line |= sq_bb(make_square(cf, cr));
            LINE_BB[a][b] = line;
        }
    }
}

std::string square_to_string(Square s) {
    if (s == NO_SQ) return "-";
    std::string out;
    out.push_back(static_cast<char>('a' + file_of(s)));
    out.push_back(static_cast<char>('1' + rank_of(s)));
    return out;
}

Square parse_square(std::string_view sv) {
    if (sv.size() != 2) return NO_SQ;
    char fc = sv[0];
    char rc = sv[1];
    if (fc < 'a' || fc > 'h' || rc < '1' || rc > '8') return NO_SQ;
    return make_square(fc - 'a', rc - '1');
}

std::string bitboard_to_string(Bitboard b) {
    std::string out;
    for (int r = 7; r >= 0; --r) {
        out.push_back(static_cast<char>('1' + r));
        out.push_back(' ');
        for (int f = 0; f < 8; ++f) {
            out.push_back((b & sq_bb(make_square(f, r))) ? '1' : '.');
            out.push_back(' ');
        }
        out.push_back('\n');
    }
    out += "  a b c d e f g h\n";
    return out;
}

} // namespace chess
