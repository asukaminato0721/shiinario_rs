//! SSE2 is mandatory on x86-64. Keep the low 64 bits to match guest MMX lanes.
use super::super::ir::SimdOp;
use std::arch::x86_64::*;

#[inline(always)]
pub(super) fn evaluate(op: SimdOp, a: u64, b: u64) -> u64 {
    use SimdOp::*;
    // These intrinsics require only the x86-64 baseline instruction set.
    unsafe {
        let a = _mm_cvtsi64_si128(a as i64);
        let b = _mm_cvtsi64_si128(b as i64);
        let result = match op {
            Paddb => _mm_add_epi8(a, b),
            Paddw => _mm_add_epi16(a, b),
            Paddd => _mm_add_epi32(a, b),
            Psubb => _mm_sub_epi8(a, b),
            Psubw => _mm_sub_epi16(a, b),
            Psubd => _mm_sub_epi32(a, b),
            Pmullw => _mm_mullo_epi16(a, b),
            Pmulhw => _mm_mulhi_epi16(a, b),
            Pmulhuw => _mm_mulhi_epu16(a, b),
            Pmaddwd => _mm_madd_epi16(a, b),
            Pcmpeqb => _mm_cmpeq_epi8(a, b),
            Pcmpgtw => _mm_cmpgt_epi16(a, b),
            Punpcklbw => _mm_unpacklo_epi8(a, b),
            Punpcklwd => _mm_unpacklo_epi16(a, b),
            Punpckldq => _mm_unpacklo_epi32(a, b),
            Punpckhbw => _mm_unpacklo_epi8(_mm_srli_si128::<4>(a), _mm_srli_si128::<4>(b)),
            Punpckhwd => _mm_unpacklo_epi16(_mm_srli_si128::<4>(a), _mm_srli_si128::<4>(b)),
            Punpckhdq => _mm_unpacklo_epi32(_mm_srli_si128::<4>(a), _mm_srli_si128::<4>(b)),
            Packuswb => _mm_packus_epi16(_mm_unpacklo_epi64(a, b), _mm_setzero_si128()),
            Packsswb => _mm_packs_epi16(_mm_unpacklo_epi64(a, b), _mm_setzero_si128()),
            Packssdw => _mm_packs_epi32(_mm_unpacklo_epi64(a, b), _mm_setzero_si128()),
            Psrlw => _mm_srl_epi16(a, b),
            Psrld => _mm_srl_epi32(a, b),
            Psllw => _mm_sll_epi16(a, b),
            Pslld => _mm_sll_epi32(a, b),
            Psraw => _mm_sra_epi16(a, b),
            Psrad => _mm_sra_epi32(a, b),
            Pxor | Por | Pand | Pandn | Psrlq | Psllq => {
                unreachable!("handled in scalar GPR fast path")
            }
        };
        _mm_cvtsi128_si64(result) as u64
    }
}
