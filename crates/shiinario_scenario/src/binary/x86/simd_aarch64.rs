//! NEON is mandatory on aarch64. Match 64-bit guest MMX lanes exactly.
use super::super::ir::SimdOp;
use std::arch::aarch64::*;

#[inline(always)]
pub(super) fn evaluate(op: SimdOp, a: u64, b: u64) -> u64 {
    use SimdOp::*;
    unsafe {
        let a8 = vreinterpret_u8_u64(vdup_n_u64(a));
        let b8 = vreinterpret_u8_u64(vdup_n_u64(b));
        let out = match op {
            Paddb => vadd_u8(a8, b8),
            Paddw => {
                vreinterpret_u8_u16(vadd_u16(vreinterpret_u16_u8(a8), vreinterpret_u16_u8(b8)))
            }
            Paddd => {
                vreinterpret_u8_u32(vadd_u32(vreinterpret_u32_u8(a8), vreinterpret_u32_u8(b8)))
            }
            Psubb => vsub_u8(a8, b8),
            Psubw => {
                vreinterpret_u8_u16(vsub_u16(vreinterpret_u16_u8(a8), vreinterpret_u16_u8(b8)))
            }
            Psubd => {
                vreinterpret_u8_u32(vsub_u32(vreinterpret_u32_u8(a8), vreinterpret_u32_u8(b8)))
            }
            Pmullw => {
                vreinterpret_u8_u16(vmul_u16(vreinterpret_u16_u8(a8), vreinterpret_u16_u8(b8)))
            }
            Pmulhw => {
                let prod = vmull_s16(vreinterpret_s16_u8(a8), vreinterpret_s16_u8(b8));
                vreinterpret_u8_s16(vshrn_n_s32::<16>(prod))
            }
            Pmulhuw => {
                let prod = vmull_u16(vreinterpret_u16_u8(a8), vreinterpret_u16_u8(b8));
                vreinterpret_u8_u16(vshrn_n_u32::<16>(prod))
            }
            Pmaddwd => {
                let prod = vmull_s16(vreinterpret_s16_u8(a8), vreinterpret_s16_u8(b8));
                let lo = vget_low_s32(prod);
                let hi = vget_high_s32(prod);
                vreinterpret_u8_s32(vpadd_s32(lo, hi))
            }
            Pcmpeqb => vceq_u8(a8, b8),
            Pcmpgtw => {
                vreinterpret_u8_u16(vcgt_s16(vreinterpret_s16_u8(a8), vreinterpret_s16_u8(b8)))
            }
            Punpcklbw => vzip1_u8(a8, b8),
            Punpcklwd => {
                vreinterpret_u8_u16(vzip1_u16(vreinterpret_u16_u8(a8), vreinterpret_u16_u8(b8)))
            }
            Punpckldq => {
                vreinterpret_u8_u32(vzip1_u32(vreinterpret_u32_u8(a8), vreinterpret_u32_u8(b8)))
            }
            Punpckhbw => vzip2_u8(a8, b8),
            Punpckhwd => {
                vreinterpret_u8_u16(vzip2_u16(vreinterpret_u16_u8(a8), vreinterpret_u16_u8(b8)))
            }
            Punpckhdq => {
                vreinterpret_u8_u32(vzip2_u32(vreinterpret_u32_u8(a8), vreinterpret_u32_u8(b8)))
            }
            Packuswb => vqmovun_s16(vcombine_s16(
                vreinterpret_s16_u8(a8),
                vreinterpret_s16_u8(b8),
            )),
            Packsswb => vreinterpret_u8_s8(vqmovn_s16(vcombine_s16(
                vreinterpret_s16_u8(a8),
                vreinterpret_s16_u8(b8),
            ))),
            Packssdw => vreinterpret_u8_s16(vqmovn_s32(vcombine_s32(
                vreinterpret_s32_u8(a8),
                vreinterpret_s32_u8(b8),
            ))),
            Psrlw => {
                if b >= 16 {
                    return 0;
                }
                vreinterpret_u8_u16(vshl_u16(vreinterpret_u16_u8(a8), vdup_n_s16(-(b as i16))))
            }
            Psrld => {
                if b >= 32 {
                    return 0;
                }
                vreinterpret_u8_u32(vshl_u32(vreinterpret_u32_u8(a8), vdup_n_s32(-(b as i32))))
            }
            Psllw => {
                if b >= 16 {
                    return 0;
                }
                vreinterpret_u8_u16(vshl_u16(vreinterpret_u16_u8(a8), vdup_n_s16(b as i16)))
            }
            Pslld => {
                if b >= 32 {
                    return 0;
                }
                vreinterpret_u8_u32(vshl_u32(vreinterpret_u32_u8(a8), vdup_n_s32(b as i32)))
            }
            Psraw => {
                let shift = b.min(15) as i16;
                vreinterpret_u8_s16(vshl_s16(vreinterpret_s16_u8(a8), vdup_n_s16(-shift)))
            }
            Psrad => {
                let shift = b.min(31) as i32;
                vreinterpret_u8_s32(vshl_s32(vreinterpret_s32_u8(a8), vdup_n_s32(-shift)))
            }
            Pxor | Por | Pand | Pandn | Psrlq | Psllq => {
                unreachable!("handled in scalar GPR fast path")
            }
        };
        vget_lane_u64::<0>(vreinterpret_u64_u8(out))
    }
}
