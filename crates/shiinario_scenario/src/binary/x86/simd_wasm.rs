//! WebAssembly simd128 backend for guest 64-bit MMX lanes.
use super::super::ir::SimdOp;
use core::arch::wasm32::*;

#[inline(always)]
pub(super) fn evaluate(op: SimdOp, a: u64, b: u64) -> u64 {
    use SimdOp::*;
    let va = u64x2(a, 0);
    let vb = u64x2(b, 0);
    let out = match op {
        Paddb => i8x16_add(va, vb),
        Paddw => i16x8_add(va, vb),
        Paddd => i32x4_add(va, vb),
        Psubb => i8x16_sub(va, vb),
        Psubw => i16x8_sub(va, vb),
        Psubd => i32x4_sub(va, vb),
        Pmullw => i16x8_mul(va, vb),
        Pmulhw => {
            let prod = i32x4_extmul_low_i16x8(va, vb);
            let shifted = i32x4_shr(prod, 16);
            i16x8_narrow_i32x4(shifted, shifted)
        }
        Pmulhuw => {
            let prod = u32x4_extmul_low_u16x8(va, vb);
            let shifted = u32x4_shr(prod, 16);
            u16x8_narrow_i32x4(shifted, shifted)
        }
        Pmaddwd => i32x4_dot_i16x8(va, vb),
        Pcmpeqb => i8x16_eq(va, vb),
        Pcmpgtw => i16x8_gt(va, vb),
        Punpcklbw => i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 8, 8, 8, 8, 8, 8, 8, 8>(va, vb),
        Punpcklwd => i8x16_shuffle::<0, 1, 16, 17, 2, 3, 18, 19, 8, 8, 8, 8, 8, 8, 8, 8>(va, vb),
        Punpckldq => i8x16_shuffle::<0, 1, 2, 3, 16, 17, 18, 19, 8, 8, 8, 8, 8, 8, 8, 8>(va, vb),
        Punpckhbw => i8x16_shuffle::<4, 20, 5, 21, 6, 22, 7, 23, 8, 8, 8, 8, 8, 8, 8, 8>(va, vb),
        Punpckhwd => i8x16_shuffle::<4, 5, 20, 21, 6, 7, 22, 23, 8, 8, 8, 8, 8, 8, 8, 8>(va, vb),
        Punpckhdq => i8x16_shuffle::<4, 5, 6, 7, 20, 21, 22, 23, 8, 8, 8, 8, 8, 8, 8, 8>(va, vb),
        Packuswb => u8x16_narrow_i16x8(u64x2(a, b), u64x2(0, 0)),
        Packsswb => i8x16_narrow_i16x8(u64x2(a, b), u64x2(0, 0)),
        Packssdw => i16x8_narrow_i32x4(u64x2(a, b), u64x2(0, 0)),
        Psrlw => {
            if b >= 16 {
                return 0;
            }
            u16x8_shr(va, b as u32)
        }
        Psrld => {
            if b >= 32 {
                return 0;
            }
            u32x4_shr(va, b as u32)
        }
        Psllw => {
            if b >= 16 {
                return 0;
            }
            i16x8_shl(va, b as u32)
        }
        Pslld => {
            if b >= 32 {
                return 0;
            }
            i32x4_shl(va, b as u32)
        }
        Psraw => i16x8_shr(va, b.min(15) as u32),
        Psrad => i32x4_shr(va, b.min(31) as u32),
        Pxor | Por | Pand | Pandn | Psrlq | Psllq => {
            unreachable!("handled in scalar GPR fast path")
        }
    };
    u64x2_extract_lane::<0>(out)
}
