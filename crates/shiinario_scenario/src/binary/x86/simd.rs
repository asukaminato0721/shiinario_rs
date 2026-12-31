use super::ir::SimdOp;

#[cfg(target_arch = "x86_64")]
#[path = "simd_native.rs"]
mod backend;

#[cfg(target_arch = "aarch64")]
#[path = "simd_aarch64.rs"]
mod backend;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[path = "simd_wasm.rs"]
mod backend;

#[inline(always)]
pub(super) fn evaluate(op: SimdOp, a: u64, b: u64) -> u64 {
    // Bitwise and 64-bit shifts are single-cycle integer ops without GPR<->SIMD transfer.
    match op {
        SimdOp::Pxor => a ^ b,
        SimdOp::Por => a | b,
        SimdOp::Pand => a & b,
        SimdOp::Pandn => (!a) & b,
        SimdOp::Psrlq => {
            if b >= 64 {
                0
            } else {
                a >> (b as u32)
            }
        }
        SimdOp::Psllq => {
            if b >= 64 {
                0
            } else {
                a << (b as u32)
            }
        }
        _ => {
            #[cfg(any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                all(target_arch = "wasm32", target_feature = "simd128")
            ))]
            {
                backend::evaluate(op, a, b)
            }
            #[cfg(not(any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                all(target_arch = "wasm32", target_feature = "simd128")
            )))]
            {
                scalar(op, a, b)
            }
        }
    }
}

#[cfg(any(
    test,
    not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
fn mask(width: usize) -> u64 {
    if width == 8 {
        u64::MAX
    } else {
        (1u64 << (width * 8)) - 1
    }
}

#[cfg(any(
    test,
    not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
fn signed(value: u64, width: usize) -> i64 {
    let shift = 64 - width * 8;
    ((value << shift) as i64) >> shift
}

#[cfg(any(
    test,
    not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
fn lanes(a: u64, b: u64, width: usize, operation: impl Fn(u64, u64) -> u64) -> u64 {
    let mut output = 0;
    let lane_mask = mask(width);
    for index in 0..8 / width {
        let shift = index * width * 8;
        output |=
            (operation((a >> shift) & lane_mask, (b >> shift) & lane_mask) & lane_mask) << shift;
    }
    output
}

#[cfg(any(
    test,
    not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
pub(super) fn scalar(op: SimdOp, a: u64, b: u64) -> u64 {
    use SimdOp::*;
    match op {
        Pxor => a ^ b,
        Por => a | b,
        Pand => a & b,
        Pandn => (!a) & b,
        Paddb | Paddw | Paddd => lanes(
            a,
            b,
            match op {
                Paddb => 1,
                Paddw => 2,
                _ => 4,
            },
            u64::wrapping_add,
        ),
        Psubb | Psubw | Psubd => lanes(
            a,
            b,
            match op {
                Psubb => 1,
                Psubw => 2,
                _ => 4,
            },
            u64::wrapping_sub,
        ),
        Pmullw => lanes(a, b, 2, u64::wrapping_mul),
        Pmulhw => lanes(a, b, 2, |a, b| ((signed(a, 2) * signed(b, 2)) >> 16) as u64),
        Pmulhuw => lanes(a, b, 2, |a, b| (a * b) >> 16),
        Pmaddwd => {
            let ab = a.to_le_bytes();
            let bb = b.to_le_bytes();
            let mut out = [0u8; 8];
            for i in 0..2 {
                let a0 = i32::from(i16::from_le_bytes([ab[4 * i], ab[4 * i + 1]]));
                let b0 = i32::from(i16::from_le_bytes([bb[4 * i], bb[4 * i + 1]]));
                let a1 = i32::from(i16::from_le_bytes([ab[4 * i + 2], ab[4 * i + 3]]));
                let b1 = i32::from(i16::from_le_bytes([bb[4 * i + 2], bb[4 * i + 3]]));
                let sum = a0.wrapping_mul(b0).wrapping_add(a1.wrapping_mul(b1));
                out[4 * i..4 * i + 4].copy_from_slice(&sum.to_le_bytes());
            }
            u64::from_le_bytes(out)
        }
        Pcmpeqb => lanes(a, b, 1, |a, b| if a == b { 0xff } else { 0 }),
        Pcmpgtw => lanes(a, b, 2, |a, b| {
            if signed(a, 2) > signed(b, 2) {
                0xffff
            } else {
                0
            }
        }),
        Punpcklbw | Punpcklwd | Punpckldq | Punpckhbw | Punpckhwd | Punpckhdq => {
            let width = match op {
                Punpcklbw | Punpckhbw => 1,
                Punpcklwd | Punpckhwd => 2,
                _ => 4,
            };
            let high = matches!(op, Punpckhbw | Punpckhwd | Punpckhdq);
            let lane_mask = mask(width);
            let mut output = 0;
            for index in 0..4 / width {
                let from = (index + if high { 4 / width } else { 0 }) * width * 8;
                let to = index * 2 * width * 8;
                output |= ((a >> from) & lane_mask) << to;
                output |= ((b >> from) & lane_mask) << (to + width * 8);
            }
            output
        }
        Packuswb | Packsswb | Packssdw => {
            let width = if op == Packssdw { 2 } else { 1 };
            let out_mask = mask(width);
            let in_mask = mask(width * 2);
            let mut output = 0;
            for index in 0..8 / width {
                let input = if index < 4 / width { a } else { b };
                let from = (index % (4 / width)) * width * 16;
                let value = signed((input >> from) & in_mask, width * 2);
                let clamped = if op == Packuswb {
                    value.clamp(0, 255)
                } else {
                    let sign = 1i64 << (width * 8 - 1);
                    value.clamp(-sign, sign - 1)
                };
                output |= ((clamped as u64) & out_mask) << (index * width * 8);
            }
            output
        }
        Psrlw | Psrld | Psrlq | Psllw | Pslld | Psllq | Psraw | Psrad => {
            let width = match op {
                Psrlw | Psllw | Psraw => 2,
                Psrld | Pslld | Psrad => 4,
                _ => 8,
            };
            lanes(a, 0, width, |value, _| {
                if matches!(op, Psraw | Psrad) {
                    (signed(value, width) >> (b.min((width * 8 - 1) as u64) as u32)) as u64
                } else if b >= width as u64 * 8 {
                    0
                } else if matches!(op, Psllw | Pslld | Psllq) {
                    value << (b as u32)
                } else {
                    value >> (b as u32)
                }
            })
        }
    }
}
