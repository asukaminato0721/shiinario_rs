//! Verified arithmetic subset shared by inline operands and command 03de.
use anyhow::{Context, Result, bail, ensure};

pub enum Variable<'a> {
    Named(&'a [u8]),
    Bank { bank: u8, index: u16 },
}

#[cfg(test)]
pub fn evaluate(bytes: &[u8], variable: impl Fn(Variable<'_>) -> Result<u32>) -> Result<u32> {
    evaluate_with_random(bytes, variable, |_| 0)
}

pub fn evaluate_with_random(
    bytes: &[u8],
    variable: impl Fn(Variable<'_>) -> Result<u32>,
    random: impl Fn(u32) -> u32,
) -> Result<u32> {
    Ok(evaluate_real_with_random(bytes, variable, random)? as i64 as u32)
}

#[cfg(test)]
pub fn evaluate_real(bytes: &[u8], variable: impl Fn(Variable<'_>) -> Result<u32>) -> Result<f64> {
    evaluate_real_with_random(bytes, variable, |_| 0)
}

pub fn evaluate_real_with_random(
    bytes: &[u8],
    variable: impl Fn(Variable<'_>) -> Result<u32>,
    random: impl Fn(u32) -> u32,
) -> Result<f64> {
    ensure!(bytes.len() <= 4096, "expression exceeds 4096 bytes");
    let mut parser = Parser {
        bytes,
        at: 0,
        variable,
        random,
    };
    let value = parser.sum(0)?;
    parser.spaces();
    ensure!(
        parser.at == bytes.len(),
        "unsupported expression syntax at byte {}",
        parser.at
    );
    Ok(value)
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum NullaryFn {
    Rand,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum UnaryFn {
    Abs,
    Fabs,
    Sqrt,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Exp,
    Log,
    Log10,
    Log2,
    Floor,
    Ceil,
    Round,
    Trunc,
    Int,
    Rnd,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BinaryFn {
    Pow,
    Atan2,
    Min,
    Max,
    Fmod,
    Hypot,
    Shl,
    Shr,
    Sar,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TernaryFn {
    Rgb,
    Clamp,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum QuaternaryFn {
    Rgba,
    Argb,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExprFn {
    Nullary(NullaryFn),
    Unary(UnaryFn),
    Binary(BinaryFn),
    Ternary(TernaryFn),
    Quaternary(QuaternaryFn),
}

enum ExprCall {
    Nullary(NullaryFn),
    Unary(UnaryFn, f64),
    Binary(BinaryFn, f64, f64),
    Ternary(TernaryFn, f64, f64, f64),
    Quaternary(QuaternaryFn, f64, f64, f64, f64),
}

impl ExprFn {
    fn parse(name: &[u8]) -> Option<Self> {
        if name.is_empty() || name.len() > 8 {
            return None;
        }
        let mut lower = [0u8; 8];
        for (dst, &src) in lower.iter_mut().zip(name) {
            *dst = src.to_ascii_lowercase();
        }
        match &lower[..name.len()] {
            b"rand" => Some(Self::Nullary(NullaryFn::Rand)),
            b"abs" => Some(Self::Unary(UnaryFn::Abs)),
            b"fabs" => Some(Self::Unary(UnaryFn::Fabs)),
            b"sqrt" => Some(Self::Unary(UnaryFn::Sqrt)),
            b"sin" => Some(Self::Unary(UnaryFn::Sin)),
            b"cos" => Some(Self::Unary(UnaryFn::Cos)),
            b"tan" => Some(Self::Unary(UnaryFn::Tan)),
            b"asin" => Some(Self::Unary(UnaryFn::Asin)),
            b"acos" => Some(Self::Unary(UnaryFn::Acos)),
            b"atan" => Some(Self::Unary(UnaryFn::Atan)),
            b"sinh" => Some(Self::Unary(UnaryFn::Sinh)),
            b"cosh" => Some(Self::Unary(UnaryFn::Cosh)),
            b"tanh" => Some(Self::Unary(UnaryFn::Tanh)),
            b"exp" => Some(Self::Unary(UnaryFn::Exp)),
            b"log" => Some(Self::Unary(UnaryFn::Log)),
            b"log10" => Some(Self::Unary(UnaryFn::Log10)),
            b"log2" => Some(Self::Unary(UnaryFn::Log2)),
            b"floor" => Some(Self::Unary(UnaryFn::Floor)),
            b"ceil" => Some(Self::Unary(UnaryFn::Ceil)),
            b"round" => Some(Self::Unary(UnaryFn::Round)),
            b"trunc" => Some(Self::Unary(UnaryFn::Trunc)),
            b"int" => Some(Self::Unary(UnaryFn::Int)),
            b"rnd" => Some(Self::Unary(UnaryFn::Rnd)),
            b"pow" => Some(Self::Binary(BinaryFn::Pow)),
            b"atan2" => Some(Self::Binary(BinaryFn::Atan2)),
            b"min" => Some(Self::Binary(BinaryFn::Min)),
            b"max" => Some(Self::Binary(BinaryFn::Max)),
            b"fmod" => Some(Self::Binary(BinaryFn::Fmod)),
            b"hypot" => Some(Self::Binary(BinaryFn::Hypot)),
            b"shl" => Some(Self::Binary(BinaryFn::Shl)),
            b"shr" => Some(Self::Binary(BinaryFn::Shr)),
            b"sar" => Some(Self::Binary(BinaryFn::Sar)),
            b"rgb" => Some(Self::Ternary(TernaryFn::Rgb)),
            b"clamp" => Some(Self::Ternary(TernaryFn::Clamp)),
            b"rgba" => Some(Self::Quaternary(QuaternaryFn::Rgba)),
            b"argb" => Some(Self::Quaternary(QuaternaryFn::Argb)),
            _ => None,
        }
    }
}

struct Parser<'a, F, R> {
    bytes: &'a [u8],
    at: usize,
    variable: F,
    random: R,
}
impl<F: Fn(Variable<'_>) -> Result<u32>, R: Fn(u32) -> u32> Parser<'_, F, R> {
    fn spaces(&mut self) {
        while self
            .bytes
            .get(self.at)
            .is_some_and(|b| matches!(b, b' ' | b'\t'))
        {
            self.at += 1;
        }
    }
    fn checked(value: f64) -> Result<f64> {
        ensure!(value.is_finite(), "nonfinite expression result");
        ensure!(
            value.abs() < (1u64 << 53) as f64,
            "expression exceeds supported numeric range"
        );
        Ok(value)
    }
    fn sum(&mut self, depth: usize) -> Result<f64> {
        let mut value = self.product(depth)?;
        loop {
            self.spaces();
            let op = self.bytes.get(self.at).copied();
            if !matches!(op, Some(b'+' | b'-')) {
                return Ok(value);
            }
            self.at += 1;
            let rhs = self.product(depth)?;
            value = Self::checked(if op == Some(b'+') {
                value + rhs
            } else {
                value - rhs
            })?;
        }
    }
    fn product(&mut self, depth: usize) -> Result<f64> {
        let mut value = self.atom(depth)?;
        loop {
            self.spaces();
            // Native 4027c0 evaluates these operators at one precedence level.
            // It reads the right operand even for logical AND and OR.
            let remaining = &self.bytes[self.at..];
            let Some(op) = [
                "<<", ">>", "==", "!=", "<=", ">=", "||", "&&", "*", "/", "%", "|", "&", "^", "<",
                ">",
            ]
            .into_iter()
            .find(|op| remaining.starts_with(op.as_bytes())) else {
                return Ok(value);
            };
            self.at += op.len();
            let rhs = self.atom(depth)?;
            let integer = value as i64 as i32;
            let rhs_integer = rhs as i64 as i32;
            value = Self::checked(match op {
                "<<" => f64::from(integer.wrapping_shl(rhs_integer as u32)),
                ">>" => f64::from(integer.wrapping_shr(rhs_integer as u32)),
                "|" => f64::from(integer | rhs_integer),
                "&" => f64::from(integer & rhs_integer),
                "^" => f64::from(integer ^ rhs_integer),
                "==" => f64::from(u32::from(value == rhs)),
                "!=" => f64::from(u32::from(value != rhs)),
                "<" => f64::from(u32::from(value < rhs)),
                ">" => f64::from(u32::from(value > rhs)),
                "<=" => f64::from(u32::from(value <= rhs)),
                ">=" => f64::from(u32::from(value >= rhs)),
                "||" => f64::from(u32::from(value != 0.0 || rhs != 0.0)),
                "&&" => f64::from(u32::from(value != 0.0 && rhs != 0.0)),
                "%" => {
                    ensure!(rhs_integer != 0, "expression remainder by zero");
                    f64::from(
                        integer
                            .checked_rem(rhs_integer)
                            .context("expression remainder overflow")?,
                    )
                }
                "*" => value * rhs,
                "/" => {
                    ensure!(rhs != 0.0, "expression division by zero");
                    value / rhs
                }
                _ => unreachable!(),
            })?;
        }
    }
    fn variable_value(&mut self, variable: Variable<'_>) -> Result<f64> {
        let value = (self.variable)(variable)?;
        let value = match self.bytes.get(self.at) {
            Some(b'i') => {
                self.at += 1;
                f64::from(value as i32)
            }
            Some(b'f') => {
                self.at += 1;
                f64::from(f32::from_bits(value))
            }
            _ => f64::from(value),
        };
        Self::checked(value)
    }
    fn comma(&mut self) -> Result<()> {
        self.spaces();
        ensure!(
            self.bytes.get(self.at) == Some(&b','),
            "missing function argument separator"
        );
        self.at += 1;
        Ok(())
    }
    fn cast_suffix(&mut self, value: f64) -> Result<f64> {
        match self.bytes.get(self.at) {
            Some(b'i') => {
                self.at += 1;
                Ok(f64::from(value as i64 as i32))
            }
            Some(b'f') => {
                self.at += 1;
                Self::checked(f64::from(f32::from_bits(value as i64 as u32)))
            }
            _ => Ok(value),
        }
    }
    fn atom(&mut self, depth: usize) -> Result<f64> {
        ensure!(depth < 64, "expression nesting exceeds 64");
        self.spaces();
        let byte = *self
            .bytes
            .get(self.at)
            .context("missing expression operand")?;
        self.at += 1;
        match byte {
            b'a'..=b'z' | b'A'..=b'Z' => {
                let start = self.at - 1;
                while self
                    .bytes
                    .get(self.at)
                    .is_some_and(u8::is_ascii_alphanumeric)
                {
                    self.at += 1;
                }
                let name = &self.bytes[start..self.at];
                let func = ExprFn::parse(name).context("unsupported expression function")?;
                self.spaces();
                ensure!(
                    self.bytes.get(self.at) == Some(&b'('),
                    "missing function opening parenthesis"
                );
                self.at += 1;
                let call = match func {
                    ExprFn::Nullary(func) => ExprCall::Nullary(func),
                    ExprFn::Unary(func) => ExprCall::Unary(func, self.sum(depth + 1)?),
                    ExprFn::Binary(func) => {
                        let a = self.sum(depth + 1)?;
                        self.comma()?;
                        let b = self.sum(depth + 1)?;
                        ExprCall::Binary(func, a, b)
                    }
                    ExprFn::Ternary(func) => {
                        let a = self.sum(depth + 1)?;
                        self.comma()?;
                        let b = self.sum(depth + 1)?;
                        self.comma()?;
                        let c = self.sum(depth + 1)?;
                        ExprCall::Ternary(func, a, b, c)
                    }
                    ExprFn::Quaternary(func) => {
                        let a = self.sum(depth + 1)?;
                        self.comma()?;
                        let b = self.sum(depth + 1)?;
                        self.comma()?;
                        let c = self.sum(depth + 1)?;
                        self.comma()?;
                        let d = self.sum(depth + 1)?;
                        ExprCall::Quaternary(func, a, b, c, d)
                    }
                };
                self.spaces();
                ensure!(
                    self.bytes.get(self.at) == Some(&b')'),
                    "missing function closing parenthesis"
                );
                self.at += 1;
                let result = match call {
                    ExprCall::Nullary(NullaryFn::Rand) => f64::from((self.random)(0x8000)),
                    ExprCall::Unary(func, a) => match func {
                        UnaryFn::Abs => f64::from((a as i64 as i32).wrapping_abs()),
                        UnaryFn::Fabs => a.abs(),
                        UnaryFn::Sqrt => a.sqrt(),
                        // Native 401d73/401dc6/401e19/401e45 use x87 radians.
                        UnaryFn::Sin => a.sin(),
                        UnaryFn::Cos => a.cos(),
                        UnaryFn::Tan => a.tan(),
                        UnaryFn::Asin => a.asin(),
                        UnaryFn::Acos => a.acos(),
                        UnaryFn::Atan => a.atan(),
                        UnaryFn::Sinh => a.sinh(),
                        UnaryFn::Cosh => a.cosh(),
                        UnaryFn::Tanh => a.tanh(),
                        UnaryFn::Exp => a.exp(),
                        UnaryFn::Log => a.ln(),
                        UnaryFn::Log10 => a.log10(),
                        UnaryFn::Log2 => a.log2(),
                        UnaryFn::Floor => a.floor(),
                        UnaryFn::Ceil => a.ceil(),
                        UnaryFn::Round => a.round(),
                        UnaryFn::Trunc => a.trunc(),
                        UnaryFn::Int => f64::from(a as i64 as i32),
                        UnaryFn::Rnd => f64::from((self.random)(a as i64 as u32)),
                    },
                    ExprCall::Binary(func, a, b) => match func {
                        BinaryFn::Pow => a.powf(b),
                        BinaryFn::Atan2 => a.atan2(b),
                        BinaryFn::Min => a.min(b),
                        BinaryFn::Max => a.max(b),
                        BinaryFn::Fmod => {
                            ensure!(b != 0.0, "expression remainder by zero");
                            a % b
                        }
                        BinaryFn::Hypot => a.hypot(b),
                        // Native v2.50 4020ef/402179/402203: shl/shr zero-extend u32, sar sign-extends i32.
                        BinaryFn::Shl => f64::from((a as i64 as u32).wrapping_shl(b as i64 as u32)),
                        BinaryFn::Shr => f64::from((a as i64 as u32).wrapping_shr(b as i64 as u32)),
                        BinaryFn::Sar => f64::from((a as i64 as i32).wrapping_shr(b as i64 as u32)),
                    },
                    ExprCall::Ternary(func, a, b, c) => match func {
                        TernaryFn::Rgb => {
                            let red = (a as i64 as u32) & 0xff;
                            let green = (b as i64 as u32) & 0xff;
                            let blue = (c as i64 as u32) & 0xff;
                            f64::from(red | (green << 8) | (blue << 16))
                        }
                        TernaryFn::Clamp => {
                            ensure!(b <= c, "invalid clamp bounds");
                            a.clamp(b, c)
                        }
                    },
                    ExprCall::Quaternary(func, a, b, c, d) => match func {
                        QuaternaryFn::Rgba => {
                            let red = (a as i64 as u32) & 0xff;
                            let green = (b as i64 as u32) & 0xff;
                            let blue = (c as i64 as u32) & 0xff;
                            let alpha = (d as i64 as u32) & 0xff;
                            f64::from(red | (green << 8) | (blue << 16) | (alpha << 24))
                        }
                        QuaternaryFn::Argb => {
                            let alpha = (a as i64 as u32) & 0xff;
                            let red = (b as i64 as u32) & 0xff;
                            let green = (c as i64 as u32) & 0xff;
                            let blue = (d as i64 as u32) & 0xff;
                            f64::from(blue | (green << 8) | (red << 16) | (alpha << 24))
                        }
                    },
                };
                let value = Self::checked(result)?;
                self.cast_suffix(value)
            }
            b'-' => Self::checked(-self.atom(depth + 1)?),
            b'+' => self.atom(depth + 1),
            b'!' => Ok(f64::from(u32::from(self.atom(depth + 1)? == 0.0))),
            b'~' => Ok(f64::from(!(self.atom(depth + 1)? as i64 as i32))),
            b'(' => {
                let value = self.sum(depth + 1)?;
                self.spaces();
                ensure!(
                    self.bytes.get(self.at) == Some(&b')'),
                    "missing expression closing parenthesis"
                );
                self.at += 1;
                self.cast_suffix(value)
            }
            b'{' => {
                let start = self.at;
                while self
                    .bytes
                    .get(self.at)
                    .is_some_and(|b| b.is_ascii_alphanumeric() || matches!(*b, b'_' | b'$' | b'.'))
                {
                    self.at += 1;
                }
                ensure!(
                    self.at > start
                        && self.at - start <= 31
                        && self.bytes.get(self.at) == Some(&b'}'),
                    "unsupported expression variable syntax"
                );
                let name = &self.bytes[start..self.at];
                self.at += 1;
                self.variable_value(Variable::Named(name))
            }
            b'_' => {
                self.spaces();
                let bank = match self.bytes.get(self.at).map(u8::to_ascii_uppercase) {
                    Some(b'M') => 2,
                    Some(b'Z') => 8,
                    Some(b'D') => 10,
                    Some(b'L') => 12,
                    Some(b'S') => 14,
                    _ => bail!("unsupported expression bank"),
                };
                self.at += 1;
                let digits = self
                    .bytes
                    .get(self.at..self.at + 3)
                    .context("truncated expression bank index")?;
                ensure!(
                    digits.iter().all(u8::is_ascii_digit),
                    "expression bank index requires three digits"
                );
                self.at += 3;
                let index = digits
                    .iter()
                    .fold(0u16, |v, digit| v * 10 + u16::from(digit - b'0'));
                self.variable_value(Variable::Bank { bank, index })
            }
            b'0'..=b'9' => {
                let mut value = f64::from(byte - b'0');
                if self.bytes.get(self.at) == Some(&b'x') {
                    self.at += 1;
                    let start = self.at;
                    loop {
                        self.spaces();
                        let digit = match self.bytes.get(self.at) {
                            Some(b @ b'0'..=b'9') => *b - b'0',
                            Some(b @ b'a'..=b'f') => *b - b'a' + 10,
                            _ => break,
                        };
                        value = Self::checked(value * 16.0 + f64::from(digit))?;
                        self.at += 1;
                    }
                    ensure!(self.at > start, "missing hexadecimal digits");
                    return Ok(value);
                }
                loop {
                    self.spaces();
                    let Some(byte @ b'0'..=b'9') = self.bytes.get(self.at) else {
                        break;
                    };
                    value = Self::checked(value * 10.0 + f64::from(*byte - b'0'))?;
                    self.at += 1;
                }
                if self.bytes.get(self.at) == Some(&b'.') {
                    self.at += 1;
                    let mut place = 0.1;
                    loop {
                        self.spaces();
                        let Some(byte @ b'0'..=b'9') = self.bytes.get(self.at) else {
                            break;
                        };
                        value = Self::checked(value + f64::from(*byte - b'0') * place)?;
                        place *= 0.1;
                        self.at += 1;
                    }
                }
                Ok(value)
            }
            _ => bail!("unsupported expression operand at byte {}", self.at - 1),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shift_rand_unary_and_suffix_functions_match_native_v250() {
        // Real CHIPPANA START.SCN expressions:
        let aligned = evaluate(b"shl(shr(({ex}-{bx}+7),2),2)", |var| match var {
            Variable::Named(b"ex") => Ok(100),
            Variable::Named(b"bx") => Ok(10),
            _ => bail!("unexpected variable"),
        })
        .unwrap();
        assert_eq!(aligned, 96);

        let padded = evaluate(b"shl((shr(({ss}f),3)+1),3)", |var| match var {
            Variable::Named(b"ss") => Ok(20.0f32.to_bits()),
            _ => bail!("unexpected variable"),
        })
        .unwrap();
        assert_eq!(padded, 24);

        assert_eq!(
            evaluate(b"shl(1,{l})", |var| match var {
                Variable::Named(b"l") => Ok(5),
                _ => bail!("unexpected variable"),
            })
            .unwrap(),
            32
        );

        // Native shl/shr zero-extend u32 while sar sign-extends i32.
        assert_eq!(
            evaluate_real(b"shl(1, 31)", |_| Ok(0)).unwrap(),
            2_147_483_648.0
        );
        assert_eq!(
            evaluate_real(b"shr(-16, 4)", |_| Ok(0)).unwrap(),
            268_435_455.0
        );
        assert_eq!(evaluate_real(b"sar(-16, 4)", |_| Ok(0)).unwrap(), -1.0);
        assert_eq!(
            evaluate_real(b"-(shr(-16, 4))", |_| Ok(0)).unwrap(),
            -268_435_455.0
        );

        // Zero-arity rand() delegates to 0x8000 bound (MSVC rand range 0..=0x7fff).
        assert_eq!(
            evaluate_with_random(
                b"rand()+1",
                |_| bail!("unexpected variable"),
                |bound| {
                    assert_eq!(bound, 0x8000);
                    12345
                }
            )
            .unwrap(),
            12346
        );
        assert!(evaluate(b"rand(1)", |_| Ok(0)).is_err());

        // Unary !, ~, + and trailing i/f suffixes on calls and groups.
        assert_eq!(evaluate(b"!0", |_| Ok(0)).unwrap(), 1);
        assert_eq!(evaluate(b"!(5)", |_| Ok(0)).unwrap(), 0);
        assert_eq!(evaluate_real(b"~0", |_| Ok(0)).unwrap(), -1.0);
        assert_eq!(evaluate_real(b"+42", |_| Ok(0)).unwrap(), 42.0);
        assert_eq!(evaluate_real(b"(1069547520)f", |_| Ok(0)).unwrap(), 1.5);
        assert_eq!(
            evaluate_real(b"shl(1, 31)i", |_| Ok(0)).unwrap(),
            -2_147_483_648.0
        );
    }

    #[test]
    fn rnd_delegates_bound_and_returns_generator_value() {
        let value = evaluate_with_random(
            b"(rnd(3)-1)*10",
            |_| bail!("unexpected variable"),
            |bound| {
                assert_eq!(bound, 3);
                2
            },
        )
        .unwrap();
        assert_eq!(value, 10);
    }

    #[test]
    fn rgb_packs_three_channel_bytes_in_colorref_order() {
        let value = evaluate(b"RGB(_Z034,_Z033,_Z032)", |var| match var {
            Variable::Bank { bank: 8, index: 34 } => Ok(0x12),
            Variable::Bank { bank: 8, index: 33 } => Ok(0x34),
            Variable::Bank { bank: 8, index: 32 } => Ok(0x56),
            _ => bail!("unexpected variable"),
        })
        .unwrap();
        assert_eq!(value, 0x0056_3412);
        assert_eq!(
            evaluate(b"RGB(256, 257, 258)", |_| Ok(0)).unwrap(),
            0x0002_0100
        );
        assert_eq!(
            evaluate(b"RGBA(1, 2, 3, 4)", |_| Ok(0)).unwrap(),
            0x0403_0201
        );
        assert_eq!(
            evaluate(b"ARGB(4, 1, 2, 3)", |_| Ok(0)).unwrap(),
            0x0401_0203
        );
    }

    #[test]
    fn extended_math_functions_cover_mahost_and_standard_builtins() {
        // Real MAHOST START.SCN expressions:
        let diag = evaluate_real(b"sqrt(2*pow(max({sx}i,{sy}i),2))", |var| match var {
            Variable::Named(b"sx") => Ok(400),
            Variable::Named(b"sy") => Ok(300),
            _ => bail!("unexpected variable"),
        })
        .unwrap();
        assert!((diag - (2.0f64 * 400.0 * 400.0).sqrt()).abs() < 1e-12);

        let angle = evaluate_real(
            b"atan2(-_Z002i,_Z003i)*180.0/{PI}f+180.0",
            |var| match var {
                Variable::Bank { bank: 8, index: 2 } => Ok((-1i32) as u32),
                Variable::Bank { bank: 8, index: 3 } => Ok(1),
                Variable::Named(b"PI") => Ok(std::f32::consts::PI.to_bits()),
                _ => bail!("unexpected variable"),
            },
        )
        .unwrap();
        assert!((angle - 225.0).abs() < 1e-4);

        for (expr, expected) in [
            ("min(3, -5)", -5.0),
            ("MAX(3, -5)", 3.0),
            ("fabs(-2.5)", 2.5),
            ("asin(1)", std::f64::consts::FRAC_PI_2),
            ("acos(0)", std::f64::consts::FRAC_PI_2),
            ("sinh(0)", 0.0),
            ("cosh(0)", 1.0),
            ("tanh(0)", 0.0),
            ("exp(0)", 1.0),
            ("log(1)", 0.0),
            ("log10(1000)", 3.0),
            ("log2(8)", 3.0),
            ("floor(2.9)", 2.0),
            ("ceil(2.1)", 3.0),
            ("round(2.6)", 3.0),
            ("trunc(-2.9)", -2.0),
            ("int(-2.9)", -2.0),
            ("fmod(5.5, 2.0)", 1.5),
            ("hypot(3, 4)", 5.0),
            ("clamp(15, 0, 10)", 10.0),
        ] {
            let result = evaluate_real(expr.as_bytes(), |_| Ok(0)).unwrap();
            assert!((result - expected).abs() < 1e-12, "{expr}: {result}");
        }
        for invalid in [
            "max(1)",
            "min(1,2,3)",
            "atan2(1)",
            "asin(2)",
            "log(0)",
            "fmod(1, 0)",
            "clamp(5, 10, 0)",
        ] {
            assert!(
                evaluate_real(invalid.as_bytes(), |_| Ok(0)).is_err(),
                "{invalid}"
            );
        }
    }

    #[test]
    fn trigonometric_functions_use_radians_and_accept_nested_float_variables() {
        for (expression, expected) in [
            ("sin(0)", 0.0),
            ("cos(0)", 1.0),
            ("tan(0)", 0.0),
            ("atan(0)", 0.0),
            ("sin(1)", 0.8414709848078965),
            ("cos(1)", 0.5403023058681398),
            ("tan(1)", 1.5574077246549023),
            ("atan(1)", std::f64::consts::FRAC_PI_4),
            ("sin(-1)", -0.8414709848078965),
            ("sin(atan(1))", std::f64::consts::FRAC_1_SQRT_2),
        ] {
            let result = evaluate_real(expression.as_bytes(), |_| Ok(0)).unwrap();
            assert!((result - expected).abs() < 1e-12, "{expression}: {result}");
        }
        let result =
            evaluate_real(
                b"(sin(_Z012f)*(_Z016i-_Z014i))+_Z014i",
                |variable| match variable {
                    Variable::Bank { bank: 8, index: 12 } => Ok(1.0f32.to_bits()),
                    Variable::Bank { bank: 8, index: 14 } => Ok((-100i32) as u32),
                    Variable::Bank { bank: 8, index: 16 } => Ok(100),
                    _ => bail!("unexpected variable"),
                },
            )
            .unwrap();
        assert!((result - 68.2941969615793).abs() < 1e-12);
        for invalid in ["sin()", "cos(1,2)", "tan(1", "atan(1,2)"] {
            assert!(evaluate_real(invalid.as_bytes(), |_| Ok(0)).is_err());
        }
    }

    #[test]
    fn comparisons_and_logical_operators_use_native_precedence_and_eager_operands() {
        for value in [0, 100, 50] {
            assert_eq!(
                evaluate(b"({z}==0)||({z}==100)", |_| Ok(value)).unwrap(),
                u32::from(value != 50)
            );
        }
        for (expression, expected) in [
            ("1+2==3", 1),
            ("2==2*4", 4),
            ("0||2+3", 4),
            ("1||0&&0", 0),
            ("2!=3", 1),
            ("2<=2", 1),
            ("2>=3", 0),
            ("-1<0", 1),
            ("3>2", 1),
            ("3&1", 1),
            ("3^1", 2),
            ("1|2", 3),
            ("4>>1", 2),
            ("1<<2", 4),
        ] {
            assert_eq!(
                evaluate(expression.as_bytes(), |_| Ok(0)).unwrap(),
                expected,
                "{expression}"
            );
        }
        let reads = std::cell::Cell::new(0);
        assert_eq!(
            evaluate(b"1||{rhs}", |_| {
                reads.set(reads.get() + 1);
                Ok(0)
            })
            .unwrap(),
            1
        );
        assert_eq!(reads.get(), 1);
        assert!(evaluate(b"1||(1/0)", |_| Ok(0)).is_err());
        assert!(evaluate(b"0&&{missing}", |_| bail!("undefined variable")).is_err());
    }
    #[test]
    fn rejects_unsupported_syntax_missing_variables_and_unbounded_work() {
        for bytes in [
            b"".as_slice(),
            b"1/0",
            b"1%0",
            b"1%0.5",
            b"(-2147483648)%-1",
            b"{array[1]}",
            b"{missing}",
            b"1=2",
            b"1+",
            b"pow(2)",
            b"pow(2,3,4)",
            b"sqrt(-1)",
            b"sqrt(1,2)",
            b"abs()",
            b"unknown(1)",
            b"(1",
            b"9007199254740992+1",
            b"_Q000",
            b"_Z0",
            b"_L00x",
            b"_D1000",
        ] {
            assert!(evaluate(bytes, |_| bail!("undefined variable")).is_err());
        }
        assert!(evaluate(&vec![b'-'; 4097], |_| Ok(0)).is_err());
        for bits in [
            f32::NAN.to_bits(),
            f32::INFINITY.to_bits(),
            f32::MAX.to_bits(),
        ] {
            assert!(evaluate_real(b"{value}f", |_| Ok(bits)).is_err());
        }
        assert!(
            evaluate(
                format!("{}1{}", "(".repeat(64), ")".repeat(64)).as_bytes(),
                |_| Ok(0)
            )
            .is_err()
        );
    }
}
