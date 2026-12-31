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
enum ExprFn {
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
    Pow,
    Atan2,
    Min,
    Max,
    Fmod,
    Hypot,
    Rgb,
    Clamp,
    Rgba,
    Argb,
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
            b"abs" => Some(Self::Abs),
            b"fabs" => Some(Self::Fabs),
            b"sqrt" => Some(Self::Sqrt),
            b"sin" => Some(Self::Sin),
            b"cos" => Some(Self::Cos),
            b"tan" => Some(Self::Tan),
            b"asin" => Some(Self::Asin),
            b"acos" => Some(Self::Acos),
            b"atan" => Some(Self::Atan),
            b"sinh" => Some(Self::Sinh),
            b"cosh" => Some(Self::Cosh),
            b"tanh" => Some(Self::Tanh),
            b"exp" => Some(Self::Exp),
            b"log" => Some(Self::Log),
            b"log10" => Some(Self::Log10),
            b"log2" => Some(Self::Log2),
            b"floor" => Some(Self::Floor),
            b"ceil" => Some(Self::Ceil),
            b"round" => Some(Self::Round),
            b"trunc" => Some(Self::Trunc),
            b"int" => Some(Self::Int),
            b"rnd" => Some(Self::Rnd),
            b"pow" => Some(Self::Pow),
            b"atan2" => Some(Self::Atan2),
            b"min" => Some(Self::Min),
            b"max" => Some(Self::Max),
            b"fmod" => Some(Self::Fmod),
            b"hypot" => Some(Self::Hypot),
            b"rgb" => Some(Self::Rgb),
            b"clamp" => Some(Self::Clamp),
            b"rgba" => Some(Self::Rgba),
            b"argb" => Some(Self::Argb),
            _ => None,
        }
    }
    const fn arity(self) -> usize {
        match self {
            Self::Abs
            | Self::Fabs
            | Self::Sqrt
            | Self::Sin
            | Self::Cos
            | Self::Tan
            | Self::Asin
            | Self::Acos
            | Self::Atan
            | Self::Sinh
            | Self::Cosh
            | Self::Tanh
            | Self::Exp
            | Self::Log
            | Self::Log10
            | Self::Log2
            | Self::Floor
            | Self::Ceil
            | Self::Round
            | Self::Trunc
            | Self::Int
            | Self::Rnd => 1,
            Self::Pow | Self::Atan2 | Self::Min | Self::Max | Self::Fmod | Self::Hypot => 2,
            Self::Rgb | Self::Clamp => 3,
            Self::Rgba | Self::Argb => 4,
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
                let arity = func.arity();
                let mut args = [0.0f64; 4];
                for index in 0..arity {
                    if index > 0 {
                        self.spaces();
                        ensure!(
                            self.bytes.get(self.at) == Some(&b','),
                            "missing function argument separator"
                        );
                        self.at += 1;
                    }
                    args[index] = self.sum(depth + 1)?;
                }
                self.spaces();
                ensure!(
                    self.bytes.get(self.at) == Some(&b')'),
                    "missing function closing parenthesis"
                );
                self.at += 1;
                let [a, b, c, d] = args;
                let result = match func {
                    ExprFn::Abs => f64::from((a as i64 as i32).wrapping_abs()),
                    ExprFn::Fabs => a.abs(),
                    ExprFn::Sqrt => a.sqrt(),
                    // Native 401d73/401dc6/401e19/401e45 use x87 radians.
                    ExprFn::Sin => a.sin(),
                    ExprFn::Cos => a.cos(),
                    ExprFn::Tan => a.tan(),
                    ExprFn::Asin => a.asin(),
                    ExprFn::Acos => a.acos(),
                    ExprFn::Atan => a.atan(),
                    ExprFn::Sinh => a.sinh(),
                    ExprFn::Cosh => a.cosh(),
                    ExprFn::Tanh => a.tanh(),
                    ExprFn::Exp => a.exp(),
                    ExprFn::Log => a.ln(),
                    ExprFn::Log10 => a.log10(),
                    ExprFn::Log2 => a.log2(),
                    ExprFn::Floor => a.floor(),
                    ExprFn::Ceil => a.ceil(),
                    ExprFn::Round => a.round(),
                    ExprFn::Trunc => a.trunc(),
                    ExprFn::Int => f64::from(a as i64 as i32),
                    ExprFn::Rnd => f64::from((self.random)(a as i64 as u32)),
                    ExprFn::Pow => a.powf(b),
                    ExprFn::Atan2 => a.atan2(b),
                    ExprFn::Min => a.min(b),
                    ExprFn::Max => a.max(b),
                    ExprFn::Fmod => {
                        ensure!(b != 0.0, "expression remainder by zero");
                        a % b
                    }
                    ExprFn::Hypot => a.hypot(b),
                    ExprFn::Rgb => {
                        let red = (a as i64 as u32) & 0xff;
                        let green = (b as i64 as u32) & 0xff;
                        let blue = (c as i64 as u32) & 0xff;
                        f64::from(red | (green << 8) | (blue << 16))
                    }
                    ExprFn::Clamp => {
                        ensure!(b <= c, "invalid clamp bounds");
                        a.clamp(b, c)
                    }
                    ExprFn::Rgba => {
                        let red = (a as i64 as u32) & 0xff;
                        let green = (b as i64 as u32) & 0xff;
                        let blue = (c as i64 as u32) & 0xff;
                        let alpha = (d as i64 as u32) & 0xff;
                        f64::from(red | (green << 8) | (blue << 16) | (alpha << 24))
                    }
                    ExprFn::Argb => {
                        let alpha = (a as i64 as u32) & 0xff;
                        let red = (b as i64 as u32) & 0xff;
                        let green = (c as i64 as u32) & 0xff;
                        let blue = (d as i64 as u32) & 0xff;
                        f64::from(blue | (green << 8) | (red << 16) | (alpha << 24))
                    }
                };
                Self::checked(result)
            }
            b'-' => Self::checked(-self.atom(depth + 1)?),
            b'(' => {
                let value = self.sum(depth + 1)?;
                self.spaces();
                ensure!(
                    self.bytes.get(self.at) == Some(&b')'),
                    "missing expression closing parenthesis"
                );
                self.at += 1;
                if self.bytes.get(self.at) == Some(&b'i') {
                    self.at += 1;
                    Ok(f64::from(value as i64 as i32))
                } else {
                    Ok(value)
                }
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
