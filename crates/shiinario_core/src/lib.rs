//! Version selection shared by configuration, archive decoding and the VM.
pub mod coroutine;

use anyhow::{Result, ensure};
use serde::{Serialize, Serializer};

/// Bounded, non-empty logical canvas dimensions validated at configuration parse time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Viewport {
    width: u32,
    height: u32,
}

impl Viewport {
    /// Matches the maximum surface dimension accepted by the drawing subsystem.
    pub const MAX_DIMENSION: u32 = 16384;

    pub fn new(width: u32, height: u32) -> Result<Self> {
        ensure!(
            width > 0
                && height > 0
                && width <= Self::MAX_DIMENSION
                && height <= Self::MAX_DIMENSION,
            "unsupported viewport {width}x{height}"
        );
        Ok(Self { width, height })
    }

    pub const fn width(self) -> u32 {
        self.width
    }

    pub const fn height(self) -> u32 {
        self.height
    }

    pub const fn size(self) -> [u32; 2] {
        [self.width, self.height]
    }

    pub const fn rect(self) -> [i32; 4] {
        [0, 0, self.width as i32, self.height as i32]
    }
}

impl Default for Viewport {
    fn default() -> Self {
        Self {
            width: 800,
            height: 600,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MusicDialect {
    /// v2.02..=v2.35: `0686`–`068B` operate on a single implicit stream (no handle operand).
    SingleStream,
    /// v2.36+: `0686`–`068B` take a leading stream handle operand.
    MultiStream,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrawItemDialect {
    /// v2.02..=v2.36: `04BD` reads 7 base operands + flag-gated alpha/RGB, and `0x12` auto-creates globals.
    LegacyVariable,
    /// v2.37+: `04BD` always reads 8 fixed operands.
    FixedEight,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageOpDialect {
    /// v2.02..=v2.37: `055A` takes 1 operand and `055B` takes 0.
    LegacyStub,
    /// v2.38+: `055A` creates a mutable image (5 operands) and `055B` fills it (7 operands).
    MutableImage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FormatArgsDialect {
    /// v2.02: `02DA` reads its argument-list operand with GetVarAdr.
    VarAddress,
    /// v2.10+: `02DA` reads its argument-list operand as a pointer value.
    Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectMovieDialect {
    /// v2.47/v2.48: `05D5` gets volume, `05D6` sets volume.
    V247,
    /// v2.49+: `05C9` bit-31 direct surface & file-0 reuse, `05D5` sets grabber target, `05D6` waits frame.
    V249,
}

/// All version-dependent bytecode and archive layout choices in one place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineDialect {
    pub music: MusicDialect,
    pub draw_item: DrawItemDialect,
    pub image_op: ImageOpDialect,
    pub format_args: FormatArgsDialect,
    pub direct_movie: DirectMovieDialect,
    pub yield_on_repeat_poll: bool,
    pub has_decode_bin: bool,
    pub entry_name_size: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EngineVersion {
    V2_36,
    #[default]
    V2_47,
    V2_48,
    V2_49,
    V2_50,
    /// Recognized engine version that uses the available parsers on a trial basis.
    Unverified(u16),
}

impl EngineVersion {
    pub fn from_config(section: &str) -> Option<Self> {
        let minor = section
            .strip_prefix("椎名里緒 v2.")
            .or_else(|| section.strip_prefix("Rio Shiina v2."))?;
        if minor.len() != 2 || !minor.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        Self::from_scheme(2000 + minor.parse::<i128>().ok()? * 10)
    }

    pub fn from_scheme(version: i128) -> Option<Self> {
        match version {
            2360 => Some(Self::V2_36),
            2470 => Some(Self::V2_47),
            2480 => Some(Self::V2_48),
            2490 => Some(Self::V2_49),
            2500 => Some(Self::V2_50),
            2000..=2990 if version % 10 == 0 => Some(Self::Unverified((version / 10) as u16)),
            _ => None,
        }
    }

    pub const fn number(self) -> u16 {
        match self {
            Self::V2_36 => 236,
            Self::V2_47 => 247,
            Self::V2_48 => 248,
            Self::V2_49 => 249,
            Self::V2_50 => 250,
            Self::Unverified(number) => number,
        }
    }

    /// Single source of truth for version-dependent bytecode and archive behavior.
    pub const fn dialect(self) -> EngineDialect {
        let n = self.number();
        EngineDialect {
            music: if n < 236 {
                MusicDialect::SingleStream
            } else {
                MusicDialect::MultiStream
            },
            draw_item: if n <= 236 {
                DrawItemDialect::LegacyVariable
            } else {
                DrawItemDialect::FixedEight
            },
            image_op: if n <= 237 {
                ImageOpDialect::LegacyStub
            } else {
                ImageOpDialect::MutableImage
            },
            format_args: if n == 202 {
                FormatArgsDialect::VarAddress
            } else {
                FormatArgsDialect::Value
            },
            direct_movie: if n >= 249 {
                DirectMovieDialect::V249
            } else {
                DirectMovieDialect::V247
            },
            yield_on_repeat_poll: n < 236,
            has_decode_bin: n >= 237,
            entry_name_size: if n <= 236 { 16 } else { 32 },
        }
    }

    /// Number of addressable image slots for this engine version.
    /// v2.02..v2.49 allocate 256 slots; v2.50 expands the table to 1024.
    pub const fn max_image_slots(self) -> u32 {
        if self.number() >= 250 { 1024 } else { 256 }
    }

    /// Add this diagnostic only after a parser fails. Recognition is not a support check.
    pub fn failure_context(self) -> Option<String> {
        matches!(self, Self::Unverified(_)).then(|| {
            format!(
                "parsing failed for unverified ShiinaRio v{}.{:02}. Version compatibility is not established",
                self.number() / 100,
                self.number() % 100
            )
        })
    }

    /// Values returned by SCN opcode 03c0 in the original executables.
    pub const fn program_info(self) -> [u32; 2] {
        match self {
            Self::V2_36 => [236, 20050900],
            // The original stamp ends in 00. Startup tests bit 0 of this value.
            Self::V2_47 => [247, 20090400],
            Self::V2_48 => [248, 20101101],
            Self::V2_49 => [249, 20110301],
            Self::V2_50 => [250, 20120101],
            // Preserve the reported version. The original build date is unknown.
            Self::Unverified(number) => [number as u32, 0],
        }
    }
}

impl Serialize for EngineVersion {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&format!(
            "椎名里緒 v{}.{:02}",
            self.number() / 100,
            self.number() % 100
        ))
    }
}
