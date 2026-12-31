//! Declarative polyfills for the supported Windows DLL calls (SCN opcode `0x01a4`).

use super::*;
use std::marker::PhantomData;
use std::num::NonZeroU32;

/// Validated memory write whose byte slice length matches its target range by construction.
pub(super) struct CheckedMemoryWrite {
    range: MemoryRange,
    bytes: Vec<u8>,
}

impl CheckedMemoryWrite {
    pub(super) fn into_parts(self) -> (MemoryRange, Vec<u8>) {
        (self.range, self.bytes)
    }
}

/// Closed set of effects a DLL polyfill can produce.
pub(super) enum DllOutcome {
    Immediate(u32),
    MemoryWrite {
        write: CheckedMemoryWrite,
        result: u32,
    },
    Platform {
        request: PlatformRequest,
        byte_destination: Option<u32>,
    },
}

impl DllOutcome {
    fn platform(request: PlatformRequest) -> Self {
        Self::Platform {
            request,
            byte_destination: None,
        }
    }

    fn platform_bytes(request: PlatformRequest, byte_destination: u32) -> Self {
        Self::Platform {
            request,
            byte_destination: Some(byte_destination),
        }
    }

    fn gdi(command: GdiCommand) -> Self {
        Self::platform(PlatformRequest::Gdi(command))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CallingConvention {
    Stdcall,
}

impl CallingConvention {
    fn parse(raw: u32) -> Option<Self> {
        match raw {
            1 => Some(Self::Stdcall),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DllModule {
    User32,
    Kernel32,
    Gdi32,
}

impl DllModule {
    fn parse(name: &str) -> Option<Self> {
        const MODULES: &[(&str, DllModule)] = &[
            ("user32.dll", DllModule::User32),
            ("kernel32.dll", DllModule::Kernel32),
            ("gdi32.dll", DllModule::Gdi32),
        ];
        MODULES
            .iter()
            .find(|(expected, _)| name.eq_ignore_ascii_case(expected))
            .map(|&(_, module)| module)
    }
}

struct ArgCursor<'a> {
    vm: &'a BinaryVm,
    remaining: &'a [u32],
}

impl<'a> ArgCursor<'a> {
    fn new(vm: &'a BinaryVm, remaining: &'a [u32]) -> Self {
        Self { vm, remaining }
    }

    fn next_word(&mut self) -> Result<u32> {
        let (&word, rest) = self
            .remaining
            .split_first()
            .context("missing DLL argument")?;
        self.remaining = rest;
        Ok(word)
    }

    fn finish(self) -> Result<()> {
        ensure!(
            self.remaining.is_empty(),
            "unexpected trailing DLL arguments ({} remaining)",
            self.remaining.len()
        );
        Ok(())
    }
}

trait FromDllArgs: Sized {
    fn decode(cursor: &mut ArgCursor<'_>) -> Result<Self>;
}

impl FromDllArgs for u32 {
    fn decode(cursor: &mut ArgCursor<'_>) -> Result<Self> {
        cursor.next_word()
    }
}

impl FromDllArgs for i32 {
    fn decode(cursor: &mut ArgCursor<'_>) -> Result<Self> {
        Ok(cursor.next_word()? as i32)
    }
}

/// Requires an explicit zero argument (e.g. `NULL` handle or `lpSecurityAttributes`).
struct Null;

impl FromDllArgs for Null {
    fn decode(cursor: &mut ArgCursor<'_>) -> Result<Self> {
        let value = cursor.next_word()?;
        ensure!(value == 0, "expected null (0) DLL argument, got {value:#x}");
        Ok(Self)
    }
}

/// Accepts either an empty argument list or a single dummy `0`.
struct OptionalZero;

impl FromDllArgs for OptionalZero {
    fn decode(cursor: &mut ArgCursor<'_>) -> Result<Self> {
        match cursor.remaining {
            [] => Ok(Self),
            [0] => {
                cursor.remaining = &[];
                Ok(Self)
            }
            _ => bail!("expected no arguments or a single 0"),
        }
    }
}

/// Proof token that a pointer argument addresses at least `N` valid VM bytes.
struct ValidBuf<const N: usize>;

impl<const N: usize> FromDllArgs for ValidBuf<N> {
    fn decode(cursor: &mut ArgCursor<'_>) -> Result<Self> {
        let address = cursor.next_word()?;
        cursor.vm.memory_range(address, N)?;
        Ok(Self)
    }
}

/// Decoded NUL-terminated string argument from VM memory.
struct DllString(String);

impl FromDllArgs for DllString {
    fn decode(cursor: &mut ArgCursor<'_>) -> Result<Self> {
        let address = cursor.next_word()?;
        Ok(Self(cursor.vm.string(address)?))
    }
}

/// Validated `(address, capacity)` output buffer pair with non-zero capacity.
struct OutBuf {
    address: u32,
    capacity: NonZeroU32,
}

impl FromDllArgs for OutBuf {
    fn decode(cursor: &mut ArgCursor<'_>) -> Result<Self> {
        let address = cursor.next_word()?;
        let raw_capacity = cursor.next_word()?;
        let capacity = NonZeroU32::new(raw_capacity).context("module filename capacity is zero")?;
        cursor.vm.memory_range(address, capacity.get() as usize)?;
        Ok(Self { address, capacity })
    }
}

trait SizedStructSpec {
    const NAME: &'static str;
    const ALLOWED_SIZES: &'static [u32];
}

struct MemoryStatusExSpec;
impl SizedStructSpec for MemoryStatusExSpec {
    const NAME: &'static str = "MEMORYSTATUSEX";
    const ALLOWED_SIZES: &'static [u32] = &[64];
}

struct OsVersionInfoASpec;
impl SizedStructSpec for OsVersionInfoASpec {
    const NAME: &'static str = "OSVERSIONINFOA";
    const ALLOWED_SIZES: &'static [u32] = &[148, 156];
}

/// Validated Win32 self-sized output struct whose leading `u32` matches `S::ALLOWED_SIZES`.
struct SizedOutBuf<S: SizedStructSpec> {
    range: MemoryRange,
    size: u32,
    _spec: PhantomData<S>,
}

impl<S: SizedStructSpec> FromDllArgs for SizedOutBuf<S> {
    fn decode(cursor: &mut ArgCursor<'_>) -> Result<Self> {
        let address = cursor.next_word()?;
        let size_bytes: [u8; 4] = cursor
            .vm
            .memory_read(address, 4)?
            .try_into()
            .map_err(|_| anyhow::anyhow!("truncated {} size header", S::NAME))?;
        let size = u32::from_le_bytes(size_bytes);
        ensure!(
            S::ALLOWED_SIZES.contains(&size),
            "unsupported {} size {size}",
            S::NAME
        );
        let range = cursor.vm.memory_range(address, size as usize)?;
        Ok(Self {
            range,
            size,
            _spec: PhantomData,
        })
    }
}

impl<S: SizedStructSpec> SizedOutBuf<S> {
    fn into_write(self, fill: impl FnOnce(&mut [u8])) -> CheckedMemoryWrite {
        let mut bytes = vec![0u8; self.size as usize];
        bytes[0..4].copy_from_slice(&self.size.to_le_bytes());
        fill(&mut bytes);
        CheckedMemoryWrite {
            range: self.range,
            bytes,
        }
    }
}

fn global_memory_status_ex(buf: SizedOutBuf<MemoryStatusExSpec>) -> DllOutcome {
    let write = buf.into_write(|status| {
        status[4..8].copy_from_slice(&25u32.to_le_bytes()); // dwMemoryLoad
        let phys_total: u64 = 4 * 1024 * 1024 * 1024;
        let phys_avail: u64 = 2 * 1024 * 1024 * 1024;
        let virt_total: u64 = 2 * 1024 * 1024 * 1024;
        let virt_avail: u64 = 1024 * 1024 * 1024;
        status[8..16].copy_from_slice(&phys_total.to_le_bytes());
        status[16..24].copy_from_slice(&phys_avail.to_le_bytes());
        status[24..32].copy_from_slice(&phys_total.to_le_bytes());
        status[32..40].copy_from_slice(&phys_avail.to_le_bytes());
        status[40..48].copy_from_slice(&virt_total.to_le_bytes());
        status[48..56].copy_from_slice(&virt_avail.to_le_bytes());
    });
    DllOutcome::MemoryWrite { write, result: 1 }
}

fn get_version_ex_a(buf: SizedOutBuf<OsVersionInfoASpec>) -> DllOutcome {
    let write = buf.into_write(|info| {
        // Report Windows 7 SP1 (6.1.7601, VER_PLATFORM_WIN32_NT).
        info[4..8].copy_from_slice(&6u32.to_le_bytes());
        info[8..12].copy_from_slice(&1u32.to_le_bytes());
        info[12..16].copy_from_slice(&7601u32.to_le_bytes());
        info[16..20].copy_from_slice(&2u32.to_le_bytes());
    });
    DllOutcome::MemoryWrite { write, result: 1 }
}

macro_rules! dll_shims {
    (
        $(
            $convention:ident $module:ident {
                $(
                    fn $symbol:ident ( $($arg:tt : $ty:ty),* $(,)? ) -> $body:expr ;
                )*
            }
        )*
    ) => {
        fn dispatch_known(
            vm: &BinaryVm,
            convention: CallingConvention,
            module: DllModule,
            symbol: &str,
            arguments: &[u32],
        ) -> Option<Result<DllOutcome>> {
            match (convention, module, symbol) {
                $(
                    $(
                        (CallingConvention::$convention, DllModule::$module, stringify!($symbol)) => Some((|| {
                            let mut cursor = ArgCursor::new(vm, arguments);
                            $(
                                let $arg: $ty = <$ty as FromDllArgs>::decode(&mut cursor)?;
                            )*
                            cursor.finish()?;
                            Ok($body)
                        })()),
                    )*
                )*
                _ => None,
            }
        }
    };
}

dll_shims! {
    Stdcall User32 {
        // Portable host default, in milliseconds.
        fn GetDoubleClickTime(_: OptionalZero) -> DllOutcome::Immediate(500);
        fn GetMessageExtraInfo(_: OptionalZero) -> DllOutcome::Immediate(0);
        // Main window handle is 0 in the portable host.
        fn GetForegroundWindow(_: OptionalZero) -> DllOutcome::Immediate(0);
        // Validate the 16-byte RECT buffer; presentation scales the client area.
        fn AdjustWindowRect(_rect: ValidBuf<16>, _style: u32, _menu: u32) -> DllOutcome::Immediate(1);
        fn SetMenuItemInfoW(_menu: u32, _item: u32, _by_pos: u32, _info: ValidBuf<48>) -> DllOutcome::Immediate(1);
    }

    Stdcall Kernel32 {
        fn GlobalMemoryStatusEx(buf: SizedOutBuf<MemoryStatusExSpec>) -> global_memory_status_ex(buf);
        fn GetVersionExA(buf: SizedOutBuf<OsVersionInfoASpec>) -> get_version_ex_a(buf);
        fn GetModuleFileNameA(_module: Null, out: OutBuf) -> DllOutcome::platform_bytes(
            PlatformRequest::ModuleFileName { capacity: out.capacity.get() },
            out.address,
        );
        fn CreateDirectoryA(path: DllString, _security: Null) -> DllOutcome::platform(
            PlatformRequest::CreateDirectory { path: path.0 },
        );
    }

    Stdcall Gdi32 {
        fn CreateSolidBrush(color: u32) -> DllOutcome::gdi(GdiCommand::CreateSolidBrush { color });
        fn CreatePen(style: u32, width: i32, color: u32) -> DllOutcome::gdi(GdiCommand::CreatePen {
            style,
            width,
            color,
        });
        fn SelectObject(dc: u32, object: u32) -> DllOutcome::gdi(GdiCommand::SelectObject { dc, object });
        fn DeleteObject(object: u32) -> DllOutcome::gdi(GdiCommand::DeleteObject { object });
        fn Ellipse(dc: u32, left: i32, top: i32, right: i32, bottom: i32) -> DllOutcome::gdi(GdiCommand::Ellipse {
            dc,
            rect: [left, top, right, bottom],
        });
    }
}

impl BinaryVm {
    pub(super) fn dispatch_dll(
        &self,
        convention: u32,
        module: &str,
        symbol: &str,
        arguments: &[u32],
    ) -> Result<DllOutcome> {
        let parsed = CallingConvention::parse(convention)
            .zip(DllModule::parse(module))
            .and_then(|(conv, module)| dispatch_known(self, conv, module, symbol, arguments));

        match parsed {
            Some(result) => {
                result.with_context(|| format!("invalid arguments for {module}!{symbol}"))
            }
            None => bail!("unsupported DLL call {module}!{symbol} (convention {convention})"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn operand(value: u32) -> Vec<u8> {
        [vec![4], value.to_le_bytes().to_vec()].concat()
    }

    fn dll_call(convention: u32, module: &str, symbol: &str, values: &[u32]) -> Vec<u8> {
        let mut args = operand(convention);
        args.push(0x10);
        args.extend_from_slice(module.as_bytes());
        args.push(0);
        args.push(0x10);
        args.extend_from_slice(symbol.as_bytes());
        args.push(0);
        args.extend(values.iter().flat_map(|v| operand(*v)));
        args.extend([0xff, 12, 0, 0]);
        [0x01a4u16.to_le_bytes().to_vec(), args].concat()
    }

    #[test]
    fn sized_struct_and_buffer_shims_validate_invariants() -> Result<()> {
        let addr = 0x2000_0000;

        // GlobalMemoryStatusEx: writes 64-byte MEMORYSTATUSEX and returns 1.
        let mut mem_buf = vec![0u8; 64];
        mem_buf[0..4].copy_from_slice(&64u32.to_le_bytes());
        let mut vm = BinaryVm::new(
            "mem.scn",
            dll_call(1, "KERNEL32.DLL", "GlobalMemoryStatusEx", &[addr]),
        )?;
        vm.allocations.insert(addr, mem_buf);
        vm.step()?;
        assert_eq!(vm.banks[&12][0], 1);
        let out = vm.memory_read(addr, 64)?;
        assert_eq!(u32::from_le_bytes(out[0..4].try_into().unwrap()), 64);
        assert_eq!(u32::from_le_bytes(out[4..8].try_into().unwrap()), 25);

        // GetVersionExA: accepts 148 and 156, rejects other sizes.
        for size in [148u32, 156u32] {
            let mut ver_buf = vec![0u8; size as usize];
            ver_buf[0..4].copy_from_slice(&size.to_le_bytes());
            let mut vm = BinaryVm::new(
                "ver.scn",
                dll_call(1, "kernel32.dll", "GetVersionExA", &[addr]),
            )?;
            vm.allocations.insert(addr, ver_buf);
            vm.step()?;
            assert_eq!(vm.banks[&12][0], 1);
            let out = vm.memory_read(addr, 20)?;
            assert_eq!(u32::from_le_bytes(out[0..4].try_into().unwrap()), size);
            assert_eq!(u32::from_le_bytes(out[4..8].try_into().unwrap()), 6);
            assert_eq!(u32::from_le_bytes(out[8..12].try_into().unwrap()), 1);
            assert_eq!(u32::from_le_bytes(out[12..16].try_into().unwrap()), 7601);
            assert_eq!(u32::from_le_bytes(out[16..20].try_into().unwrap()), 2);
        }

        let mut bad_ver = vec![0u8; 64];
        bad_ver[0..4].copy_from_slice(&64u32.to_le_bytes());
        let mut vm = BinaryVm::new(
            "bad-ver.scn",
            dll_call(1, "kernel32.dll", "GetVersionExA", &[addr]),
        )?;
        vm.allocations.insert(addr, bad_ver);
        assert!(vm.step().is_err());

        // ValidBuf shims & OptionalZero shims.
        let mut vm = BinaryVm::new(
            "user32.scn",
            [
                dll_call(1, "user32.dll", "AdjustWindowRect", &[addr, 0, 0]),
                dll_call(1, "user32.dll", "SetMenuItemInfoW", &[0, 0, 0, addr]),
                dll_call(1, "user32.dll", "GetMessageExtraInfo", &[0]),
                dll_call(1, "user32.dll", "GetForegroundWindow", &[]),
            ]
            .concat(),
        )?;
        vm.allocations.insert(addr, vec![0u8; 48]);
        for expected in [1, 1, 0, 0] {
            vm.step()?;
            assert_eq!(vm.banks[&12][0], expected);
        }

        // Wrong convention or non-zero OptionalZero must fail without advancing pc.
        for code in [
            dll_call(2, "user32.dll", "GetDoubleClickTime", &[]),
            dll_call(1, "user32.dll", "GetDoubleClickTime", &[1]),
            dll_call(1, "kernel32.dll", "GetModuleFileNameA", &[1, addr, 16]),
        ] {
            let mut vm = BinaryVm::new("invalid.scn", code)?;
            vm.allocations.insert(addr, vec![0u8; 16]);
            assert!(vm.step().is_err());
            assert_eq!(vm.pc, 0);
        }

        Ok(())
    }
}
