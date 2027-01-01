//! Verified subset of the supplied v2.47 engine. See docs/SCN_RESEARCH.md.
use crate::{Event, Location, SharedMemory};
use anyhow::{Context, Result, bail, ensure};
use shiinario_core::{
    DirectMovieDialect, DrawItemDialect, EngineVersion, FormatArgsDialect, ImageOpDialect,
    MusicDialect, Viewport,
};
use std::sync::Arc;
mod compat;
mod dll;
mod image_memory;
pub mod scan;
mod text_execution;
mod x86;
use text_execution::{AsyncText, StagedText, TextCallback, TextStringIndex};
pub use x86::audit as x86_audit;

/// The original engine stores the full operand and treats every nonzero value as
/// swapped. Input bits 0, 1 and 2 represent the first three physical mouse buttons.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MouseButtonMapping {
    pub value: u32,
}
impl MouseButtonMapping {
    pub fn map_buttons(self, physical: u8) -> u8 {
        let buttons = physical & 7;
        if self.value == 0 {
            buttons
        } else {
            ((buttons & 1) << 1) | ((buttons & 2) >> 1) | (buttons & 4)
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SurfacePoint {
    pub id: u32,
    pub x: i32,
    pub y: i32,
}
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SurfaceBlend {
    pub destination: SurfacePoint,
    pub sources: [SurfacePoint; 2],
    pub size: [i32; 2],
    pub weights: [u32; 2],
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ImagePoint {
    pub id: u32,
    pub frame: u32,
    pub x: i32,
    pub y: i32,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ImageBlend {
    pub destination: ImagePoint,
    pub sources: [ImagePoint; 2],
    pub size: [i32; 2],
    pub weights: [u32; 2],
}
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SurfaceCopy {
    pub destination: SurfacePoint,
    pub source: SurfacePoint,
    pub size: [i32; 2],
}
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ImageCopy {
    pub destination: ImagePoint,
    pub source: ImagePoint,
    pub size: [i32; 2],
}
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SurfaceArithmetic {
    pub copy: SurfaceCopy,
    pub amount: u32,
    pub subtract: bool,
}
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SurfaceWave {
    pub copy: SurfaceCopy,
    pub phase: u32,
    pub step: u32,
    pub amplitude: i32,
    pub vertical: bool,
}
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SurfaceRipple {
    pub destination: u32,
    pub source: u32,
    pub phase: i32,
    pub frequency: i32,
    pub amplitude: i32,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub enum GdiCommand {
    CreateSolidBrush { color: u32 },
    CreatePen { style: u32, width: i32, color: u32 },
    SelectObject { dc: u32, object: u32 },
    DeleteObject { object: u32 },
    Ellipse { dc: u32, rect: [i32; 4] },
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ImageBoxBlur {
    pub destination: [u32; 2],
    pub destination_rect: [i32; 4],
    pub source: [u32; 2],
    pub source_origin: [i32; 2],
    pub radius: [u32; 2],
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct RectCrossfade {
    pub destination: [i32; 2],
    pub size: [i32; 2],
    pub from: i32,
    pub from_origin: [i32; 2],
    pub to: u32,
    pub to_origin: [i32; 2],
    pub duration_ms: u32,
    pub flags: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct CustomBitmapGlyph {
    pub code: u16,
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// 0574 uses IEEE-754 f32 bit patterns for angle (degrees) and x/y scales.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ImageAffine {
    pub destination: [u32; 2],
    pub destination_rect: [u32; 4],
    pub source: [u32; 2],
    pub source_rect: [u32; 4],
    pub center: [i32; 2],
    pub transform: [u32; 3],
    pub flags: u32,
    pub background: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SurfaceCapture {
    pub image: u32,
    pub frame: u32,
    pub destination: [i32; 2],
    pub size: [i32; 2],
    pub source: SurfacePoint,
}
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SurfaceStretch {
    pub destination: SurfacePoint,
    pub destination_size: [i32; 2],
    pub source: SurfacePoint,
    pub source_size: [i32; 2],
    pub mode: u32,
}
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct MaskTransition {
    pub destination: u32,
    pub first: u32,
    pub second: Option<u32>,
    pub mask: u32,
    pub flags: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ImageDraw {
    pub image: u32,
    pub frame: u32,
    pub flags: u32,
    pub layer: u32,
    pub x: i32,
    pub y: i32,
    pub extra: [u32; 2],
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub enum SoundCommand {
    Play { flags: u32 },
    Stop,
    Release,
    Volume { attenuation: i32 },
    Pan { attenuation: i32 },
    Frequency { hz: u32 },
    Status,
}

/// Legacy movie controls (05b4..05c3). Times are in milliseconds.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub enum MovieCommand {
    Open {
        name: String,
        flags: u32,
        surface: u32,
        play: bool,
    },
    Stop,
    Close,
    DrawToSurface {
        surface: u32,
        position: [i32; 2],
    },
    SetTarget {
        surface: u32,
        position: [i32; 2],
    },
    WaitFrame,
    Pause,
    Play,
    Status,
    Position,
    Seek {
        milliseconds: u32,
    },
    LoopCount,
    Dimensions,
    Update {
        present: bool,
    },
    Rect {
        rect: [i32; 4],
    },
    Volume,
    SetVolume {
        percent: u32,
    },
}

/// Requests are explicit so a headless trace cannot invent operating-system results.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub enum PlatformRequest {
    EngineIntegrity,
    ModuleFileName {
        capacity: u32,
    },
    FadeFrame {
        from: u32,
        to: u32,
        duration: u32,
    },
    CreateEdit {
        text: String,
        rect: [i32; 4],
    },
    DestroyEdit {
        window: u32,
    },
    WindowText {
        window: u32,
        capacity: u32,
    },
    ImageStride {
        image: u32,
        frame: u32,
    },
    ImagePixels {
        image: u32,
        frame: u32,
        position: [u32; 2],
    },
    PostWindowMessage {
        window: u32,
        message: u32,
        wparam: u32,
        lparam: u32,
    },
    Movie {
        id: u32,
        command: MovieCommand,
    },
    DirectMovie {
        id: u32,
        command: MovieCommand,
    },
    PlayMovies {
        ids: Vec<u32>,
    },
    PlayDirectMovies {
        ids: Vec<u32>,
    },
    DirectShowAvailable,
    BoxBlurImage(ImageBoxBlur),
    ArchiveFileExists {
        archive: Option<String>,
        name: String,
    },
    DrawBitmapGlyph {
        surface: u32,
        position: [i32; 2],
        width: u32,
        height: u32,
        color: [u8; 3],
        pixels: Vec<u8>,
    },
    CrossfadeRect(RectCrossfade),
    GetAudioStreamElapsed {
        handle: u32,
    },
    CopyArchiveFile {
        folder: String,
        name: String,
    },
    /// Controls plus bit 16 for the WM_CHAR-style latch. A clear only resets
    /// that latch; it does not consume physical button/key state.
    TextInput {
        clear: bool,
    },
    DrawGlyph {
        surface: u32,
        position: [i32; 2],
        character: char,
        style: crate::TextStyle,
    },
    DrawImageGlyph {
        image: u32,
        frame: u32,
        position: [i32; 2],
        character: char,
        style: crate::TextStyle,
    },
    Sound {
        id: u32,
        command: SoundCommand,
    },
    ReadKeyState {
        key: u32,
    },
    ReadControls,
    /// Focused keyboard/mouse controls plus the configured joystick input.
    ReadMergedControls,
    ReadRepeatedControls,
    /// Device-zero direction bits and the complete raw button word.
    ReadJoystick,
    ReadMouseButtons,
    ReadScanKey {
        scan: u32,
    },
    ReadRepeatedScanKey {
        scan: u32,
    },
    CursorPosition,
    MapCursor {
        point: [i32; 2],
    },
    HitTestImages {
        x: i32,
        y: i32,
        items: Vec<ImageDraw>,
    },
    ImageBounds {
        id: u32,
        frame: u32,
    },
    ImageFrameExists {
        id: u32,
        frame: u32,
    },
    SetImageOrigin {
        id: u32,
        frame: u32,
        position: [i32; 2],
    },
    ImageOrigin {
        id: u32,
        frame: u32,
    },
    DrawImages {
        id: u32,
        items: Vec<ImageDraw>,
        /// Optional left/top/right/bottom clipping rectangle.
        clip: Option<[i32; 4]>,
    },
    /// Logical left/top/right/bottom; request repaint without clearing.
    InvalidateRect {
        rect: [i32; 4],
    },
    UpdateWindow,
    ValidateRect {
        rect: [i32; 4],
    },
    MessageBox {
        text: String,
        title: String,
        flags: u32,
    },
    EnumerateFonts {
        charset: u32,
    },
    WaitControl {
        mask: u32,
    },
    DrawingContext {
        surface: u32,
    },
    Gdi(GdiCommand),
    BlendSurfaces(SurfaceBlend),
    BlendImages(ImageBlend),
    /// Copy working pixels without requesting a window paint (e.g. 0500).
    CopySurface(SurfaceCopy),
    /// Native 04e2 also invalidates the copied screen rectangle.
    CopySurfaceAndInvalidate(SurfaceCopy),
    BitBlt {
        copy: SurfaceCopy,
        raster_operation: u32,
    },
    PixelateSurface {
        copy: SurfaceCopy,
        block_size: i32,
    },
    AffineImage(ImageAffine),
    StretchSurface(SurfaceStretch),
    DrawImageIntoImage {
        destination: [u32; 2],
        position: [i32; 2],
        source: [u32; 2],
    },
    CaptureSurface(SurfaceCapture),
    CopyImage(ImageCopy),
    ArithmeticSurface(SurfaceArithmetic),
    WaveSurface(SurfaceWave),
    RippleSurface(SurfaceRipple),
    PresentSurface {
        source: u32,
        level: u32,
        update: bool,
    },
    MaskTransition(MaskTransition),
    SurfacePixels {
        id: u32,
    },
    FillSurface {
        id: u32,
        rect: [i32; 4],
        color: [u8; 3],
    },
    ClearSurface {
        id: u32,
    },
    SetAudioStreamVolume {
        handle: u32,
        percent: u32,
    },
    GetAudioStreamVolume {
        handle: u32,
    },
    GetAudioStreamStatus {
        handle: u32,
    },
    GetAudioStreamFrequency {
        handle: u32,
    },
    GetAudioStreamDuration {
        handle: u32,
    },
    SetAudioStreamLoop {
        handle: u32,
        start_ms: u32,
        end_ms: u32,
        repeats: u32,
    },
    SetCursorPosition {
        position: [i32; 2],
    },
    FadeAudioStream {
        handle: u32,
        interval: u32,
        step: i32,
        target: u32,
    },
    StopAudioStream {
        handle: u32,
    },
    PauseAudioStream {
        handle: u32,
        paused: bool,
    },
    ReleaseAudioStream {
        handle: u32,
    },
    PlayAudioStream {
        handle: u32,
        flags: u32,
    },
    CreateAudioStream {
        address: u32,
        flags: u32,
    },
    AssetSizes {
        name: String,
    },
    ReadAssetInto {
        name: String,
        address: u32,
    },
    OpenFile {
        name: String,
        access: u32,
    },
    CloseFile {
        handle: u32,
    },
    ReadFile {
        handle: u32,
        address: u32,
        length: u32,
    },
    WriteFileHandle {
        handle: u32,
        address: u32,
        length: u32,
    },
    SeekFile {
        handle: u32,
        distance: i32,
        origin: u32,
    },
    ReadFlags {
        name: String,
        system: bool,
    },
    WriteFlags {
        name: String,
        system: bool,
    },
    WriteFile {
        name: String,
        address: u32,
        length: u32,
    },
    LocalCalendar {
        time: bool,
    },
    LoadAsset {
        name: String,
    },
    BeginAssetLoad {
        name: String,
    },
    LoadScenario {
        id: u32,
        name: String,
        activate: bool,
    },
    InitializeAudio {
        flags: u32,
    },
    /// Release static sound buffers. OGV streams use a separate subsystem.
    ReleaseAudio,
    InitializeGraphics,
    ReleaseGraphics,
    SetFullscreen {
        enabled: bool,
    },
    SetMinimizeButton {
        enabled: bool,
    },
    SetWindowTimer {
        id: u32,
        milliseconds: u32,
    },
    KillWindowTimer {
        id: u32,
    },
    CreateSurface {
        id: u32,
        width: u32,
        height: u32,
        flags: u32,
    },
    ReleaseSurface {
        id: u32,
    },
    CpuFeatures,
    ReleaseImage {
        id: u32,
    },
    LoadImage {
        id: u32,
        name: String,
    },
    BindImageMemory {
        id: u32,
        address: u32,
    },
    LoadSound {
        id: u32,
        name: String,
        flags: u32,
    },
    LoadSoundMemory {
        id: u32,
        address: u32,
        flags: u32,
    },
    CreateImage {
        id: u32,
        width: u32,
        height: u32,
        bytes_per_pixel: u32,
        frames: u32,
    },
    CreateImageFromSurface {
        id: u32,
        surface: u32,
    },
    FillImage {
        id: u32,
        frame: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        color: u32,
    },
    /// Low 32 bits of the host monotonic clock in milliseconds.
    ClockMilliseconds,
    /// Hold the current task until wrapping clock minus epoch reaches duration.
    /// A false reply keeps this request pending, without scheduling another task.
    WaitTaskTimer {
        epoch: u32,
        duration: u32,
    },
    ReadIniInteger {
        file: String,
        section: String,
        key: String,
        default: u32,
    },
    FileExists {
        path: String,
    },
    CreateDirectory {
        path: String,
    },
    DeleteFile {
        path: String,
    },
    RenameFile {
        from: String,
        to: String,
    },
    FindMedia {
        name: String,
    },
    SetMediaRoot {
        root: String,
    },
    MouseButtons,
    SystemMetric {
        index: i32,
    },
    ReadRegistryValue {
        root: u32,
        path: String,
        name: String,
    },
    RegistryValueExists {
        root: u32,
        path: String,
        name: String,
    },
    ReadRegistryString {
        root: u32,
        path: String,
        name: String,
    },
    ProjectDirectory,
    PumpMessages,
    DisableIme,
    DeviceCaps {
        device: u32,
        index: i32,
    },
    GetClassLong {
        window: u32,
        index: i32,
    },
    SetClassLong {
        window: u32,
        index: i32,
        value: u32,
    },
    FindWindow {
        class: String,
        title: String,
    },
    SetWindowTitle {
        window: u32,
        title: String,
    },
    DestroyMenu {
        menu: u32,
    },
}

const CELLS: usize = 1000;
const SCRIPT_BASE: u32 = 0x1000_0000;

#[derive(Debug, Clone, Copy)]
enum Destination {
    Discard,
    Bank(u8, usize),
    /// A stack cell of another task, reached by overflowing the current stack.
    TaskStack(u32, usize),
    Memory(u32, usize),
    NewGlobal([u8; 32]),
}

enum StackCell {
    Current(usize),
    Next(u32, usize),
}

enum MemoryRange {
    Shared(u32, std::ops::Range<usize>),
    Script(std::ops::Range<usize>),
    Scenario(u32, std::ops::Range<usize>),
    Bank(u8, std::ops::Range<usize>),
    TaskBank(u32, u8, std::ops::Range<usize>),
    Heap(u32, std::ops::Range<usize>),
}

#[derive(Clone, Copy)]
enum WindowCallbackKind {
    Message(u32),
    Close,
}

struct WindowCallback {
    previous: u32,
    stack_pointer: usize,
    kind: WindowCallbackKind,
}

enum QueuedWindowMessage {
    Message([u32; 4]),
    CloseHook,
    ClickSlot(u32),
}

fn bank_base(tag: u8) -> u32 {
    0x1100_0000 + u32::from(tag) * 0x10000
}

fn task_bank_base(task: u32, tag: u8) -> u32 {
    if task == 0 || !matches!(tag, 8 | 12) {
        bank_base(tag)
    } else {
        0x8000_0000 + task * 0x2000 + if tag == 12 { 0x1000 } else { 0 }
    }
}

struct TaskState {
    base: u32,
    pc: usize,
    sp: usize,
    flags: u32,
    stack: Vec<u32>,
    locals: Vec<u32>,
    scopes: Vec<NamedScope>,
    parameters: Vec<u32>,
    text_context: u32,
    text_surface: u32,
    read_cursor: u32,
}

/// A restart plan contains a defined task and a validated scenario entry.
struct TaskRestart {
    id: u32,
    base: u32,
    entry: usize,
}
impl TaskState {
    fn new(base: u32, pc: usize) -> Self {
        Self {
            base,
            pc,
            sp: CELLS,
            flags: 0,
            stack: vec![0; CELLS],
            locals: vec![0; CELLS],
            scopes: Vec::new(),
            parameters: Vec::new(),
            text_context: 0,
            text_surface: 0,
            read_cursor: 0,
        }
    }
    fn bank(&self, tag: u8) -> &[u32] {
        if tag == 8 { &self.stack } else { &self.locals }
    }
    fn bank_mut(&mut self, tag: u8) -> &mut [u32] {
        if tag == 8 {
            &mut self.stack
        } else {
            &mut self.locals
        }
    }
}

#[derive(Default)]
struct Scheduler {
    started: bool,
    scan: u32,
    pass_live: bool,
    dispatching: bool,
    used: u32,
    yielded: bool,
}

struct NamedScope {
    allocation: u32,
    names: Vec<Vec<u8>>,
}
const BANK_TAGS: [u8; 6] = [2, 6, 8, 10, 12, 14];

/// Fixed O(1) storage for the 6 VM variable banks (`2, 6, 8, 10, 12, 14`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct BankTable([Vec<u32>; 6]);
impl BankTable {
    #[inline(always)]
    const fn slot(tag: u8) -> Option<usize> {
        match tag {
            2 => Some(0),
            6 => Some(1),
            8 => Some(2),
            10 => Some(3),
            12 => Some(4),
            14 => Some(5),
            _ => None,
        }
    }

    fn new() -> Self {
        Self(std::array::from_fn(|_| vec![0; CELLS]))
    }

    #[inline(always)]
    pub(super) fn get_mut(&mut self, tag: &u8) -> Option<&mut Vec<u32>> {
        Self::slot(*tag).map(|idx| &mut self.0[idx])
    }

    #[inline(always)]
    fn keys(&self) -> impl Iterator<Item = &u8> {
        BANK_TAGS.iter()
    }
}
impl std::ops::Index<&u8> for BankTable {
    type Output = Vec<u32>;

    #[inline(always)]
    fn index(&self, tag: &u8) -> &Self::Output {
        let idx = Self::slot(*tag).expect("invalid VM bank tag");
        &self.0[idx]
    }
}

enum PreEffect {
    NativeWrites(Vec<x86::Write>),
    MemoryWrite(MemoryRange, Vec<u8>),
    CallbackAdvance(usize),
    StageText(u32),
    ResumeStagedText(u32, Destination),
    SelectTextContext(u32),
    SetCustomGlyph {
        slot: u32,
        glyph: Option<CustomBitmapGlyph>,
    },
    CreateDrawList(u32, usize),
    AppendDrawItem(ImageDraw),
    CreateRiotContext(u32),
    SetCounterDivisor(usize, u32),
    ReleaseScopes(Vec<u32>),
    CollectRetiredScopes {
        memory_write: Option<(MemoryRange, Vec<u8>)>,
    },
    SortMemory {
        base: u32,
        count: usize,
        elem_size: usize,
        task: u32,
    },
}

enum PostEffect {
    DefineTask(u32, u32, usize),
    RescanTasks,
    RestartTask(TaskRestart),
}

enum PendingTarget {
    Bounds([Destination; 4]),
    Point([Destination; 2]),
    Sizes([Destination; 2]),
    Calendar([Destination; 4]),
    File([Destination; 4]),
    Counter(usize, u32),
    Timer(bool),
    Delay(u32),
    PerfCounter([Destination; 2]),
}

struct Scenario {
    name: Arc<str>,
    data: Vec<u8>,
}

struct Cursor<'a> {
    data: &'a [u8],
    pc: usize,
}
impl Cursor<'_> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let end = self.pc.checked_add(N).context("operand offset overflow")?;
        let bytes = self
            .data
            .get(self.pc..end)
            .context("truncated SCN operand")?;
        self.pc = end;
        Ok(bytes.try_into()?)
    }
    fn byte(&mut self) -> Result<u8> {
        Ok(self.bytes::<1>()?[0])
    }
    fn word(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.bytes()?))
    }
    fn dword(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn variable_name(&mut self) -> Result<Vec<u8>> {
        let mut name = Vec::new();
        loop {
            match self.byte()? {
                0 | b'}' => break,
                b' ' | b'\t' => continue,
                b'[' => bail!("array expression in named variable is unresolved"),
                b => name.push(b),
            }
            ensure!(name.len() <= 31, "named variable exceeds 31 bytes");
        }
        ensure!(!name.is_empty(), "empty named variable");
        Ok(name)
    }
    fn declaration_name(&mut self) -> Result<Vec<u8>> {
        let mut name = Vec::new();
        loop {
            match self.byte()? {
                0 => break,
                b'[' => bail!("array declaration is unresolved"),
                byte => name.push(byte),
            }
            ensure!(name.len() <= 31, "named variable exceeds 31 bytes");
        }
        ensure!(!name.is_empty(), "empty named variable");
        Ok(name)
    }
}

#[derive(Clone, Copy)]
struct VirtualArena {
    start: u32,
    end: u32,
}

const HEAP_ARENA: VirtualArena = VirtualArena {
    start: 0x2000_0000,
    end: 0x3000_0000,
};
const SHARED_ARENA: VirtualArena = VirtualArena {
    start: 0x9000_0000,
    end: 0xf000_0000,
};
const SHARED_MEMORY_LIMIT: usize = 256 * 1024 * 1024;

impl VirtualArena {
    fn page_guarded_span(len: usize) -> Option<u32> {
        u32::try_from(len)
            .ok()
            .and_then(|n| n.checked_add(4095))
            .map(|n| n & !4095)
            .and_then(|n| n.checked_add(4096))
    }

    /// First-fit placement among sorted live `(base, len)` regions in this arena,
    /// preserving a trailing 4 KiB guard page after every region.
    fn first_fit(
        self,
        size: usize,
        occupied: impl IntoIterator<Item = (u32, usize)>,
    ) -> Result<Option<u32>> {
        let needed = Self::page_guarded_span(size).context("region size overflow")?;
        let mut iter = occupied.into_iter();
        let mut candidate = self.start;
        let mut placed = false;
        while !placed && let Some((base, length)) = iter.next() {
            if candidate.checked_add(needed).is_some_and(|end| end <= base) {
                placed = true;
            } else {
                let span = Self::page_guarded_span(length).context("region span overflow")?;
                let after = base.checked_add(span).context("region address overflow")?;
                candidate = candidate.max(after);
            }
        }
        Ok(candidate
            .checked_add(needed)
            .filter(|&end| end < self.end)
            .map(|_| candidate))
    }
}

#[derive(Clone, Copy)]
struct Counter {
    divisor: u32,
    value: u32,
    epoch: u32,
}
impl Default for Counter {
    fn default() -> Self {
        Self {
            divisor: 1,
            value: 0,
            epoch: 0,
        }
    }
}
impl Counter {
    fn reset(&mut self, value: u32, epoch: u32) {
        self.value = value;
        self.epoch = epoch;
    }
}

pub struct BinaryVm {
    version: EngineVersion,
    name: Arc<str>,
    data: Vec<u8>,
    script_base: u32,
    scenarios: std::collections::BTreeMap<u32, Scenario>,
    next_scenario_base: u32,
    pc: usize,
    steps: usize,
    mouse_mapping: MouseButtonMapping,
    failure: Option<String>,
    // Banks 8 and 12 belong to the selected task; all other banks are shared.
    banks: BankTable,
    sp: usize,
    thread_limit: u32,
    thread_limit_override: u32,
    // Each entry contains the allocation address, used count, and capacity.
    draw_lists: std::collections::BTreeMap<u32, (u32, usize, usize)>,
    draw_list_id: u32,
    last_frame_blend: Option<u32>,
    frame_blend_level: u32,
    file_read_marker: u32,
    file_write_marker: u32,
    input_latches: [u32; 2],
    save_encoding: u32,
    // The seed query retains the last explicit seed, independently of rand's
    // evolving CRT state. Script tasks share one generator.
    random_seed: u32,
    random_state: std::cell::Cell<u32>,
    media_flags: u32,
    viewport: Viewport,
    pending: Option<(Event, Option<Destination>)>,
    allocations: std::collections::BTreeMap<u32, Vec<u8>>,
    shared_regions: std::collections::BTreeMap<u32, SharedMemory>,
    raw_image_regions: std::collections::BTreeMap<(u32, u32), u32>,
    surface_regions: std::collections::BTreeMap<u32, u32>,
    image_regions: std::collections::BTreeMap<u32, (u32, SharedMemory)>,
    next_menu: u32,
    in_sort_comparator: bool,
    sort_comparator_result: u32,
    // Entry points are separate from the task's resumable program counter.
    task_entries: std::collections::BTreeMap<u32, (u32, usize)>,
    current_task: u32,
    tasks: std::collections::BTreeMap<u32, TaskState>,
    scheduler: Scheduler,
    dispatch_quantum: u32,
    callback_tasks: std::collections::BTreeMap<u16, u32>,
    window_messages: std::collections::VecDeque<QueuedWindowMessage>,
    window_callback: Option<WindowCallback>,
    ended: bool,
    named_scopes: Vec<NamedScope>,
    global_scope: Option<NamedScope>,
    retired_scopes: std::collections::BTreeSet<u32>,
    parameters: Vec<u32>,
    registry_root: u32,
    registry_path: String,
    ini_path: String,
    pending_bytes: Option<u32>,
    pending_counter: Option<(usize, u32)>,
    counters: [Counter; 256],
    asset_load_address: u32,
    font_allocation: Option<u32>,
    riot_context: Option<u32>,
    pending_bounds: Option<[Destination; 4]>,
    pending_point: Option<[Destination; 2]>,
    pending_sizes: Option<[Destination; 2]>,
    pending_calendar: Option<[Destination; 4]>,
    pending_file: Option<[Destination; 4]>,
    // Some(true) resets this task's epoch; Some(false) reads elapsed time.
    pending_timer: Option<bool>,
    pending_delay: Option<u32>,
    pending_perf_counter: Option<[Destination; 2]>,
    perf_counter_reads: u64,
    has_pending_target: bool,
    task_timers: std::collections::BTreeMap<u32, u32>,
    custom_glyphs: std::collections::BTreeMap<(u32, u32), CustomBitmapGlyph>,
    last_char_box: [i32; 4],
    last_char_bytes: Vec<u8>,
    left_click_slot: Option<u32>,
    right_click_slot: Option<u32>,
    loop_sleep_ms: u32,
    legacy_engine_flag: u32,
    frame_counter: u64,
    legacy_poll_state: std::collections::BTreeMap<(u32, u16), (u64, usize)>,
    context_flags: u32,
    message_mode: u32,
    background_mode: u32,
    archive_paths: Vec<String>,
    text_context: u32,
    text_contexts: std::collections::BTreeMap<u32, TextContext>,
    staged_texts: std::collections::BTreeMap<u32, StagedText>,
    text_surface: u32,
    read_cursor: u32,
    text_style: crate::text::TextStyle,
    text_encoding: crate::text::TextEncoding,
    text_image_offset: [u32; 2],
    /// Line-start X, current X, current Y in the selected text context.
    text_cursor: [u32; 3],
    text_layout: crate::text_layout::TextLayout,
    async_text: Option<AsyncText>,
    text_callback: Option<TextCallback>,
    text_callback_result: u32,
    // The inline ~ control and opcode 0069 share one value across text contexts.
    text_marker: u32,
    text_strings: std::collections::BTreeMap<TextStringIndex, [u8; 256]>,
    pending_text_style: Option<(crate::text::TextStyle, crate::text::TextClock)>,
    x86_cache: std::cell::RefCell<x86::CodeCache>,
    x86_scratch: std::cell::RefCell<x86::MemoryScratch>,
}
#[derive(Clone)]
struct TextContext {
    style: crate::text::TextStyle,
    image_offset: [u32; 2],
    cursor: [u32; 3],
    layout: crate::text_layout::TextLayout,
}
impl Default for TextContext {
    fn default() -> Self {
        Self {
            style: Default::default(),
            image_offset: [0; 2],
            cursor: [0; 3],
            layout: crate::text_layout::TextLayout::new([0; 3]),
        }
    }
}
// Each executable opcode must declare its static operand layout.
// Both the scanner and the VM use these patterns.
macro_rules! binary_dispatch {
    (
        fn execute(&mut $vm:ident) -> $result:ty { $($prepare:tt)* }
        match $opcode:ident {
            $($pattern:pat => $layout:expr => $handler:expr,)*
        }
        then { $($finish:tt)* }
    ) => {
        fn instruction_layout($opcode: u16) -> Option<scan::Layout> {
            match $opcode {
                $($pattern => Some($layout),)*
                _ => None,
            }
        }
        fn execute(&mut $vm) -> $result {
            $($prepare)*
            match $opcode {
                $($pattern => $handler,)*
                _ => bail!("unsupported binary SCN opcode 0x{:04x}", $opcode),
            }
            $($finish)*
        }
    };
}

impl BinaryVm {
    pub fn new(name: impl Into<String>, data: Vec<u8>) -> Result<Self> {
        Self::with_version(name, data, EngineVersion::V2_47)
    }
    pub fn with_version(
        name: impl Into<String>,
        data: Vec<u8>,
        version: EngineVersion,
    ) -> Result<Self> {
        ensure!(data.len() <= 16 * 1024 * 1024, "scenario exceeds size cap");
        Ok(Self {
            version,
            name: Arc::from(name.into()),
            data,
            script_base: SCRIPT_BASE,
            scenarios: Default::default(),
            next_scenario_base: 0x4000_0000,
            pc: 0,
            steps: 0,
            mouse_mapping: MouseButtonMapping::default(),
            failure: None,
            banks: BankTable::new(),
            sp: CELLS,
            thread_limit: 1,
            thread_limit_override: 0,
            draw_lists: Default::default(),
            draw_list_id: 0,
            last_frame_blend: None,
            frame_blend_level: 255,
            file_read_marker: 0,
            file_write_marker: 0,
            input_latches: [0; 2],
            save_encoding: 1,
            random_seed: 0,
            random_state: std::cell::Cell::new(1),
            media_flags: 0,
            viewport: Viewport::default(),
            pending: None,
            allocations: Default::default(),
            shared_regions: Default::default(),
            raw_image_regions: Default::default(),
            surface_regions: Default::default(),
            image_regions: Default::default(),
            next_menu: 1,
            in_sort_comparator: false,
            sort_comparator_result: 0,
            task_entries: Default::default(),
            current_task: 0,
            tasks: Default::default(),
            scheduler: Scheduler::default(),
            dispatch_quantum: 1,
            callback_tasks: Default::default(),
            window_messages: Default::default(),
            window_callback: None,
            ended: false,
            named_scopes: Vec::new(),
            global_scope: None,
            retired_scopes: Default::default(),
            parameters: Vec::new(),
            registry_root: 0,
            registry_path: String::new(),
            ini_path: String::new(),
            pending_bytes: None,
            pending_counter: None,
            counters: [Counter::default(); 256],
            asset_load_address: 0,
            font_allocation: None,
            riot_context: None,
            pending_bounds: None,
            pending_point: None,
            pending_sizes: None,
            pending_calendar: None,
            pending_file: None,
            pending_timer: None,
            pending_delay: None,
            pending_perf_counter: None,
            perf_counter_reads: 0,
            has_pending_target: false,
            task_timers: Default::default(),
            custom_glyphs: Default::default(),
            last_char_box: [0; 4],
            last_char_bytes: Vec::new(),
            left_click_slot: None,
            right_click_slot: None,
            loop_sleep_ms: 0,
            legacy_engine_flag: 0,
            frame_counter: 0,
            legacy_poll_state: Default::default(),
            text_style: Default::default(),
            text_encoding: Default::default(),
            text_context: 0,
            text_contexts: Default::default(),
            staged_texts: Default::default(),
            text_surface: 0,
            read_cursor: 0,
            text_image_offset: [0; 2],
            text_cursor: [0; 3],
            text_layout: crate::text_layout::TextLayout::new([0; 3]),
            async_text: None,
            text_callback: None,
            text_callback_result: 0,
            text_marker: 0,
            text_strings: Default::default(),
            pending_text_style: None,
            x86_cache: Default::default(),
            x86_scratch: Default::default(),
            context_flags: 1,
            message_mode: 0,
            background_mode: 0,
            archive_paths: Vec::new(),
        })
    }
    pub fn current_task(&self) -> u32 {
        self.current_task
    }
    /// Permit only explicitly identified presentation omissions. Unknown operand
    /// boundaries and control-flow operations still fail.
    /// Number of instructions per native dispatcher invocation (INI Turbo).
    pub fn set_dispatch_quantum(&mut self, value: u32) -> Result<()> {
        ensure!(value > 0, "dispatcher quantum must be positive");
        self.dispatch_quantum = value;
        Ok(())
    }
    fn task_flags(&self, id: u32) -> u32 {
        if id == self.current_task {
            self.context_flags
        } else {
            self.tasks.get(&id).map_or(0, |t| t.flags)
        }
    }
    fn rescan_tasks(&mut self) {
        if self.thread_limit_override == 0 {
            self.thread_limit = (0..CELLS as u32)
                .rev()
                .find(|&id| self.task_flags(id) & 1 != 0)
                .unwrap_or(0)
                + 1;
        }
    }
    fn define_task(&mut self, id: u32, base: u32, pc: usize, activate: bool) {
        let task = self
            .tasks
            .entry(id)
            .or_insert_with(|| TaskState::new(base, pc));
        task.base = base;
        task.pc = pc;
        task.sp = CELLS;
        task.flags = u32::from(activate);
        task.parameters.clear();
        self.task_entries.insert(id, (base, pc));
        self.collect_retired_scopes();
    }
    /// Precondition: none. Task numbers and entries can be invalid.
    /// Postcondition: return a valid restart plan or an error. VM state is unchanged.
    fn prepare_task_restart(&self, id: u32) -> Result<TaskRestart> {
        ensure!(id < CELLS as u32, "task restart slot out of bounds");
        let &(base, entry) = self
            .task_entries
            .get(&id)
            .with_context(|| format!("restart of undefined task {id}"))?;
        ensure!(
            entry < self.scenario_size(base)?,
            "task restart entry outside scenario"
        );
        Ok(TaskRestart { id, base, entry })
    }

    /// Precondition: the plan came from `prepare_task_restart` in this step.
    /// Postcondition: reset PC, parameter count, SP and flags. Keep banks and text state.
    fn apply_task_restart(&mut self, restart: TaskRestart) {
        if restart.id == self.current_task {
            self.switch_scenario(restart.base);
            self.pc = restart.entry;
            self.sp = CELLS;
            self.parameters.clear();
            self.context_flags = 1;
            self.collect_retired_scopes();
        } else {
            self.define_task(restart.id, restart.base, restart.entry, true);
        }
        self.rescan_tasks();
    }
    fn select_task(&mut self, id: u32) {
        if id == self.current_task {
            return;
        }
        let task = self.tasks.remove(&id).expect("defined runnable task");
        let old = TaskState {
            base: self.script_base,
            pc: self.pc,
            sp: self.sp,
            flags: self.context_flags,
            stack: std::mem::replace(self.banks.get_mut(&8).unwrap(), task.stack),
            locals: std::mem::replace(self.banks.get_mut(&12).unwrap(), task.locals),
            scopes: std::mem::replace(&mut self.named_scopes, task.scopes),
            parameters: std::mem::replace(&mut self.parameters, task.parameters),
            text_context: self.text_context,
            text_surface: self.text_surface,
            read_cursor: self.read_cursor,
        };
        self.tasks.insert(self.current_task, old);
        self.switch_scenario(task.base);
        self.pc = task.pc;
        self.sp = task.sp;
        self.context_flags = task.flags;
        self.current_task = id;
        self.text_surface = task.text_surface;
        self.read_cursor = task.read_cursor;
        self.select_text_context(task.text_context);
    }
    fn select_text_context(&mut self, id: u32) {
        if id == self.text_context {
            return;
        }
        let next = self.text_contexts.remove(&id).unwrap_or_default();
        let previous = TextContext {
            style: std::mem::replace(&mut self.text_style, next.style),
            image_offset: std::mem::replace(&mut self.text_image_offset, next.image_offset),
            cursor: std::mem::replace(&mut self.text_cursor, next.cursor),
            layout: std::mem::replace(&mut self.text_layout, next.layout),
        };
        self.text_contexts.insert(self.text_context, previous);
        self.text_context = id;
    }
    pub(super) fn custom_glyph_for(&self, code: u16) -> Option<&CustomBitmapGlyph> {
        self.custom_glyphs
            .range((self.text_context, 0)..=(self.text_context, u32::MAX))
            .find_map(|(_, glyph)| (glyph.code == code).then_some(glyph))
    }

    fn should_yield_legacy_poll(&mut self) -> bool {
        if !self.version.dialect().yield_on_repeat_poll {
            return false;
        }
        let Some(bytes) = self.data.get(self.pc..self.pc + 2) else {
            return false;
        };
        let opcode = u16::from_le_bytes([bytes[0], bytes[1]]);
        let tracked = matches!(
            opcode,
            0x03bd | 0x03bc | 0x03b6 | 0x0456 | 0x0458 | 0x05b9 | 0x06e8
        );
        if !tracked {
            return false;
        }
        let key = (self.current_task, opcode);
        let repeat = self
            .legacy_poll_state
            .get(&key)
            .is_some_and(|&(frame, prev_pc)| {
                frame == self.frame_counter && (opcode != 0x03bd || prev_pc == self.pc)
            });
        if !repeat {
            self.legacy_poll_state
                .insert(key, (self.frame_counter, self.pc));
        }
        repeat
    }

    fn scheduler_poll(&mut self) -> Event {
        self.frame_counter = self.frame_counter.wrapping_add(1);
        let event = Event::SchedulerPoll;
        self.pending = Some((event.clone(), None));
        event
    }
    /// Precondition: message values use the Win32 convention.
    /// Postcondition: queue supported messages until any pending reply is done.
    /// The 07e4 task receives hwnd/message/wparam/lparam. An unconsumed WM_CLOSE
    /// then invokes the 078a task without arguments, as in v2.48 4362cc.
    pub fn window_message(&mut self, message: u32, wparam: u32, lparam: u32) {
        if message == 0x201
            && let Some(slot) = self.left_click_slot
        {
            self.window_messages
                .push_back(QueuedWindowMessage::ClickSlot(slot));
        }
        if message == 0x204
            && let Some(slot) = self.right_click_slot
        {
            self.window_messages
                .push_back(QueuedWindowMessage::ClickSlot(slot));
        }
        if message == 0x10
            || self.callback_tasks.contains_key(&0x07e4)
            || (message == 0x104 && wparam == 0x0d && self.callback_tasks.contains_key(&0x0794))
            || (message == 0x113 && self.callback_tasks.contains_key(&0x0af0))
        {
            if message == 0x113
                && self
                    .window_messages
                    .iter()
                    .any(|item| matches!(item, QueuedWindowMessage::Message(args) if args[1] == message && args[2] == wparam))
            {
                return;
            }
            self.window_messages
                .push_back(QueuedWindowMessage::Message([0, message, wparam, lparam]));
        }
    }
    /// Advance the original cooperative scheduler, including explicit host polls.
    /// Outstanding platform requests must be answered before another task runs.
    pub fn scheduled_step(&mut self) -> Result<Event> {
        if self.failure.is_some() || self.ended || self.pending.is_some() {
            return self.step();
        }
        if self.text_callback.is_some() {
            if self.context_flags & 1 == 0 {
                self.finish_text_callback();
            } else if self.async_text.is_none() {
                return self.step();
            } else if self.context_flags & 8 != 0 {
                self.async_text.as_mut().unwrap().ticking = true;
                return self.text_step();
            }
        }
        if self.async_text.as_ref().is_some_and(|text| text.ticking) {
            return self.text_step();
        }
        if let Some(callback) = &self.window_callback
            && self.context_flags & 1 == 0
        {
            let previous = callback.previous;
            self.sp = callback.stack_pointer;
            self.window_callback = None;
            self.select_task(previous);
        }
        if self.window_callback.is_none() {
            let mut dispatched = false;
            while !dispatched && let Some(message) = self.window_messages.pop_front() {
                match message {
                    QueuedWindowMessage::ClickSlot(slot) => {
                        if self.task_flags(slot) & 1 == 0
                            && let Some(&(base, pc)) = self.task_entries.get(&slot)
                        {
                            self.apply_task_restart(TaskRestart {
                                id: slot,
                                base,
                                entry: pc,
                            });
                        }
                    }
                    QueuedWindowMessage::Message(_) | QueuedWindowMessage::CloseHook => {
                        let (arguments, close_hook) = match message {
                            QueuedWindowMessage::Message(arguments) => (arguments, false),
                            QueuedWindowMessage::CloseHook => ([0, 0x10, 0, 0], true),
                            QueuedWindowMessage::ClickSlot(_) => unreachable!(),
                        };
                        // v2.48 4365e9 handles WM_SYSKEYDOWN/VK_RETURN by running
                        // the 0794 task synchronously, without window-message arguments.
                        let alt_enter = arguments[1] == 0x104
                            && arguments[2] == 0x0d
                            && self.callback_tasks.contains_key(&0x0794);
                        let timer =
                            arguments[1] == 0x113 && self.callback_tasks.contains_key(&0x0af0);
                        let generic = self
                            .callback_tasks
                            .get(&0x07e4)
                            .is_some_and(|task| self.task_entries.contains_key(task));
                        let close_hook = close_hook || (arguments[1] == 0x10 && !generic);
                        let callback = self
                            .callback_tasks
                            .get(&if close_hook {
                                0x078a
                            } else if alt_enter {
                                0x0794
                            } else if timer {
                                0x0af0
                            } else {
                                0x07e4
                            })
                            .and_then(|&id| {
                                self.task_entries.get(&id).map(|&(base, pc)| (id, base, pc))
                            });
                        if let Some((id, base, pc)) = callback {
                            ensure!(id != self.current_task, "recursive window callback");
                            let previous = self.current_task;
                            self.select_task(id);
                            let count = if close_hook || alt_enter || timer {
                                0
                            } else {
                                4
                            };
                            ensure!(self.sp >= count, "window callback stack overflow");
                            self.window_callback = Some(WindowCallback {
                                previous,
                                stack_pointer: self.sp,
                                kind: if close_hook {
                                    WindowCallbackKind::Close
                                } else {
                                    WindowCallbackKind::Message(arguments[1])
                                },
                            });
                            self.sp -= count;
                            self.banks.get_mut(&8).unwrap()[self.sp..self.sp + count]
                                .copy_from_slice(&arguments[..count]);
                            self.switch_scenario(base);
                            self.pc = pc;
                            self.context_flags = 1;
                            dispatched = true;
                        } else if arguments[1] == 0x10 {
                            self.ended = true;
                            return Ok(Event::End);
                        }
                    }
                }
            }
        }
        if self.window_callback.is_some() {
            return self.step();
        }
        if !self.scheduler.started {
            self.scheduler.started = true;
            return Ok(self.scheduler_poll());
        }
        if self.scheduler.dispatching && self.scheduler.yielded {
            self.scheduler.dispatching = false;
            if self.context_flags & 4 != 0 {
                return Ok(self.scheduler_poll());
            }
            self.scheduler.pass_live |= self.context_flags & 1 != 0;
            self.scheduler.scan = self.current_task + 1;
        }
        while !self.scheduler.dispatching {
            if self.scheduler.scan >= self.thread_limit {
                if !self.scheduler.pass_live {
                    self.ended = true;
                    return Ok(Event::End);
                }
                self.scheduler.scan = 0;
                self.scheduler.pass_live = false;
                return Ok(self.scheduler_poll());
            }
            let flags = self.task_flags(self.scheduler.scan);
            ensure!(
                flags & 2 == 0,
                "task {}: unsupported timer/transition flags {flags:#x}",
                self.scheduler.scan
            );
            if flags & 1 == 0 {
                self.scheduler.scan += 1;
                continue;
            }
            self.select_task(self.scheduler.scan);
            if flags & 8 != 0 {
                let text = self
                    .async_text
                    .as_mut()
                    .context("text task has no text context")?;
                ensure!(
                    text.owner == self.current_task,
                    "shared concurrent text contexts are unresolved"
                );
                text.ticking = true;
                return self.text_step();
            }
            self.scheduler.dispatching = true;
            self.scheduler.used = 0;
            self.scheduler.yielded = false;
        }
        if self.should_yield_legacy_poll() {
            self.scheduler.yielded = true;
            return Ok(self.scheduler_poll());
        }
        let event = self.step()?;
        self.scheduler.used += 1;
        self.scheduler.yielded = self.scheduler.used >= self.dispatch_quantum
            || self.message_mode != 0
            || self.context_flags == 0
            || self.context_flags & 8 != 0
            || matches!(
                &event,
                Event::Platform {
                    request: PlatformRequest::PumpMessages,
                    ..
                }
            );
        Ok(event)
    }
    pub fn location(&self) -> Location {
        Location {
            scenario: Arc::clone(&self.name),
            offset: self.pc,
            line: None,
        }
    }
    /// Read-only scenario memory for inspection after self-modifying scripts.
    pub fn scenario_buffers(&self) -> impl Iterator<Item = (&str, &[u8])> {
        std::iter::once((&*self.name, self.data.as_slice())).chain(
            self.scenarios
                .values()
                .map(|s| (&*s.name, s.data.as_slice())),
        )
    }
    pub fn mouse_mapping(&self) -> MouseButtonMapping {
        self.mouse_mapping
    }
    /// Native 413160 dispatches queued window paints only in message mode.
    /// Explicit 0034 pumps messages regardless of this mode.
    pub fn message_pump_enabled(&self) -> bool {
        self.message_mode != 0
    }
    pub fn set_background_mode(&mut self, value: u32) {
        self.background_mode = value;
    }
    pub fn set_viewport(&mut self, viewport: Viewport) {
        self.viewport = viewport;
    }
    /// Complete the outstanding platform request. Repeated step calls before a
    /// response return the same request, without executing the next instruction.
    pub fn respond(&mut self, value: u32) -> Result<()> {
        ensure!(
            self.pending_file.is_none(),
            "platform request requires file metadata"
        );
        ensure!(
            self.pending_calendar.is_none(),
            "platform request requires calendar values"
        );
        ensure!(
            self.pending_sizes.is_none(),
            "platform request requires asset sizes"
        );
        ensure!(
            self.pending_point.is_none(),
            "platform request requires a point reply"
        );
        ensure!(
            self.pending_bounds.is_none(),
            "platform request requires image bounds"
        );
        ensure!(
            self.pending_bytes.is_none(),
            "platform request requires a byte-string reply"
        );
        if let Some((Event::Platform { location, request }, _)) = &self.pending {
            if matches!(
                request,
                PlatformRequest::WaitControl { .. }
                    | PlatformRequest::FadeFrame { .. }
                    | PlatformRequest::CrossfadeRect(_)
            ) {
                ensure!(value <= 1, "control wait requires a Boolean reply");
                if value == 0 {
                    return Ok(());
                }
            }
            if matches!(request, PlatformRequest::WaitTaskTimer { .. }) {
                ensure!(value <= 1, "timer wait requires a Boolean reply");
                if value == 0 {
                    return Ok(());
                }
            }
            ensure!(
                !matches!(
                    request,
                    PlatformRequest::ReadFile { .. }
                        | PlatformRequest::ReadFlags { .. }
                        | PlatformRequest::LoadScenario { .. }
                        | PlatformRequest::LoadAsset { .. }
                        | PlatformRequest::BeginAssetLoad { .. }
                        | PlatformRequest::ReadAssetInto { .. }
                        | PlatformRequest::SurfacePixels { .. }
                ),
                "asset/scenario loading requires a byte-buffer reply"
            );
            if matches!(
                request,
                PlatformRequest::WriteFile { .. }
                    | PlatformRequest::WriteFlags { .. }
                    | PlatformRequest::CreateAudioStream { .. }
                    | PlatformRequest::DrawGlyph { .. }
                    | PlatformRequest::DrawImageGlyph { .. }
                    | PlatformRequest::DrawBitmapGlyph { .. }
                    | PlatformRequest::CreateSurface { .. }
                    | PlatformRequest::ReleaseSurface { .. }
                    | PlatformRequest::LoadImage { .. }
                    | PlatformRequest::BindImageMemory { .. }
                    | PlatformRequest::CreateImage { .. }
                    | PlatformRequest::CreateImageFromSurface { .. }
                    | PlatformRequest::FillImage { .. }
                    | PlatformRequest::LoadSound { .. }
                    | PlatformRequest::LoadSoundMemory { .. }
            ) {
                ensure!(
                    value != 0,
                    "{}:{:#x}: resource operation failed: {request:?}",
                    location.scenario,
                    location.offset
                );
            }
            if matches!(
                request,
                PlatformRequest::InitializeAudio { .. } | PlatformRequest::InitializeGraphics
            ) {
                ensure!(value <= 1, "device initialization requires a Boolean reply");
            }
        }
        let (event, destination) = self.pending.take().context("no pending platform request")?;
        if let Some(duration) = self.pending_delay.take() {
            let Event::Platform {
                location,
                request: PlatformRequest::ClockMilliseconds,
            } = event
            else {
                bail!("delay requires a clock reply");
            };
            self.pending = Some((
                Event::Platform {
                    location,
                    request: PlatformRequest::WaitTaskTimer {
                        epoch: value,
                        duration,
                    },
                },
                None,
            ));
            return Ok(());
        }
        if let Some([lo_dst, hi_dst]) = self.pending_perf_counter.take() {
            self.perf_counter_reads = self.perf_counter_reads.wrapping_add(100);
            let now_us = u64::from(value)
                .wrapping_mul(1000)
                .wrapping_add(self.perf_counter_reads);
            self.write(lo_dst, now_us as u32)?;
            self.write(hi_dst, (now_us >> 32) as u32)?;
            return Ok(());
        }
        if let Some((index, initial)) = self.pending_counter.take() {
            self.counters[index].reset(initial, value);
        }
        if let Event::Platform {
            request: PlatformRequest::FadeFrame { to, .. },
            ..
        } = &event
        {
            self.frame_blend_level = *to;
            self.last_frame_blend = None;
        }
        self.text_response(&event, value)?;
        if let Some((mut style, clock)) = self.pending_text_style.take() {
            match clock {
                crate::text::TextClock::Character => style.character_epoch = value,
                crate::text::TextClock::Wait => style.wait_epoch = value,
            }
            self.text_style = style;
        }
        let value = match self.pending_timer.take() {
            Some(true) => {
                self.task_timers.insert(self.current_task, value);
                value
            }
            Some(false) => {
                value.wrapping_sub(*self.task_timers.get(&self.current_task).unwrap_or(&0))
            }
            None => value,
        };
        if let Event::Platform {
            request: PlatformRequest::CreateAudioStream { address, .. },
            ..
        } = &event
        {
            // 453010 changes OGV's compressed length field after using it to
            // find loop metadata. The host reads the original bytes first.
            let range = self.memory_range(address + 8, 4)?;
            self.memory_write(range, b"WAVE");
        }
        if matches!(
            &event,
            Event::Platform {
                request: PlatformRequest::LoadSound { .. }
                    | PlatformRequest::LoadSoundMemory { .. },
                ..
            }
        ) && self.background_mode != 0
        {
            self.media_flags |= 0x8000;
        }
        if matches!(
            event,
            Event::SchedulerPoll
                | Event::Platform {
                    request: PlatformRequest::PumpMessages,
                    ..
                }
        ) && value == 0
        {
            self.ended = true;
        }
        if let Some(destination) = destination {
            self.write(destination, value)?;
        }
        match &event {
            Event::Platform {
                request: PlatformRequest::BindImageMemory { id, address },
                ..
            } => {
                // A successful runtime bind shares the heap region first.
                self.image_regions.remove(id);
                if let Some(memory) = self.shared_regions.get(address) {
                    self.image_regions.insert(*id, (*address, memory.clone()));
                }
            }
            Event::Platform {
                request: PlatformRequest::ReleaseImage { id },
                ..
            } => {
                // Native 425b1a frees the slot's bound pointer, including
                // externally loaded buffers bound through 04b2.
                if let Some((address, memory)) = self.image_regions.remove(id)
                    && self
                        .shared_regions
                        .get(&address)
                        .is_some_and(|mapped| mapped.same_region(&memory))
                {
                    self.shared_regions.remove(&address);
                }
            }
            Event::Platform {
                request:
                    PlatformRequest::LoadImage { id, .. }
                    | PlatformRequest::CreateImage { id, .. }
                    | PlatformRequest::CreateImageFromSurface { id, .. },
                ..
            } => {
                // Replacing an external binding does not free its caller-owned
                // buffer (405b30/425b60 test the native ownership flag).
                self.image_regions.remove(id);
            }
            _ => {}
        }
        if let Event::Platform {
            request:
                PlatformRequest::CreateImage { id, .. }
                | PlatformRequest::CreateImageFromSurface { id, .. }
                | PlatformRequest::LoadImage { id, .. }
                | PlatformRequest::BindImageMemory { id, .. }
                | PlatformRequest::ReleaseImage { id },
            ..
        } = &event
        {
            self.raw_image_regions.retain(|&(slot, _), base| {
                let keep = slot != *id && *id != 256;
                if !keep {
                    self.shared_regions.remove(base);
                }
                keep
            });
        }
        if let Event::Platform {
            request:
                PlatformRequest::CreateSurface { id, .. } | PlatformRequest::ReleaseSurface { id },
            ..
        } = event
            && let Some(base) = self.surface_regions.remove(&id)
        {
            self.shared_regions.remove(&base);
        }
        Ok(())
    }
    /// Map a shared host memory region into the shared arena using first-fit
    /// gap reuse so repeated image/surface allocations do not exhaust virtual addresses.
    pub(super) fn map_shared_region(
        &mut self,
        memory: SharedMemory,
        replacing: Option<u32>,
    ) -> Result<u32> {
        let retained: usize = self
            .shared_regions
            .iter()
            .filter(|(base, _)| Some(**base) != replacing)
            .map(|(_, region)| region.len())
            .sum();
        ensure!(
            retained + memory.len() <= SHARED_MEMORY_LIMIT,
            "mapped resources exceed 256 MiB"
        );
        let occupied = self
            .shared_regions
            .range(SHARED_ARENA.start..SHARED_ARENA.end)
            .map(|(&base, region)| (base, region.len()));
        let base = SHARED_ARENA
            .first_fit(memory.len(), occupied)?
            .context("shared memory address space exhausted")?;
        self.shared_regions.insert(base, memory);
        Ok(base)
    }
    /// Bind the actual host pixel storage, preserving pointer identity on
    /// repeated queries. Host drawing and VM writes observe the same bytes.
    pub fn respond_surface_pixels(&mut self, memory: Option<SharedMemory>) -> Result<u32> {
        let Some((
            Event::Platform {
                request: PlatformRequest::SurfacePixels { id },
                ..
            },
            destination,
        )) = &self.pending
        else {
            bail!("no pending surface memory request");
        };
        let id = *id;
        let destination = destination.context("surface pointer requires a destination")?;
        let old = self.surface_regions.get(&id).copied();
        let address = if let Some(memory) = memory {
            if let Some(base) = old.filter(|base| self.shared_regions[base].same_region(&memory)) {
                base
            } else {
                let base = self.map_shared_region(memory, old)?;
                self.surface_regions.insert(id, base);
                base
            }
        } else {
            self.surface_regions.remove(&id);
            0
        };
        // Write while the previous region still exists: the script may have
        // placed the destination inside the region being replaced.
        self.write(destination, address)?;
        if let Some(old) = old.filter(|old| *old != address) {
            self.shared_regions.remove(&old);
        }
        self.pending = None;
        Ok(address)
    }
    pub fn set_text_encoding(&mut self, encoding: crate::text::TextEncoding) {
        self.text_encoding = encoding;
    }

    pub fn detect_text_encoding(&mut self, source: &[u8]) {
        self.text_encoding =
            crate::text::TextEncoding::detect_with_preference(source, self.text_encoding);
    }
    /// Read bytes from a VM allocation or scenario buffer starting at `address`.
    pub fn allocation_bytes(&self, address: u32) -> Result<Vec<u8>> {
        if let Some((&base, data)) = self.allocations.range(..=address).next_back() {
            let offset = (address - base) as usize;
            if offset < data.len() {
                return Ok(data[offset..].to_vec());
            }
        }
        if let Some((&base, memory)) = self.shared_regions.range(..=address).next_back() {
            let offset = (address - base) as usize;
            if offset < memory.len() {
                return memory.read(offset, memory.len() - offset);
            }
        }
        if let Some((&base, scenario)) = self.scenarios.range(..=address).next_back() {
            let offset = (address - base) as usize;
            if offset < scenario.data.len() {
                return Ok(scenario.data[offset..].to_vec());
            }
        }
        bail!("resource address {address:#x} is outside allocated memory")
    }
    /// Share a heap allocation without changing its script address.
    pub fn share_allocation(&mut self, address: u32) -> Result<SharedMemory> {
        ensure!(
            (0x2000_0000..0x3000_0000).contains(&address),
            "image address is not a heap allocation"
        );
        if let Some(memory) = self.shared_regions.get(&address) {
            return Ok(memory.clone());
        }
        let bytes = self
            .allocations
            .remove(&address)
            .context("image address is not an allocation base")?;
        let memory = SharedMemory::from_bytes(bytes)?;
        self.shared_regions.insert(address, memory.clone());
        Ok(memory)
    }
    /// Read the active list from VM memory, including changes made through 04b9.
    fn draw_list(&self) -> Result<Vec<ImageDraw>> {
        let Some(&(address, count, _)) = self.draw_lists.get(&self.draw_list_id) else {
            return Ok(Vec::new());
        };
        if count == 0 {
            return Ok(Vec::new());
        }
        let bytes = self.memory_read(address, count * 32)?;
        Ok(bytes
            .as_chunks::<32>()
            .0
            .iter()
            .map(|record| {
                let values: [u32; 8] = std::array::from_fn(|i| {
                    u32::from_le_bytes(record[i * 4..i * 4 + 4].try_into().unwrap())
                });
                ImageDraw {
                    image: values[0],
                    frame: values[1],
                    flags: values[2],
                    layer: values[3],
                    x: values[4] as i32,
                    y: values[5] as i32,
                    extra: [values[6], values[7]],
                }
            })
            .collect())
    }
    fn create_draw_list(&mut self, id: u32, capacity: usize) -> Result<()> {
        ensure!(id < 256, "draw list slot out of bounds");
        let capacity = if capacity == 0 { 1024 } else { capacity };
        ensure!(
            capacity <= 65536,
            "draw list capacity exceeds 65536 entries"
        );
        let address = self.allocation_address(capacity * 32)?;
        self.allocations.insert(address, vec![0; capacity * 32]);
        if let Some((previous, _, _)) = self.draw_lists.insert(id, (address, 0, capacity)) {
            self.allocations.remove(&previous);
        }
        Ok(())
    }
    /// First-fit placement among live allocations. Each has a trailing guard
    /// page; released local scopes must not consume virtual addresses forever.
    fn allocation_address(&self, size: usize) -> Result<u32> {
        ensure!(
            size > 0 && size <= crate::memory::MAX_ALLOCATION_BYTES,
            "allocation size outside 1..64 MiB"
        );
        let regions: std::collections::BTreeMap<_, _> = self
            .allocations
            .iter()
            .map(|(&base, bytes)| (base, bytes.len()))
            .chain(
                self.shared_regions
                    .range(HEAP_ARENA.start..HEAP_ARENA.end)
                    .map(|(&base, memory)| (base, memory.len())),
            )
            .collect();
        HEAP_ARENA
            .first_fit(size, regions.iter().map(|(&base, &len)| (base, len)))?
            .with_context(|| {
                format!(
                    "VM allocation address space exhausted: requested={size}, live_regions={}, live_bytes={}",
                    regions.len(),
                    regions.values().sum::<usize>()
                )
            })
    }
    /// Install a decoded archive entry and return its VM address to the script.
    pub fn respond_asset(&mut self, data: Vec<u8>) -> Result<u32> {
        let Some((
            Event::Platform {
                request: PlatformRequest::LoadAsset { .. } | PlatformRequest::BeginAssetLoad { .. },
                ..
            },
            destination,
        )) = self.pending.as_ref()
        else {
            bail!("no pending asset load");
        };
        let destination = *destination;
        ensure!(
            !data.is_empty() && data.len() <= crate::memory::MAX_ALLOCATION_BYTES,
            "asset allocation outside 1..64 MiB"
        );
        let address = self.allocation_address(data.len())?;
        self.allocations.insert(address, data);
        if let Some(destination) = destination {
            self.write(destination, address)?;
        } else {
            self.asset_load_address = address;
        }
        self.pending = None;
        Ok(address)
    }
    /// Install scenario bytes; 0001 also activates the target task, 0002 does not.
    pub fn respond_scenario(&mut self, data: Vec<u8>) -> Result<()> {
        let Some((
            Event::Platform {
                request: PlatformRequest::LoadScenario { id, name, activate },
                ..
            },
            _,
        )) = &self.pending
        else {
            bail!("no pending scenario load");
        };
        ensure!(
            !data.is_empty() && data.len() <= 16 * 1024 * 1024,
            "invalid scenario size"
        );
        let total = self.data.len()
            + self.scenarios.values().map(|s| s.data.len()).sum::<usize>()
            + data.len();
        ensure!(
            total <= 256 * 1024 * 1024,
            "scenario memory exceeds 256 MiB"
        );
        let base = self.next_scenario_base;
        let next = base
            .checked_add((data.len() as u32 + 4095) & !4095)
            .filter(|&address| address <= 0x7000_0000)
            .context("scenario address space exhausted")?;
        self.scenarios.insert(
            base,
            Scenario {
                name: Arc::from(name.as_str()),
                data,
            },
        );
        let (id, activate) = (*id, *activate);
        self.task_entries.insert(id, (base, 0));
        if id == self.current_task {
            self.switch_scenario(base);
            self.pc = 0;
            self.sp = CELLS;
            if activate {
                self.parameters.clear();
                self.context_flags = 1;
            }
        } else {
            let task = self
                .tasks
                .entry(id)
                .or_insert_with(|| TaskState::new(base, 0));
            task.base = base;
            task.pc = 0;
            task.sp = CELLS;
            if activate {
                task.parameters.clear();
                task.flags = 1;
            }
        }
        if activate {
            self.rescan_tasks();
        }
        self.next_scenario_base = next;
        self.pending = None;
        self.collect_retired_scopes();
        Ok(())
    }
    fn scenario_size(&self, base: u32) -> Result<usize> {
        if base == self.script_base {
            Ok(self.data.len())
        } else {
            Ok(self
                .scenarios
                .get(&base)
                .context("unknown scenario base")?
                .data
                .len())
        }
    }
    fn switch_scenario(&mut self, base: u32) {
        if base == self.script_base {
            return;
        }
        let scenario = self
            .scenarios
            .remove(&base)
            .expect("validated scenario base");
        let old = Scenario {
            name: std::mem::replace(&mut self.name, scenario.name),
            data: std::mem::replace(&mut self.data, scenario.data),
        };
        self.scenarios.insert(self.script_base, old);
        self.script_base = base;
    }
    pub fn respond_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let address = self
            .pending_bytes
            .context("no pending byte-string request")?;
        ensure!(
            bytes.len() < 256 && !bytes.contains(&0),
            "platform string exceeds 255 bytes or contains NUL"
        );
        if let Some((
            Event::Platform {
                request:
                    PlatformRequest::WindowText { capacity, .. }
                    | PlatformRequest::ModuleFileName { capacity },
                ..
            },
            _,
        )) = &self.pending
        {
            ensure!(
                bytes.len() < *capacity as usize,
                "platform string exceeds destination capacity"
            );
        }
        let range = self.memory_range(address, bytes.len() + 1)?;
        let mut terminated = bytes.to_vec();
        terminated.push(0);
        self.memory_write(range, &terminated);
        if let Some((
            Event::Platform {
                request: PlatformRequest::ModuleFileName { .. },
                ..
            },
            Some(destination),
        )) = self.pending
        {
            self.write(destination, bytes.len() as u32)?;
        }
        self.pending_bytes = None;
        self.pending = None;
        Ok(())
    }
    /// Complete a frame metadata query with signed left/top/right/bottom edges.
    pub fn respond_image_bounds(&mut self, bounds: [i32; 4]) -> Result<()> {
        let destinations = self
            .pending_bounds
            .take()
            .context("no pending image bounds query")?;
        for (destination, value) in destinations.into_iter().zip(bounds) {
            self.write(destination, value as u32)?;
        }
        self.pending = None;
        Ok(())
    }
    pub fn respond_file_open(&mut self, values: [u32; 4]) -> Result<()> {
        let destinations = self.pending_file.take().context("no pending file open")?;
        for (destination, value) in destinations.into_iter().zip(values) {
            self.write(destination, value)?;
        }
        self.pending = None;
        Ok(())
    }
    pub fn respond_file_read(&mut self, bytes: &[u8]) -> Result<()> {
        let Some((
            Event::Platform {
                request:
                    PlatformRequest::ReadFile {
                        address, length, ..
                    },
                ..
            },
            destination,
        )) = &self.pending
        else {
            bail!("no pending file read");
        };
        ensure!(
            bytes.len() <= *length as usize,
            "file reply exceeds requested length"
        );
        let destination = *destination;
        let range = self.memory_range(*address, bytes.len())?;
        self.memory_write(range, bytes);
        if let Some(destination) = destination {
            self.write(destination, bytes.len() as u32)?;
        }
        self.pending = None;
        Ok(())
    }
    pub fn flag_write_bytes(&self) -> Result<Vec<u8>> {
        let Some((
            Event::Platform {
                request: PlatformRequest::WriteFlags { system, .. },
                ..
            },
            _,
        )) = &self.pending
        else {
            bail!("no pending flag write");
        };
        let mut bytes = if *system {
            self.memory_read(bank_base(14), 4000)?
        } else {
            let mut bytes = self.memory_read(bank_base(6), 1000)?;
            bytes.extend(self.memory_read(bank_base(10), 4000)?);
            bytes
        };
        let length = bytes.len();
        bytes.resize(length + 8, 0);
        if self.save_encoding != 0 {
            // The native rand() byte is stored in the trailer. Any byte is a
            // valid seed; use the instruction counter for repeatable traces.
            let seed = self.steps as u8;
            let checksum: u32 = bytes[..length]
                .iter()
                .map(|byte| u32::from(byte ^ 0xd3))
                .sum();
            for byte in &mut bytes[..length] {
                *byte ^= seed ^ 0xf4;
            }
            bytes[length] = seed ^ 0xb1;
            bytes[length + 4..].copy_from_slice(&(checksum ^ 0x4bc57d21).to_le_bytes());
        }
        Ok(bytes)
    }
    pub fn respond_flags(&mut self, bytes: &[u8]) -> Result<()> {
        let Some((
            Event::Platform {
                request: PlatformRequest::ReadFlags { system, .. },
                ..
            },
            _,
        )) = &self.pending
        else {
            bail!("no pending flag read");
        };
        let system = *system;
        let length = if system { 4000 } else { 5000 };
        ensure!(bytes.len() == length + 8, "invalid flag file length");
        let mut data = bytes[..length].to_vec();
        if self.save_encoding != 0 {
            for byte in &mut data {
                *byte ^= bytes[length] ^ 0xb1 ^ 0xf4;
            }
        }
        // Native loaders validate length but do not verify the checksum.
        if system {
            self.memory_write(self.memory_range(bank_base(14), 4000)?, &data);
        } else {
            self.memory_write(self.memory_range(bank_base(6), 1000)?, &data[..1000]);
            self.memory_write(self.memory_range(bank_base(10), 4000)?, &data[1000..]);
        }
        self.pending = None;
        Ok(())
    }
    pub fn respond_calendar(&mut self, values: [u32; 4]) -> Result<()> {
        let destinations = self
            .pending_calendar
            .take()
            .context("no pending calendar query")?;
        for (destination, value) in destinations.into_iter().zip(values) {
            self.write(destination, value)?;
        }
        self.pending = None;
        Ok(())
    }
    /// Snapshot a validated pending write without exposing host pointers.
    pub fn file_write_bytes(&self) -> Result<Vec<u8>> {
        let Some((
            Event::Platform {
                request:
                    PlatformRequest::WriteFile {
                        address, length, ..
                    }
                    | PlatformRequest::WriteFileHandle {
                        address, length, ..
                    },
                ..
            },
            _,
        )) = &self.pending
        else {
            bail!("no pending file write");
        };
        self.memory_read(*address, *length as usize)
    }
    pub fn respond_asset_sizes(&mut self, sizes: [u32; 2]) -> Result<()> {
        let destinations = self
            .pending_sizes
            .take()
            .context("no pending asset sizes query")?;
        for (destination, value) in destinations.into_iter().zip(sizes) {
            self.write(destination, value)?;
        }
        self.pending = None;
        Ok(())
    }
    pub fn respond_asset_into(&mut self, bytes: &[u8]) -> Result<()> {
        let Some((
            Event::Platform {
                request: PlatformRequest::ReadAssetInto { address, .. },
                ..
            },
            _,
        )) = &self.pending
        else {
            bail!("no pending asset read into memory");
        };
        let range = self.memory_range(*address, bytes.len())?;
        self.memory_write(range, bytes);
        self.pending = None;
        Ok(())
    }
    pub fn respond_point(&mut self, point: [i32; 2]) -> Result<()> {
        let destinations = self
            .pending_point
            .take()
            .context("no pending point query")?;
        for (destination, value) in destinations.into_iter().zip(point) {
            self.write(destination, value as u32)?;
        }
        self.pending = None;
        Ok(())
    }
    fn destination(&self, cursor: &mut Cursor<'_>) -> Result<Destination> {
        let tag = cursor.byte()?;
        match tag & 0x7f {
            4 => {
                cursor.dword()?;
                Ok(Destination::Discard)
            }
            8 => {
                let index = self
                    .sp
                    .checked_add(usize::from(cursor.word()?))
                    .context("stack index overflow")?;
                Ok(match self.stack_cell(index)? {
                    StackCell::Current(index) => Destination::Bank(8, index),
                    StackCell::Next(task, slot) => Destination::TaskStack(task, slot),
                })
            }
            bank @ (2 | 6 | 10 | 12 | 14) => {
                let index = usize::from(cursor.word()?);
                ensure!(
                    index < CELLS,
                    "operand bank {bank:#x} index {index} out of bounds"
                );
                Ok(Destination::Bank(bank, index))
            }
            3 | 5 | 7 | 9 | 11 | 13 | 15 => {
                let (address, width) = self.indirect_address(tag, cursor)?;
                self.memory_range(address, width)?;
                Ok(Destination::Memory(address, width))
            }
            0x12 | 0x13 => {
                let name = cursor.variable_name()?;
                // v2.36's scalar setter (428d40) creates a global when no
                // local or global matches. v2.47's 4352c0 does not. Indirect
                // destinations still require an existing pointer variable.
                if tag & 0x7f == 0x12
                    && (self.version.dialect().draw_item == DrawItemDialect::LegacyVariable
                        || name.starts_with(b".."))
                    && self.find_named_address(&name).is_none()
                {
                    let mut key = [0; 32];
                    key[..name.len()].copy_from_slice(&name);
                    return Ok(Destination::NewGlobal(key));
                }
                let mut address = self.named_address(&name)?;
                if tag & 0x7f == 0x13 {
                    address = u32::from_le_bytes(self.memory_read(address, 4)?.try_into().unwrap());
                    if tag & 0x80 != 0 {
                        address = address.wrapping_add(self.script_base);
                    }
                }
                self.memory_range(address, 4)?;
                Ok(Destination::Memory(address, 4))
            }
            _ => bail!("unsupported destination tag {tag:#04x}"),
        }
    }
    fn read(&self, cursor: &mut Cursor<'_>) -> Result<u32> {
        let start = cursor.pc;
        let tag = cursor.byte()?;
        if tag & 0x40 != 0 {
            return self.operand_address(tag, cursor);
        }
        self.read_value(tag, start, cursor)
    }
    fn operand_address(&self, tag: u8, cursor: &mut Cursor<'_>) -> Result<u32> {
        match tag & 0x3f {
            4 => Ok(self.script_base.wrapping_add(cursor.dword()?)),
            bank @ (2 | 6 | 8 | 10 | 12 | 14) => {
                let index = usize::from(cursor.word()?) + if bank == 8 { self.sp } else { 0 };
                // Taking the address of the empty stack's end is valid;
                // dereferencing it still requires an in-bounds memory range.
                ensure!(index <= CELLS, "bank address index {index} out of bounds");
                Ok(task_bank_base(self.current_task, bank)
                    + (index * if bank == 6 { 1 } else { 4 }) as u32)
            }
            0x12 => self.named_address(&cursor.variable_name()?),
            _ => bail!("unsupported address operand tag {tag:#04x}"),
        }
    }
    /// v2.47 4148e0/414975 address stack cells as 0xbcf6f0[task * 1000 + sp +
    /// index] without a bounds check: one array holds every task's stack, so
    /// a cell past this task's stack is the next task's first cell. Scripts
    /// use [sp+0] as scratch while sp is still at its initial 1000.
    fn stack_cell(&self, index: usize) -> Result<StackCell> {
        if index < CELLS {
            return Ok(StackCell::Current(index));
        }
        let task = self.current_task + 1;
        ensure!(
            index < 2 * CELLS && (task as usize) < CELLS,
            "operand bank 0x8 index {index} out of bounds"
        );
        Ok(StackCell::Next(task, index - CELLS))
    }
    fn read_value(&self, tag: u8, start: usize, cursor: &mut Cursor<'_>) -> Result<u32> {
        let value = match tag & 0x7f {
            4 => cursor.dword()?,
            bank @ (2 | 6 | 8 | 10 | 12 | 14) => self.bank_value(bank, cursor.word()?)?,
            0x11 if tag == 0x11 => {
                let length = cursor.data[cursor.pc..]
                    .iter()
                    .position(|&b| b == 0)
                    .context("unterminated inline expression")?;
                let bytes = &cursor.data[cursor.pc..cursor.pc + length];
                let value = crate::expression::evaluate_with_random(
                    bytes,
                    |variable| self.expression_variable(variable),
                    |bound| self.next_random(bound),
                )?;
                cursor.pc += length + 1;
                return Ok(value);
            }
            0x10 if tag == 0x10 => {
                let address = self.script_base + cursor.pc as u32;
                let size = cursor.data[cursor.pc..]
                    .iter()
                    .position(|&b| b == 0)
                    .context("unterminated inline string")?;
                cursor.pc += size + 1;
                return Ok(address);
            }
            3 | 5 | 7 | 9 | 11 | 13 | 15 => {
                let (address, width) = self.indirect_address(tag, cursor)?;
                let bytes = self.memory_read(address, width)?;
                return Ok(if width == 1 {
                    u32::from(bytes[0])
                } else {
                    u32::from_le_bytes(bytes.try_into().unwrap())
                });
            }
            0x12 | 0x13 => {
                let value = self.named_value(&cursor.variable_name()?)?;
                if tag & 0x7f == 0x13 {
                    let address =
                        value.wrapping_add(if tag & 0x80 != 0 { self.script_base } else { 0 });
                    return Ok(u32::from_le_bytes(
                        self.memory_read(address, 4)?.try_into().unwrap(),
                    ));
                }
                value
            }
            _ => bail!("unsupported operand tag {tag:#04x} at {start:#x}"),
        };
        Ok(if tag & 0x80 != 0 {
            value.wrapping_add(self.script_base)
        } else {
            value
        })
    }
    fn string(&self, value: u32) -> Result<String> {
        let bytes = self.string_bytes(value)?;
        let (text, _, bad) = encoding_rs::SHIFT_JIS.decode(&bytes);
        ensure!(!bad, "invalid CP932 string at {value:#x}");
        Ok(text.into_owned())
    }
    /// Precondition: `value` points to a terminated title within VM memory.
    /// Postcondition: return Unicode text or an error. VM state remains unchanged.
    fn window_title(&self, value: u32) -> Result<String> {
        let bytes = self.string_bytes(value)?;
        let encoding =
            crate::text::TextEncoding::detect_with_preference(&bytes, self.text_encoding);
        encoding
            .codec()
            .decode_without_bom_handling_and_without_replacement(&bytes)
            .map(|text| text.into_owned())
            .with_context(|| format!("invalid window title at {value:#x}"))
    }
    fn string_bytes(&self, address: u32) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        for index in 0..65536u32 {
            let address = address
                .checked_add(index)
                .context("string address overflow")?;
            let byte = self.memory_read(address, 1)?[0];
            if byte == 0 {
                return Ok(bytes);
            }
            bytes.push(byte);
        }
        bail!("unterminated string within 64 KiB cap")
    }
    fn next_random(&self, bound: u32) -> u32 {
        // v2.36 415a20 and v2.47 41cca0 use unsigned rand() % bound.
        // A zero bound writes zero without advancing the generator.
        if bound == 0 {
            0
        } else {
            let next = self
                .random_state
                .get()
                .wrapping_mul(214013)
                .wrapping_add(2531011);
            self.random_state.set(next);
            ((next >> 16) & 0x7fff) % bound
        }
    }
    fn expression_variable(&self, variable: crate::expression::Variable<'_>) -> Result<u32> {
        match variable {
            crate::expression::Variable::Named(name) => self.named_value(name),
            crate::expression::Variable::Bank { bank, index } => self.bank_value(bank, index),
        }
    }
    fn return_destinations(&self) -> Vec<u32> {
        let mut result = Vec::new();
        for parameters in std::iter::once(&self.parameters)
            .chain(self.tasks.values().map(|task| &task.parameters))
        {
            let mut end = parameters.len();
            while end > 0 {
                let count = parameters[end - 1] as usize;
                let Some(start) = end.checked_sub(count + 2) else {
                    break;
                };
                result.push(parameters[start]);
                end = start;
            }
        }
        result
    }
    fn release_scope(&mut self, address: u32) {
        let length = self.allocations[&address].len() as u32;
        if self
            .return_destinations()
            .iter()
            .any(|&destination| destination >= address && destination < address + length)
        {
            // The original scripts mix 0281 calls with 026c returns. This can
            // leave a result pointer into a scope that 03cf has already freed.
            // Keep only that VM backing allocation until the pending return;
            // remove the names immediately and never dereference a host pointer.
            self.retired_scopes.insert(address);
        } else {
            self.allocations.remove(&address);
        }
    }
    fn collect_retired_scopes(&mut self) {
        let destinations = self.return_destinations();
        self.retired_scopes.retain(|address| {
            let Some(bytes) = self.allocations.get(address) else {
                return false;
            };
            if destinations.iter().any(|destination| {
                *destination >= *address && *destination < *address + bytes.len() as u32
            }) {
                true
            } else {
                self.allocations.remove(address);
                false
            }
        });
    }
    fn named_value(&self, name: &[u8]) -> Result<u32> {
        // Local declarations shadow the engine's global built-ins.
        if name == b"__LOCAL__"
            && !self
                .named_scopes
                .iter()
                .any(|scope| scope.names.iter().any(|n| n == name))
        {
            return Ok(self.named_scopes.len() as u32);
        }
        if (name.starts_with(b"..") || self.version.number() >= 250)
            && self.find_named_address(name).is_none()
        {
            return Ok(0);
        }
        let address = self.named_address(name)?;
        Ok(u32::from_le_bytes(
            self.memory_read(address, 4)?.as_slice().try_into()?,
        ))
    }
    fn named_address(&self, name: &[u8]) -> Result<u32> {
        self.find_named_address(name).with_context(|| {
            format!(
                "undefined named variable {:?}",
                String::from_utf8_lossy(name)
            )
        })
    }
    fn find_named_address(&self, name: &[u8]) -> Option<u32> {
        for scope in self.named_scopes.iter().rev().chain(&self.global_scope) {
            if let Some(index) = scope.names.iter().position(|n| n == name) {
                return Some(scope.allocation + (index as u32 * 40) + 32);
            }
        }
        None
    }
    fn write(&mut self, destination: Destination, value: u32) -> Result<()> {
        match destination {
            Destination::NewGlobal(key) => {
                if self.global_scope.is_none() {
                    // A single native-sized table gives globals stable
                    // addresses shared by every task and scenario.
                    let allocation = self.allocation_address(CELLS * 40)?;
                    self.allocations.insert(allocation, vec![0; CELLS * 40]);
                    self.global_scope = Some(NamedScope {
                        allocation,
                        names: Vec::new(),
                    });
                }
                let name = &key[..key.iter().position(|&b| b == 0).unwrap()];
                let scope = self.global_scope.as_mut().unwrap();
                // One platform reply can write the same new name more than
                // once. Resolve it again when committing the write.
                let index = match scope.names.iter().position(|n| n == name) {
                    Some(index) => index,
                    None => {
                        ensure!(scope.names.len() < CELLS, "global variable table is full");
                        let index = scope.names.len();
                        scope.names.push(name.to_vec());
                        index
                    }
                };
                let bytes = self
                    .allocations
                    .get_mut(&scope.allocation)
                    .context("global variable table was freed")?;
                let record = &mut bytes[index * 40..(index + 1) * 40];
                record[..32].copy_from_slice(&key);
                record[32..36].copy_from_slice(&value.to_le_bytes());
                record[36..40].copy_from_slice(&1u32.to_le_bytes());
            }
            Destination::Bank(bank, index) => {
                self.banks.get_mut(&bank).unwrap()[index] =
                    if bank == 6 { value & 1 } else { value }
            }
            Destination::TaskStack(task, slot) if task == self.current_task => {
                self.banks.get_mut(&8).unwrap()[slot] = value;
            }
            Destination::TaskStack(task, slot) => {
                // Every task slot exists statically in the original; an
                // undefined one stays dormant (flags 0) until it is defined.
                let base = self.script_base;
                self.tasks
                    .entry(task)
                    .or_insert_with(|| TaskState::new(base, 0))
                    .stack[slot] = value;
            }
            Destination::Memory(address, width) => {
                // Range validation happens when decoding the destination. No
                // allocations can be freed while a platform reply is pending.
                let range = self.memory_range(address, width).unwrap();
                let value = if width == 1 { value & 1 } else { value };
                self.memory_write(range, &value.to_le_bytes()[..width]);
            }
            Destination::Discard => {}
        }
        Ok(())
    }
    /// Every bank read goes through here, so the stack overflow rule of
    /// `stack_cell` holds for operands, expressions and indirect addresses.
    fn bank_value(&self, bank: u8, index: u16) -> Result<u32> {
        match bank {
            8 => {
                let index = self
                    .sp
                    .checked_add(usize::from(index))
                    .context("stack index overflow")?;
                Ok(match self.stack_cell(index)? {
                    StackCell::Current(index) => self.banks[&8][index],
                    StackCell::Next(task, slot) => {
                        self.tasks.get(&task).map_or(0, |state| state.stack[slot])
                    }
                })
            }
            _ => self.banks[&bank]
                .get(usize::from(index))
                .copied()
                .with_context(|| format!("operand bank {bank:#x} index {index} out of bounds")),
        }
    }
    fn indirect_address(&self, tag: u8, cursor: &mut Cursor<'_>) -> Result<(u32, usize)> {
        let base = tag & 0x7f;
        let address = if base == 5 {
            cursor.dword()?
        } else {
            let bank = base - 1;
            self.bank_value(bank, cursor.word()?)?
        };
        Ok((
            address.wrapping_add(if tag & 0x80 != 0 { self.script_base } else { 0 }),
            if base == 7 { 1 } else { 4 },
        ))
    }
    fn memory_range(&self, address: u32, len: usize) -> Result<MemoryRange> {
        ensure!(
            len <= crate::memory::MAX_ALLOCATION_BYTES,
            "memory operation exceeds 64 MiB cap"
        );
        let range = |base: u32, size: usize| {
            let start = address.checked_sub(base)? as usize;
            let end = start.checked_add(len)?;
            (end <= size).then_some(start..end)
        };
        if let Some(r) = range(self.script_base, self.data.len()) {
            return Ok(MemoryRange::Script(r));
        }
        if let Some((&base, scenario)) = self.scenarios.range(..=address).next_back()
            && let Some(r) = range(base, scenario.data.len())
        {
            return Ok(MemoryRange::Scenario(base, r));
        }
        for &bank in self.banks.keys() {
            if let Some(r) = range(
                task_bank_base(self.current_task, bank),
                CELLS * if bank == 6 { 1 } else { 4 },
            ) {
                return Ok(MemoryRange::Bank(bank, r));
            }
        }
        if address >= 0x8000_0000 {
            let rel = address - 0x8000_0000;
            let id = rel / 0x2000;
            let tag = if (rel % 0x2000) >= 0x1000 { 12 } else { 8 };
            if id != 0
                && self.tasks.contains_key(&id)
                && let Some(r) = range(task_bank_base(id, tag), CELLS * 4)
            {
                return Ok(MemoryRange::TaskBank(id, tag, r));
            }
        }
        if let Some((&base, data)) = self.allocations.range(..=address).next_back()
            && let Some(r) = range(base, data.len())
        {
            return Ok(MemoryRange::Heap(base, r));
        }
        if let Some((&base, memory)) = self.shared_regions.range(..=address).next_back()
            && let Some(r) = range(base, memory.len())
        {
            return Ok(MemoryRange::Shared(base, r));
        }
        bail!("invalid memory range {address:#x} + {len:#x}")
    }
    fn memory_read(&self, address: u32, len: usize) -> Result<Vec<u8>> {
        fn read_u32_cells(cells: &[u32], r: std::ops::Range<usize>) -> Vec<u8> {
            if r.start.is_multiple_of(4) && r.len().is_multiple_of(4) {
                let mut out = Vec::with_capacity(r.len());
                for &cell in &cells[r.start / 4..r.end / 4] {
                    out.extend_from_slice(&cell.to_le_bytes());
                }
                out
            } else {
                r.map(|index| cells[index / 4].to_le_bytes()[index % 4])
                    .collect()
            }
        }
        Ok(match self.memory_range(address, len)? {
            MemoryRange::Shared(base, r) => self.shared_regions[&base].read(r.start, r.len())?,
            MemoryRange::Script(r) => self.data[r].to_vec(),
            MemoryRange::Scenario(base, r) => self.scenarios[&base].data[r].to_vec(),
            MemoryRange::Heap(base, r) => self.allocations[&base][r].to_vec(),
            MemoryRange::TaskBank(id, tag, r) => read_u32_cells(self.tasks[&id].bank(tag), r),
            MemoryRange::Bank(bank, r) => {
                if bank == 6 {
                    self.banks[&bank][r].iter().map(|&v| v as u8).collect()
                } else {
                    read_u32_cells(&self.banks[&bank], r)
                }
            }
        })
    }
    fn memory_write(&mut self, range: MemoryRange, bytes: &[u8]) {
        fn write_u32_cells(cells: &mut [u32], r: std::ops::Range<usize>, bytes: &[u8]) {
            if r.start.is_multiple_of(4) && bytes.len().is_multiple_of(4) {
                for (cell, chunk) in cells[r.start / 4..r.end / 4]
                    .iter_mut()
                    .zip(bytes.as_chunks::<4>().0)
                {
                    *cell = u32::from_le_bytes(*chunk);
                }
            } else {
                for (index, &value) in r.zip(bytes) {
                    let shift = (index & 3) * 8;
                    let slot = &mut cells[index / 4];
                    *slot = (*slot & !(0xffu32 << shift)) | (u32::from(value) << shift);
                }
            }
        }
        match range {
            MemoryRange::Shared(base, r) => self.shared_regions[&base]
                .write(r.start, bytes)
                .expect("validated fixed-size resource range"),
            MemoryRange::Script(r) => self.data[r].copy_from_slice(bytes),
            MemoryRange::Scenario(base, r) => {
                self.scenarios.get_mut(&base).unwrap().data[r].copy_from_slice(bytes)
            }
            MemoryRange::Heap(base, r) => {
                self.allocations.get_mut(&base).unwrap()[r].copy_from_slice(bytes)
            }
            MemoryRange::TaskBank(id, tag, r) => {
                write_u32_cells(self.tasks.get_mut(&id).unwrap().bank_mut(tag), r, bytes);
            }
            MemoryRange::Bank(bank, r) => {
                let cells = self.banks.get_mut(&bank).unwrap();
                if bank == 6 {
                    for (cell, &value) in cells[r].iter_mut().zip(bytes) {
                        *cell = u32::from(value);
                    }
                } else {
                    write_u32_cells(cells, r, bytes);
                }
            }
        }
    }
    pub fn step(&mut self) -> Result<Event> {
        if let Some(error) = &self.failure {
            bail!("{error}");
        }
        if self.ended {
            return Ok(Event::End);
        }
        if let Some((event, _)) = &self.pending {
            return Ok(event.clone());
        }
        if self.context_flags & 1 == 0 {
            return Ok(Event::End);
        }
        ensure!(
            self.context_flags & 8 == 0,
            "asynchronous text requires scheduled_step"
        );
        let saved_random_state = self.random_state.get();
        match self.execute() {
            Ok(event) => Ok(event),
            Err(error) => {
                self.random_state.set(saved_random_state);
                let opcode = self
                    .data
                    .get(self.pc..self.pc + 2)
                    .map(|b| format!("0x{:04x}", u16::from_le_bytes([b[0], b[1]])))
                    .unwrap_or_else(|| "truncated".into());
                let mut message = format!(
                    "{}:{:#x}: {error:#}; opcode={opcode}, task={}, executed_steps={}, stack_pointer={}, thread_limit={}, mouse_button_mapping={:#x}, next_bytes={:02x?}",
                    self.name,
                    self.pc,
                    self.current_task,
                    self.steps,
                    self.sp,
                    self.thread_limit,
                    self.mouse_mapping.value,
                    &self.data[self.pc..self.data.len().min(self.pc + 24)]
                );
                if let Some(context) = self.version.failure_context() {
                    message.push_str(". ");
                    message.push_str(&context);
                }
                self.failure = Some(message.clone());
                bail!("{message}");
            }
        }
    }
    fn apply_pre_effect(&mut self, effect: PreEffect, location: &Location) -> Result<()> {
        match effect {
            PreEffect::NativeWrites(writes) => {
                for write in writes {
                    write.apply(self);
                }
            }
            PreEffect::MemoryWrite(range, bytes) => {
                self.memory_write(range, &bytes);
            }
            PreEffect::CallbackAdvance(offset) => {
                self.advance_callback_character(offset);
            }
            PreEffect::StageText(address) => {
                self.stage_text(address, location.clone())?;
            }
            PreEffect::ResumeStagedText(task, destination) => {
                self.resume_staged_text(task, destination, location.clone())?;
            }
            PreEffect::SelectTextContext(id) => {
                self.select_text_context(id);
            }
            PreEffect::SetCustomGlyph { slot, glyph } => {
                let key = (self.text_context, slot);
                match glyph {
                    Some(glyph) => {
                        self.custom_glyphs.insert(key, glyph);
                    }
                    None => {
                        self.custom_glyphs.remove(&key);
                    }
                }
            }
            PreEffect::CreateDrawList(id, capacity) => {
                self.create_draw_list(id, capacity)?;
            }
            PreEffect::AppendDrawItem(item) => {
                if self.draw_list_id == 0 && !self.draw_lists.contains_key(&0) {
                    self.create_draw_list(0, 1024)?;
                }
                let (address, count, _) = self.draw_lists[&self.draw_list_id];
                let mut bytes = [0u8; 32];
                for (slot, word) in [
                    item.image,
                    item.frame,
                    item.flags,
                    item.layer,
                    item.x as u32,
                    item.y as u32,
                    item.extra[0],
                    item.extra[1],
                ]
                .into_iter()
                .enumerate()
                {
                    bytes[slot * 4..slot * 4 + 4].copy_from_slice(&word.to_le_bytes());
                }
                let range = self.memory_range(address + (count * 32) as u32, 32)?;
                self.memory_write(range, &bytes);
                self.draw_lists.get_mut(&self.draw_list_id).unwrap().1 += 1;
            }
            PreEffect::CreateRiotContext(address) => {
                self.allocations.insert(address, vec![0; 12]);
                self.riot_context = Some(address);
            }
            PreEffect::SetCounterDivisor(index, divisor) => {
                self.counters[index].divisor = divisor;
            }
            PreEffect::ReleaseScopes(addresses) => {
                for address in addresses {
                    self.release_scope(address);
                }
            }
            PreEffect::CollectRetiredScopes { memory_write } => {
                if let Some((range, bytes)) = memory_write {
                    self.memory_write(range, &bytes);
                }
                self.collect_retired_scopes();
            }
            PreEffect::SortMemory {
                base,
                count,
                elem_size,
                task,
            } => {
                self.sort_memory(base, count, elem_size, task)?;
            }
        }
        Ok(())
    }

    fn sort_memory(&mut self, base: u32, count: usize, elem_size: usize, task: u32) -> Result<()> {
        if count < 2 || elem_size == 0 {
            return Ok(());
        }
        let total = count
            .checked_mul(elem_size)
            .filter(|&n| n <= 64 * 1024 * 1024)
            .context("sort memory range exceeds limit")?;
        let original = self.memory_read(base, total)?;
        let mut indices: Vec<usize> = (0..count).collect();
        self.sort_indices(&mut indices, base, elem_size, task)?;
        let mut sorted = Vec::with_capacity(total);
        for index in indices {
            sorted.extend_from_slice(&original[index * elem_size..(index + 1) * elem_size]);
        }
        let range = self.memory_range(base, total)?;
        self.memory_write(range, &sorted);
        Ok(())
    }

    fn sort_indices(
        &mut self,
        indices: &mut [usize],
        base: u32,
        elem_size: usize,
        task: u32,
    ) -> Result<()> {
        if indices.len() < 2 {
            return Ok(());
        }
        let mid = indices.len() / 2;
        self.sort_indices(&mut indices[..mid], base, elem_size, task)?;
        self.sort_indices(&mut indices[mid..], base, elem_size, task)?;
        let mut merged = Vec::with_capacity(indices.len());
        let (mut left, mut right) = (0, mid);
        while left < mid && right < indices.len() {
            let a = base + (indices[left] * elem_size) as u32;
            let b = base + (indices[right] * elem_size) as u32;
            if self.run_sort_comparator(task, a, b)? <= 0 {
                merged.push(indices[left]);
                left += 1;
            } else {
                merged.push(indices[right]);
                right += 1;
            }
        }
        merged.extend_from_slice(&indices[left..mid]);
        merged.extend_from_slice(&indices[right..]);
        indices.copy_from_slice(&merged);
        Ok(())
    }

    fn run_sort_comparator(&mut self, task: u32, a: u32, b: u32) -> Result<i32> {
        ensure!(
            task != self.current_task,
            "sort comparator task cannot be the active task"
        );
        let &(entry_base, entry_pc) = self
            .task_entries
            .get(&task)
            .with_context(|| format!("sort comparator task {task} is undefined"))?;
        self.tasks
            .entry(task)
            .or_insert_with(|| TaskState::new(entry_base, entry_pc));
        let caller = self.current_task;
        self.select_task(task);
        let saved_sp = self.sp;
        let saved_pc = self.pc;
        let saved_base = self.script_base;
        let saved_flags = self.context_flags;
        let saved_params = std::mem::take(&mut self.parameters);
        let saved_in_sort = self.in_sort_comparator;
        self.in_sort_comparator = true;
        self.sort_comparator_result = 0;

        let outcome = (|| -> Result<i32> {
            ensure!(self.sp >= 2, "sort comparator stack overflow");
            self.sp -= 2;
            let sp = self.sp;
            let stack = self.banks.get_mut(&8).unwrap();
            // Native 417a5a pushes b first (sp+1), then a (sp+0).
            stack[sp] = a;
            stack[sp + 1] = b;
            self.switch_scenario(entry_base);
            self.pc = entry_pc;
            self.context_flags = 1;
            let mut steps = 0usize;
            while self.context_flags != 0 && steps < 4096 {
                match self.execute()? {
                    Event::BinaryInstruction { .. } => steps += 1,
                    other => bail!("sort comparator emitted unsupported event {other:?}"),
                }
            }
            ensure!(
                self.context_flags == 0,
                "sort comparator exceeded 4096 step budget"
            );
            Ok(self.sort_comparator_result as i32)
        })();

        self.in_sort_comparator = saved_in_sort;
        self.sp = saved_sp;
        self.pc = saved_pc;
        self.switch_scenario(saved_base);
        self.context_flags = saved_flags;
        self.parameters = saved_params;
        self.select_task(caller);
        outcome
    }

    fn apply_pending_target(&mut self, target: Option<PendingTarget>) {
        self.pending_bounds = None;
        self.pending_point = None;
        self.pending_sizes = None;
        self.pending_calendar = None;
        self.pending_file = None;
        self.pending_counter = None;
        self.pending_timer = None;
        self.pending_delay = None;
        self.pending_perf_counter = None;
        self.has_pending_target = target.is_some();
        if let Some(target) = target {
            match target {
                PendingTarget::Bounds(d) => self.pending_bounds = Some(d),
                PendingTarget::Point(d) => self.pending_point = Some(d),
                PendingTarget::Sizes(d) => self.pending_sizes = Some(d),
                PendingTarget::Calendar(d) => self.pending_calendar = Some(d),
                PendingTarget::File(d) => self.pending_file = Some(d),
                PendingTarget::Counter(idx, val) => self.pending_counter = Some((idx, val)),
                PendingTarget::Timer(reset) => self.pending_timer = Some(reset),
                PendingTarget::Delay(ms) => self.pending_delay = Some(ms),
                PendingTarget::PerfCounter(d) => self.pending_perf_counter = Some(d),
            }
        }
    }

    binary_dispatch! {
    fn execute(&mut self) -> Result<Event> {
        let location = self.location();
        let mut cursor = Cursor {
            data: &self.data,
            pc: self.pc,
        };
        let opcode = cursor.word().context("truncated SCN opcode")?;
        let mut writes = Vec::new();
        let mut request = None;
        let mut response_destination = None;
        let mut byte_destination = None;
        let mut pending_target = None;
        let mut pre_effect = None;
        let mut post_effect = None;
        let mut next_base = self.script_base;
        let mut event = None;
    }
        match opcode {
            0x01a4 => scan::Layout::Dll => {
                // v2.36: 416580 calls 416490 with convention/module/symbol,
                // a FF-terminated argument list, then reads the result target.
                let convention = self.read(&mut cursor)?;
                let module = self.string(self.read(&mut cursor)?)?;
                let symbol = self.string(self.read(&mut cursor)?)?;
                let mut arguments = Vec::new();
                while cursor.data.get(cursor.pc) != Some(&0xff) {
                    ensure!(arguments.len() < 256, "DLL argument count exceeds limit");
                    arguments.push(self.read(&mut cursor)?);
                }
                cursor.byte()?;
                let destination = self.destination(&mut cursor)?;
                match self.dispatch_dll(convention, &module, &symbol, &arguments)? {
                    dll::DllOutcome::Immediate(value) => {
                        writes.push((destination, value));
                    }
                    dll::DllOutcome::MemoryWrite { write, result } => {
                        let (range, bytes) = write.into_parts();
                        pre_effect = Some(PreEffect::MemoryWrite(range, bytes));
                        writes.push((destination, result));
                    }
                    dll::DllOutcome::Platform {
                        request: platform_request,
                        byte_destination: target_bytes,
                    } => {
                        byte_destination = target_bytes;
                        response_destination = Some(destination);
                        request = Some(platform_request);
                    }
                }
            },
            0x0276 => scan::Layout::Operands(1) => {
                let address = self.read(&mut cursor)?;
                pre_effect = Some(PreEffect::NativeWrites(self.emulate_native(address)?));
            },
            0x0294 => scan::Layout::Operands(4) => {
                // v2.50 42ae30 -> 417b80: qsort(base, count, elem_size, comparator_task).
                let base = self.read(&mut cursor)?;
                let count = self.read(&mut cursor)? as usize;
                let elem_size = self.read(&mut cursor)? as usize;
                let task = self.read(&mut cursor)?;
                pre_effect = Some(PreEffect::SortMemory {
                    base,
                    count,
                    elem_size,
                    task,
                });
            },
            0x05b4..=0x05c3 => scan::Layout::Movie => {
                if opcode == 0x05be {
                    let mut ids = Vec::new();
                    loop {
                        let id = self.read(&mut cursor)?;
                        if id == u32::MAX {
                            break;
                        }
                        ensure!(id < 16 && ids.len() < 16, "invalid movie play list");
                        ids.push(id);
                    }
                    request = Some(PlatformRequest::PlayMovies { ids });
                } else {
                    let id = self.read(&mut cursor)?;
                    ensure!(id < 16, "movie slot out of bounds");
                    let command = match opcode {
                        0x05b4 => MovieCommand::Rect {
                            rect: [
                                self.read(&mut cursor)? as i32,
                                self.read(&mut cursor)? as i32,
                                self.read(&mut cursor)? as i32,
                                self.read(&mut cursor)? as i32,
                            ],
                        },
                        0x05b5 | 0x05bd => {
                            let name = self.string(self.read(&mut cursor)?)?;
                            let flags = self.read(&mut cursor)?;
                            let surface = self.read(&mut cursor)?;
                            ensure!(
                                surface < 256 || surface == u32::MAX,
                                "movie surface out of bounds"
                            );
                            MovieCommand::Open {
                                name,
                                flags,
                                surface,
                                play: opcode == 0x05b5,
                            }
                        }
                        0x05b6 => MovieCommand::Stop,
                        0x05b7 => MovieCommand::Pause,
                        0x05b8 => MovieCommand::Play,
                        0x05bb => MovieCommand::Seek {
                            milliseconds: self.read(&mut cursor)?,
                        },
                        0x05bf => {
                            pending_target = Some(PendingTarget::Point([
                                self.destination(&mut cursor)?,
                                self.destination(&mut cursor)?,
                            ]));
                            MovieCommand::Dimensions
                        }
                        0x05c0 | 0x05c1 => MovieCommand::Update {
                            present: opcode == 0x05c1,
                        },
                        0x05c3 => MovieCommand::SetVolume {
                            percent: self.read(&mut cursor)?,
                        },
                        _ => {
                            response_destination = Some(self.destination(&mut cursor)?);
                            match opcode {
                                0x05b9 => MovieCommand::Status,
                                0x05ba => MovieCommand::Position,
                                0x05bc => MovieCommand::LoopCount,
                                0x05c2 => MovieCommand::Volume,
                                _ => unreachable!(),
                            }
                        }
                    };
                    request = Some(PlatformRequest::Movie { id, command });
                }
            },
            0x05c9..=0x05d1 | 0x05d3 | 0x05d4 | 0x05d6..=0x05d8 => scan::Layout::Operands(match opcode {
                0x05c9 | 0x05d1 | 0x05d3 => 3,
                0x05d4 => 4,
                0x05ca..=0x05cc => 1,
                _ => 2,
            }) => {
                let id = self.read(&mut cursor)?;
                ensure!(id < 16, "DirectShow movie slot out of bounds");
                let direct_movie = self.version.dialect().direct_movie;
                let command = match (opcode, direct_movie) {
                    (0x05c9, DirectMovieDialect::V249) => {
                        let file_ptr = self.read(&mut cursor)?;
                        let flags = self.read(&mut cursor)?;
                        let name = if file_ptr == 0 {
                            String::new()
                        } else {
                            self.window_title(file_ptr)?
                        };
                        let surface = if flags & 0x8000_0000 != 0 {
                            (flags >> 16) & 0xff
                        } else {
                            u32::MAX
                        };
                        MovieCommand::Open {
                            name,
                            flags: (flags & 1) | (flags & 0x8000_0000),
                            surface,
                            play: true,
                        }
                    }
                    (0x05c9, DirectMovieDialect::V247) => MovieCommand::Open {
                        name: self.window_title(self.read(&mut cursor)?)?,
                        flags: self.read(&mut cursor)?,
                        surface: u32::MAX,
                        play: true,
                    },
                    (0x05d1, dialect) => {
                        let name = self.window_title(self.read(&mut cursor)?)?;
                        let flags = self.read(&mut cursor)?;
                        MovieCommand::Open {
                            name,
                            flags: match dialect {
                                DirectMovieDialect::V249 => u32::MAX,
                                DirectMovieDialect::V247 => flags,
                            },
                            surface: u32::MAX,
                            play: false,
                        }
                    }
                    (0x05ca, _) => MovieCommand::Close,
                    (0x05cb, _) => MovieCommand::Pause,
                    (0x05cc, _) => MovieCommand::Play,
                    (0x05cd, _) => {
                        response_destination = Some(self.destination(&mut cursor)?);
                        MovieCommand::Status
                    }
                    (0x05ce, _) => {
                        response_destination = Some(self.destination(&mut cursor)?);
                        MovieCommand::Position
                    }
                    (0x05cf, _) => MovieCommand::Seek {
                        milliseconds: self.read(&mut cursor)?.saturating_mul(1000),
                    },
                    (0x05d0, _) => {
                        response_destination = Some(self.destination(&mut cursor)?);
                        MovieCommand::LoopCount
                    }
                    (0x05d3, _) => {
                        pending_target = Some(PendingTarget::Point([
                            self.destination(&mut cursor)?,
                            self.destination(&mut cursor)?,
                        ]));
                        MovieCommand::Dimensions
                    }
                    (0x05d4, dialect) => {
                        let surface = self.read(&mut cursor)?;
                        let detach_allowed = dialect == DirectMovieDialect::V249 && surface == u32::MAX;
                        ensure!(
                            surface < 256 || detach_allowed,
                            "movie destination surface out of bounds"
                        );
                        MovieCommand::DrawToSurface {
                            surface,
                            position: [
                                self.read(&mut cursor)? as i32,
                                self.read(&mut cursor)? as i32,
                            ],
                        }
                    }
                    (0x05d6, DirectMovieDialect::V249) => MovieCommand::WaitFrame,
                    (0x05d7, _) => {
                        response_destination = Some(self.destination(&mut cursor)?);
                        MovieCommand::Volume
                    }
                    _ => MovieCommand::SetVolume {
                        percent: self.read(&mut cursor)?,
                    },
                };
                request = Some(PlatformRequest::DirectMovie { id, command });
            },
            0x05d2 => scan::Layout::DirectMovie => {
                let mut ids = Vec::new();
                let mut more = true;
                while more {
                    let id = self.read(&mut cursor)?;
                    if id == u32::MAX {
                        more = false;
                    } else {
                        ensure!(id < 16 && ids.len() < 16, "invalid DirectShow movie play list");
                        ids.push(id);
                    }
                }
                request = Some(PlatformRequest::PlayDirectMovies { ids });
            },
            0x05d5 => scan::Layout::DirectMovie => {
                let id = self.read(&mut cursor)?;
                ensure!(id < 16, "DirectShow movie slot out of bounds");
                let command = match self.version.dialect().direct_movie {
                    DirectMovieDialect::V249 => {
                        let surface = self.read(&mut cursor)?;
                        ensure!(
                            surface < 256 || surface == u32::MAX,
                            "movie destination surface out of bounds"
                        );
                        MovieCommand::SetTarget {
                            surface,
                            position: [
                                self.read(&mut cursor)? as i32,
                                self.read(&mut cursor)? as i32,
                            ],
                        }
                    }
                    DirectMovieDialect::V247 => {
                        response_destination = Some(self.destination(&mut cursor)?);
                        MovieCommand::Volume
                    }
                };
                request = Some(PlatformRequest::DirectMovie { id, command });
            },
            0x073f => scan::Layout::Operands(1) => {
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::DirectShowAvailable);
            },
            // v2.48 002a (42459a) calls Sleep(milliseconds). The portable
            // host uses the same elapsed-time wait while servicing events.
            // 07bf uses MsgWaitForMultipleObjects in v2.36 (4183d0).
            0x0028 | 0x002a | 0x07bf => scan::Layout::Operands(1) => {
                pending_target = Some(PendingTarget::Delay(self.read(&mut cursor)?));
                request = Some(PlatformRequest::ClockMilliseconds);
            },
            0x06a7..=0x06ab | 0x06af | 0x06b0 => scan::Layout::Sound => {
                let id = self.read(&mut cursor)?;
                ensure!(id < 256, "unsupported sound slot/handle {id:#x}");
                let command = match opcode {
                    0x06a7 => SoundCommand::Play {
                        flags: self.read(&mut cursor)?,
                    },
                    0x06a8 => SoundCommand::Stop,
                    0x06b0 => SoundCommand::Release,
                    0x06a9 => SoundCommand::Volume {
                        attenuation: self.read(&mut cursor)? as i32,
                    },
                    0x06aa => SoundCommand::Pan {
                        attenuation: self.read(&mut cursor)? as i32,
                    },
                    0x06ab => SoundCommand::Frequency {
                        hz: self.read(&mut cursor)?,
                    },
                    _ => {
                        response_destination = Some(self.destination(&mut cursor)?);
                        SoundCommand::Status
                    }
                };
                request = Some(PlatformRequest::Sound { id, command });
            },
            0x03e8 => scan::Layout::Operands(2) => {
                let key = self.read(&mut cursor)?;
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::ReadKeyState { key });
            },
            0x03eb => scan::Layout::Operands(1) => {
                request = Some(PlatformRequest::WaitControl { mask: self.read(&mut cursor)? });
            },
            0x0066 => scan::Layout::Operands(1) => {
                let destination = self.destination(&mut cursor)?;
                let (value, next) = self.next_callback_character()?;
                pre_effect = Some(PreEffect::CallbackAdvance(next));
                writes.push((destination, value));
            },
            0x006f => scan::Layout::Operands(2) => {
                let charset = self.read(&mut cursor)?;
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::EnumerateFonts { charset });
            },
            0x0780 => scan::Layout::Operands(4) => {
                let text = self.window_title(self.read(&mut cursor)?)?;
                let title = self.window_title(self.read(&mut cursor)?)?;
                let flags = self.read(&mut cursor)?;
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::MessageBox { text, title, flags });
            },
            0x07d2 => scan::Layout::Operands(4) => {
                request = Some(PlatformRequest::ValidateRect { rect: [
                    self.read(&mut cursor)? as i32, self.read(&mut cursor)? as i32,
                    self.read(&mut cursor)? as i32, self.read(&mut cursor)? as i32,
                ] });
            },
            0x0529 => scan::Layout::Operands(2) => {
                let surface = self.read(&mut cursor)?;
                ensure!(surface < 256 || surface == u32::MAX, "drawing context surface out of bounds");
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::DrawingContext { surface });
            },
            0x06db | 0x06dc => scan::Layout::Operands(1) => {
                request = Some(PlatformRequest::PauseAudioStream {
                    handle: self.read(&mut cursor)?, paused: opcode == 0x06db,
                });
            },
            0x03ec => scan::Layout::Operands(2) => {
                let scan = self.read(&mut cursor)?;
                ensure!(scan < 256, "keyboard scan code out of bounds");
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::ReadRepeatedScanKey { scan });
            },
            0x0410 => scan::Layout::Operands(1) => {
                // Report scan-code mode (GetKeyboardState = 0) matching 0x03ec.
                writes.push((self.destination(&mut cursor)?, 0));
            },
            0x0459 => scan::Layout::Operands(1) => {
                // v2.48 41db20 -> 40d590 returns the three mapped button bits.
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::ReadMouseButtons);
            },
            0x0457 => scan::Layout::Operands(2) => {
                request = Some(PlatformRequest::SetCursorPosition {
                    position: [
                        self.read(&mut cursor)? as i32,
                        self.read(&mut cursor)? as i32,
                    ],
                });
            },
            0x0456 | 0x0458 | 0x0492 => scan::Layout::Operands(2) => {
                let begin = cursor.pc;
                request = Some(if opcode == 0x0492 {
                    let point = [
                        self.read(&mut cursor)? as i32,
                        self.read(&mut cursor)? as i32,
                    ];
                    cursor.pc = begin;
                    PlatformRequest::MapCursor { point }
                } else if opcode == 0x0458 {
                    PlatformRequest::MouseButtons
                } else {
                    PlatformRequest::CursorPosition
                });
                pending_target = Some(PendingTarget::Point([
                    self.destination(&mut cursor)?,
                    self.destination(&mut cursor)?,
                ]));
            },
            0x03e9 | 0x03ea => scan::Layout::Operands(1) => {
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(if opcode == 0x03ea {
                    PlatformRequest::ReadRepeatedControls
                } else {
                    PlatformRequest::ReadControls
                });
            },
            0x03fc => scan::Layout::Operands(2) => {
                pending_target = Some(PendingTarget::Point([
                    self.destination(&mut cursor)?,
                    self.destination(&mut cursor)?,
                ]));
                request = Some(PlatformRequest::ReadJoystick);
            },
            0x07e5 => scan::Layout::Operands(0) => self.background_mode = 1,
            0x07e6 => scan::Layout::Operands(0) => self.background_mode = 0,
            0x07e8 => scan::Layout::Operands(1) => writes.push((self.destination(&mut cursor)?, self.background_mode)),
            0x0000 => scan::Layout::Operands(1) => {
                let result = self.read(&mut cursor)?;
                if self.in_sort_comparator {
                    self.sort_comparator_result = result;
                    self.context_flags = 0;
                } else {
                    if self.text_callback.is_some() {
                        self.text_callback_result = result;
                    }
                    self.context_flags = 0;
                    post_effect = Some(PostEffect::RescanTasks);
                    // 435890: a nonzero 07e4 result consumes the message.
                    // 4362cc: WM_CLOSE then invokes the separate 078a task.
                    // Its zero result cancels default closure; nonzero closes.
                    let close = self.window_callback.as_ref().is_some_and(|callback| {
                        matches!(callback.kind, WindowCallbackKind::Close) && result != 0
                    });
                    if result == 0
                        && self.window_callback.as_ref().is_some_and(|callback| {
                            matches!(callback.kind, WindowCallbackKind::Message(0x10))
                        })
                    {
                        self.window_messages
                            .push_front(QueuedWindowMessage::CloseHook);
                    }
                    if close
                        || (result != 0
                            && self.window_callback.is_none()
                            && self.text_callback.is_none())
                    {
                        self.ended = true;
                    }
                }
            },
            0x0001 | 0x0002 => scan::Layout::Operands(2) => {
                let id = self.read(&mut cursor)?;
                ensure!(id < CELLS as u32, "unsupported scenario task slot {id}");
                let name = self.string(self.read(&mut cursor)?)?;
                request = Some(PlatformRequest::LoadScenario {
                    id,
                    name,
                    activate: opcode == 1,
                });
            },
            0x07d0 => scan::Layout::Operands(4) => {
                let rect = [
                    self.read(&mut cursor)? as i32,
                    self.read(&mut cursor)? as i32,
                    self.read(&mut cursor)? as i32,
                    self.read(&mut cursor)? as i32,
                ];
                request = Some(PlatformRequest::InvalidateRect { rect });
            },
            0x07d1 => scan::Layout::Operands(0) => {
                // v2.48 4205e0 calls UpdateWindow without operands.
                request = Some(PlatformRequest::UpdateWindow);
            },
            0x0568 => scan::Layout::Operands(5) => {
                let destination = self.read(&mut cursor)?;
                let first = self.read(&mut cursor)?;
                let second = self.read(&mut cursor)?;
                let mask = self.read(&mut cursor)?;
                let flags = self.read(&mut cursor)?;
                ensure!(
                    destination < 256
                        && first < 256
                        && mask < 256
                        && (second < 256 || second == u32::MAX),
                    "mask transition surface slot out of bounds"
                );
                request = Some(PlatformRequest::MaskTransition(MaskTransition {
                    destination,
                    first,
                    second: (second != u32::MAX).then_some(second),
                    mask,
                    flags,
                }));
            },
            0x0574 => scan::Layout::Operands(19) => {
                let mut arguments = [0u32; 19];
                for value in &mut arguments {
                    *value = self.read(&mut cursor)?;
                }
                request = Some(PlatformRequest::AffineImage(ImageAffine {
                    destination: [arguments[0], arguments[1]],
                    destination_rect: arguments[2..6].try_into().unwrap(),
                    source: [arguments[6], arguments[7]],
                    source_rect: arguments[8..12].try_into().unwrap(),
                    center: [arguments[12] as i32, arguments[13] as i32],
                    transform: arguments[14..17].try_into().unwrap(),
                    flags: arguments[17],
                    background: arguments[18],
                }));
            },
            0x0563 => scan::Layout::Operands(16) => {
                // v2.48 41fa10 reads three image/frame/position groups,
                // width/height, then two independent 8-bit fixed-point weights.
                let mut point = || -> Result<ImagePoint> {
                    let id = self.read(&mut cursor)?;
                    ensure!(
                        id < self.version.max_image_slots(),
                        "image blend slot out of bounds"
                    );
                    Ok(ImagePoint {
                        id,
                        frame: self.read(&mut cursor)?,
                        x: self.read(&mut cursor)? as i32,
                        y: self.read(&mut cursor)? as i32,
                    })
                };
                let destination = point()?;
                let sources = [point()?, point()?];
                request = Some(PlatformRequest::BlendImages(ImageBlend {
                    destination,
                    sources,
                    size: [
                        self.read(&mut cursor)? as i32,
                        self.read(&mut cursor)? as i32,
                    ],
                    weights: [self.read(&mut cursor)?, self.read(&mut cursor)?],
                }));
            },
            0x0562 => scan::Layout::Operands(6) => {
                let destination = [self.read(&mut cursor)?, self.read(&mut cursor)?];
                let position = [
                    self.read(&mut cursor)? as i32,
                    self.read(&mut cursor)? as i32,
                ];
                let source = [self.read(&mut cursor)?, self.read(&mut cursor)?];
                request = Some(PlatformRequest::DrawImageIntoImage {
                    destination,
                    position,
                    source,
                });
            },
            0x0560 | 0x0561 => scan::Layout::Operands(4) => {
                let id = self.read(&mut cursor)?;
                let frame = self.read(&mut cursor)?;
                ensure!(
                    id < self.version.max_image_slots(),
                    "image slot out of bounds"
                );
                request = Some(if opcode == 0x0560 {
                    let position = [
                        self.read(&mut cursor)? as i32,
                        self.read(&mut cursor)? as i32,
                    ];
                    PlatformRequest::SetImageOrigin {
                        id,
                        frame,
                        position,
                    }
                } else {
                    pending_target = Some(PendingTarget::Point([
                        self.destination(&mut cursor)?,
                        self.destination(&mut cursor)?,
                    ]));
                    PlatformRequest::ImageOrigin { id, frame }
                });
            },
            0x055e => scan::Layout::Operands(9) => {
                let image = self.read(&mut cursor)?;
                let frame = self.read(&mut cursor)?;
                let destination = [
                    self.read(&mut cursor)? as i32,
                    self.read(&mut cursor)? as i32,
                ];
                let size = [
                    self.read(&mut cursor)? as i32,
                    self.read(&mut cursor)? as i32,
                ];
                let source = SurfacePoint {
                    id: self.read(&mut cursor)?,
                    x: self.read(&mut cursor)? as i32,
                    y: self.read(&mut cursor)? as i32,
                };
                request = Some(PlatformRequest::CaptureSurface(SurfaceCapture {
                    image,
                    frame,
                    destination,
                    size,
                    source,
                }));
            },
            0x055f => scan::Layout::Operands(10) => {
                let destination = ImagePoint { id: self.read(&mut cursor)?, frame: self.read(&mut cursor)?,
                    x: self.read(&mut cursor)? as i32, y: self.read(&mut cursor)? as i32 };
                let size = [self.read(&mut cursor)? as i32, self.read(&mut cursor)? as i32];
                let source = ImagePoint { id: self.read(&mut cursor)?, frame: self.read(&mut cursor)?,
                    x: self.read(&mut cursor)? as i32, y: self.read(&mut cursor)? as i32 };
                let max_images = self.version.max_image_slots();
                ensure!(
                    destination.id < max_images && source.id < max_images,
                    "image copy slot out of bounds"
                );
                request = Some(PlatformRequest::CopyImage(ImageCopy { destination, source, size }));
            },
            0x04fb | 0x04fc | 0x0566 => scan::Layout::Operands(if opcode == 0x0566 { 12 } else { 9 }) => {
                let destination = SurfacePoint { id: self.read(&mut cursor)?,
                    x: self.read(&mut cursor)? as i32, y: self.read(&mut cursor)? as i32 };
                let size = [self.read(&mut cursor)? as i32, self.read(&mut cursor)? as i32];
                let source = SurfacePoint { id: self.read(&mut cursor)?,
                    x: self.read(&mut cursor)? as i32, y: self.read(&mut cursor)? as i32 };
                ensure!(destination.id < 256 && source.id < 256, "surface effect slot out of bounds");
                let copy = SurfaceCopy { destination, source, size };
                request = Some(if opcode == 0x0566 {
                    PlatformRequest::WaveSurface(SurfaceWave { copy,
                        phase: self.read(&mut cursor)?, step: self.read(&mut cursor)?,
                        amplitude: self.read(&mut cursor)? as i32, vertical: self.read(&mut cursor)? & 1 != 0 })
                } else { PlatformRequest::ArithmeticSurface(SurfaceArithmetic { copy,
                    amount: self.read(&mut cursor)?, subtract: opcode == 0x04fc }) });
            },
            0x056c => scan::Layout::Operands(5) => {
                let destination = self.read(&mut cursor)?;
                let source = self.read(&mut cursor)?;
                ensure!(destination < 256 && source < 256, "ripple surface slot out of bounds");
                request = Some(PlatformRequest::RippleSurface(SurfaceRipple { destination, source,
                    phase: self.read(&mut cursor)? as i32, frequency: self.read(&mut cursor)? as i32,
                    amplitude: self.read(&mut cursor)? as i32 }));
            },
            0x04c6 => scan::Layout::Operands(2) => {
                let source = self.read(&mut cursor)?;
                ensure!(source < 256, "presentation surface slot out of bounds");
                let update = self.read(&mut cursor)? != 0;
                request = Some(PlatformRequest::PresentSurface { source, level: self.frame_blend_level, update });
                if source != 0 {
                    self.last_frame_blend = (self.frame_blend_level != 256).then_some(self.frame_blend_level);
                }
            },
            0x0514 => scan::Layout::Operands(9) => {
                // v2.48 41e340 -> 41e230 maps surface slots to GDI DCs.
                let destination = SurfacePoint {
                    id: self.read(&mut cursor)?,
                    x: self.read(&mut cursor)? as i32,
                    y: self.read(&mut cursor)? as i32,
                };
                let size = [
                    self.read(&mut cursor)? as i32,
                    self.read(&mut cursor)? as i32,
                ];
                let source = SurfacePoint {
                    id: self.read(&mut cursor)?,
                    x: self.read(&mut cursor)? as i32,
                    y: self.read(&mut cursor)? as i32,
                };
                let raster_operation = self.read(&mut cursor)?;
                request = Some(PlatformRequest::BitBlt {
                    copy: SurfaceCopy {
                        destination,
                        source,
                        size,
                    },
                    raster_operation,
                });
            },
            0x0516 => scan::Layout::Operands(12) => {
                let raw_dst = self.read(&mut cursor)?;
                ensure!(
                    raw_dst < 256 || raw_dst == u32::MAX,
                    "stretch destination surface {raw_dst:#x} out of bounds"
                );
                let destination = SurfacePoint {
                    id: if raw_dst == u32::MAX { 0 } else { raw_dst },
                    x: self.read(&mut cursor)? as i32,
                    y: self.read(&mut cursor)? as i32,
                };
                let destination_size = [
                    self.read(&mut cursor)? as i32,
                    self.read(&mut cursor)? as i32,
                ];
                let src_id = self.read(&mut cursor)?;
                ensure!(src_id < 256, "stretch source surface {src_id:#x} out of bounds");
                let source = SurfacePoint {
                    id: src_id,
                    x: self.read(&mut cursor)? as i32,
                    y: self.read(&mut cursor)? as i32,
                };
                let source_size = [
                    self.read(&mut cursor)? as i32,
                    self.read(&mut cursor)? as i32,
                ];
                let mode = self.read(&mut cursor)?;
                let extra = self.read(&mut cursor)?;
                ensure!(extra == 0, "unsupported stretch extra operand {extra:#x}");
                request = Some(PlatformRequest::StretchSurface(SurfaceStretch {
                    destination,
                    destination_size,
                    source,
                    source_size,
                    mode,
                }));
            },
            0x051e => scan::Layout::Operands(11) => {
                let destination = SurfacePoint {
                    id: self.read(&mut cursor)?,
                    x: self.read(&mut cursor)? as i32,
                    y: self.read(&mut cursor)? as i32,
                };
                let destination_size = [
                    self.read(&mut cursor)? as i32,
                    self.read(&mut cursor)? as i32,
                ];
                let source = SurfacePoint {
                    id: self.read(&mut cursor)?,
                    x: self.read(&mut cursor)? as i32,
                    y: self.read(&mut cursor)? as i32,
                };
                let source_size = [
                    self.read(&mut cursor)? as i32,
                    self.read(&mut cursor)? as i32,
                ];
                let mode = self.read(&mut cursor)?;
                request = Some(PlatformRequest::StretchSurface(SurfaceStretch {
                    destination,
                    destination_size,
                    source,
                    source_size,
                    mode,
                }));
            },
            0x04e7 => scan::Layout::Operands(4) => {
                // Report the portable software renderer (original mode 1).
                // This mode has no hardware texture filtering options.
                for value in [1, 0, 0, 0] {
                    writes.push((self.destination(&mut cursor)?, value));
                }
            },
            0x04e8 => scan::Layout::Operands(5) => {
                let mode = self.read(&mut cursor)?;
                let _min_filter = self.read(&mut cursor)?;
                let _mag_filter = self.read(&mut cursor)?;
                let _options = self.read(&mut cursor)?;
                let destination = self.destination(&mut cursor)?;
                writes.push((destination, u32::from(mode == 1)));
            },
            0x04e2 | 0x0564 => scan::Layout::SurfaceCopy => {
                let destination = SurfacePoint {
                    id: self.read(&mut cursor)?,
                    x: self.read(&mut cursor)? as i32,
                    y: self.read(&mut cursor)? as i32,
                };
                let size = [
                    self.read(&mut cursor)? as i32,
                    self.read(&mut cursor)? as i32,
                ];
                let source = SurfacePoint {
                    id: self.read(&mut cursor)?,
                    x: self.read(&mut cursor)? as i32,
                    y: self.read(&mut cursor)? as i32,
                };
                ensure!(
                    destination.id < 256 && source.id < 256,
                    "copy surface slot out of bounds"
                );
                let copy = SurfaceCopy {
                    destination,
                    source,
                    size,
                };
                request = Some(if opcode == 0x0564 {
                    let block_size = self.read(&mut cursor)? as i32;
                    if block_size > 0 {
                        PlatformRequest::PixelateSurface { copy, block_size }
                    } else {
                        PlatformRequest::CopySurface(copy)
                    }
                } else {
                    // v2.48 418280 -> 418424 queues a window invalidation
                    // when the destination is the screen surface.
                    PlatformRequest::CopySurfaceAndInvalidate(copy)
                });
            },
            0x04f6 => scan::Layout::Operands(13) => {
                let mut point = || -> Result<SurfacePoint> {
                    let id = self.read(&mut cursor)?;
                    ensure!(id < 256, "unsupported blend surface index/flags {id:#x}");
                    Ok(SurfacePoint {
                        id,
                        x: self.read(&mut cursor)? as i32,
                        y: self.read(&mut cursor)? as i32,
                    })
                };
                let destination = point()?;
                let sources = [point()?, point()?];
                let size = [
                    self.read(&mut cursor)? as i32,
                    self.read(&mut cursor)? as i32,
                ];
                let weights = [self.read(&mut cursor)?, self.read(&mut cursor)?];
                request = Some(PlatformRequest::BlendSurfaces(SurfaceBlend {
                    destination,
                    sources,
                    size,
                    weights,
                }));
            },
            0x0528 => scan::Layout::Operands(2) => {
                let id = self.read(&mut cursor)?;
                ensure!(id < 256, "drawing surface slot out of bounds: {id}");
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::SurfacePixels { id });
            },
            0x04d8 => scan::Layout::Operands(8) => {
                let id = self.read(&mut cursor)?;
                ensure!(id < 256, "drawing surface slot out of bounds: {id}");
                let mut rect = [0; 4];
                for value in &mut rect {
                    *value = self.read(&mut cursor)? as i32;
                }
                let mut color = [0; 3];
                for value in &mut color {
                    *value = self.read(&mut cursor)? as u8;
                }
                request = Some(PlatformRequest::FillSurface { id, rect, color });
            },
            0x06e3 | 0x06e6 | 0x06e8 | 0x06f0 => scan::Layout::Operands(2) => {
                let handle = self.read(&mut cursor)?;
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(match opcode {
                    0x06e6 => PlatformRequest::GetAudioStreamFrequency { handle },
                    0x06e8 => PlatformRequest::GetAudioStreamStatus { handle },
                    0x06f0 => PlatformRequest::GetAudioStreamDuration { handle },
                    _ => PlatformRequest::GetAudioStreamVolume { handle },
                });
            },
            0x06ec => scan::Layout::Operands(4) => {
                let handle = self.read(&mut cursor)?;
                let interval = self.read(&mut cursor)?;
                let step = self.read(&mut cursor)? as i32;
                let target = self.read(&mut cursor)?;
                request = Some(PlatformRequest::FadeAudioStream {
                    handle,
                    interval,
                    step,
                    target,
                });
            },
            0x06ef => scan::Layout::Operands(4) => {
                let handle = self.read(&mut cursor)?;
                let start_ms = self.read(&mut cursor)?;
                let end_ms = self.read(&mut cursor)?;
                let repeats = self.read(&mut cursor)?;
                request = Some(PlatformRequest::SetAudioStreamLoop {
                    handle,
                    start_ms,
                    end_ms,
                    repeats,
                });
            },
            0x06df => scan::Layout::Operands(2) => {
                let handle = self.read(&mut cursor)?;
                let percent = self.read(&mut cursor)?;
                request = Some(PlatformRequest::SetAudioStreamVolume { handle, percent });
            },
            0x06d8 | 0x06da => scan::Layout::Operands(1) => {
                let handle = self.read(&mut cursor)?;
                request = Some(if opcode == 0x06d8 {
                    PlatformRequest::ReleaseAudioStream { handle }
                } else {
                    PlatformRequest::StopAudioStream { handle }
                });
            },
            0x06d9 => scan::Layout::Operands(2) => {
                let handle = self.read(&mut cursor)?;
                let flags =
                    self.read(&mut cursor)? | if self.media_flags & 8 != 0 { 0x10 } else { 0 };
                request = Some(PlatformRequest::PlayAudioStream { handle, flags });
            },
            0x06d6 => scan::Layout::Operands(3) => {
                let address = self.read(&mut cursor)?;
                let flags =
                    self.read(&mut cursor)? | 0x20 | if self.background_mode != 0 { 8 } else { 0 };
                ensure!(
                    flags == 0x21 || flags == 0x29,
                    "unsupported audio stream flags {flags:#x}"
                );
                let data = self.allocation_bytes(address)?;
                ensure!(
                    data.len() >= 12 && data.starts_with(b"OGV\0"),
                    "audio stream requires a loaded OGV allocation"
                );
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::CreateAudioStream { address, flags });
            },
            0x06a6 => scan::Layout::Operands(2) => {
                let id = self.read(&mut cursor)?;
                ensure!(id < 256, "sound slot {id} out of bounds");
                let name = self.string(self.read(&mut cursor)?)?;
                request = Some(PlatformRequest::LoadSound {
                    id,
                    name,
                    flags: self.media_flags | if self.background_mode != 0 { 0x8000 } else { 0 },
                });
            },
            0x06b1 => scan::Layout::Operands(2) => {
                // v2.48 422830 decodes a memory buffer before creating sound.
                let id = self.read(&mut cursor)?;
                ensure!(id < 256, "sound slot {id} out of bounds");
                let address = self.read(&mut cursor)?;
                request = Some(PlatformRequest::LoadSoundMemory {
                    id,
                    address,
                    flags: self.media_flags | if self.background_mode != 0 { 0x8000 } else { 0 },
                });
            },
            0x055a => scan::Layout::Operands(5) => {
                match self.version.dialect().image_op {
                    ImageOpDialect::LegacyStub => {
                        let _ = self.read(&mut cursor)?;
                    }
                    ImageOpDialect::MutableImage => {
                        request = Some(PlatformRequest::CreateImage {
                            id: self.read(&mut cursor)?,
                            width: self.read(&mut cursor)?,
                            height: self.read(&mut cursor)?,
                            bytes_per_pixel: self.read(&mut cursor)?,
                            frames: self.read(&mut cursor)?,
                        });
                    }
                }
            },
            0x055b => scan::Layout::Operands(7) => {
                match self.version.dialect().image_op {
                    ImageOpDialect::LegacyStub => {}
                    ImageOpDialect::MutableImage => {
                        request = Some(PlatformRequest::FillImage {
                            id: self.read(&mut cursor)?,
                            frame: self.read(&mut cursor)?,
                            x: self.read(&mut cursor)?,
                            y: self.read(&mut cursor)?,
                            width: self.read(&mut cursor)?,
                            height: self.read(&mut cursor)?,
                            color: self.read(&mut cursor)?,
                        });
                    }
                }
            },
            0x055c => scan::Layout::Operands(2) => {
                // v2.48 41f640 -> 4113d0 copies the complete DIB into one frame.
                let id = self.read(&mut cursor)?;
                let surface = self.read(&mut cursor)?;
                ensure!(
                    id < self.version.max_image_slots(),
                    "image slot {id} out of bounds"
                );
                ensure!(
                    surface < 256,
                    "drawing surface slot {surface} out of bounds"
                );
                request = Some(PlatformRequest::CreateImageFromSurface { id, surface });
            },
            0x04c7 => scan::Layout::Operands(3) => {
                let x = self.read(&mut cursor)? as i32;
                let y = self.read(&mut cursor)? as i32;
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::HitTestImages {
                    x,
                    y,
                    items: self.draw_list()?,
                });
            },
            0x04c8 => scan::Layout::Operands(6) => {
                let id = self.read(&mut cursor)?;
                let frame = self.read(&mut cursor)?;
                ensure!(
                    id < self.version.max_image_slots(),
                    "image slot {id} out of bounds"
                );
                pending_target = Some(PendingTarget::Bounds([
                    self.destination(&mut cursor)?,
                    self.destination(&mut cursor)?,
                    self.destination(&mut cursor)?,
                    self.destination(&mut cursor)?,
                ]));
                request = Some(PlatformRequest::ImageBounds { id, frame });
            },
            0x04c9 => scan::Layout::Operands(3) => {
                // v2.48 426117 tests both frame count and the frame pointer.
                let id = self.read(&mut cursor)?;
                let frame = self.read(&mut cursor)?;
                ensure!(
                    id < self.version.max_image_slots(),
                    "image slot {id} out of bounds"
                );
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::ImageFrameExists { id, frame });
            },
            0x04b5 => scan::Layout::Operands(2) => {
                let id = self.read(&mut cursor)?;
                let capacity = self.read(&mut cursor)? as usize;
                pre_effect = Some(PreEffect::CreateDrawList(id, capacity));
            },
            0x04b6 => scan::Layout::Operands(1) => {
                let id = self.read(&mut cursor)?;
                ensure!(id < 256, "draw list slot out of bounds");
                if let Some((address, _, _)) = self.draw_lists.insert(id, (0, 0, 0)) {
                    self.allocations.remove(&address);
                }
            },
            0x04b7 => scan::Layout::Operands(1) => writes.push((self.destination(&mut cursor)?, self.draw_list_id)),
            0x04b8 => scan::Layout::Operands(1) => {
                let id = self.read(&mut cursor)?;
                ensure!(id < 256, "draw list slot out of bounds");
                self.draw_list_id = id;
            },
            0x04b9 => scan::Layout::Operands(2) => {
                let id = self.read(&mut cursor)?;
                ensure!(id < 256, "draw list slot out of bounds");
                let address = self
                    .draw_lists
                    .get(&id)
                    .map_or(0, |&(address, _, _)| address);
                writes.push((self.destination(&mut cursor)?, address));
            },
            0x04ba => scan::Layout::Operands(0) => {
                if let Some((_, count, _)) = self.draw_lists.get_mut(&self.draw_list_id) {
                    *count = 0;
                }
            },
            0x04bb => scan::Layout::Operands(1) => {
                let count = self.read(&mut cursor)? as usize;
                let list = self
                    .draw_lists
                    .get_mut(&self.draw_list_id)
                    .context("draw list is not allocated")?;
                ensure!(count <= list.2, "draw list count exceeds capacity");
                list.1 = count;
            },
            0x04bc => scan::Layout::Operands(1) => {
                let count = self
                    .draw_lists
                    .get(&self.draw_list_id)
                    .map_or(0, |list| list.1);
                writes.push((self.destination(&mut cursor)?, count as u32));
            },
            0x04bd => scan::Layout::DrawItem => {
                let (_, count, capacity) = self
                    .draw_lists
                    .get(&self.draw_list_id)
                    .copied()
                    .or_else(|| (self.draw_list_id == 0).then_some((0, 0, 1024)))
                    .context("draw list is not allocated")?;
                ensure!(count < capacity, "draw list exceeds {capacity} entries");
                let mut item = ImageDraw {
                    image: self.read(&mut cursor)?,
                    frame: self.read(&mut cursor)?,
                    flags: self.read(&mut cursor)?,
                    layer: self.read(&mut cursor)?,
                    x: self.read(&mut cursor)? as i32,
                    y: self.read(&mut cursor)? as i32,
                    extra: [self.read(&mut cursor)?, 0],
                };
                match self.version.dialect().draw_item {
                    DrawItemDialect::LegacyVariable => {
                        // Original 4110d0 reads seven base operands, followed
                        // by optional flag bits and RGB values.
                        if item.flags & 0x6000_0000 != 0 {
                            item.flags |= self.read(&mut cursor)?;
                        }
                        if item.flags & 0x2000_0000 != 0 {
                            let red = self.read(&mut cursor)? & 255;
                            let green = self.read(&mut cursor)? & 255;
                            let blue = self.read(&mut cursor)? & 255;
                            item.extra[1] = red | green << 8 | blue << 16;
                        }
                    }
                    DrawItemDialect::FixedEight => item.extra[1] = self.read(&mut cursor)?,
                }
                pre_effect = Some(PreEffect::AppendDrawItem(item));
            },
            0x04c4 | 0x04c5 => scan::Layout::DrawImages => {
                let id = self.read(&mut cursor)?;
                ensure!(id < 256, "draw surface index out of bounds");
                let clip = if opcode == 0x04c5 {
                    Some([
                        self.read(&mut cursor)? as i32,
                        self.read(&mut cursor)? as i32,
                        self.read(&mut cursor)? as i32,
                        self.read(&mut cursor)? as i32,
                    ])
                } else {
                    None
                };
                request = Some(PlatformRequest::DrawImages {
                    id,
                    items: self.draw_list()?,
                    clip,
                });
            },
            0x04ce => scan::Layout::Operands(1) => {
                // v2.48 426154 clears the surface and invalidates window zero.
                let id = self.read(&mut cursor)?;
                ensure!(id < 256, "clear surface slot out of bounds");
                request = Some(PlatformRequest::ClearSurface { id });
            },
            0x0320 | 0x0321 => scan::Layout::Operands(2) => {
                let index = self.read(&mut cursor)? as usize;
                ensure!(index < self.counters.len(), "counter index exceeds 255");
                let value = self.read(&mut cursor)?;
                if opcode == 0x0320 {
                    pre_effect = Some(PreEffect::SetCounterDivisor(index, value.max(1)));
                } else {
                    pending_target = Some(PendingTarget::Counter(index, value));
                    request = Some(PlatformRequest::ClockMilliseconds);
                }
            },
            0x04ee => scan::Layout::Operands(4) => {
                for value in [0, 0, self.viewport.width(), self.viewport.height()] {
                    writes.push((self.destination(&mut cursor)?, value));
                }
            },
            0x04f0 => scan::Layout::Operands(2) => {
                for _ in 0..2 {
                    writes.push((self.destination(&mut cursor)?, 1.0f32.to_bits()));
                }
            },
            0x0502 => scan::Layout::Operands(2) => {
                let duration = self.read(&mut cursor)?;
                let to = self.read(&mut cursor)?;
                ensure!(to <= 255, "fade level exceeds 255");
                request = Some(PlatformRequest::FadeFrame { from: self.frame_blend_level.min(255), to, duration });
            },
            0x0fd4 | 0x0fd5 => scan::Layout::Operands(if opcode == 0x0fd4 { 3 } else { 5 }) => {
                let image = self.read(&mut cursor)?;
                let frame = self.read(&mut cursor)?;
                ensure!(
                    image < self.version.max_image_slots(),
                    "image slot exceeds limit"
                );
                request = Some(if opcode == 0x0fd4 {
                    PlatformRequest::ImageStride { image, frame }
                } else {
                    PlatformRequest::ImagePixels { image, frame, position: [self.read(&mut cursor)?, self.read(&mut cursor)?] }
                });
                response_destination = Some(self.destination(&mut cursor)?);
            },
            0x0500 => scan::Layout::Operands(1) => {
                // v2.48 4261ba -> 412770 updates surface zero from surface one.
                // 256 preserves the current pixels. Repeated levels do no work.
                let level = self.read(&mut cursor)?;
                ensure!(level <= 256, "frame blend level exceeds 256");
                self.frame_blend_level = level;
                if level != 256 && self.last_frame_blend != Some(level) {
                    let point = |id| SurfacePoint { id, x: 0, y: 0 };
                    let size = self.viewport.size().map(|n| n as i32);
                    request = Some(match level {
                        0 => PlatformRequest::FillSurface {
                            id: 0,
                            rect: [0, 0, size[0], size[1]],
                            color: [0; 3],
                        },
                        255 => PlatformRequest::CopySurface(SurfaceCopy {
                            destination: point(0),
                            source: point(1),
                            size,
                        }),
                        _ => PlatformRequest::BlendSurfaces(SurfaceBlend {
                            destination: point(0),
                            sources: [point(0), point(1)],
                            size,
                            weights: [255 - level, level],
                        }),
                    });
                    self.last_frame_blend = Some(level);
                }
            },
            0x04b1 => scan::Layout::Operands(1) => {
                let id = self.read(&mut cursor)?;
                ensure!(
                    id <= self.version.max_image_slots(),
                    "image release slot {id} out of bounds"
                );
                request = Some(PlatformRequest::ReleaseImage { id });
            },
            0x04b0 => scan::Layout::Operands(2) => {
                let id = self.read(&mut cursor)?;
                ensure!(
                    id < self.version.max_image_slots(),
                    "image slot {id} out of bounds"
                );
                let name = self.string(self.read(&mut cursor)?)?;
                request = Some(PlatformRequest::LoadImage { id, name });
            },
            0x04b2 => scan::Layout::Operands(2) => {
                // v2.48 425b60 binds and relocates the supplied S25 allocation.
                let id = self.read(&mut cursor)?;
                ensure!(
                    id < self.version.max_image_slots(),
                    "image slot {id} out of bounds"
                );
                let address = self.read(&mut cursor)?;
                request = Some(PlatformRequest::BindImageMemory { id, address });
            },
            0x0154 => scan::Layout::Operands(6) => {
                let name = self.string(self.read(&mut cursor)?)?;
                let access = self.read(&mut cursor)?;
                pending_target = Some(PendingTarget::File([
                    self.destination(&mut cursor)?,
                    self.destination(&mut cursor)?,
                    self.destination(&mut cursor)?,
                    self.destination(&mut cursor)?,
                ]));
                request = Some(PlatformRequest::OpenFile { name, access });
            },
            0x0155 => scan::Layout::Operands(1) => {
                request = Some(PlatformRequest::CloseFile {
                    handle: self.read(&mut cursor)?,
                })
            },
            0x0156 | 0x0157 => scan::Layout::Operands(4) => {
                let handle = self.read(&mut cursor)?;
                let address = self.read(&mut cursor)?;
                let length = self.read(&mut cursor)?;
                self.memory_range(address, length as usize)?;
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(if opcode == 0x0156 {
                    PlatformRequest::ReadFile {
                        handle,
                        address,
                        length,
                    }
                } else {
                    PlatformRequest::WriteFileHandle {
                        handle,
                        address,
                        length,
                    }
                });
            },
            0x0159 => scan::Layout::Operands(4) => {
                let handle = self.read(&mut cursor)?;
                let distance = self.read(&mut cursor)? as i32;
                let origin = self.read(&mut cursor)?;
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::SeekFile {
                    handle,
                    distance,
                    origin,
                });
            },
            0x0158 => scan::Layout::Operands(3) => {
                let name = self.string(self.read(&mut cursor)?)?;
                pending_target = Some(PendingTarget::Sizes([
                    self.destination(&mut cursor)?,
                    self.destination(&mut cursor)?,
                ]));
                request = Some(PlatformRequest::AssetSizes { name });
            },
            0x00c8 => scan::Layout::Operands(2) => {
                let name = self.string(self.read(&mut cursor)?)?;
                let address = self.read(&mut cursor)?;
                self.memory_range(address, 0)?;
                request = Some(PlatformRequest::ReadAssetInto { name, address });
            },
            0x00c9 => scan::Layout::Operands(2) => {
                let name = self.string(self.read(&mut cursor)?)?;
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::LoadAsset { name });
            },
            0x00ce => scan::Layout::Operands(1) => {
                let name = self.string(self.read(&mut cursor)?)?;
                request = Some(PlatformRequest::BeginAssetLoad { name });
            },
            0x00cf => scan::Layout::Operands(1) => {
                // The portable host completes the read before replying to CE.
                writes.push((self.destination(&mut cursor)?, 0));
            },
            0x00d0 => scan::Layout::Operands(1) => {
                writes.push((self.destination(&mut cursor)?, self.asset_load_address));
            },
            0x00d1 => scan::Layout::Operands(0) => {
                // Join the completed job. Its result remains script-owned.
            },
            0x00d2 => scan::Layout::Operands(3) => {
                // 424793 -> 405ba0 writes these bytes verbatim. The scenario
                // owns the slot format; 0136 does not transform raw file writes.
                let address = self.read(&mut cursor)?;
                let length = self.read(&mut cursor)?;
                let name = self.string(self.read(&mut cursor)?)?;
                ensure!(length <= 16 * 1024 * 1024, "file write exceeds 16 MiB");
                self.memory_range(address, length as usize)?;
                request = Some(PlatformRequest::WriteFile {
                    name,
                    address,
                    length,
                });
            },
            0x00dd | 0x00df => scan::Layout::Operands(1) => {
                ensure!(
                    opcode == 0x00df || self.archive_paths.len() < 256,
                    "archive search list exceeds 256 entries"
                );
                let address = self.read(&mut cursor)?;
                let mut bytes = self.string_bytes(address)?;
                ensure!(
                    bytes.is_ascii(),
                    "non-ASCII archive path case mapping is unresolved"
                );
                ensure!(bytes.len() < 260, "archive path exceeds engine buffer");
                bytes.make_ascii_lowercase();
                let name = String::from_utf8(bytes.clone())?;
                bytes.push(0);
                pre_effect = Some(PreEffect::MemoryWrite(
                    self.memory_range(address, bytes.len())?,
                    bytes,
                ));
                if opcode == 0x00df {
                    // v2.49 429c76 lowercases the caller's buffer and removes
                    // the matching archive, shifting later entries in order.
                    if let Some(index) = self.archive_paths.iter().position(|item| item == &name) {
                        self.archive_paths.remove(index);
                    }
                    event = Some(Event::ArchiveSearchPathRemoved {
                        location: location.clone(),
                        name,
                    });
                } else {
                    if !self.archive_paths.contains(&name) {
                        self.archive_paths.push(name.clone());
                    }
                    event = Some(Event::ArchiveSearchPath {
                        location: location.clone(),
                        name,
                    });
                }
            },
            0x0032 => scan::Layout::Operands(0) => self.message_mode = 0,
            0x0a5c => scan::Layout::Operands(1) => {
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::CpuFeatures);
            },
            0x0033 => scan::Layout::Operands(0) => self.message_mode = 1,
            0x001e => scan::Layout::Operands(0) => self.context_flags |= 4,
            0x001f => scan::Layout::Operands(0) => self.context_flags &= !4,
            0x02e4 => scan::Layout::Operands(1) => {
                // v2.48 4269df stores a separate cursor for each task.
                let address = self.read(&mut cursor)?;
                self.memory_range(address, 0)?;
                self.read_cursor = address;
            },
            0x02e5..=0x02e7 => scan::Layout::Operands(1) => {
                let width = match opcode {
                    0x02e5 => 4,
                    0x02e6 => 1,
                    _ => 2,
                };
                let bytes = self.memory_read(self.read_cursor, width)?;
                let mut value = [0; 4];
                value[..width].copy_from_slice(&bytes);
                let destination = self.destination(&mut cursor)?;
                let next = self
                    .read_cursor
                    .checked_add(width as u32)
                    .context("read cursor overflow")?;
                writes.push((destination, u32::from_le_bytes(value)));
                self.read_cursor = next;
            },
            0x02e8 | 0x02e9 => scan::Layout::Operands(1) => {
                let address = if opcode == 0x02e8 {
                    self.read_cursor.wrapping_sub(self.script_base)
                } else {
                    self.read_cursor
                };
                writes.push((self.destination(&mut cursor)?, address));
            },
            0x02ee => scan::Layout::Operands(1) => {
                let selector = self.read(&mut cursor)?;
                ensure!(self.sp > 0, "stack overflow saving execution mode");
                let value = match selector {
                    0 => self.context_flags & 4,
                    1 => self.message_mode,
                    _ => 0,
                };
                self.sp -= 1;
                writes.push((Destination::Bank(8, self.sp), value));
            },
            0x02ef => scan::Layout::Operands(1) => {
                let selector = self.read(&mut cursor)?;
                ensure!(self.sp < CELLS, "stack underflow restoring execution mode");
                let value = self.banks[&8][self.sp];
                self.sp += 1;
                match selector {
                    0 => self.context_flags |= value,
                    1 => self.message_mode = value,
                    _ => {}
                }
            },
            // v2.49 also exposes desktop-sized borderless fullscreen (0778).
            // Both modes use the portable host's borderless fullscreen request.
            0x0776 | 0x0778 => scan::Layout::Operands(1) => {
                request = Some(PlatformRequest::SetFullscreen {
                    enabled: self.read(&mut cursor)? != 0,
                })
            },
            0x06a5 => scan::Layout::Operands(0) => request = Some(PlatformRequest::ReleaseAudio),
            0x06c3 | 0x06cd => scan::Layout::Operands(0) => {
                request = Some(PlatformRequest::ReleaseGraphics)
            },
            0x0546 => scan::Layout::Operands(1) => {
                let operand = self.read(&mut cursor)?;
                let (id, flags) = if operand & 0x8000_0000 != 0 {
                    (operand & 0x3fff_ffff, operand & 0xc000_0000)
                } else {
                    (operand, 0)
                };
                ensure!(id < 256, "surface index {id} out of bounds");
                request = Some(PlatformRequest::CreateSurface {
                    id,
                    width: self.viewport.width(),
                    height: self.viewport.height(),
                    flags,
                });
            },
            0x0548 => scan::Layout::Operands(5) => {
                // v2.50 4241b0: CreateSurface(id, width, height, bpp, flags).
                let id = self.read(&mut cursor)?;
                let width = self.read(&mut cursor)?;
                let height = self.read(&mut cursor)?;
                let bpp = self.read(&mut cursor)?;
                let flags = self.read(&mut cursor)?;
                ensure!(id < 256, "surface index {id} out of bounds");
                ensure!(bpp == 24, "unsupported surface bit depth {bpp}");
                ensure!(
                    flags & !0xc000_0001 == 0,
                    "unsupported 0x0548 surface flags {flags:#x}"
                );
                request = Some(PlatformRequest::CreateSurface {
                    id,
                    width,
                    height,
                    flags: flags & 0xc000_0000,
                });
            },
            0x06a4 | 0x06c2 | 0x06cc => scan::Layout::Operands(1) => {
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(if opcode == 0x06a4 {
                    PlatformRequest::InitializeAudio {
                        flags: self.media_flags,
                    }
                } else {
                    PlatformRequest::InitializeGraphics
                });
            },
            0x077a => scan::Layout::Operands(2) => {
                let width = self.read(&mut cursor)?;
                let height = self.read(&mut cursor)?;
                self.viewport = Viewport::new(width, height)?;
            },
            0x0a00 => scan::Layout::Operands(3) => {
                let width = self.read(&mut cursor)?;
                let height = self.read(&mut cursor)?;
                let _flags = self.read(&mut cursor)?;
                let width = if width == 0 {
                    self.viewport.width()
                } else {
                    width
                };
                let height = if height == 0 {
                    self.viewport.height()
                } else {
                    height
                };
                self.viewport = Viewport::new(width, height)?;
            },
            0x02db => scan::Layout::VarArgs => {
                let mut arguments = Vec::new();
                while cursor.data.get(cursor.pc) != Some(&0xff) {
                    ensure!(arguments.len() < 256, "format exceeds 256 operands");
                    arguments.push(self.read(&mut cursor)?);
                }
                cursor.byte()?;
                ensure!(
                    arguments.len() >= 2,
                    "format needs destination and format string"
                );
                let format = self.string_bytes(arguments[1])?;
                let mut bytes = crate::format::ansi_format(&format, &arguments[2..], |address| {
                    self.string_bytes(address)
                })?;
                bytes.push(0);
                pre_effect = Some(PreEffect::MemoryWrite(
                    self.memory_range(arguments[0], bytes.len())?,
                    bytes,
                ));
            },
            0x02da => scan::Layout::Operands(3) => {
                let destination = self.read(&mut cursor)?;
                let format_address = self.read(&mut cursor)?;
                let format = self.string_bytes(format_address)?;
                let arguments = match self.version.dialect().format_args {
                    FormatArgsDialect::VarAddress => {
                        let tag = cursor.byte()?;
                        self.operand_address(tag, &mut cursor)?
                    }
                    FormatArgsDialect::Value => self.read(&mut cursor)?,
                };
                let mut argument_bytes = 0;
                let mut bytes = crate::format::ansi_format_with(
                    &format,
                    |index| {
                        argument_bytes = (index + 1) * 4;
                        let address = arguments
                            .checked_add(index as u32 * 4)
                            .context("format argument address overflow")?;
                        Ok(u32::from_le_bytes(
                            self.memory_read(address, 4)?.as_slice().try_into()?,
                        ))
                    },
                    |address| self.string_bytes(address),
                )?;
                bytes.push(0);
                for (source, length) in [
                    (format_address, format.len() + 1),
                    (arguments, argument_bytes),
                ] {
                    ensure!(
                        length == 0
                            || u64::from(destination) + bytes.len() as u64 <= u64::from(source)
                            || u64::from(source) + length as u64 <= u64::from(destination),
                        "overlapping format buffers are unresolved"
                    );
                }
                pre_effect = Some(PreEffect::MemoryWrite(
                    self.memory_range(destination, bytes.len())?,
                    bytes,
                ));
            },
            0x0104 => scan::Layout::Operands(1) => {
                let address = self.read(&mut cursor)?;
                ensure!(
                    self.string_bytes(address)?.len() < 260,
                    "INI path exceeds engine buffer"
                );
                self.ini_path = self.string(address)?;
            },
            0x0107 => scan::Layout::Operands(3) => {
                let section = self.string(self.read(&mut cursor)?)?;
                let key = self.string(self.read(&mut cursor)?)?;
                let start = cursor.pc;
                let default = self.read(&mut cursor)?;
                cursor.pc = start;
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::ReadIniInteger {
                    file: self.ini_path.clone(),
                    section,
                    key,
                    default,
                });
            },
            0x03b6 => scan::Layout::Operands(1) => {
                // v2.48 41d310: timeGetTime, then write one destination.
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::ClockMilliseconds);
            },
            0x03b7 | 0x03b8 => scan::Layout::Operands(4) => {
                pending_target = Some(PendingTarget::Calendar([
                    self.destination(&mut cursor)?,
                    self.destination(&mut cursor)?,
                    self.destination(&mut cursor)?,
                    self.destination(&mut cursor)?,
                ]));
                request = Some(PlatformRequest::LocalCalendar {
                    time: opcode == 0x03b8,
                });
            },
            0x03bb..=0x03bd => scan::Layout::Timer => {
                if opcode != 0x03bb {
                    response_destination = Some(self.destination(&mut cursor)?);
                }
                pending_target = match opcode {
                    0x03bb => Some(PendingTarget::Timer(true)),
                    0x03bc => Some(PendingTarget::Timer(false)),
                    _ => None,
                };
                request = Some(PlatformRequest::ClockMilliseconds);
            },
            0x03be => scan::Layout::Operands(1) => {
                let duration = self.read(&mut cursor)?;
                let epoch = *self.task_timers.get(&self.current_task).unwrap_or(&0);
                request = Some(PlatformRequest::WaitTaskTimer { epoch, duration });
            },
            0x00b4 | 0x00b6 => scan::Layout::Operands(2) => {
                let values = [self.read(&mut cursor)?, self.read(&mut cursor)?];
                if opcode == 0x00b4 {
                    ensure!(
                        values[0] == u32::MAX || values[0] < self.version.max_image_slots(),
                        "image text slot out of bounds"
                    );
                    self.text_style.image = values;
                } else {
                    self.text_image_offset = values;
                }
            },
            0x00b5 | 0x00b7 => scan::Layout::Operands(2) => {
                let values = if opcode == 0x00b5 {
                    self.text_style.image
                } else {
                    self.text_image_offset
                };
                for value in values {
                    writes.push((self.destination(&mut cursor)?, value));
                }
            },
            0x0096 => scan::Layout::Operands(1) => {
                // v2.48 424d6a selects the task's text context without
                // resetting its font, cursor, or image bindings.
                let id = self.read(&mut cursor)?;
                ensure!(id < 256, "text context slot out of bounds");
                pre_effect = Some(PreEffect::SelectTextContext(id));
            },
            0x009c => scan::Layout::CustomGlyph => {
                // v2.50 416e90 registers or clears a custom gaiji bitmap glyph.
                let slot = self.read(&mut cursor)?;
                ensure!(slot < 1024, "custom glyph slot out of bounds");
                let character_ptr = self.read(&mut cursor)?;
                let glyph = if character_ptr != 0 {
                    let pair = self.memory_read(character_ptr, 2)?;
                    let width = self.read(&mut cursor)?;
                    let height = self.read(&mut cursor)?;
                    let pixels_ptr = self.read(&mut cursor)?;
                    ensure!(
                        width <= 256 && height <= 256,
                        "custom glyph dimensions {width}x{height} exceed 256"
                    );
                    let byte_len = (width as usize) * (height as usize);
                    let pixels = if byte_len > 0 {
                        self.memory_read(pixels_ptr, byte_len)?
                    } else {
                        Vec::new()
                    };
                    Some(CustomBitmapGlyph {
                        code: u16::from_be_bytes([pair[0], pair[1]]),
                        width,
                        height,
                        pixels,
                    })
                } else {
                    None
                };
                pre_effect = Some(PreEffect::SetCustomGlyph { slot, glyph });
            },
            0x0078 | 0x007a => scan::Layout::TextPosition => {
                let x = self.read(&mut cursor)?;
                let y = self.read(&mut cursor)?;
                let start_x = if opcode == 0x007a {
                    self.read(&mut cursor)?
                } else {
                    x
                };
                self.text_cursor = [start_x, x, y];
            },
            0x0079 => scan::Layout::Operands(2) => {
                let x = self.destination(&mut cursor)?;
                let y = self.destination(&mut cursor)?;
                writes.push((x, self.text_cursor[1]));
                writes.push((y, self.text_cursor[2]));
            },
            0x0083 => scan::Layout::Operands(2) => {
                let surface = self.read(&mut cursor)?;
                let address = self.read(&mut cursor)?;
                self.text_surface = surface;
                ensure!(
                    surface < 256 || surface == u32::MAX,
                    "text surface out of bounds"
                );
                ensure!(
                    self.async_text.is_none(),
                    "shared concurrent text contexts are unresolved"
                );
                let source = self.string_bytes(address)?;
                ensure!(source.len() <= 65536, "text exceeds 64 KiB");
                let encoding =
                    crate::TextEncoding::detect_with_preference(&source, self.text_encoding);
                self.text_layout.begin(self.text_cursor);
                self.async_text = Some(AsyncText::new(
                    self.current_task,
                    surface,
                    address,
                    location.clone(),
                    encoding,
                ));
                self.context_flags |= 8;
                if self.text_style.skip_mask & 8 != 0 {
                    request = Some(PlatformRequest::TextInput { clear: true });
                }
            },
            0x0084 => scan::Layout::Operands(2) => {
                let surface = self.read(&mut cursor)?;
                ensure!(
                    surface < 256 || surface == u32::MAX,
                    "text surface out of bounds"
                );
                let address = self.read(&mut cursor)?;
                let controls = self.string_bytes(address)?;
                let mut checked = self.text_style.clone();
                let mut at = 0;
                while at < controls.len()
                    && controls[at] == b'_'
                    && controls.get(at + 1) != Some(&b'_')
                {
                    let (style, _, consumed) = checked.prefix(&controls[at..], self.version)?;
                    checked = style;
                    at += consumed;
                }
                if at < controls.len() {
                    // 0084 also processes glyphs without character delays.
                    // Surface -1 measures text without drawing it.
                    ensure!(
                        self.async_text.is_none(),
                        "shared concurrent text contexts are unresolved"
                    );
                    self.text_layout.begin(self.text_cursor);
                    let encoding =
                        crate::TextEncoding::detect_with_preference(&controls, self.text_encoding);
                    let mut text = AsyncText::new(
                        self.current_task,
                        surface,
                        address,
                        location.clone(),
                        encoding,
                    );
                    text.immediate = true;
                    self.async_text = Some(text);
                    self.context_flags |= 8;
                } else {
                    let (style, clock_read) = self
                        .text_style
                        .configure_for_version(&controls, self.version)?;
                    if let Some(clock) = clock_read {
                        self.pending_text_style = Some((style, clock));
                        request = Some(PlatformRequest::ClockMilliseconds);
                    } else {
                        self.text_style = style;
                    }
                }
            },
            0x00a0 => scan::Layout::Operands(1) => {
                pre_effect = Some(PreEffect::StageText(self.read(&mut cursor)?));
            },
            0x00a1 => scan::Layout::Operands(2) => {
                let task = self.read(&mut cursor)?;
                ensure!(task < CELLS as u32, "text task slot out of bounds");
                let destination = self.destination(&mut cursor)?;
                pre_effect = Some(PreEffect::ResumeStagedText(task, destination));
            },
            0x0547 => scan::Layout::Operands(1) => {
                let id = self.read(&mut cursor)?;
                ensure!(id < 256, "surface release slot out of bounds");
                request = Some(PlatformRequest::ReleaseSurface { id });
            },
            0x0014 => scan::Layout::Operands(1) => {
                // v2.50 429bcb returns the active task identifier.
                writes.push((self.destination(&mut cursor)?, self.current_task));
            },
            0x0460 | 0x0461 => scan::Layout::Operands(0) => {
                // v2.50 423130 / 423150: ShowCursor / HideCursor.
            },
            0x07bd => scan::Layout::Operands(4) => {
                // v2.50 425b90: SendMessageA(hwnd, msg, wparam, lparam).
                for _ in 0..4 {
                    let _ = self.read(&mut cursor)?;
                }
            },
            0x02fd => scan::Layout::Operands(5) => {
                // v2.50 421f90 -> 441b60: zlib deflate into [total_len, raw_len, payload...].
                use std::io::Write;
                let source = self.read(&mut cursor)?;
                let length = self.read(&mut cursor)? as usize;
                let level = self.read(&mut cursor)?.min(9);
                ensure!(
                    length <= 64 * 1024 * 1024,
                    "zlib compression input exceeds 64 MiB"
                );
                let input = self.memory_read(source, length)?;
                let mut encoder = flate2::write::ZlibEncoder::new(
                    Vec::new(),
                    flate2::Compression::new(level),
                );
                encoder.write_all(&input)?;
                let compressed = encoder.finish()?;
                let total = compressed
                    .len()
                    .checked_add(8)
                    .filter(|&n| n <= 64 * 1024 * 1024)
                    .context("zlib compression output exceeds 64 MiB")?;
                let mut output = Vec::with_capacity(total);
                output.extend_from_slice(&(total as u32).to_le_bytes());
                output.extend_from_slice(&(length as u32).to_le_bytes());
                output.extend_from_slice(&compressed);
                let address = self.allocation_address(total)?;
                let out_ptr = self.destination(&mut cursor)?;
                let out_len = self.destination(&mut cursor)?;
                self.allocations.insert(address, output);
                writes.push((out_ptr, address));
                writes.push((out_len, total as u32));
            },
            0x02fe => scan::Layout::Operands(3) => {
                // v2.50 422030 -> 441c50: zlib inflate from [total_len, raw_len, payload...].
                use std::io::Read;
                let source = self.read(&mut cursor)?;
                let header = self.memory_read(source, 8)?;
                let total = u32::from_le_bytes(header[0..4].try_into().unwrap()) as usize;
                let raw_len = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
                ensure!(
                    total >= 8 && total <= 64 * 1024 * 1024 && raw_len <= 64 * 1024 * 1024,
                    "invalid zlib decompression header ({total}, {raw_len})"
                );
                let packed = self.memory_read(
                    source.checked_add(8).context("zlib input overflow")?,
                    total - 8,
                )?;
                let mut decoder = flate2::read::ZlibDecoder::new(packed.as_slice());
                let mut output = Vec::with_capacity(raw_len);
                (&mut decoder)
                    .take(raw_len as u64 + 1)
                    .read_to_end(&mut output)?;
                ensure!(
                    output.len() == raw_len,
                    "zlib decompression length mismatch: expected {raw_len}, got {}",
                    output.len()
                );
                let address = self.allocation_address(raw_len)?;
                let out_ptr = self.destination(&mut cursor)?;
                let out_len = self.destination(&mut cursor)?;
                self.allocations.insert(address, output);
                writes.push((out_ptr, address));
                writes.push((out_len, raw_len as u32));
            },
            0x012d => scan::Layout::Operands(3) => {
                // v2.50 426680 joins directory with source/target and calls MoveFileA.
                let dir = self.string(self.read(&mut cursor)?)?;
                let src = self.string(self.read(&mut cursor)?)?;
                let dst = self.string(self.read(&mut cursor)?)?;
                let join = |base: &str, name: &str| -> Result<String> {
                    let mut path = base.to_owned();
                    if !path.is_empty() && !path.ends_with(['\\', '/']) {
                        path.push('\\');
                    }
                    path.push_str(name);
                    ensure!(
                        encoding_rs::SHIFT_JIS.encode(&path).0.len() < 260,
                        "file rename path exceeds engine buffer"
                    );
                    Ok(path)
                };
                let from = join(&dir, &src)?;
                let to = join(&dir, &dst)?;
                request = Some(PlatformRequest::RenameFile { from, to });
            },
            0x0123 => scan::Layout::Operands(2) => {
                // v2.48 420f40 joins directory and filename (414310), then
                // calls DeleteFileA. The script receives no result operand.
                let mut path = self.string(self.read(&mut cursor)?)?;
                let name = self.string(self.read(&mut cursor)?)?;
                if !path.is_empty() && !path.ends_with(['\\', '/']) {
                    path.push('\\');
                }
                path.push_str(&name);
                ensure!(
                    encoding_rs::SHIFT_JIS.encode(&path).0.len() < 260,
                    "file deletion path exceeds engine buffer"
                );
                request = Some(PlatformRequest::DeleteFile { path });
            },
            0x010e => scan::Layout::Operands(2) => {
                let path = self.string(self.read(&mut cursor)?)?;
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::FileExists { path });
            },
            0x00fd => scan::Layout::Operands(2) => {
                let name = self.string(self.read(&mut cursor)?)?;
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::ReadRegistryValue {
                    root: self.registry_root,
                    path: self.registry_path.clone(),
                    name,
                });
            },
            0x02cb => scan::Layout::Operands(4) => {
                // v2.47 425f00 compares unsigned bytes and returns -1, 0 or 1.
                let left = self.read(&mut cursor)?;
                let right = self.read(&mut cursor)?;
                let length = self.read(&mut cursor)? as usize;
                let destination = self.destination(&mut cursor)?;
                let comparison = if length == 0 {
                    std::cmp::Ordering::Equal
                } else {
                    self.memory_read(left, length)?.cmp(&self.memory_read(right, length)?)
                };
                let value = match comparison {
                    std::cmp::Ordering::Less => u32::MAX,
                    std::cmp::Ordering::Equal => 0,
                    std::cmp::Ordering::Greater => 1,
                };
                writes.push((destination, value));
            },
            0x02c6 => scan::Layout::Operands(3) => {
                let destination = self.read(&mut cursor)?;
                let source = self.read(&mut cursor)?;
                let length = self.read(&mut cursor)? as usize;
                let range = self.memory_range(destination, length)?;
                pre_effect = Some(PreEffect::MemoryWrite(
                    range,
                    self.memory_read(source, length)?,
                ));
            },
            0x00fe => scan::Layout::Operands(2) => {
                let name = self.string(self.read(&mut cursor)?)?;
                let address = self.read(&mut cursor)?;
                self.memory_range(address, 256)?;
                byte_destination = Some(address);
                request = Some(PlatformRequest::ReadRegistryString {
                    root: self.registry_root,
                    path: self.registry_path.clone(),
                    name,
                });
            },
            0x00ff => scan::Layout::Operands(2) => {
                let name = self.string(self.read(&mut cursor)?)?;
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::RegistryValueExists {
                    root: self.registry_root,
                    path: self.registry_path.clone(),
                    name,
                });
            },
            0x0a28 => scan::Layout::Operands(1) => {
                let address = self.read(&mut cursor)?;
                self.memory_range(address, 256)?;
                byte_destination = Some(address);
                request = Some(PlatformRequest::ProjectDirectory);
            },
            0x0a30 => scan::Layout::Operands(2) => {
                // v2.36 418d60 searches CD drives for a named file and writes
                // a root string, or an empty string when no disc contains it.
                let name = self.string(self.read(&mut cursor)?)?;
                let address = self.read(&mut cursor)?;
                self.memory_range(address, 4)?;
                byte_destination = Some(address);
                request = Some(PlatformRequest::FindMedia { name });
            },
            0x0a31 => scan::Layout::Operands(1) => {
                let root = self.string(self.read(&mut cursor)?)?;
                request = Some(PlatformRequest::SetMediaRoot { root });
            },
            0x0303 | 0x0309 => scan::Layout::Operands(if opcode < 0x0308 { 2 } else { 3 }) => {
                let base = self.read(&mut cursor)?;
                let offset = if opcode == 0x0309 {
                    self.read(&mut cursor)?
                } else {
                    0
                };
                let value = self.read(&mut cursor)?;
                pre_effect = Some(PreEffect::MemoryWrite(
                    self.memory_range(base.wrapping_add(offset), 4)?,
                    value.to_le_bytes().to_vec(),
                ));
            },
            0x0302 | 0x0308 => scan::Layout::Operands(if opcode < 0x0308 { 2 } else { 3 }) => {
                let base = self.read(&mut cursor)?;
                let offset = if opcode == 0x0308 {
                    self.read(&mut cursor)?
                } else {
                    0
                };
                let value = u32::from_le_bytes(
                    self.memory_read(base.wrapping_add(offset), 4)?
                        .as_slice()
                        .try_into()?,
                );
                writes.push((self.destination(&mut cursor)?, value));
            },
            0x0304 | 0x0306 | 0x030a | 0x030c => scan::Layout::Operands(if opcode < 0x0308 { 2 } else { 3 }) => {
                let address = self.read(&mut cursor)?;
                let offset = if matches!(opcode, 0x0304 | 0x0306) {
                    0
                } else {
                    self.read(&mut cursor)?
                };
                let width = if matches!(opcode, 0x0306 | 0x030c) {
                    2
                } else {
                    1
                };
                let bytes = self.memory_read(address.wrapping_add(offset), width)?;
                let value = if width == 1 {
                    u32::from(bytes[0])
                } else {
                    u32::from(u16::from_le_bytes(bytes.try_into().unwrap()))
                };
                writes.push((self.destination(&mut cursor)?, value));
            },
            0x0305 | 0x0307 | 0x030b | 0x030d => scan::Layout::Operands(if opcode < 0x0308 { 2 } else { 3 }) => {
                let address = self.read(&mut cursor)?;
                let offset = if matches!(opcode, 0x0305 | 0x0307) {
                    0
                } else {
                    self.read(&mut cursor)?
                };
                let width = if matches!(opcode, 0x0307 | 0x030d) {
                    2
                } else {
                    1
                };
                let value = self.read(&mut cursor)?;
                pre_effect = Some(PreEffect::MemoryWrite(
                    self.memory_range(address.wrapping_add(offset), width)?,
                    value.to_le_bytes()[..width].to_vec(),
                ));
            },
            0x03de => scan::Layout::RealExpression => {
                let expression = self.string_bytes(self.read(&mut cursor)?)?;
                let value = crate::expression::evaluate_real_with_random(
                    &expression,
                    |variable| self.expression_variable(variable),
                    |bound| self.next_random(bound),
                )?;
                let mode = cursor.byte()?;
                let value = if mode == 0 {
                    value as i64 as u32
                } else {
                    (value as f32).to_bits()
                };
                writes.push((self.destination(&mut cursor)?, value));
            },
            0x02d0 => scan::Layout::Operands(2) => {
                let length = self.string_bytes(self.read(&mut cursor)?)?.len() as u32;
                writes.push((self.destination(&mut cursor)?, length));
            },
            0x02d1 | 0x02d3 => scan::Layout::Operands(2) => {
                let mut destination = self.read(&mut cursor)?;
                let source = self.read(&mut cursor)?;
                let mut bytes = self.string_bytes(source)?;
                bytes.push(0);
                if opcode == 0x02d3 {
                    destination = destination
                        .checked_add(self.string_bytes(destination)?.len() as u32)
                        .context("string destination overflow")?;
                }
                pre_effect = Some(PreEffect::MemoryWrite(
                    self.memory_range(destination, bytes.len())?,
                    bytes,
                ));
            },
            0xfdf2 | 0xfe10 => scan::Layout::Operands(1) => {
                // v2.49 42f625/42f667 both call 4266e0. The native handler
                // evaluates one operand and discards it without any side effect.
                self.read(&mut cursor)?;
            },
            0xfe2e => scan::Layout::Operands(1) => {
                // 426740 returns the stable three-word RIOT debugger context.
                // No RIOT debugger is attached to the portable VM.
                let destination = self.destination(&mut cursor)?;
                let address = if let Some(address) = self.riot_context {
                    self.memory_range(address, 12)?;
                    address
                } else {
                    let address = self.allocation_address(12)?;
                    pre_effect = Some(PreEffect::CreateRiotContext(address));
                    address
                };
                writes.push((destination, address));
            },
            0xfe2f => scan::Layout::Operands(0) => {
                // 426770 clears the RIOT context and notifies attached debugger
                // windows. The portable VM has no external debugger windows.
                if let Some(address) = self.riot_context {
                    pre_effect = Some(PreEffect::MemoryWrite(
                        self.memory_range(address, 12)?,
                        vec![0; 12],
                    ));
                }
            },
            0x0208 => scan::Layout::Operands(1) => {
                // The marker evaluates its operand but does not retain it.
                self.read(&mut cursor)?;
            },
            0x0209 => scan::Layout::Case => {
                let source = cursor.dword()? as usize;
                let mut selector = Cursor {
                    data: cursor.data,
                    pc: source,
                };
                let value = self.read(&mut selector)?;
                let matched_target = cursor.dword()? as usize;
                let mut entries = 0;
                let target = loop {
                    if cursor.data.get(cursor.pc) == Some(&0xff) {
                        cursor.byte()?;
                        break cursor.dword()? as usize;
                    }
                    ensure!(entries < 4096, "case list exceeds 4096 operands");
                    entries += 1;
                    if self.read(&mut cursor)? == value {
                        break matched_target;
                    }
                };
                ensure!(target < self.data.len(), "case target outside scenario");
                cursor.pc = target;
            },
            0x0259 => scan::Layout::JumpTable => {
                let table_end = cursor.dword()? as usize;
                let selector = self.read(&mut cursor)?;
                ensure!(
                    table_end >= cursor.pc && table_end <= self.data.len(),
                    "indexed jump table end {table_end:#x} outside scenario"
                );
                let mut index = 0;
                while cursor.pc < table_end {
                    let address = self.read(&mut cursor)?;
                    ensure!(
                        cursor.pc <= table_end,
                        "operand crosses indexed jump table end"
                    );
                    if index == selector {
                        let target = address
                            .checked_sub(self.script_base)
                            .context("indexed jump address outside scenario")?
                            as usize;
                        ensure!(
                            target < self.data.len(),
                            "indexed jump target outside scenario"
                        );
                        cursor.pc = target;
                        break;
                    }
                    index += 1;
                }
            },
            0x0258 => scan::Layout::Operands(1) => {
                let address = self.read(&mut cursor)?;
                let target = address
                    .checked_sub(self.script_base)
                    .context("jump address outside scenario")?
                    as usize;
                ensure!(
                    target < self.data.len(),
                    "jump target {target:#x} outside scenario"
                );
                cursor.pc = target;
            },
            0x03d0 => scan::Layout::Operands(2) => {
                let task = self.read(&mut cursor)?;
                let count = self.read(&mut cursor)? as i32;
                ensure!(
                    task == u32::MAX || task < CELLS as u32,
                    "scope release task out of bounds"
                );
                let scopes = std::iter::once((self.current_task, &mut self.named_scopes)).chain(
                    self.tasks
                        .iter_mut()
                        .map(|(&id, state)| (id, &mut state.scopes)),
                );
                let mut released = Vec::new();
                for (id, scopes) in scopes {
                    if task == u32::MAX || task == id {
                        // Native count -1 is the top index, not the scope count:
                        // retain the oldest scope. Explicit positive counts may pop it.
                        let count = if count == -1 {
                            scopes.len().saturating_sub(1)
                        } else {
                            count.max(0) as usize
                        }
                        .min(scopes.len());
                        for scope in scopes.drain(scopes.len() - count..) {
                            released.push(scope.allocation);
                        }
                    }
                }
                if !released.is_empty() {
                    pre_effect = Some(PreEffect::ReleaseScopes(released));
                }
            },
            0x03ce => scan::Layout::Declarations => {
                // v2.48: 4270fd calls 41d8f0. The shared declaration helper
                // uses the global table, skips existing names, and stores zero.
                let count = cursor.word()? as usize;
                ensure!(count <= 256, "named declaration exceeds 256 variables");
                for _ in 0..count {
                    ensure!(cursor.byte()? == 0x12, "unsupported declaration operand");
                    let name = cursor.declaration_name()?;
                    if self.find_named_address(&name).is_none() {
                        let mut key = [0; 32];
                        key[..name.len()].copy_from_slice(&name);
                        writes.push((Destination::NewGlobal(key), 0));
                    }
                }
            },
            0x03cf => scan::Layout::Declarations => {
                let count = cursor.word()? as usize;
                ensure!(count <= 256, "named declaration exceeds 256 variables");
                if count == 0 {
                    if let Some(scope) = self.named_scopes.pop() {
                        pre_effect = Some(PreEffect::ReleaseScopes(vec![scope.allocation]));
                    }
                } else {
                    ensure!(
                        self.named_scopes.len() < 256,
                        "named scope depth exceeds 256"
                    );
                    let mut names = Vec::with_capacity(count);
                    for _ in 0..count {
                        ensure!(cursor.byte()? == 0x12, "unsupported declaration operand");
                        names.push(cursor.declaration_name()?);
                    }
                    let size = count * 40;
                    let mut bytes = vec![0; size];
                    for (i, name) in names.iter().enumerate() {
                        bytes[i * 40..i * 40 + name.len()].copy_from_slice(name);
                        bytes[i * 40 + 36] = 1;
                    }
                    let address = self.allocation_address(bytes.len())?;
                    self.allocations.insert(address, bytes);
                    self.named_scopes.push(NamedScope {
                        allocation: address,
                        names,
                    });
                }
            },
            0x00fa => scan::Layout::Operands(2) => {
                let root = self.read(&mut cursor)?;
                let address = self.read(&mut cursor)?;
                ensure!(
                    self.string_bytes(address)?.len() < 256,
                    "registry path exceeds engine buffer"
                );
                let path = self.string(address)?;
                self.registry_root = root;
                self.registry_path = path;
            },
            0x0034 => scan::Layout::Operands(0) => request = Some(PlatformRequest::PumpMessages),
            0x0a8d => scan::Layout::Operands(0) => request = Some(PlatformRequest::DisableIme),
            0x02f8 => scan::Layout::Operands(1) => {
                let value = self.read(&mut cursor)?;
                ensure!(self.sp > 0, "stack overflow pushing operand");
                self.sp -= 1;
                writes.push((Destination::Bank(8, self.sp), value));
            },
            0x02f9 => scan::Layout::Operands(1) => {
                ensure!(self.sp < CELLS, "stack underflow popping operand");
                let value = self.banks[&8][self.sp];
                // Destination operands see the stack after the pop. Restore
                // the pointer until validation succeeds, including indirects.
                self.sp += 1;
                let destination = self.destination(&mut cursor);
                self.sp -= 1;
                writes.push((destination?, value));
                self.sp += 1;
            },
            0x0212 => scan::Layout::LoopStart => {
                let end = cursor.dword()?;
                let counter = end
                    .checked_sub(8)
                    .context("loop counter address underflow")?;
                let value = self.read(&mut cursor)?;
                let address = self
                    .script_base
                    .checked_add(counter)
                    .context("loop counter address overflow")?;
                pre_effect = Some(PreEffect::MemoryWrite(
                    self.memory_range(address, 4)?,
                    value.to_le_bytes().to_vec(),
                ));
            },
            0x0213 => scan::Layout::LoopEnd => {
                let counter = cursor.pc;
                let value = cursor.dword()?.wrapping_sub(1);
                let target = cursor.dword()? as usize;
                if value != 0 {
                    ensure!(target < self.data.len(), "loop target outside scenario");
                    cursor.pc = target;
                }
                pre_effect = Some(PreEffect::MemoryWrite(
                    self.memory_range(self.script_base + counter as u32, 4)?,
                    value.to_le_bytes().to_vec(),
                ));
            },
            0x0280 => scan::Layout::Parameters => {
                let count = cursor.word()? as usize;
                let argc = *self
                    .parameters
                    .last()
                    .context("parameter binding outside function")?
                    as usize;
                ensure!(count <= argc, "parameter binding exceeds argument count");
                for i in 0..count {
                    let value = self.parameters[self.parameters.len() - i - 2];
                    writes.push((self.destination(&mut cursor)?, value));
                }
            },
            0x0281 | 0x0283 => scan::Layout::CallArguments => {
                let tag = cursor.byte()?;
                let destination = self.operand_address(tag, &mut cursor)?;
                // Native 417803 treats script_base - 1 (tag 0x04 with -1) as a discarded return.
                let destination = if destination == self.script_base.wrapping_sub(1) {
                    0
                } else {
                    destination
                };
                if destination != 0 {
                    self.memory_range(destination, 4)?;
                }
                let operand = self.read(&mut cursor)?;
                let (base, target) = if opcode == 0x0283 {
                    *self.task_entries.get(&operand).with_context(|| {
                        format!("parameterized call to undefined task {operand}")
                    })?
                } else {
                    (
                        self.script_base,
                        operand
                            .checked_sub(self.script_base)
                            .context("function address outside scenario")?
                            as usize,
                    )
                };
                ensure!(
                    target < self.scenario_size(base)?,
                    "function target outside scenario"
                );
                let count = cursor.word()? as usize;
                ensure!(
                    self.parameters.len() + count + 2 <= CELLS,
                    "function parameter stack overflow"
                );
                ensure!(self.sp >= 2, "call stack overflow");
                let mut arguments = Vec::with_capacity(count);
                for _ in 0..count {
                    arguments.push(self.read(&mut cursor)?);
                }
                self.parameters.push(destination);
                self.parameters.extend(arguments.into_iter().rev());
                self.parameters.push(count as u32);
                writes.push((Destination::Bank(8, self.sp - 1), self.script_base));
                writes.push((
                    Destination::Bank(8, self.sp - 2),
                    self.script_base + cursor.pc as u32,
                ));
                self.sp -= 2;
                cursor.pc = target;
                next_base = base;
            },
            0x0285 => scan::Layout::Operands(1) => {
                let count = *self
                    .parameters
                    .last()
                    .context("function return without frame")? as usize;
                let start = self
                    .parameters
                    .len()
                    .checked_sub(count + 2)
                    .context("invalid function parameter frame")?;
                let destination = self.parameters[start];
                let range = if destination == 0 {
                    None
                } else {
                    Some(self.memory_range(destination, 4)?)
                };
                let value = self.read(&mut cursor)?;
                ensure!(self.sp <= CELLS - 2, "return stack underflow");
                // Native writes the return value before popping the saved PC.
                // Apply an overlapping result to this temporary stack snapshot.
                let stack_address = task_bank_base(self.current_task, 8) + self.sp as u32 * 4;
                let mut saved = self.memory_read(stack_address, 8)?;
                for (i, byte) in value.to_le_bytes().into_iter().enumerate() {
                    let at = u64::from(destination) + i as u64;
                    if at >= u64::from(stack_address) && at < u64::from(stack_address) + 8 {
                        saved[(at - u64::from(stack_address)) as usize] = byte;
                    }
                }
                let address = u32::from_le_bytes(saved[..4].try_into()?);
                let base = u32::from_le_bytes(saved[4..].try_into()?);
                let target = address
                    .checked_sub(base)
                    .context("return address outside scenario")?
                    as usize;
                ensure!(
                    target < self.scenario_size(base)?,
                    "return target outside scenario"
                );
                pre_effect = Some(PreEffect::CollectRetiredScopes {
                    memory_write: range.map(|range| (range, value.to_le_bytes().to_vec())),
                });
                self.parameters.truncate(start);
                self.sp += 2;
                cursor.pc = target;
                next_base = base;
            },
            0x0262 | 0x0267 => scan::Layout::Operands(1) => {
                let operand = self.read(&mut cursor)?;
                let (base, target) = if opcode == 0x0267 {
                    *self
                        .task_entries
                        .get(&operand)
                        .with_context(|| format!("call to undefined task {operand}"))?
                } else {
                    (
                        self.script_base,
                        operand
                            .checked_sub(self.script_base)
                            .context("call address outside scenario")?
                            as usize,
                    )
                };
                ensure!(
                    target < self.scenario_size(base)?,
                    "call target {target:#x} outside scenario"
                );
                ensure!(self.sp >= 2, "call stack overflow");
                writes.push((Destination::Bank(8, self.sp - 1), self.script_base));
                writes.push((
                    Destination::Bank(8, self.sp - 2),
                    self.script_base + cursor.pc as u32,
                ));
                self.sp -= 2;
                cursor.pc = target;
                next_base = base;
            },
            0x026c | 0x026d => scan::Layout::Return => {
                ensure!(self.sp <= CELLS - 2, "return stack underflow");
                let address = self.banks[&8][self.sp];
                let base = self.banks[&8][self.sp + 1];
                let target = address
                    .checked_sub(base)
                    .context("return address outside scenario")?
                    as usize;
                ensure!(
                    target < self.scenario_size(base)?,
                    "return target {target:#x} outside scenario"
                );
                let count = if opcode == 0x026d {
                    self.sp += 2;
                    let count = self.read(&mut cursor);
                    self.sp -= 2;
                    count? as usize
                } else {
                    0
                };
                let next_sp = (self.sp + 2)
                    .checked_add(count)
                    .filter(|&sp| sp <= CELLS)
                    .context("return argument stack underflow")?;
                cursor.pc = target;
                self.sp = next_sp;
                next_base = base;
            },
            0x000f => scan::Layout::Operands(1) => {
                let task = self.read(&mut cursor)?;
                ensure!(task < CELLS as u32, "task release slot out of bounds");
                if task == self.current_task {
                    self.context_flags = 0;
                } else if let Some(state) = self.tasks.get_mut(&task) {
                    state.flags = 0;
                }
                self.task_entries.remove(&task);
                // Keep the scenario cache and task-local banks. Original 415460
                // clears entry/PC/flags, but does not reset stack or local data.
                // A later definition supplies a new entry and resets the stack.
                post_effect = Some(PostEffect::RescanTasks);
            },
            0x000d => scan::Layout::Operands(1) => {
                // v2.48 424197 restores the registered entry, clears the
                // parameter count, resets SP to 1000 and sets flags to one.
                post_effect = Some(PostEffect::RestartTask(
                    self.prepare_task_restart(self.read(&mut cursor)?)?,
                ));
            },
            0x000c => scan::Layout::Operands(2) => {
                let task = self.read(&mut cursor)?;
                ensure!(
                    task != self.current_task && task < CELLS as u32,
                    "unsupported task definition {task:#x}"
                );
                let address = self.read(&mut cursor)?;
                let target = address
                    .checked_sub(self.script_base)
                    .context("task address outside scenario")?
                    as usize;
                ensure!(
                    target < self.data.len(),
                    "task target {target:#x} outside scenario"
                );
                post_effect = Some(PostEffect::DefineTask(task, self.script_base, target));
            },
            0x076c | 0x076d | 0x078a | 0x0794 | 0x07e4 | 0x0af0 => scan::Layout::Operands(1) => {
                let task = self.read(&mut cursor)?;
                self.callback_tasks.insert(opcode, task);
            },
            0x02c7 => scan::Layout::Operands(3) => {
                let address = self.read(&mut cursor)?;
                let size = self.read(&mut cursor)? as usize;
                let value = self.read(&mut cursor)? as u8;
                pre_effect = Some(PreEffect::MemoryWrite(
                    self.memory_range(address, size)?,
                    vec![value; size],
                ));
            },
            0x02bd => scan::Layout::Operands(1) => {
                let address = self.read(&mut cursor)?;
                if address != 0 {
                    ensure!(
                        self.allocations.remove(&address).is_some()
                            || ((0x2000_0000..0x3000_0000).contains(&address)
                                && self.shared_regions.remove(&address).is_some()),
                        "free of unknown allocation {address:#x}"
                    );
                }
            },
            0x02bc => scan::Layout::Operands(2) => {
                let size = self.read(&mut cursor)? as usize;
                ensure!(
                    size > 0 && size <= crate::memory::MAX_ALLOCATION_BYTES,
                    "allocation size outside 1..64 MiB"
                );
                let destination = self.destination(&mut cursor)?;
                let address = self.allocation_address(size)?;
                self.allocations.insert(address, vec![0; size]);
                writes.push((destination, address));
            },
            0x09dd => scan::Layout::Operands(2) => {
                // v2.49 425f80: GetSystemMetrics(index), then result destination.
                let index = self.read(&mut cursor)? as i32;
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::SystemMetric { index });
            },
            0x09e2 => scan::Layout::Operands(3) => {
                let device = self.read(&mut cursor)?;
                let index = self.read(&mut cursor)? as i32;
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::DeviceCaps { device, index });
            },
            0x049c => scan::Layout::Operands(1) => {
                // v2.48 41dd00: return the current mouse-button mapping.
                writes.push((self.destination(&mut cursor)?, self.mouse_mapping.value));
            },
            0x049d => scan::Layout::Operands(1) => {
                let value = self.read(&mut cursor)?;
                self.mouse_mapping.value = value;
                event = Some(Event::MouseButtonMapping {
                    location: location.clone(),
                    value,
                });
            },
            0x000a => scan::Layout::Operands(1) => {
                let value = self.read(&mut cursor)?.min(CELLS as u32);
                if value != 0 {
                    self.thread_limit = value;
                } else if self.thread_limit_override == 0 {
                    post_effect = Some(PostEffect::RescanTasks);
                }
                self.thread_limit_override = value;
            },
            0xd382 => scan::Layout::Operands(0) => self.file_read_marker = 0xd382,
            0xaa82 => scan::Layout::Operands(0) => self.file_write_marker = 0xaa82,
            0x0048 => scan::Layout::Operands(0) => self.input_latches = [0; 2],
            // v2.48 4244ee reads the value set by the inline ~ control.
            0x0069 => scan::Layout::Operands(1) => writes.push((self.destination(&mut cursor)?, self.text_marker)),
            0x0316 | 0x0317 => scan::Layout::Operands(1) => {
                let count = self.read(&mut cursor)? as usize;
                let sp = if opcode == 0x0316 {
                    self.sp.checked_sub(count)
                } else {
                    self.sp.checked_add(count)
                };
                self.sp = sp
                    .filter(|&v| v <= CELLS)
                    .context("stack allocation outside 0..1000")?;
            },
            0x0138..=0x013b => scan::Layout::Operands(1) => {
                let name = self.string(self.read(&mut cursor)?)?;
                let system = opcode >= 0x013a;
                request = Some(if opcode & 1 == 0 {
                    PlatformRequest::ReadFlags { name, system }
                } else {
                    PlatformRequest::WriteFlags { name, system }
                });
            },
            0x0136 => scan::Layout::Operands(1) => self.save_encoding = self.read(&mut cursor)?,
            0x06ba => scan::Layout::Operands(1) => self.media_flags = self.read(&mut cursor)?,
            0x06bb => scan::Layout::Operands(1) => writes.push((self.destination(&mut cursor)?, self.media_flags)),
            0x0bcf => scan::Layout::Operands(4) => {
                let left = self.read(&mut cursor)?;
                let right = self.read(&mut cursor)?;
                let count = self.read(&mut cursor)?;
                let mut value = 0;
                for index in 0..count {
                    ensure!(index < 65536, "string comparison exceeds 64 KiB cap");
                    let left = self.memory_read(
                        left.checked_add(index).context("string address overflow")?,
                        1,
                    )?[0];
                    let right = self.memory_read(
                        right
                            .checked_add(index)
                            .context("string address overflow")?,
                        1,
                    )?[0];
                    if left != right {
                        value = if left < right { u32::MAX } else { 1 };
                        break;
                    }
                    if left == 0 {
                        break;
                    }
                }
                writes.push((self.destination(&mut cursor)?, value));
            },
            0x0bcc => scan::Layout::Operands(3) => {
                // v2.50 429260 -> 44f470: strchr(s, ch) -> address or 0.
                let address = self.read(&mut cursor)?;
                let needle = self.read(&mut cursor)? as u8;
                let bytes = self.string_bytes(address)?;
                let result = if needle == 0 {
                    address.wrapping_add(bytes.len() as u32)
                } else {
                    bytes
                        .iter()
                        .position(|&b| b == needle)
                        .map_or(0, |offset| address.wrapping_add(offset as u32))
                };
                writes.push((self.destination(&mut cursor)?, result));
            },
            0x0bd4 => scan::Layout::Operands(3) => {
                // v2.50 429410 -> 44f530: strstr(haystack, needle) -> address or 0.
                let haystack_addr = self.read(&mut cursor)?;
                let needle_addr = self.read(&mut cursor)?;
                let haystack = self.string_bytes(haystack_addr)?;
                let needle = self.string_bytes(needle_addr)?;
                let result = if needle.is_empty() {
                    haystack_addr
                } else {
                    haystack
                        .windows(needle.len())
                        .position(|window| window == needle.as_slice())
                        .map_or(0, |offset| haystack_addr.wrapping_add(offset as u32))
                };
                writes.push((self.destination(&mut cursor)?, result));
            },
            0x0bd0 => scan::Layout::Operands(3) => {
                let destination = self.read(&mut cursor)?;
                let source = self.read(&mut cursor)?;
                let count = self.read(&mut cursor)? as usize;
                if count != 0 {
                    let range = self.memory_range(destination, count)?;
                    let mut bytes = vec![0; count];
                    let mut consumed = 0;
                    for byte in &mut bytes {
                        let address = source
                            .checked_add(consumed)
                            .context("string source overflow")?;
                        *byte = self.memory_read(address, 1)?[0];
                        consumed += 1;
                        if *byte == 0 {
                            break;
                        }
                    }
                    ensure!(
                        destination == source
                            || u64::from(destination) + count as u64 <= u64::from(source)
                            || u64::from(source) + u64::from(consumed) <= u64::from(destination),
                        "overlapping bounded string copy is unresolved"
                    );
                    pre_effect = Some(PreEffect::MemoryWrite(range, bytes));
                }
            },
            0x02d4 | 0x02d6 => scan::Layout::Operands(3) => {
                let left = self.string_bytes(self.read(&mut cursor)?)?;
                let right = self.string_bytes(self.read(&mut cursor)?)?;
                let comparison = if opcode == 0x02d4 {
                    left.cmp(&right)
                } else {
                    left.iter()
                        .map(u8::to_ascii_lowercase)
                        .cmp(right.iter().map(u8::to_ascii_lowercase))
                };
                let value = match comparison {
                    std::cmp::Ordering::Less => u32::MAX,
                    std::cmp::Ordering::Equal => 0,
                    std::cmp::Ordering::Greater => 1,
                };
                writes.push((self.destination(&mut cursor)?, value));
            },
            0x02d5 => scan::Layout::Operands(2) => {
                let value = self.read(&mut cursor)?;
                let tag = *cursor
                    .data
                    .get(cursor.pc)
                    .context("truncated pointer destination")?;
                let value = if tag & 0x80 != 0 {
                    value.wrapping_sub(self.script_base)
                } else {
                    value
                };
                writes.push((self.destination(&mut cursor)?, value));
            },
            0x038e => scan::Layout::Operands(2) => {
                let value = self.read(&mut cursor)?;
                writes.push((self.destination(&mut cursor)?, value));
            },
            0x038f => scan::Layout::Operands(2) => {
                let tag = cursor.byte()?;
                let address = self.operand_address(tag, &mut cursor)?;
                writes.push((self.destination(&mut cursor)?, address));
            },
            0x0391 | 0x0392 | 0x0395 | 0x0399 | 0x03a2 => scan::Layout::Operands(1) => {
                let saved = cursor.pc;
                let value = self.read(&mut cursor)?;
                cursor.pc = saved;
                let destination = self.destination(&mut cursor)?;
                writes.push((
                    destination,
                    match opcode {
                        0x0391 => value.wrapping_add(1),
                        0x0392 => value.wrapping_sub(1),
                        // v2.50 4223b0 bitwise-inverts the operand in place.
                        0x0395 => !value,
                        // v2.48 41cf60 negates the existing operand in place.
                        0x0399 => value.wrapping_neg(),
                        // v2.36 4158e0 and v2.47 41cbe0 take signed abs
                        // in place; INT_MIN retains its 0x80000000 bits.
                        _ => (value as i32).wrapping_abs() as u32,
                    },
                ));
            },
            0x0393..=0x0394 | 0x0396..=0x0398 | 0x039a..=0x039f => scan::Layout::Operands(2) => {
                let first = self.read(&mut cursor)?;
                let saved = cursor.pc;
                let second = self.read(&mut cursor)?;
                cursor.pc = saved;
                let destination = self.destination(&mut cursor)?;
                let value = match opcode {
                    0x393 => second.wrapping_add(first),
                    0x394 => second.wrapping_sub(first),
                    0x396 => first & second,
                    0x397 => first | second,
                    0x398 => first ^ second,
                    0x39a => second.wrapping_shr(first),
                    0x39b => second.wrapping_shl(first),
                    0x39c => second.rotate_right(first),
                    0x39d => second.rotate_left(first),
                    _ => second.wrapping_mul(first),
                };
                writes.push((destination, value));
            },
            0x03ac => scan::Layout::Operands(2) => {
                let bound = self.read(&mut cursor)?;
                let destination = self.destination(&mut cursor)?;
                let value = self.next_random(bound);
                writes.push((destination, value));
            },
            0x03ad => scan::Layout::Operands(1) => {
                writes.push((self.destination(&mut cursor)?, self.random_seed));
            },
            0x03ae => scan::Layout::Operands(1) => {
                let seed = self.read(&mut cursor)?;
                self.random_seed = seed;
                self.random_state.set(seed);
            },
            0x03a0 => scan::Layout::Operands(3) => {
                let divisor = self.read(&mut cursor)?;
                ensure!(divisor != 0, "unsigned division by zero");
                let saved = cursor.pc;
                let dividend = self.read(&mut cursor)?;
                // The original also reads the old remainder before writing.
                self.read(&mut cursor)?;
                cursor.pc = saved;
                let mut destinations = Vec::with_capacity(2);
                for _ in 0..2 {
                    let tag = *cursor
                        .data
                        .get(cursor.pc)
                        .context("truncated division destination")?
                        & 0x7f;
                    ensure!(
                        matches!(tag, 2 | 6 | 8 | 10 | 12 | 14 | 18),
                        "indirect division destinations are unresolved"
                    );
                    destinations.push(self.destination(&mut cursor)?);
                }
                writes.push((destinations[0], dividend / divisor));
                writes.push((destinations[1], dividend % divisor));
            },
            0x01f4 | 0x01fe | 0x01ff => scan::Layout::Conditional => {
                let left = self.read(&mut cursor)?;
                let comparison = cursor.byte()?;
                let right = self.read(&mut cursor)?;
                let target = cursor.dword()? as usize;
                ensure!(
                    opcode == 0x01f4 || comparison <= 5,
                    "unsupported comparison {comparison:#x} for opcode {opcode:#06x}"
                );
                // 0x1f4 compares unsigned, 0x1fe compares signed, and 0x1ff compares
                // IEEE-754 f32 bits. Predicates are the jump condition (the inverse
                // of a compiler's source 'if').
                let branch = if opcode == 0x01ff {
                    let a = f32::from_bits(left);
                    let b = f32::from_bits(right);
                    match comparison {
                        0 => a != b,
                        1 => a == b,
                        2 => a < b,
                        3 => a <= b,
                        4 => a > b,
                        5 => a >= b,
                        _ => unreachable!("validated float comparison"),
                    }
                } else {
                    let less = if opcode == 0x1f4 {
                        left < right
                    } else {
                        (left as i32) < (right as i32)
                    };
                    let greater = if opcode == 0x1f4 {
                        left > right
                    } else {
                        (left as i32) > (right as i32)
                    };
                    match comparison {
                        0 => left != right,
                        1 => left == right,
                        2 => less,
                        3 => !greater,
                        4 => greater,
                        5 => !less,
                        6 => left & right == 0,
                        7 => left == 0 && right == 0,
                        _ => bail!("unsupported comparison {comparison:#x}"),
                    }
                };
                if branch {
                    ensure!(
                        target < self.data.len(),
                        "branch target {target:#x} outside scenario"
                    );
                    cursor.pc = target;
                }
            },
            0x03c2 => scan::Layout::Operands(1) => {
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::EngineIntegrity);
            },
            0x03c0 | 0x09f6 => scan::Layout::Operands(2) => {
                let values = if opcode == 0x03c0 {
                    self.version.program_info()
                } else {
                    self.viewport.size()
                };
                for value in values {
                    writes.push((self.destination(&mut cursor)?, value));
                }
            },
            0x07ee | 0x07ef => scan::Layout::Operands(3) => {
                let window = self.read(&mut cursor)?;
                let index = self.read(&mut cursor)? as i32;
                request = Some(if opcode == 0x07ee {
                    response_destination = Some(self.destination(&mut cursor)?);
                    PlatformRequest::GetClassLong { window, index }
                } else {
                    let value = self.read(&mut cursor)?;
                    PlatformRequest::SetClassLong {
                        window,
                        index,
                        value,
                    }
                });
            },
            // PostMessageA: v2.36 4182b0, v2.47 41fde0. Window zero
            // selects the engine's main window; all four arguments are read.
            0x07bc => scan::Layout::Operands(4) => {
                request = Some(PlatformRequest::PostWindowMessage {
                    window: self.read(&mut cursor)?,
                    message: self.read(&mut cursor)?,
                    wparam: self.read(&mut cursor)?,
                    lparam: self.read(&mut cursor)?,
                });
            },
            0x0afa => scan::Layout::Operands(3) => {
                let id = self.read(&mut cursor)?;
                let milliseconds = self.read(&mut cursor)?;
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::SetWindowTimer { id, milliseconds });
            },
            0x0afb => scan::Layout::Operands(1) => {
                request = Some(PlatformRequest::KillWindowTimer {
                    id: self.read(&mut cursor)?,
                })
            },
            0x079e | 0x079f => scan::Layout::Operands(0) => {
                // v2.48 420770/4207f0 set/clear WS_MINIMIZEBOX. No operands.
                request = Some(PlatformRequest::SetMinimizeButton {
                    enabled: opcode == 0x079e,
                });
            },
            0x07b3 => scan::Layout::Operands(1) => {
                // v2.48: 4200e0 returns the main window. The portable host
                // represents this window with token zero.
                writes.push((self.destination(&mut cursor)?, 0));
            },
            0x07b2 => scan::Layout::Operands(3) => {
                let class = self.string(self.read(&mut cursor)?)?;
                let title = self.window_title(self.read(&mut cursor)?)?;
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::FindWindow { class, title });
            },
            0x0960 => scan::Layout::Operands(6) => {
                let text = self.window_title(self.read(&mut cursor)?)?;
                let mut rect = [0; 4];
                for value in &mut rect { *value = self.read(&mut cursor)? as i32; }
                ensure!(rect[2] > 0 && rect[3] > 0, "edit control size must be positive");
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::CreateEdit { text, rect });
            },
            0x097e => scan::Layout::Operands(1) => {
                request = Some(PlatformRequest::DestroyEdit { window: self.read(&mut cursor)? });
            },
            0x07a9 => scan::Layout::Operands(3) => {
                let window = self.read(&mut cursor)?;
                let address = self.read(&mut cursor)?;
                let capacity = self.read(&mut cursor)?;
                ensure!(capacity > 0 && capacity <= 256, "window text capacity must be 1..256");
                self.memory_range(address, capacity as usize)?;
                byte_destination = Some(address);
                request = Some(PlatformRequest::WindowText { window, capacity });
            },
            0x07a8 => scan::Layout::Operands(2) => {
                let window = self.read(&mut cursor)?;
                let title = self.window_title(self.read(&mut cursor)?)?;
                request = Some(PlatformRequest::SetWindowTitle { window, title });
            },
            0x0898 | 0x08a2 => scan::Layout::Operands(1) => {
                // CreateMenu / CreatePopupMenu: allocate a synthetic nonzero handle.
                let handle = self.next_menu;
                self.next_menu = self.next_menu.checked_add(1).context("menu handle overflow")?;
                writes.push((self.destination(&mut cursor)?, handle));
            },
            0x08ac => scan::Layout::Operands(5) => {
                // AppendMenuA(menu, flags, item_id, label, callback)
                for _ in 0..5 {
                    let _ = self.read(&mut cursor)?;
                }
            },
            0x08b6 => scan::Layout::Operands(4) => {
                // TrackPopupMenu(menu, flags, x, y)
                for _ in 0..4 {
                    let _ = self.read(&mut cursor)?;
                }
            },
            0x08c0 => scan::Layout::Operands(1) => {
                // SetMenu(menu)
                let _ = self.read(&mut cursor)?;
            },
            0x08ca => scan::Layout::Operands(0) => {
                // DrawMenuBar()
            },
            0x08d4 | 0x08de | 0x08e8 => scan::Layout::Operands(3) => {
                // EnableMenuItem / RemoveMenu / CheckMenuItem
                for _ in 0..3 {
                    let _ = self.read(&mut cursor)?;
                }
            },
            0x08f2 => scan::Layout::Operands(1) => {
                // v2.48 41ffa0 reads one handle, calls DestroyMenu, and
                // discards the result. It also restores the main window
                // when the handle identifies the engine's attached menu.
                request = Some(PlatformRequest::DestroyMenu {
                    menu: self.read(&mut cursor)?,
                });
            },
            0x1072 => scan::Layout::Operands(12) => {
                // v2.50 separable box blur between image frames.
                let dst_slot = self.read(&mut cursor)?;
                let dst_frame = self.read(&mut cursor)?;
                let x = self.read(&mut cursor)? as i32;
                let y = self.read(&mut cursor)? as i32;
                let w = self.read(&mut cursor)? as i32;
                let h = self.read(&mut cursor)? as i32;
                let src_slot = self.read(&mut cursor)?;
                let src_frame = self.read(&mut cursor)?;
                let sx = self.read(&mut cursor)? as i32;
                let sy = self.read(&mut cursor)? as i32;
                let rx = self.read(&mut cursor)?.max(1);
                let ry = self.read(&mut cursor)?.max(1);
                ensure!(
                    dst_slot < self.version.max_image_slots()
                        && src_slot < self.version.max_image_slots(),
                    "box blur image slot out of bounds"
                );
                request = Some(PlatformRequest::BoxBlurImage(ImageBoxBlur {
                    destination: [dst_slot, dst_frame],
                    destination_rect: [x, y, w, h],
                    source: [src_slot, src_frame],
                    source_origin: [sx, sy],
                    radius: [rx, ry],
                }));
            },
            0x0113 => scan::Layout::Operands(3) => {
                // v2.50 archive file existence check.
                let archive_ptr = self.read(&mut cursor)?;
                let archive = if archive_ptr == 0 {
                    None
                } else {
                    Some(self.string(archive_ptr)?)
                };
                let name = self.string(self.read(&mut cursor)?)?;
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::ArchiveFileExists { archive, name });
            },
            0x0474 | 0x0475 => scan::Layout::Operands(1) => {
                // Old engines: task slot started immediately on left/right click (-1 clears).
                let raw = self.read(&mut cursor)? as i32;
                let slot = (raw >= 0 && (raw as u32) < 1000).then_some(raw as u32);
                if opcode == 0x0474 {
                    self.left_click_slot = slot;
                } else {
                    self.right_click_slot = slot;
                }
            },
            0x03ca => scan::Layout::Operands(2) => {
                // QueryPerformanceCounter (microseconds with +100 us anti-spin step).
                pending_target = Some(PendingTarget::PerfCounter([
                    self.destination(&mut cursor)?,
                    self.destination(&mut cursor)?,
                ]));
                request = Some(PlatformRequest::ClockMilliseconds);
            },
            0x03cb => scan::Layout::Operands(2) => {
                // QueryPerformanceFrequency: 1,000,000 Hz.
                writes.push((self.destination(&mut cursor)?, 1_000_000));
                writes.push((self.destination(&mut cursor)?, 0));
            },
            0x050a => scan::Layout::Operands(4) => {
                let to = self.read(&mut cursor)?;
                let from = self.read(&mut cursor)? as i32;
                let duration_ms = self.read(&mut cursor)?;
                let flags = self.read(&mut cursor)?;
                ensure!(to < 256, "crossfade target surface out of bounds");
                request = Some(PlatformRequest::CrossfadeRect(RectCrossfade {
                    destination: [0, 0],
                    size: [self.viewport.width() as i32, self.viewport.height() as i32],
                    from,
                    from_origin: [0, 0],
                    to,
                    to_origin: [0, 0],
                    duration_ms,
                    flags,
                }));
            },
            0x050c => scan::Layout::Operands(12) => {
                let x = self.read(&mut cursor)? as i32;
                let y = self.read(&mut cursor)? as i32;
                let from = self.read(&mut cursor)? as i32;
                let fx = self.read(&mut cursor)? as i32;
                let fy = self.read(&mut cursor)? as i32;
                let w = self.read(&mut cursor)? as i32;
                let h = self.read(&mut cursor)? as i32;
                let to = self.read(&mut cursor)?;
                let tx = self.read(&mut cursor)? as i32;
                let ty = self.read(&mut cursor)? as i32;
                let duration_ms = self.read(&mut cursor)?;
                let flags = self.read(&mut cursor)?;
                ensure!(to < 256, "crossfade target surface out of bounds");
                request = Some(PlatformRequest::CrossfadeRect(RectCrossfade {
                    destination: [x, y],
                    size: [w, h],
                    from,
                    from_origin: [fx, fy],
                    to,
                    to_origin: [tx, ty],
                    duration_ms,
                    flags,
                }));
            },
            0x053c => scan::Layout::Operands(10) => {
                // ScrollWindowEx(dx, dy, l, t, r, b, cl, ct, cr, cb) -> invalidate window rect.
                let _dx = self.read(&mut cursor)?;
                let _dy = self.read(&mut cursor)?;
                let rect = [
                    self.read(&mut cursor)? as i32,
                    self.read(&mut cursor)? as i32,
                    self.read(&mut cursor)? as i32,
                    self.read(&mut cursor)? as i32,
                ];
                for _ in 0..4 {
                    let _ = self.read(&mut cursor)?;
                }
                request = Some(PlatformRequest::InvalidateRect { rect });
            },
            0x0064 => scan::Layout::Operands(4) => {
                for coord in self.last_char_box {
                    writes.push((self.destination(&mut cursor)?, coord as u32));
                }
            },
            0x0065 => scan::Layout::Operands(1) => {
                let address = self.read(&mut cursor)?;
                let mut bytes = self.last_char_bytes.clone();
                bytes.push(0);
                let range = self.memory_range(address, bytes.len())?;
                pre_effect = Some(PreEffect::MemoryWrite(range, bytes));
            },
            0x00aa | 0x00ae => scan::Layout::Operands(3) => {
                let rgb = [
                    self.read(&mut cursor)? as u8,
                    self.read(&mut cursor)? as u8,
                    self.read(&mut cursor)? as u8,
                ];
                if opcode == 0x00aa {
                    self.text_style.color = rgb;
                } else {
                    self.text_style.shadow_color = rgb;
                }
            },
            0x06eb => scan::Layout::Operands(2) => {
                let handle = self.read(&mut cursor)?;
                response_destination = Some(self.destination(&mut cursor)?);
                request = Some(PlatformRequest::GetAudioStreamElapsed { handle });
            },
            0x077c => scan::Layout::Operands(7) => {
                // SetWindowPos: host manages window placement.
                for _ in 0..7 {
                    let _ = self.read(&mut cursor)?;
                }
            },
            0x0119 => scan::Layout::Operands(2) => {
                let folder = self.string(self.read(&mut cursor)?)?;
                let name = self.string(self.read(&mut cursor)?)?;
                request = Some(PlatformRequest::CopyArchiveFile { folder, name });
            },
            0x0190 => scan::Layout::Operands(1) => {
                let _ = self.read(&mut cursor)?;
            },
            0x0191 => scan::Layout::Operands(1) => {
                let symbol = self.string(self.read(&mut cursor)?)?;
                ensure!(
                    symbol == "GetFreeDiskSpace",
                    "unsupported legacy external library function {symbol:?}"
                );
                let free_bytes: u64 = 64u64 << 30;
                writes.push((Destination::Bank(14, 990), free_bytes as u32));
                writes.push((Destination::Bank(14, 991), (free_bytes >> 32) as u32));
            },
            0x0a3d => scan::Layout::Operands(1) => {
                let _ = self.read(&mut cursor)?;
            },
            0x004a => scan::Layout::Operands(1) => {
                writes.push((self.destination(&mut cursor)?, 0));
            },
            0x004b => scan::Layout::Operands(1) => {
                self.loop_sleep_ms = self.read(&mut cursor)?;
            },
            0x004c => scan::Layout::Operands(1) => {
                writes.push((self.destination(&mut cursor)?, self.loop_sleep_ms));
            },
            0x073a | 0x073e => scan::Layout::Operands(1) => {
                writes.push((self.destination(&mut cursor)?, 1));
            },
            0x07c6 => scan::Layout::Operands(1) => {
                self.legacy_engine_flag = self.read(&mut cursor)?;
            },
            0x07be => scan::Layout::Operands(0) => {
                // WaitMessage: yield to the host message loop.
                request = Some(PlatformRequest::PumpMessages);
            },
            0x0686..=0x068b => scan::Layout::LegacyMusic => {
                // Single-stream music in <= v2.35 omits the leading handle operand.
                if self.version.dialect().music == MusicDialect::MultiStream {
                    let _ = self.read(&mut cursor)?;
                }
                match opcode {
                    0x0686 | 0x0689 => {
                        let _ = self.read(&mut cursor)?;
                    }
                    0x0687 => {
                        for _ in 0..4 {
                            let _ = self.read(&mut cursor)?;
                        }
                    }
                    0x0688 => {}
                    0x068a => {
                        for _ in 0..2 {
                            let _ = self.read(&mut cursor)?;
                        }
                    }
                    0x068b => {
                        writes.push((self.destination(&mut cursor)?, 0));
                    }
                    _ => unreachable!(),
                }
            },
        }
        then {
        let next_pc = cursor.pc;
        if let Some(effect) = pre_effect {
            self.apply_pre_effect(effect, &location)?;
        }
        if pending_target.is_some() || self.has_pending_target {
            self.apply_pending_target(pending_target);
        }
        for (destination, value) in writes {
            self.write(destination, value)?;
        }
        self.pc = next_pc;
        if next_base != self.script_base {
            self.switch_scenario(next_base);
        }
        if let Some(effect) = post_effect {
            match effect {
                PostEffect::DefineTask(id, base, pc) => self.define_task(id, base, pc, false),
                PostEffect::RescanTasks => self.rescan_tasks(),
                PostEffect::RestartTask(restart) => self.apply_task_restart(restart),
            }
        }
        self.steps += 1;
        let result = if let Some(request) = request {
            let platform_event = Event::Platform { location, request };
            self.pending = Some((platform_event.clone(), response_destination));
            self.pending_bytes = byte_destination;
            platform_event
        } else if let Some(explicit) = event {
            explicit
        } else {
            Event::BinaryInstruction { location, opcode }
        };
        Ok(result)
        }
    }
}

/// Execution without a platform stops at the first request instead of guessing
/// an OS result or repeatedly emitting a pending request.
pub fn boot_binary(name: &str, data: &[u8]) -> Result<()> {
    let mut vm = BinaryVm::new(name, data.to_vec())?;
    loop {
        match vm.step()? {
            Event::End => return Ok(()),
            Event::Platform { location, request } => bail!(
                "{}:{:#x}: platform host required: {request:?}",
                location.scenario,
                location.offset
            ),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn releasing_a_bound_image_unmaps_heap_memory_and_preserves_reused_addresses() {
        let address = 0x2000_0000;
        let mut code = Vec::new();
        for id in [5, 6] {
            code.extend(instruction(
                0x04b2,
                &[immediate(id), immediate(address)].concat(),
            ));
        }
        for id in [5, 6] {
            code.extend(instruction(0x04b1, &immediate(id)));
        }
        let mut vm = BinaryVm::new("image-memory.scn", code).unwrap();
        vm.allocations.insert(address, vec![42; 64]);
        let old = vm.share_allocation(address).unwrap();
        for _ in 0..2 {
            assert!(matches!(
                vm.step().unwrap(),
                Event::Platform {
                    request: PlatformRequest::BindImageMemory { .. },
                    ..
                }
            ));
            vm.respond(1).unwrap();
        }
        assert!(vm.allocation_address(64).unwrap() > address);
        assert!(matches!(
            vm.step().unwrap(),
            Event::Platform {
                request: PlatformRequest::ReleaseImage { id: 5 },
                ..
            }
        ));
        vm.respond(1).unwrap();
        assert!(vm.memory_read(address, 1).is_err());
        assert_eq!(vm.allocation_address(64).unwrap(), address);
        assert_eq!(old.read(0, 1).unwrap(), [42]);
        vm.allocations.insert(address, vec![99; 64]);
        let replacement = vm.share_allocation(address).unwrap();
        assert!(matches!(
            vm.step().unwrap(),
            Event::Platform {
                request: PlatformRequest::ReleaseImage { id: 6 },
                ..
            }
        ));
        vm.respond(1).unwrap();
        assert_eq!(vm.memory_read(address, 1).unwrap(), [99]);
        assert!(vm.shared_regions[&address].same_region(&replacement));
        assert!(vm.image_regions.is_empty());
    }

    #[test]
    fn cursor_warp_reads_signed_coordinates_without_destination_operands() {
        let mut code = instruction(
            0x0457,
            &[immediate((-12i32) as u32), immediate(160)].concat(),
        );
        code.extend(instruction(0, &immediate(0)));
        let mut vm = BinaryVm::new("cursor.scn", code).unwrap();
        assert!(matches!(
            vm.step().unwrap(),
            Event::Platform {
                request: PlatformRequest::SetCursorPosition {
                    position: [-12, 160]
                },
                ..
            }
        ));
        vm.respond(1).unwrap();
        assert!(matches!(
            vm.step().unwrap(),
            Event::BinaryInstruction { opcode: 0, .. }
        ));
        assert_eq!(vm.step().unwrap(), Event::End);
    }

    #[test]
    fn audio_frequency_query_waits_for_the_host_and_writes_its_result() {
        let mut code = instruction(0x06e6, &[immediate(0x7000_0001), vec![12, 0, 0]].concat());
        code.extend(instruction(0, &immediate(0)));
        let mut vm = BinaryVm::new("frequency.scn", code).unwrap();
        assert!(matches!(
            vm.step().unwrap(),
            Event::Platform {
                request: PlatformRequest::GetAudioStreamFrequency {
                    handle: 0x7000_0001
                },
                ..
            }
        ));
        assert_eq!(vm.banks[&12][0], 0);
        vm.respond(44100).unwrap();
        assert_eq!(vm.banks[&12][0], 44100);
        assert!(matches!(
            vm.step().unwrap(),
            Event::BinaryInstruction { opcode: 0, .. }
        ));
        assert_eq!(vm.step().unwrap(), Event::End);
    }

    #[test]
    fn rotations_wrap_bits_and_accept_counts_above_word_width() {
        for (count, right, left) in [
            (0, 0x8123_4567, 0x8123_4567),
            (1, 0xc091_a2b3, 0x0246_8acf),
            (31, 0x0246_8acf, 0xc091_a2b3),
            (32, 0x8123_4567, 0x8123_4567),
            (33, 0xc091_a2b3, 0x0246_8acf),
            (u32::MAX, 0x0246_8acf, 0xc091_a2b3),
        ] {
            let mut code = instruction(0x039c, &[immediate(count), vec![12, 0, 0]].concat());
            code.extend(instruction(
                0x039d,
                &[immediate(count), vec![12, 1, 0]].concat(),
            ));
            code.extend(instruction(0, &immediate(0)));
            let mut vm = BinaryVm::new("rotate.scn", code).unwrap();
            vm.banks.get_mut(&12).unwrap()[..2].fill(0x8123_4567);
            while !matches!(vm.step().unwrap(), Event::End) {}
            assert_eq!(&vm.banks[&12][..2], &[right, left]);
        }
    }

    #[test]
    fn string_comparisons_use_unsigned_bytes_and_stop_at_nul() {
        for (left, right, sensitive, insensitive) in [
            (&b"same\0ignored"[..], &b"same\0other"[..], 0, 0),
            (&b"A\0"[..], &b"a\0"[..], u32::MAX, 0),
            (&b"ab\0"[..], &b"abc\0"[..], u32::MAX, u32::MAX),
            (&b"\xff\0"[..], &b"\x80\0"[..], 1, 1),
            (&b"\x80\0"[..], &b"z\0"[..], 1, 1),
        ] {
            let left_address = 0x2000_0000;
            let right_address = 0x2000_0100;
            let mut code = Vec::new();
            for (index, opcode) in [0x02d4, 0x02d6].into_iter().enumerate() {
                code.extend(instruction(
                    opcode,
                    &[
                        immediate(left_address),
                        immediate(right_address),
                        vec![12, index as u8, 0],
                    ]
                    .concat(),
                ));
            }
            code.extend(instruction(0, &immediate(0)));
            let mut vm = BinaryVm::new("compare.scn", code).unwrap();
            vm.allocations.insert(left_address, left.to_vec());
            vm.allocations.insert(right_address, right.to_vec());
            while !matches!(vm.step().unwrap(), Event::End) {}
            assert_eq!(&vm.banks[&12][..2], &[sensitive, insensitive]);
        }
    }

    #[test]
    fn sequential_memory_reads_keep_a_cursor_per_task_and_report_relative_addresses() {
        let address = 0x2000_0000u32;
        let mut code = instruction(0x02e4, &immediate(address + 1));
        for (index, opcode) in [0x02e6u16, 0x02e7, 0x02e5, 0x02e8, 0x02e9]
            .into_iter()
            .enumerate()
        {
            code.extend(instruction(opcode, &[12, index as u8, 0]));
        }
        code.extend(instruction(0, &immediate(0)));
        let mut vm = BinaryVm::new("cursor.scn", code).unwrap();
        vm.allocations
            .insert(address, vec![99, 255, 0xcd, 0xab, 1, 2, 3, 4]);
        vm.step().unwrap();
        vm.step().unwrap();
        assert_eq!(vm.read_cursor, address + 2);
        vm.define_task(1, vm.script_base, 0, false);
        vm.select_task(1);
        assert_eq!(vm.read_cursor, 0);
        vm.read_cursor = address;
        vm.select_task(0);
        assert_eq!(vm.read_cursor, address + 2);
        while !matches!(vm.step().unwrap(), Event::End) {}
        assert_eq!(
            &vm.banks[&12][..5],
            &[
                255,
                0xabcd,
                0x0403_0201,
                address + 8 - SCRIPT_BASE,
                address + 8
            ]
        );
        assert_eq!(vm.tasks[&1].read_cursor, address);
        assert!(vm.memory_read(vm.read_cursor, 1).is_err());
    }
    #[test]
    fn staged_asset_result_survives_join_and_remains_script_owned() {
        let mut code = instruction(0x00ce, b"\x10scene.txt\0");
        code.extend(instruction(0x00cf, &[12, 0, 0]));
        code.extend(instruction(0x00d0, &[12, 1, 0]));
        code.extend(instruction(0x00d1, &[]));
        code.extend(instruction(0x00d0, &[12, 2, 0]));
        code.extend(instruction(0x0304, &[12, 1, 0, 12, 3, 0]));
        code.extend(instruction(0x02bd, &[12, 1, 0]));
        code.extend(instruction(0, &immediate(0)));
        let mut vm = BinaryVm::new("loader.scn", code).unwrap();
        let mut result = 0;
        loop {
            match vm.step().unwrap() {
                Event::Platform {
                    request: PlatformRequest::BeginAssetLoad { name },
                    ..
                } => {
                    assert_eq!(name, "scene.txt");
                    assert!(vm.respond(1).is_err());
                    result = vm.respond_asset(vec![42, 0]).unwrap();
                }
                Event::End => break,
                _ => {}
            }
        }
        assert_ne!(result, 0);
        assert_eq!(&vm.banks[&12][..4], &[0, result, result, 42]);
        assert!(vm.memory_read(result, 1).is_err());
    }
    #[test]
    fn direct_word_access_is_unaligned_unsigned_and_bounded() {
        let address = 0x2000_0000u32;
        let mut code = instruction(
            0x0307,
            &[immediate(address + 1), immediate(0x1234_abcd)].concat(),
        );
        code.extend(instruction(
            0x0306,
            &[immediate(address + 1), vec![12, 0, 0]].concat(),
        ));
        code.extend(instruction(0, &immediate(0)));
        let mut vm = BinaryVm::new("words.scn", code).unwrap();
        vm.allocations.insert(address, vec![99; 4]);
        while !matches!(vm.step().unwrap(), Event::End) {}
        assert_eq!(vm.allocations[&address], [99, 0xcd, 0xab, 99]);
        assert_eq!(vm.banks[&12][0], 0xabcd);
        for opcode in [0x0306, 0x0307] {
            let mut code = instruction(opcode, &immediate(address + 3));
            code.extend(immediate(0));
            let mut vm = BinaryVm::new("bounds.scn", code).unwrap();
            vm.allocations.insert(address, vec![99; 4]);
            assert!(vm.step().is_err());
            assert_eq!(vm.allocations[&address], [99; 4]);
        }
    }

    #[test]
    fn shared_heap_binding_preserves_writes_and_reuses_memory_after_free() {
        let address = 0x2000_0000u32;
        let mut code = instruction(0x02bd, &immediate(address));
        code.extend(instruction(0, &immediate(0)));
        let mut vm = BinaryVm::new("memory.scn", code).unwrap();
        vm.allocations.insert(address, vec![1; 64]);
        let memory = vm.share_allocation(address).unwrap();
        assert!(!vm.allocations.contains_key(&address));
        assert!(memory.same_region(&vm.share_allocation(address).unwrap()));
        assert!(vm.allocation_address(64).unwrap() > address);
        let range = vm.memory_range(address + 4, 1).unwrap();
        vm.memory_write(range, &[9]);
        assert_eq!(memory.read(4, 1).unwrap(), [9]);
        memory.write(5, &[7]).unwrap();
        assert_eq!(vm.memory_read(address + 5, 1).unwrap(), [7]);
        loop {
            if matches!(vm.step().unwrap(), Event::End) {
                break;
            }
        }
        assert!(vm.memory_read(address, 1).is_err());
        assert_eq!(vm.allocation_address(64).unwrap(), address);
    }

    #[test]
    fn stack_cells_past_the_initial_sp_alias_the_next_task() {
        // mov 7 -> [sp+0] (0x88 tag, as topmenu.scn 9aaf); [sp+0] += 1;
        // mov [sp+0] -> local 0. On reads, 0x80 relocates by the script base.
        let mut code = instruction(0x038e, &[immediate(7), vec![0x88, 0, 0]].concat());
        code.extend(instruction(0x0393, &[immediate(1), vec![8, 0, 0]].concat()));
        code.extend(instruction(0x038e, &[8, 0, 0, 12, 0, 0]));
        // Expressions read the same cell (topmenu.scn 9ab9).
        code.extend(instruction(0x03de, b"\x10_Z000*2\0\0\x0c\x01\0"));
        code.extend(instruction(0x038e, &[immediate(0), vec![8, 0, 4]].concat()));
        let mut vm = BinaryVm::new("stack-scratch.scn", code).unwrap();
        assert_eq!(vm.sp, CELLS);
        for _ in 0..4 {
            vm.step().unwrap();
        }
        assert_eq!(vm.banks[&12][..2], [8, 16]);
        assert_eq!(vm.tasks[&1].stack[0], 8);
        assert_eq!(vm.tasks[&1].flags, 0);
        // A second task's worth past the stack is still out of bounds.
        assert!(vm.step().is_err());
    }

    fn instruction(opcode: u16, operands: &[u8]) -> Vec<u8> {
        let mut code = opcode.to_le_bytes().to_vec();
        code.extend(operands);
        code
    }
    fn immediate(value: u32) -> Vec<u8> {
        let mut bytes = vec![4];
        bytes.extend(value.to_le_bytes());
        bytes
    }

    #[test]
    fn task_restart_resets_execution_state_and_preserves_task_data() -> Result<()> {
        for (current, override_limit) in [(false, false), (true, false), (false, true)] {
            let id = if current { 0 } else { 255 };
            let mut code = instruction(0x000d, &immediate(id));
            code.extend(instruction(0, &immediate(0)));
            let entry = code.len();
            code.extend(instruction(
                0x038e,
                &[immediate(42), vec![12, 0, 0]].concat(),
            ));
            code.extend(instruction(0, &immediate(0)));
            let mut vm = BinaryVm::new("restart.scn", code)?;
            vm.thread_limit = 2;
            vm.thread_limit_override = u32::from(override_limit);
            if current {
                vm.task_entries.insert(id, (vm.script_base, entry));
                vm.sp = 969;
                vm.context_flags = 5;
                vm.parameters = vec![11, 22];
                vm.banks.get_mut(&8).unwrap()[10] = 0xabcdef;
                vm.banks.get_mut(&12).unwrap()[7] = 0x123456;
                vm.text_context = 17;
                vm.text_surface = 19;
                vm.read_cursor = 23;
            } else {
                vm.define_task(id, vm.script_base, entry, false);
                let task = vm.tasks.get_mut(&id).unwrap();
                task.pc = entry + 1;
                task.sp = 969;
                task.flags = 0xb;
                task.parameters = vec![11, 22];
                task.stack[10] = 0xabcdef;
                task.locals[7] = 0x123456;
                task.text_context = 17;
                task.text_surface = 19;
                task.read_cursor = 23;
            }
            vm.step()?;
            // Original 424197 and 415bd0 produced the same four resets,
            // preserved all other task bytes, and respected scan overrides.
            if current {
                assert_eq!(vm.pc, entry);
                assert_eq!(vm.sp, CELLS);
                assert_eq!(vm.context_flags, 1);
                assert!(vm.parameters.is_empty());
                assert_eq!(vm.banks[&8][10], 0xabcdef);
                assert_eq!(vm.banks[&12][7], 0x123456);
                assert_eq!(
                    (vm.text_context, vm.text_surface, vm.read_cursor),
                    (17, 19, 23)
                );
                assert!(!vm.tasks.contains_key(&id));
            } else {
                assert_eq!(vm.pc, 7);
                let task = &vm.tasks[&id];
                assert_eq!(task.pc, entry);
                assert_eq!(task.sp, CELLS);
                assert_eq!(task.flags, 1);
                assert!(task.parameters.is_empty());
                assert_eq!(task.stack[10], 0xabcdef);
                assert_eq!(task.locals[7], 0x123456);
                assert_eq!(
                    (task.text_context, task.text_surface, task.read_cursor),
                    (17, 19, 23)
                );
            }
            assert_eq!(vm.thread_limit, if override_limit { 2 } else { id + 1 });
            if !override_limit {
                assert!((0..100).any(|_| match vm.scheduled_step().unwrap() {
                    Event::SchedulerPoll => {
                        vm.respond(1).unwrap();
                        false
                    }
                    Event::End => true,
                    _ => false,
                }));
                assert_eq!(
                    vm.memory_read(task_bank_base(id, 12), 4)?,
                    42u32.to_le_bytes()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn task_restart_restores_the_registered_scenario() -> Result<()> {
        for id in [0, 255] {
            let mut vm = BinaryVm::new("caller.scn", instruction(0x000d, &immediate(id)))?;
            let worker = instruction(0, &immediate(0));
            vm.scenarios.insert(
                0x4000_0000,
                Scenario {
                    name: "worker.scn".into(),
                    data: worker,
                },
            );
            vm.task_entries.insert(id, (0x4000_0000, 0));
            vm.step()?;
            if id == 0 {
                assert_eq!(&*vm.name, "worker.scn");
                assert_eq!(vm.script_base, 0x4000_0000);
                assert_eq!(vm.pc, 0);
            } else {
                assert_eq!(&*vm.name, "caller.scn");
                assert_eq!(vm.tasks[&id].base, 0x4000_0000);
                assert_eq!(vm.tasks[&id].pc, 0);
                assert_eq!(vm.tasks[&id].flags, 1);
            }
        }
        Ok(())
    }

    #[test]
    fn task_restart_validates_entries_before_changing_state() -> Result<()> {
        for case in 0..5 {
            let id = if case == 0 { CELLS as u32 } else { 255 };
            let mut code = instruction(0x000d, &immediate(id));
            if case == 4 {
                code.pop();
            }
            let mut vm = BinaryVm::new("restart.scn", code)?;
            if case >= 2 {
                let base = if case == 2 {
                    0x4000_0000
                } else {
                    vm.script_base
                };
                vm.define_task(id, base, 9999, false);
            }
            vm.sp = 969;
            vm.parameters = vec![11, 22];
            let banks = vm.banks.clone();
            let entries = vm.task_entries.clone();
            assert!(vm.step().is_err());
            assert_eq!(vm.pc, 0);
            assert_eq!(vm.sp, 969);
            assert_eq!(vm.context_flags, 1);
            assert_eq!(vm.parameters, [11, 22]);
            assert_eq!(vm.banks, banks);
            assert_eq!(vm.task_entries, entries);
            assert_eq!(vm.thread_limit, 1);
            assert!(vm.tasks.get(&id).is_none_or(|task| task.flags == 0));
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires extracted HANAOTO start.SCN; set SHIINARIO_HANAOTO_START_SCN"]
    fn original_hanaoto_task_restart_activates_task_255() -> Result<()> {
        let path = std::env::var_os("SHIINARIO_HANAOTO_START_SCN")
            .context("set SHIINARIO_HANAOTO_START_SCN")?;
        let mut vm = BinaryVm::new("start.scn", std::fs::read(path)?)?;
        vm.pc = 0x8a9;
        vm.step()?;
        assert_eq!(vm.task_entries[&255], (vm.script_base, 0x122d));
        assert_eq!(vm.tasks[&255].flags, 0);
        vm.pc = 0x2762f;
        vm.sp = 969;
        vm.step()?;
        assert_eq!(vm.pc, 0x27636);
        assert_eq!(vm.sp, 969);
        assert_eq!(vm.thread_limit, 256);
        assert_eq!(vm.tasks[&255].pc, 0x122d);
        assert_eq!(vm.tasks[&255].sp, CELLS);
        assert_eq!(vm.tasks[&255].flags, 1);
        Ok(())
    }

    #[test]
    fn audio_release_has_no_operands_and_preserves_the_next_instruction() -> Result<()> {
        let mut vm = BinaryVm::new("release.scn", vec![0xa5, 6, 0xc3, 6])?;
        assert!(matches!(
            vm.step()?,
            Event::Platform {
                request: PlatformRequest::ReleaseAudio,
                ..
            }
        ));
        vm.respond(1)?;
        assert_eq!(vm.pc, 2);
        assert!(matches!(
            vm.step()?,
            Event::Platform {
                request: PlatformRequest::ReleaseGraphics,
                ..
            }
        ));
        Ok(())
    }

    #[test]
    #[ignore = "requires extracted HANAOTO start.SCN; set SHIINARIO_HANAOTO_START_SCN"]
    fn original_hanaoto_task_255_releases_audio_before_graphics() -> Result<()> {
        let path = std::env::var_os("SHIINARIO_HANAOTO_START_SCN")
            .context("set SHIINARIO_HANAOTO_START_SCN")?;
        let mut vm = BinaryVm::new("start.scn", std::fs::read(path)?)?;
        vm.pc = 0x1287;
        vm.current_task = 255;
        vm.thread_limit = 256;
        assert!(matches!(
            vm.step()?,
            Event::Platform {
                request: PlatformRequest::ReleaseAudio,
                ..
            }
        ));
        vm.respond(1)?;
        assert_eq!(vm.pc, 0x1289);
        assert_eq!(vm.sp, CELLS);
        assert!(matches!(
            vm.step()?,
            Event::Platform {
                request: PlatformRequest::ReleaseGraphics,
                ..
            }
        ));
        Ok(())
    }

    #[test]
    #[ignore = "requires extracted HANAOTO start.SCN; set SHIINARIO_HANAOTO_START_SCN"]
    fn original_hanaoto_image_blend_resolves_all_operands() -> Result<()> {
        let path = std::env::var_os("SHIINARIO_HANAOTO_START_SCN")
            .context("set SHIINARIO_HANAOTO_START_SCN")?;
        let mut vm = BinaryVm::new("start.scn", std::fs::read(path)?)?;
        vm.pc = 0x13154;
        vm.sp = 956;
        for (name, value) in [(b"xfl", 3), (b"xff", 128)] {
            let mut key = [0; 32];
            key[..name.len()].copy_from_slice(name);
            vm.write(Destination::NewGlobal(key), value)?;
        }
        let Event::Platform {
            request: PlatformRequest::BlendImages(blend),
            ..
        } = vm.step()?
        else {
            panic!("expected image blend")
        };
        assert_eq!(
            blend.destination,
            ImagePoint {
                id: 19,
                frame: 3,
                x: 0,
                y: 0
            }
        );
        assert_eq!(
            blend.sources,
            [
                ImagePoint {
                    id: 19,
                    frame: 11,
                    x: 0,
                    y: 0
                },
                ImagePoint {
                    id: 19,
                    frame: 10,
                    x: 0,
                    y: 0
                }
            ]
        );
        assert_eq!(blend.size, [800, 620]);
        assert_eq!(blend.weights, [128, 128]);
        assert_eq!(vm.pc, 0x131ac);
        assert_eq!(vm.sp, 956);
        Ok(())
    }

    #[test]
    fn image_blend_reads_sixteen_operands_and_rejects_invalid_slots() -> Result<()> {
        let arguments = [
            19,
            3,
            u32::MAX,
            2,
            20,
            11,
            3,
            4,
            21,
            10,
            5,
            6,
            800,
            620,
            128,
            256,
        ];
        let code = instruction(
            0x0563,
            &arguments
                .into_iter()
                .flat_map(immediate)
                .collect::<Vec<_>>(),
        );
        let mut vm = BinaryVm::new("blend.scn", code.clone())?;
        let Event::Platform {
            request: PlatformRequest::BlendImages(blend),
            ..
        } = vm.step()?
        else {
            panic!("expected image blend")
        };
        assert_eq!(
            blend.destination,
            ImagePoint {
                id: 19,
                frame: 3,
                x: -1,
                y: 2
            }
        );
        assert_eq!(
            blend.sources,
            [
                ImagePoint {
                    id: 20,
                    frame: 11,
                    x: 3,
                    y: 4
                },
                ImagePoint {
                    id: 21,
                    frame: 10,
                    x: 5,
                    y: 6
                }
            ]
        );
        assert_eq!(blend.size, [800, 620]);
        assert_eq!(blend.weights, [128, 256]);
        assert_eq!(vm.pc, code.len());
        for index in [0, 4, 8] {
            let mut arguments = arguments;
            arguments[index] = 256;
            let code = instruction(
                0x0563,
                &arguments
                    .into_iter()
                    .flat_map(immediate)
                    .collect::<Vec<_>>(),
            );
            let mut vm = BinaryVm::new("blend.scn", code)?;
            assert!(vm.step().is_err());
            assert_eq!(vm.pc, 0);
        }
        let mut vm = BinaryVm::new("blend.scn", code[..code.len() - 1].to_vec())?;
        assert!(vm.step().is_err());
        assert_eq!(vm.pc, 0);
        Ok(())
    }

    #[test]
    fn renderer_query_commits_only_after_all_destinations_are_valid() {
        let args = [12, 0, 0, 12, 1, 0, 12, 2, 0, 12, 3, 0];
        for length in 0..args.len() {
            let mut vm = BinaryVm::new("query.scn", instruction(0x4e7, &args[..length])).unwrap();
            vm.banks.get_mut(&12).unwrap()[..4].fill(9);
            assert!(vm.step().is_err());
            assert_eq!(vm.pc, 0);
            assert_eq!(&vm.banks[&12][..4], &[9; 4]);
        }
        let mut vm = BinaryVm::new("query.scn", instruction(0x4e7, &args)).unwrap();
        vm.step().unwrap();
        assert_eq!(&vm.banks[&12][..4], &[1, 0, 0, 0]);
        for mode in [0, 1, 2, 3] {
            let mut args: Vec<_> = [mode, 0, 0, 0].into_iter().flat_map(immediate).collect();
            args.extend([12, 0, 0]);
            let mut vm = BinaryVm::new("renderer.scn", instruction(0x4e8, &args)).unwrap();
            vm.step().unwrap();
            assert_eq!(vm.banks[&12][0], u32::from(mode == 1));
        }
    }

    #[test]
    fn destroy_menu_reads_one_handle_and_discards_the_reply() -> Result<()> {
        for menu in [0, 0x1234_5678] {
            // RanSem start.SCN:0x1652 uses global bank 14, cell 105.
            let mut code = instruction(0x08f2, &[14, 105, 0]);
            code.extend(instruction(0x049d, &immediate(7)));
            let mut vm = BinaryVm::new("destroy-menu.scn", code)?;
            vm.banks.get_mut(&14).unwrap()[105] = menu;
            assert!(matches!(
                vm.step()?,
                Event::Platform {
                    request: PlatformRequest::DestroyMenu { menu: actual }, ..
                } if actual == menu
            ));
            assert_eq!(vm.pc, 5);
            vm.respond(0)?;
            assert_eq!(vm.banks[&14][105], menu);
            vm.step()?;
            assert_eq!(vm.mouse_mapping().value, 7);
        }
        let mut vm = BinaryVm::new("destroy-menu.scn", instruction(0x08f2, &[14, 105]))?;
        assert!(vm.step().is_err());
        assert_eq!(vm.pc, 0);
        Ok(())
    }

    #[test]
    fn v249_menu_commands_preserve_operand_boundaries() {
        let mut code = instruction(
            0x562,
            &[33, 0, u32::MAX, 4, 31, 2]
                .into_iter()
                .flat_map(immediate)
                .collect::<Vec<_>>(),
        );
        code.extend(instruction(
            0x6df,
            &[1, 200].into_iter().flat_map(immediate).collect::<Vec<_>>(),
        ));
        code.extend(instruction(0x778, &immediate(1)));
        code.extend(instruction(0x49d, &immediate(7)));
        let mut vm = BinaryVm::with_version("menu.scn", code, EngineVersion::V2_49).unwrap();
        for expected in [
            PlatformRequest::DrawImageIntoImage {
                destination: [33, 0],
                position: [-1, 4],
                source: [31, 2],
            },
            PlatformRequest::SetAudioStreamVolume {
                handle: 1,
                percent: 200,
            },
            PlatformRequest::SetFullscreen { enabled: true },
        ] {
            assert!(
                matches!(vm.step().unwrap(), Event::Platform { request, .. } if request == expected)
            );
            vm.respond(1).unwrap();
        }
        vm.step().unwrap();
        assert_eq!(vm.mouse_mapping().value, 7);
    }

    #[test]
    fn double_click_time_dll_call_returns_portable_default() {
        let mut args = immediate(1);
        args.extend(b"\x10USER32.DLL\0\x10GetDoubleClickTime\0\xff\x0c\0\0");
        let mut vm = BinaryVm::new("double-click.scn", instruction(0x1a4, &args)).unwrap();
        vm.step().unwrap();
        assert_eq!(vm.banks[&12][0], 500);
    }

    #[test]
    fn close_hooks_follow_the_message_hook_and_can_cancel_closure() {
        for (generic, close, expected, ended) in [
            (None, Some(1), 2, true),
            (None, Some(0), 2, false),
            (Some(0), Some(1), 3, true),
            (Some(0), Some(0), 3, false),
            (Some(1), Some(1), 1, false),
            (Some(0), None, 1, true),
        ] {
            let mut code = instruction(0x0258, &[0x84, 0, 0, 0, 0]);
            let mut entries = Vec::new();
            for (registration, task, bit, result) in
                [(0x07e4, 10, 1, generic), (0x078a, 11, 2, close)]
            {
                if let Some(result) = result {
                    let entry = code.len();
                    code.extend(instruction(
                        0x0397,
                        &[immediate(bit), vec![14, 0, 0]].concat(),
                    ));
                    code.extend(instruction(0, &immediate(result)));
                    entries.push((registration, task, entry));
                }
            }
            let mut vm = BinaryVm::new("close.scn", code).unwrap();
            vm.sp = 900;
            for (registration, task, entry) in entries {
                vm.define_task(task, vm.script_base, entry, false);
                vm.callback_tasks.insert(registration, task);
            }
            vm.window_message(0x10, 0, 0);
            let finished = (0..100).any(|_| {
                let event = vm.scheduled_step().unwrap();
                if vm.current_task == 11 {
                    assert_eq!(vm.sp, CELLS); // 078a receives no message arguments.
                }
                if event == Event::SchedulerPoll {
                    vm.respond(1).unwrap();
                }
                event == Event::End
                    || (vm.window_messages.is_empty() && vm.window_callback.is_none())
            });
            assert!(finished);
            assert_eq!(vm.banks[&14][0], expected);
            assert_eq!(vm.ended, ended);
            if !ended {
                assert_eq!(vm.current_task, 0);
                assert_eq!(vm.sp, 900);
            }
        }
    }

    #[test]
    fn joystick_query_retains_two_destinations_and_all_button_bits() {
        for reply in [[0, 0], [5, 0x8000_0003u32 as i32]] {
            let mut code = instruction(0x03fc, &[12, 0, 0, 14, 2, 0]);
            let next = code.len();
            code.extend(instruction(0x049d, &[14, 2, 0]));
            let mut vm =
                BinaryVm::with_version("joystick.scn", code, EngineVersion::V2_49).unwrap();
            let event = vm.step().unwrap();
            assert!(matches!(
                &event,
                Event::Platform {
                    request: PlatformRequest::ReadJoystick,
                    ..
                }
            ));
            assert_eq!(vm.step().unwrap(), event);
            vm.respond_point(reply).unwrap();
            assert_eq!(vm.location().offset, next);
            assert_eq!(vm.banks[&12][0], reply[0] as u32);
            assert_eq!(vm.banks[&14][2], reply[1] as u32);
            assert!(
                matches!(vm.step().unwrap(), Event::MouseButtonMapping { value, .. } if value == reply[1] as u32)
            );
        }
    }

    #[test]
    fn window_key_release_callback_clears_skip_and_preserves_interrupted_task() {
        let mut code = instruction(0x03e9, &[12, 0, 0]);
        code.extend(instruction(0x0258, &[0x84, 0, 0, 0, 0]));
        let callback = code.len();
        // Callback arguments are hwnd, message, wparam, lparam in _Z000..003.
        for index in 0..4 {
            code.extend(instruction(0x038e, &[8, index, 0, 12, index, 0]));
        }
        let mut compare = vec![8, 1, 0, 0];
        compare.extend(immediate(0x101));
        let jump = code.len() + 2 + compare.len();
        compare.extend([0; 4]);
        code.extend(instruction(0x01f4, &compare));
        let mut clear = immediate(0);
        clear.extend([14, 23, 0]);
        code.extend(instruction(0x038e, &clear));
        let end = code.len() as u32;
        code[jump..jump + 4].copy_from_slice(&end.to_le_bytes());
        code.extend(instruction(0x0000, &immediate(1)));
        let mut vm = BinaryVm::new("callback.scn", code).unwrap();
        vm.define_task(10, vm.script_base, callback, false);
        vm.callback_tasks.insert(0x07e4, 10);
        vm.banks.get_mut(&14).unwrap()[23] = 2;

        assert_eq!(vm.scheduled_step().unwrap(), Event::SchedulerPoll);
        vm.respond(1).unwrap();
        let pending = vm.scheduled_step().unwrap();
        assert!(matches!(
            pending,
            Event::Platform {
                request: PlatformRequest::ReadControls,
                ..
            }
        ));
        vm.window_message(0x100, 0x11, 0);
        vm.window_message(0x101, 0x11, 0xc01d0001);
        assert_eq!(vm.scheduled_step().unwrap(), pending);
        vm.respond(123).unwrap();
        for _ in 0..100 {
            let event = vm.scheduled_step().unwrap();
            assert_ne!(event, Event::End); // callback return 1 does not exit the game
            if vm.window_messages.is_empty() && vm.window_callback.is_none() {
                break;
            }
        }
        assert_eq!(vm.banks[&14][23], 0);
        assert_eq!(vm.current_task, 0);
        assert_eq!(vm.banks[&12][0], 123);
        assert_eq!(vm.sp, CELLS);
        assert_eq!(vm.tasks[&10].sp, CELLS);
        assert_eq!(&vm.tasks[&10].locals[..4], &[0, 0x101, 0x11, 0xc01d0001]);
        assert!(!vm.ended);
    }

    #[test]
    fn file_write_validates_buffer_and_waits_for_success() {
        let mut operands = vec![0x84];
        operands.extend(128u32.to_le_bytes());
        operands.extend(immediate(4));
        operands.extend(b"\x10fixture.dat\0");
        let mut code = instruction(0xd2, &operands);
        code.extend(instruction(0x49d, &immediate(11)));
        code.resize(132, 7);
        let mut vm = BinaryVm::new("write.scn", code.clone()).unwrap();
        let event = vm.step().unwrap();
        assert!(
            matches!(&event, Event::Platform { request: PlatformRequest::WriteFile { name, length: 4, .. }, .. } if name == "fixture.dat")
        );
        assert_eq!(vm.file_write_bytes().unwrap(), [7; 4]);
        assert_eq!(vm.step().unwrap(), event);
        assert!(vm.respond(0).is_err());
        assert_eq!(vm.step().unwrap(), event);
        vm.respond(1).unwrap();
        assert_eq!(vm.data, code);
        vm.step().unwrap();
        assert_eq!(vm.mouse_mapping.value, 11);
        code.truncate(131);
        let mut vm = BinaryVm::new("short.scn", code).unwrap();
        assert!(vm.step().is_err());
        assert_eq!(vm.pc, 0);
    }

    #[test]
    fn image_from_surface_preserves_operands_replies_and_instruction_boundaries() {
        let mut operands = immediate(31);
        operands.extend(immediate(3));
        let capture = instruction(0x055c, &operands);
        let mut code = capture.clone();
        code.extend(instruction(0x049d, &immediate(7)));
        let mut vm = BinaryVm::new("image-from-surface.scn", code).unwrap();
        let memory = SharedMemory::zeroed(4).unwrap();
        vm.shared_regions.insert(0x100000, memory.clone());
        vm.image_regions.insert(31, (0x100000, memory));
        let event = vm.step().unwrap();
        assert!(matches!(
            &event,
            Event::Platform {
                request: PlatformRequest::CreateImageFromSurface { id: 31, surface: 3 },
                ..
            }
        ));
        assert!(vm.respond(0).is_err());
        assert_eq!(vm.step().unwrap(), event);
        assert!(vm.image_regions.contains_key(&31));
        vm.respond(1).unwrap();
        assert!(!vm.image_regions.contains_key(&31));
        assert!(vm.shared_regions.contains_key(&0x100000));
        vm.step().unwrap();
        assert_eq!(vm.mouse_mapping.value, 7);

        for end in 2..capture.len() {
            let mut vm = BinaryVm::new("truncated.scn", capture[..end].to_vec()).unwrap();
            assert!(vm.step().is_err());
            assert_eq!(vm.pc, 0);
        }
        for (id, surface) in [(256, 3), (31, 256)] {
            let mut operands = immediate(id);
            operands.extend(immediate(surface));
            let mut vm = BinaryVm::new("invalid.scn", instruction(0x055c, &operands)).unwrap();
            assert!(vm.step().is_err());
            assert_eq!(vm.pc, 0);
        }
    }

    #[test]
    fn graphics_dispatch_preserves_operands_and_instruction_boundaries() {
        let affine = [
            1,
            0,
            0,
            0,
            6,
            5,
            2,
            0,
            0,
            0,
            6,
            5,
            3,
            2,
            90f32.to_bits(),
            1f32.to_bits(),
            2f32.to_bits(),
            1,
            0x11223344,
        ];
        let pixelation = [1, 0, 0, 6, 5, 2, 0, 0, 3];
        let operands = |args: &[u32]| args.iter().flat_map(|v| immediate(*v)).collect::<Vec<_>>();
        let mut code = instruction(0x574, &operands(&affine));
        code.extend(instruction(0x564, &operands(&pixelation)));
        code.extend(instruction(0x546, &immediate(0xc0000001)));
        code.extend(instruction(0x49d, &immediate(7)));
        let mut vm = BinaryVm::new("graphics.scn", code.clone()).unwrap();
        let event = vm.step().unwrap();
        assert!(matches!(&event, Event::Platform {
            request: PlatformRequest::AffineImage(op), ..
        } if op.transform == [90f32.to_bits(), 1f32.to_bits(), 2f32.to_bits()]
            && op.source == [2, 0] && op.background == 0x11223344));
        assert_eq!(vm.step().unwrap(), event);
        vm.respond(1).unwrap();
        assert!(matches!(
            vm.step().unwrap(),
            Event::Platform {
                request: PlatformRequest::PixelateSurface { block_size: 3, .. },
                ..
            }
        ));
        vm.respond(1).unwrap();
        assert!(matches!(
            vm.step().unwrap(),
            Event::Platform {
                request: PlatformRequest::CreateSurface {
                    id: 1,
                    flags: 0xc0000000,
                    ..
                },
                ..
            }
        ));
        vm.respond(1).unwrap();
        vm.step().unwrap();
        assert_eq!(vm.mouse_mapping.value, 7);
        let mut vm = BinaryVm::new("truncated-affine.scn", code[..96].to_vec()).unwrap();
        assert!(vm.step().is_err());
        assert_eq!(vm.pc, 0);
    }

    #[test]
    fn calendar_requires_complete_reply_and_validates_all_destinations() {
        let mut code = instruction(0x3b7, &[12, 0, 0, 12, 1, 0, 12, 2, 0, 12, 3, 0]);
        code.extend(instruction(
            0x3b8,
            &[12, 4, 0, 12, 5, 0, 12, 6, 0, 12, 7, 0],
        ));
        code.extend(instruction(0x49d, &immediate(9)));
        let mut vm = BinaryVm::new("calendar.scn", code.clone()).unwrap();
        vm.banks.get_mut(&12).unwrap()[..8].fill(999);
        for values in [[2026, 9, 20, 0], [23, 59, 58, 987]] {
            let event = vm.step().unwrap();
            assert_eq!(vm.step().unwrap(), event);
            assert!(vm.respond(1).is_err());
            vm.respond_calendar(values).unwrap();
        }
        assert_eq!(&vm.banks[&12][..8], &[2026, 9, 20, 0, 23, 59, 58, 987]);
        let mut invalid = BinaryVm::new("bad-calendar.scn", code[..13].to_vec()).unwrap();
        assert!(invalid.step().is_err());
        assert_eq!(invalid.pc, 0);
        assert!(invalid.respond_calendar([0; 4]).is_err());
        vm.step().unwrap();
        assert_eq!(vm.mouse_mapping.value, 9);
    }

    #[test]
    fn movie_requests_preserve_destinations_and_instruction_boundaries() {
        let mut args = immediate(0);
        args.extend(b"\x10fixture.mpg\0");
        args.extend(immediate(0));
        args.extend(immediate(13));
        let mut code = instruction(0x5b5, &args);
        let mut args = immediate(0);
        args.extend([12, 0, 0, 12, 1, 0]);
        code.extend(instruction(0x5bf, &args));
        let mut args = immediate(0);
        args.extend([12, 2, 0]);
        code.extend(instruction(0x5b9, &args));
        code.extend(instruction(0x5b6, &immediate(0)));
        code.extend(instruction(0x73f, &[12, 3, 0]));
        code.extend(instruction(0x49d, &immediate(7)));
        let mut vm = BinaryVm::new("movie.scn", code).unwrap();
        for command in [
            MovieCommand::Open {
                name: "fixture.mpg".into(),
                flags: 0,
                surface: 13,
                play: true,
            },
            MovieCommand::Dimensions,
            MovieCommand::Status,
            MovieCommand::Stop,
        ] {
            let event = vm.step().unwrap();
            assert!(
                matches!(&event, Event::Platform { request: PlatformRequest::Movie { id: 0, command: actual }, .. } if *actual == command)
            );
            assert_eq!(vm.step().unwrap(), event);
            if command == MovieCommand::Dimensions {
                vm.respond_point([320, 240]).unwrap();
            } else {
                vm.respond(if command == MovieCommand::Status {
                    0x20e
                } else {
                    1
                })
                .unwrap();
            }
        }
        assert!(matches!(
            vm.step().unwrap(),
            Event::Platform {
                request: PlatformRequest::DirectShowAvailable,
                ..
            }
        ));
        vm.respond(0).unwrap();
        assert_eq!(vm.banks[&12][..4], [320, 240, 0x20e, 0]);
        vm.step().unwrap();
        assert_eq!(vm.mouse_mapping.value, 7);
    }

    #[test]
    fn parameterized_library_call_preserves_caller_and_optional_result() {
        for discard in [false, true] {
            let mut args = if discard {
                immediate(0)
            } else {
                vec![12, 1, 0]
            };
            args.extend(immediate(77));
            args.extend(2u16.to_le_bytes());
            args.extend(immediate(11));
            args.extend(immediate(22));
            let mut code = instruction(0x283, &args);
            let return_pc = code.len();
            code.extend(instruction(0, &immediate(0)));
            let mut vm = BinaryVm::new("caller.scn", code).unwrap();
            let mut callee = instruction(0x280, &[2, 0, 12, 3, 0, 12, 4, 0]);
            callee.extend(instruction(0x285, &[12, 4, 0]));
            vm.scenarios.insert(
                0x40000000,
                Scenario {
                    name: "library.scn".into(),
                    data: callee,
                },
            );
            vm.define_task(77, 0x40000000, 0, false);
            vm.banks.get_mut(&12).unwrap()[1] = 99;
            vm.step().unwrap();
            assert_eq!(&*vm.name, "library.scn");
            assert_eq!(vm.sp, 998);
            vm.step().unwrap();
            assert_eq!(vm.banks[&12][3..5], [11, 22]);
            vm.step().unwrap();
            assert_eq!(&*vm.name, "caller.scn");
            assert_eq!(vm.pc, return_pc);
            assert_eq!(vm.banks[&12][1], if discard { 99 } else { 22 });
            assert_eq!(vm.sp, 1000);
            assert!(vm.parameters.is_empty());
        }
    }

    #[test]
    fn relative_delay_preserves_task_timer_and_blocks_following_instruction() {
        let mut code = instruction(0x28, &immediate(10));
        code.extend(instruction(0x49d, &immediate(42)));
        let mut vm = BinaryVm::new("delay.scn", code).unwrap();
        vm.task_timers.insert(0, 17);
        assert!(matches!(
            vm.step().unwrap(),
            Event::Platform {
                request: PlatformRequest::ClockMilliseconds,
                ..
            }
        ));
        vm.respond(u32::MAX - 4).unwrap();
        for _ in 0..3 {
            assert!(
                matches!(vm.scheduled_step().unwrap(), Event::Platform { request: PlatformRequest::WaitTaskTimer { epoch, duration: 10 }, .. } if epoch == u32::MAX - 4)
            );
            assert_eq!(vm.steps, 1);
            vm.respond(0).unwrap();
        }
        vm.respond(1).unwrap();
        vm.step().unwrap();
        assert_eq!(vm.mouse_mapping.value, 42);
        assert_eq!(vm.task_timers[&0], 17);
    }

    #[test]
    fn counted_loop_writes_its_counter_and_exits_at_zero() {
        let mut args = 28u32.to_le_bytes().to_vec();
        args.extend(immediate(2));
        let mut code = instruction(0x212, &args);
        code.extend(instruction(0x2f8, &immediate(7)));
        code.extend(instruction(0x213, &[0, 0, 0, 0, 11, 0, 0, 0]));
        code.extend(instruction(0, &immediate(0)));
        let mut vm = BinaryVm::new("loop.scn", code).unwrap();
        for _ in 0..5 {
            vm.step().unwrap();
        }
        assert_eq!(vm.pc, 28);
        assert_eq!(vm.sp, 998);
        assert_eq!(vm.banks[&8][998..1000], [7, 7]);
        assert_eq!(&vm.data[20..24], &[0; 4]);
    }

    #[test]
    fn free_invalidates_pointers_reuses_space_and_preserves_other_allocations() {
        let mut code = instruction(0x02bc, &[immediate(64), vec![12, 0, 0]].concat());
        code.extend(instruction(0x02bd, &[12, 0, 0]));
        code.extend(instruction(
            0x02bc,
            &[immediate(64), vec![12, 1, 0]].concat(),
        ));
        code.extend(instruction(0x02bd, &[12, 1, 0]));
        code.extend(instruction(0x02bd, &[12, 1, 0]));
        let mut vm = BinaryVm::new("free.scn", code).unwrap();
        vm.step().unwrap();
        let pointer = vm.banks[&12][0];
        let other = vm.allocation_address(64).unwrap();
        vm.allocations.insert(other, vec![0xa5; 64]);
        vm.step().unwrap();
        assert_eq!(vm.banks[&12][0], pointer); // operand is not a write destination
        assert!(vm.memory_read(pointer, 1).is_err());
        assert_eq!(vm.memory_read(other, 64).unwrap(), vec![0xa5; 64]);
        vm.step().unwrap();
        assert_eq!(vm.banks[&12][1], pointer);
        vm.step().unwrap();
        assert!(
            vm.step()
                .unwrap_err()
                .to_string()
                .contains("unknown allocation")
        );
        assert_eq!(vm.allocations.len(), 1);
    }

    #[test]
    fn released_task_entry_cannot_be_called_and_locals_survive_redefinition() {
        let mut code = instruction(0x000f, &immediate(10));
        code.extend(instruction(0x0267, &immediate(10)));
        let mut vm = BinaryVm::new("release.scn", code).unwrap();
        vm.define_task(10, vm.script_base, 0, true);
        vm.tasks.get_mut(&10).unwrap().locals[0] = 77;
        vm.step().unwrap();
        assert_eq!(vm.task_flags(10), 0);
        assert!(!vm.task_entries.contains_key(&10));
        assert_eq!(vm.thread_limit, 1);
        assert!(
            vm.step()
                .unwrap_err()
                .to_string()
                .contains("undefined task 10")
        );
        vm.define_task(10, vm.script_base, 0, true);
        assert_eq!(vm.tasks[&10].locals[0], 77);
        assert_eq!(vm.tasks[&10].sp, CELLS);
    }

    #[test]
    fn selected_text_context_retains_state_across_context_and_task_switches() {
        let mut code = instruction(0x96, &immediate(1));
        code.extend(instruction(
            0x84,
            &[immediate(u32::MAX), b"\x10_c4,5,6_t/-1\0".to_vec()].concat(),
        ));
        code.extend(instruction(0x78, &[immediate(10), immediate(20)].concat()));
        code.extend(instruction(0xb4, &[immediate(7), immediate(8)].concat()));
        code.extend(instruction(0x96, &immediate(2)));
        code.extend(instruction(
            0x84,
            &[immediate(u32::MAX), b"\x10_c7,8,9\0".to_vec()].concat(),
        ));
        code.extend(instruction(0x78, &[immediate(30), immediate(40)].concat()));
        code.extend(instruction(0x96, &immediate(1)));
        let mut vm = BinaryVm::with_version("context.scn", code, EngineVersion::V2_48).unwrap();
        for _ in 0..8 {
            vm.step().unwrap();
        }
        assert_eq!(vm.text_style.color, [4, 5, 6]);
        assert_eq!(vm.text_cursor, [10, 10, 20]);
        assert_eq!(vm.text_style.image, [7, 8]);
        vm.define_task(10, vm.script_base, 0, false);
        vm.select_task(10);
        assert_eq!(vm.text_context, 0);
        assert_eq!(vm.text_style, crate::TextStyle::default());
        vm.select_task(0);
        assert_eq!(vm.text_context, 1);
        assert_eq!(vm.text_style.color, [4, 5, 6]);
        assert_eq!(vm.text_cursor, [10, 10, 20]);
        vm.select_text_context(2);
        assert_eq!(vm.text_style.color, [7, 8, 9]);
        assert_eq!(vm.text_cursor, [30, 30, 40]);
    }

    #[test]
    fn draw_list_is_bounded_and_reset_reuses_capacity() {
        let item = instruction(0x04bd, &immediate(0).repeat(8));
        let mut code = item.repeat(1024);
        code.extend(instruction(0x04ba, &[]));
        code.extend(item.repeat(1025));
        let mut vm = BinaryVm::new("queue.scn", code).unwrap();
        for _ in 0..1024 {
            vm.step().unwrap();
        }
        assert_eq!(vm.draw_list().unwrap().len(), 1024);
        vm.step().unwrap();
        assert!(vm.draw_list().unwrap().is_empty());
        for _ in 0..1024 {
            vm.step().unwrap();
        }
        assert!(vm.step().unwrap_err().to_string().contains("draw list"));
        assert_eq!(vm.draw_list().unwrap().len(), 1024);
    }

    #[test]
    fn malformed_function_calls_and_returns_preserve_frames_and_stack() {
        for code in [
            instruction(0x281, &[4, 0, 0, 0, 0]),
            instruction(0x281, &[4, 0, 0, 0, 0, 0x84, 0, 0, 0, 0, 0xff, 0xff]),
            instruction(0x280, &[1, 0, 12, 0, 0]),
            instruction(0x285, &immediate(17)),
        ] {
            let mut vm = BinaryVm::new("bad-function.scn", code).unwrap();
            let before = vm.data.clone();
            assert!(vm.step().is_err());
            assert_eq!(vm.pc, 0);
            assert_eq!(vm.sp, CELLS);
            assert!(vm.parameters.is_empty());
            assert_eq!(vm.data, before);
        }
    }

    #[test]
    fn shared_memory_reuses_freed_addresses_past_arena_size() {
        // 32 MiB * 64 iterations = 2 GiB cumulative (> 1.5 GiB shared arena).
        let region_bytes = 32 * 1024 * 1024;
        let mut query_surface = immediate(3);
        query_surface.extend([12, 0, 0]);
        let mut query_image = immediate(1);
        query_image.extend(immediate(0));
        query_image.extend(immediate(0));
        query_image.extend(immediate(0));
        query_image.extend([12, 1, 0]);
        let mut code = Vec::new();
        for _ in 0..64 {
            code.extend(instruction(0x0528, &query_surface));
            code.extend(instruction(0x0fd5, &query_image));
            code.extend(instruction(0x04b1, &immediate(1)));
        }
        let mut vm = BinaryVm::new("reuse.scn", code).unwrap();
        let mut prev_surface = 0;
        for _ in 0..64 {
            vm.step().unwrap();
            let surface = vm
                .respond_surface_pixels(Some(SharedMemory::zeroed(region_bytes).unwrap()))
                .unwrap();
            assert_ne!(surface, prev_surface);
            prev_surface = surface;
            vm.step().unwrap();
            let image = vm
                .respond_image_pixels(SharedMemory::zeroed(region_bytes).unwrap(), 0)
                .unwrap();
            assert_ne!(image, surface);
            vm.step().unwrap();
            vm.respond(1).unwrap();
        }
        assert_eq!(vm.shared_regions.len(), 1);
    }

    #[test]
    fn shared_surface_replacement_invalidates_pointers_without_losing_pending_requests() {
        let mut operands = immediate(3);
        operands.extend([12, 0, 0]);
        let query = instruction(0x0528, &operands);
        let mut code = query.repeat(2);
        code.extend(instruction(0x0546, &immediate(3)));
        code.extend(query);
        let mut vm = BinaryVm::new("pixels.scn", code).unwrap();
        let memory = SharedMemory::zeroed(16).unwrap();
        vm.step().unwrap();
        let first = vm.respond_surface_pixels(Some(memory.clone())).unwrap();
        memory.write(12, &[1, 2, 3, 4]).unwrap();
        assert_eq!(vm.memory_read(first + 12, 4).unwrap(), [1, 2, 3, 4]);
        assert!(vm.memory_read(first + 13, 4).is_err());
        assert!(memory.write(usize::MAX, &[1]).is_err());
        assert!(memory.read(16, 1).is_err());
        assert!(SharedMemory::zeroed(0).is_err());
        assert!(SharedMemory::zeroed(crate::memory::MAX_ALLOCATION_BYTES + 1).is_err());
        vm.step().unwrap();
        // A legal destination can itself point into the old resource.
        vm.pending.as_mut().unwrap().1 = Some(Destination::Memory(first, 4));
        let replacement = SharedMemory::zeroed(16).unwrap();
        let second = vm
            .respond_surface_pixels(Some(replacement.clone()))
            .unwrap();
        assert_ne!(first, second);
        assert_eq!(memory.read(0, 4).unwrap(), second.to_le_bytes());
        assert!(vm.memory_read(first, 1).is_err());
        vm.step().unwrap();
        assert!(vm.respond(0).is_err());
        assert!(vm.memory_read(second, 1).is_ok());
        vm.respond(1).unwrap();
        assert!(vm.memory_read(second, 1).is_err());
        vm.step().unwrap();
        assert_eq!(vm.respond_surface_pixels(None).unwrap(), 0);
        assert_eq!(vm.banks[&12][0], 0);
    }

    #[test]
    fn surface_release_invalidates_old_pointers_only_after_success() {
        let mut args = immediate(20);
        args.extend([12, 0, 0]);
        let mut code = instruction(0x528, &args);
        code.extend(instruction(0x547, &immediate(20)));
        code.extend(instruction(0x528, &args));
        let mut vm = BinaryVm::new("release.scn", code).unwrap();
        vm.step().unwrap();
        let pointer = vm
            .respond_surface_pixels(Some(SharedMemory::zeroed(16).unwrap()))
            .unwrap();
        vm.step().unwrap();
        assert!(vm.respond(0).is_err());
        assert!(vm.memory_read(pointer, 1).is_ok());
        vm.respond(1).unwrap();
        assert!(vm.memory_read(pointer, 1).is_err());
        assert!(vm.shared_regions.is_empty());
        vm.step().unwrap();
        assert_eq!(vm.respond_surface_pixels(None).unwrap(), 0);
        for id in [256, u32::MAX] {
            let mut vm = BinaryVm::new("invalid.scn", instruction(0x547, &immediate(id))).unwrap();
            assert!(vm.step().is_err());
            assert_eq!(vm.pc, 0);
        }
    }

    #[test]
    fn malformed_indexed_jumps_and_memory_operations_stop_without_writes() {
        let mut table = instruction(0x259, &100u32.to_le_bytes());
        table.extend(immediate(0));
        let mut crossing = instruction(0x259, &12u32.to_le_bytes());
        crossing.extend(immediate(1));
        crossing.extend(immediate(0));
        let mut target = instruction(0x259, &16u32.to_le_bytes());
        target.extend(immediate(0));
        target.extend(immediate(0));
        let mut cases = vec![table, crossing, target];
        for opcode in [0x305, 0x2d0, 0xbcf] {
            let mut code = instruction(opcode, &immediate(u32::MAX));
            if opcode == 0xbcf {
                code.extend(immediate(u32::MAX));
                code.extend(immediate(1));
            }
            code.extend(if opcode == 0x305 {
                immediate(77)
            } else {
                vec![12, 0, 0]
            });
            cases.push(code);
        }
        for opcode in [0x308, 0x309, 0x30a, 0x30b, 0x30c, 0x30d] {
            let mut code = instruction(opcode, &immediate(0xffff_fffe));
            code.extend(immediate(1));
            code.extend(if opcode & 1 == 0 {
                vec![12, 0, 0]
            } else {
                immediate(77)
            });
            cases.push(code);
        }
        for code in cases {
            let mut vm = BinaryVm::new("invalid.scn", code.clone()).unwrap();
            let error = vm.step().unwrap_err().to_string();
            assert_eq!(vm.pc, 0);
            assert_eq!(vm.data, code);
            assert_eq!(vm.banks[&12][0], 0);
            assert_eq!(vm.step().unwrap_err().to_string(), error);
        }
    }

    #[test]
    fn scheduler_holds_task_until_reply_and_honors_host_shutdown() {
        let mut code = instruction(0x3bd, &[12, 0, 0]);
        code.extend(instruction(0, &immediate(0)));
        let mut vm = BinaryVm::new("caller.scn", code).unwrap();
        let mut worker = instruction(0x38e, &immediate(99));
        worker.extend([12, 0, 0]);
        worker.extend(instruction(0, &immediate(0)));
        vm.scenarios.insert(
            0x4000_0000,
            Scenario {
                name: "worker.scn".into(),
                data: worker,
            },
        );
        vm.define_task(1, 0x4000_0000, 0, true);
        vm.rescan_tasks();
        assert_eq!(vm.scheduled_step().unwrap(), Event::SchedulerPoll);
        vm.respond(1).unwrap();
        let request = vm.scheduled_step().unwrap();
        assert!(matches!(
            request,
            Event::Platform {
                request: PlatformRequest::ClockMilliseconds,
                ..
            }
        ));
        assert_eq!(vm.scheduled_step().unwrap(), request);
        assert_eq!(vm.current_task(), 0);
        vm.respond(123).unwrap();
        vm.scheduled_step().unwrap();
        assert_eq!(vm.current_task(), 1);
        assert_eq!(vm.banks[&12][0], 99);
        assert_eq!(vm.tasks[&0].locals[0], 123);
        assert_eq!(vm.scheduled_step().unwrap(), Event::SchedulerPoll);
        vm.respond(0).unwrap();
        assert_eq!(vm.scheduled_step().unwrap(), Event::End);
        assert_eq!(vm.steps, 2);
    }

    #[test]
    fn invalid_pop_and_return_cleanup_keep_stack_and_location() {
        let mut code = instruction(0x2f8, &immediate(7));
        code.extend(instruction(0x2f9, &[0xff]));
        let mut vm = BinaryVm::new("bad-pop.scn", code).unwrap();
        vm.step().unwrap();
        let pc = vm.pc;
        assert!(vm.step().is_err());
        assert_eq!((vm.sp, vm.pc), (999, pc));
        assert_eq!(vm.banks[&8][999], 7);

        let mut code = instruction(0x262, &[0x84, 32, 0, 0, 0]);
        code.resize(32, 0);
        code.extend(instruction(0x26d, &immediate(1)));
        let mut vm = BinaryVm::new("bad-return.scn", code).unwrap();
        vm.step().unwrap();
        let stack = vm.banks[&8].clone();
        assert!(vm.step().is_err());
        assert_eq!((vm.sp, vm.pc), (998, 32));
        assert_eq!(vm.banks[&8], stack);
    }

    #[test]
    fn clock_and_shutdown_replies_control_execution() {
        for opcode in [0x03b6, 0x03bd] {
            let mut code = instruction(opcode, &[12, 0, 0]);
            code.extend(instruction(0x34, &[]));
            let mut vm = BinaryVm::new("clock.scn", code).unwrap();
            assert!(matches!(
                vm.step().unwrap(),
                Event::Platform {
                    request: PlatformRequest::ClockMilliseconds,
                    ..
                }
            ));
            assert_eq!(vm.steps, 1);
            assert!(vm.respond_bytes(b"wrong type").is_err());
            vm.respond(u32::MAX).unwrap();
            assert_eq!(vm.banks[&12][0], u32::MAX);
            assert!(matches!(
                vm.step().unwrap(),
                Event::Platform {
                    request: PlatformRequest::PumpMessages,
                    ..
                }
            ));
            vm.respond(0).unwrap();
            assert!(matches!(vm.step().unwrap(), Event::End));
            assert!(matches!(vm.step().unwrap(), Event::End));
            assert_eq!(vm.steps, 2);
        }
    }

    #[test]
    fn device_failure_is_written_but_resource_failure_stops() {
        for opcode in [0x6a4, 0x6c2] {
            let mut vm = BinaryVm::new("device.scn", instruction(opcode, &[12, 0, 0])).unwrap();
            vm.step().unwrap();
            assert!(vm.respond(2).is_err());
            vm.respond(0).unwrap();
            assert_eq!(vm.banks[&12][0], 0);
        }
        let mut vm = BinaryVm::new("surface.scn", instruction(0x546, &immediate(2))).unwrap();
        let event = vm.step().unwrap();
        assert!(
            vm.respond(0)
                .unwrap_err()
                .to_string()
                .contains("surface.scn:0x0")
        );
        assert_eq!(vm.step().unwrap(), event);
        vm.respond(1).unwrap();
    }

    #[test]
    fn archive_removal_lowercases_in_place_preserves_order_and_allows_reregistration() {
        let remove = instruction(0xdf, b"\x10SECOND.WAR\0");
        let mut code = remove.clone();
        code.extend(instruction(0xdf, b"\x10missing.war\0"));
        code.extend(instruction(0xdd, b"\x10SECOND.WAR\0"));
        let mut vm = BinaryVm::new("archive.scn", code).unwrap();
        vm.archive_paths = ["first.war", "second.war", "third.war"]
            .map(str::to_owned)
            .to_vec();
        assert!(
            matches!(vm.step().unwrap(), Event::ArchiveSearchPathRemoved { name, .. } if name == "second.war")
        );
        assert_eq!(&vm.data[3..remove.len()], b"second.war\0");
        assert_eq!(vm.archive_paths, ["first.war", "third.war"]);
        vm.step().unwrap();
        assert_eq!(vm.archive_paths, ["first.war", "third.war"]);
        vm.step().unwrap();
        assert_eq!(vm.archive_paths, ["first.war", "third.war", "second.war"]);
        for args in [&b"\x10unterminated"[..], &b"\x10\x82\xa0\0"[..]] {
            let mut vm = BinaryVm::new("invalid.scn", instruction(0xdf, args)).unwrap();
            vm.archive_paths.push("keep.war".into());
            let before = vm.data.clone();
            assert!(vm.step().is_err());
            assert_eq!(vm.pc, 0);
            assert_eq!(vm.data, before);
            assert_eq!(vm.archive_paths, ["keep.war"]);
        }
        let mut vm = BinaryVm::new("full.scn", remove).unwrap();
        vm.archive_paths = (0..256).map(|i| format!("{i}.war")).collect();
        vm.archive_paths[100] = "second.war".into();
        vm.step().unwrap();
        assert_eq!(vm.archive_paths.len(), 255);
    }

    #[test]
    #[ignore = "requires extracted original topmenu.scn; set SHIINARIO_TOPMENU_SCN"]
    fn original_v249_scene_switch_removes_archives_and_clears_the_path_buffer() -> Result<()> {
        let code = std::fs::read(
            std::env::var_os("SHIINARIO_TOPMENU_SCN").context("set SHIINARIO_TOPMENU_SCN")?,
        )?;
        ensure!(
            code.get(0x15e..0x165) == Some(&b"\xdf\0\x12ptr\0"[..]),
            "unexpected topmenu layout"
        );
        let mut vm = BinaryVm::with_version("topmenu.scn", code, EngineVersion::V2_49)?;
        let mut paths = vec![0; 36 * 10];
        for (i, path) in [b"release00\\SCA001.WAR", b"release00\\SCA002.WAR"]
            .iter()
            .enumerate()
        {
            paths[i * 36..i * 36 + path.len()].copy_from_slice(*path);
        }
        let address = vm.allocation_address(paths.len())?;
        vm.allocations.insert(address, paths);
        vm.banks.get_mut(&14).unwrap()[127] = address;
        vm.archive_paths = [
            "haku_com.war",
            "release00\\sca001.war",
            "release00\\sca002.war",
            "other.war",
        ]
        .map(str::to_owned)
        .to_vec();
        vm.pc = 0xf4;
        let mut removed = Vec::new();
        for _ in 0..200 {
            if vm.pc == 0x196 {
                break;
            }
            if let Event::ArchiveSearchPathRemoved { name, .. } = vm.step()? {
                removed.push(name);
            }
        }
        assert_eq!(vm.pc, 0x196);
        assert_eq!(removed, ["release00\\sca001.war", "release00\\sca002.war"]);
        assert_eq!(vm.archive_paths, ["haku_com.war", "other.war"]);
        assert_eq!(vm.allocations[&address], vec![0; 360]);
        Ok(())
    }

    #[test]
    fn archive_registration_lowercases_in_place_and_deduplicates() {
        let first = instruction(0xdd, b"\x10DATA.WAR\0");
        let mut code = first.clone();
        code.extend(instruction(0xdd, b"\x10data.war\0"));
        let mut vm = BinaryVm::new("archive.scn", code).unwrap();
        vm.step().unwrap();
        assert_eq!(&vm.data[3..first.len()], b"data.war\0");
        vm.step().unwrap();
        assert_eq!(vm.archive_paths, ["data.war"]);
        let mut invalid =
            BinaryVm::new("archive.scn", instruction(0xdd, b"\x10\x82\xa0\0")).unwrap();
        assert!(invalid.step().is_err());
        assert!(invalid.archive_paths.is_empty());
    }

    #[test]
    fn platform_string_replies_are_bounded_and_can_retry() {
        let mut vm = BinaryVm::new("directory.scn", instruction(0xa28, &[0x4c, 0, 0])).unwrap();
        assert!(matches!(
            vm.step().unwrap(),
            Event::Platform {
                request: PlatformRequest::ProjectDirectory,
                ..
            }
        ));
        assert!(vm.respond(1).is_err());
        for bytes in [vec![b'x'; 256], b"bad\0path".to_vec()] {
            assert!(vm.respond_bytes(&bytes).is_err());
            assert!(vm.banks[&12].iter().all(|&v| v == 0));
        }
        vm.respond_bytes(b"Saves\\").unwrap();
        assert_eq!(vm.string_bytes(bank_base(12)).unwrap(), b"Saves\\");
        assert!(vm.respond_bytes(b"again").is_err());
    }

    #[test]
    fn ini_read_uses_old_destination_as_default() {
        let mut code = instruction(0x104, b"\x10settings.ini\0");
        let mut args = immediate(77);
        args.extend([12, 0, 0]);
        code.extend(instruction(0x38e, &args));
        code.extend(instruction(0x107, b"\x10Engine\0\x10Volume\0\x0c\0\0"));
        let mut vm = BinaryVm::new("ini.scn", code).unwrap();
        vm.step().unwrap();
        vm.step().unwrap();
        assert!(matches!(vm.step().unwrap(), Event::Platform {
            request: PlatformRequest::ReadIniInteger { file, section, key, default: 77 }, ..
        } if file == "settings.ini" && section == "Engine" && key == "Volume"));
        vm.respond(23).unwrap();
        assert_eq!(vm.banks[&12][0], 23);
    }

    #[test]
    fn formatting_consumes_terminator_and_bounds_destination() {
        let mut args = vec![0x4c, 0, 0];
        args.extend(b"\x10save%03d.dat\0");
        args.extend(immediate(54));
        args.push(0xff);
        let mut code = instruction(0x2db, &args);
        let next = code.len();
        code.extend(instruction(0x49d, &immediate(7)));
        let mut vm = BinaryVm::new("format.scn", code).unwrap();
        vm.step().unwrap();
        assert_eq!(vm.pc, next);
        assert_eq!(vm.string_bytes(bank_base(12)).unwrap(), b"save054.dat");
        vm.step().unwrap();
        assert_eq!(vm.mouse_mapping.value, 7);
        for end in 0..args.len() {
            let mut vm = BinaryVm::new("short.scn", instruction(0x2db, &args[..end])).unwrap();
            assert!(vm.step().is_err());
            assert!(vm.banks[&12].iter().all(|&v| v == 0));
        }
        args[1..3].copy_from_slice(&999u16.to_le_bytes());
        let mut vm = BinaryVm::new("bounds.scn", instruction(0x2db, &args)).unwrap();
        assert!(vm.step().is_err());
        assert!(vm.banks[&12].iter().all(|&v| v == 0));
    }

    #[test]
    fn repeated_local_scopes_reuse_addresses_without_overwriting_live_memory() {
        let mut args = immediate(64);
        args.extend([12, 0, 0]);
        let mut code = instruction(0x2bc, &args);
        let loop_start = code.len();
        code.extend(instruction(0x3cf, b"\x01\0\x12local\0"));
        code.extend(instruction(0x3cf, b"\0\0"));
        code.extend(instruction(
            0x258,
            &immediate(SCRIPT_BASE + loop_start as u32),
        ));
        let mut vm = BinaryVm::new("scope-loop.scn", code).unwrap();
        vm.step().unwrap();
        let persistent = vm.banks[&12][0];
        vm.allocations.get_mut(&persistent).unwrap().fill(0xa5);
        let mut previous = None;
        // The old monotonic allocator exhausted its 256 MiB address arena
        // after fewer than 32,768 push/pop pairs, despite only one live scope.
        for _ in 0..40000 {
            vm.step().unwrap();
            let scope = vm.named_scopes.last().unwrap().allocation;
            assert_eq!(*previous.get_or_insert(scope), scope);
            assert_ne!(scope, persistent);
            assert_eq!(vm.allocations[&scope][32..36], [0; 4]);
            vm.step().unwrap();
            assert!(vm.memory_read(scope, 4).is_err());
            vm.step().unwrap();
        }
        assert_eq!(vm.allocations.len(), 1);
        assert_eq!(vm.allocations[&persistent], vec![0xa5; 64]);
        assert!(vm.memory_read(persistent + 64, 1).is_err());
    }

    #[test]
    fn invalid_named_declarations_do_not_allocate_or_push_scopes() {
        for args in [
            b"\x02\0\x12valid\0\x12truncated".as_slice(),
            b"\x01\0\x12array[4]\0",
            b"\x01\0\x12\0",
        ] {
            let mut vm = BinaryVm::new("scope.scn", instruction(0x3cf, args)).unwrap();
            assert!(vm.step().is_err());
            assert!(vm.allocations.is_empty());
            assert!(vm.named_scopes.is_empty());
            assert_eq!(vm.pc, 0);
        }
        let mut code = instruction(0x3cf, b"\x01\0\x12local\0");
        code.extend(instruction(0x3cf, b"\0\0"));
        code.extend(instruction(0x49d, b"\x12local\0"));
        let mut vm = BinaryVm::new("scope.scn", code).unwrap();
        vm.step().unwrap();
        vm.step().unwrap();
        assert!(vm.allocations.is_empty());
        assert!(
            vm.step()
                .unwrap_err()
                .to_string()
                .contains("undefined named variable")
        );
    }

    #[test]
    fn matches_original_mouse_masks() {
        for (value, masks) in [
            (0, [0, 1, 2, 3, 4, 5, 6, 7]),
            (1, [0, 2, 1, 3, 4, 6, 5, 7]),
            (2, [0, 2, 1, 3, 4, 6, 5, 7]),
            (u32::MAX, [0, 2, 1, 3, 4, 6, 5, 7]),
        ] {
            let mut vm = BinaryVm::new("mouse.scn", instruction(0x49d, &immediate(value))).unwrap();
            assert!(
                matches!(vm.step().unwrap(), Event::MouseButtonMapping { value: v, .. } if v == value)
            );
            assert_eq!(vm.pc, 7);
            for (physical, expected) in masks.into_iter().enumerate() {
                assert_eq!(vm.mouse_mapping().map_buttons(physical as u8), expected);
            }
        }
    }

    #[test]
    fn mouse_mapping_query_preserves_raw_value_and_next_instruction() {
        for value in [0, 1, 2, u32::MAX] {
            let mut code = instruction(0x49d, &immediate(value));
            code.extend(instruction(0x49c, &[12, 0, 0]));
            code.extend(instruction(0x49d, &immediate(0)));
            code.extend(instruction(0x49d, &[12, 0, 0]));
            let mut vm = BinaryVm::with_version("mouse.scn", code, EngineVersion::V2_48).unwrap();
            vm.step().unwrap();
            vm.step().unwrap();
            assert_eq!(vm.pc, 12);
            assert_eq!(vm.banks[&12][0], value);
            assert_eq!(vm.mouse_mapping.value, value);
            vm.step().unwrap();
            assert_eq!(vm.mouse_mapping.value, 0);
            vm.step().unwrap();
            assert_eq!(vm.mouse_mapping.value, value);
        }
    }

    #[test]
    fn platform_request_waits_for_reply_and_writes_the_result() {
        let mut operands = immediate(0);
        operands.extend(immediate((-26i32) as u32));
        operands.extend([12, 3, 0]);
        let mut code = instruction(0x7ee, &operands);
        code.extend(instruction(0x49d, &[12, 3, 0]));
        let mut vm = BinaryVm::new("host.scn", code).unwrap();
        for _ in 0..3 {
            assert!(matches!(
                vm.step().unwrap(),
                Event::Platform {
                    request: PlatformRequest::GetClassLong {
                        window: 0,
                        index: -26
                    },
                    ..
                }
            ));
            assert_eq!(vm.pc, 15);
            assert_eq!(vm.steps, 1);
        }
        vm.respond(0x12345678).unwrap();
        assert!(vm.respond(0).is_err());
        vm.step().unwrap();
        assert_eq!(vm.mouse_mapping.value, 0x12345678);
    }

    #[test]
    fn malformed_operands_and_stack_errors_preserve_state() {
        for code in [
            instruction(0x49d, &immediate(1)),
            instruction(0x7ee, &[4, 0, 0, 0, 0, 4, 230, 255, 255, 255, 12, 0, 0]),
        ] {
            for end in 0..code.len() {
                let mut vm = BinaryVm::new("short.scn", code[..end].to_vec()).unwrap();
                let error = vm.step().unwrap_err().to_string();
                assert_eq!(vm.pc, 0);
                assert_eq!(vm.steps, 0);
                assert_eq!(vm.mouse_mapping.value, 0);
                assert_eq!(error, vm.step().unwrap_err().to_string());
            }
        }
        for code in [
            instruction(0x316, &immediate(1001)),
            instruction(0x317, &immediate(1)),
            instruction(0x49d, &[12, 232, 3]),
            // sp + 1000 lies past the next task's stack as well.
            instruction(0x49d, &[8, 232, 3]),
            instruction(0x49d, &[0x43, 0, 0, 0, 0]),
        ] {
            let mut vm = BinaryVm::new("invalid.scn", code).unwrap();
            assert!(vm.step().is_err());
            assert_eq!(vm.sp, 1000);
            assert_eq!(vm.pc, 0);
            assert_eq!(vm.mouse_mapping.value, 0);
        }
        let mut vm = BinaryVm::new("unknown.scn", vec![0xf5, 1]).unwrap();
        let error = vm.step().unwrap_err().to_string();
        assert!(error.contains("unknown.scn:0x0"));
        assert!(error.contains("opcode 0x01f5"));
    }

    #[test]
    fn malformed_second_destination_does_not_write_first() {
        let mut vm =
            BinaryVm::new("atomic.scn", instruction(0x9f6, &[12, 0, 0, 12, 232, 3])).unwrap();
        assert!(vm.step().is_err());
        assert_eq!(vm.banks[&12][0], 0);
        assert_eq!(vm.pc, 0);
        for (divisor, remainder) in [(0, vec![12, 1, 0]), (2, vec![12, 232, 3]), (2, vec![0xff])] {
            let mut args = immediate(divisor);
            args.extend([12, 0, 0]);
            args.extend(remainder);
            let mut vm = BinaryVm::new("bad-divide.scn", instruction(0x3a0, &args)).unwrap();
            vm.banks.get_mut(&12).unwrap()[0] = 127;
            assert!(vm.step().is_err());
            assert_eq!(vm.pc, 0);
            assert_eq!(vm.banks[&12][0], 127);
        }
    }

    #[test]
    fn invalid_branch_target_is_diagnostic_not_a_panic() {
        let mut args = immediate(0);
        args.push(1);
        args.extend(immediate(0));
        args.extend(u32::MAX.to_le_bytes());
        let mut vm = BinaryVm::new("branch.scn", instruction(0x1f4, &args)).unwrap();
        assert!(vm.step().unwrap_err().to_string().contains("branch target"));
        assert_eq!(vm.pc, 0);
    }

    #[test]
    fn heap_memory_is_zeroed_bounded_and_distinct_from_script_addresses() {
        let mut args = immediate(8);
        args.extend([12, 0, 0]);
        let mut code = instruction(0x2bc, &args);
        code.extend(instruction(0x49d, &[13, 0, 0]));
        let mut args = vec![12, 0, 0];
        args.extend(immediate(8));
        args.extend(immediate(0x12));
        code.extend(instruction(0x2c7, &args));
        code.extend(instruction(0x49d, &[13, 0, 0]));
        let mut vm = BinaryVm::new("heap.scn", code).unwrap();
        vm.step().unwrap();
        let address = vm.banks[&12][0];
        assert!(address >= 0x2000_0000);
        vm.step().unwrap();
        assert_eq!(vm.mouse_mapping.value, 0);
        vm.step().unwrap();
        vm.step().unwrap();
        assert_eq!(vm.mouse_mapping.value, 0x12121212);
        assert!(vm.memory_read(address + 5, 4).is_err());
        assert!(vm.memory_read(address - 1, 4).is_err());
        assert!(vm.memory_read(u32::MAX, 4).is_err());
        assert!(vm.memory_read(address, usize::MAX).is_err());
    }

    #[test]
    fn invalid_fill_and_allocation_leave_memory_unchanged() {
        let mut args = vec![0x4c, 0, 0];
        args.extend(immediate(4001));
        args.extend(immediate(0xff));
        let mut vm = BinaryVm::new("fill.scn", instruction(0x2c7, &args)).unwrap();
        assert!(vm.step().is_err());
        assert!(vm.banks[&12].iter().all(|&value| value == 0));
        assert_eq!(vm.pc, 0);
        for size in [0, u32::MAX, crate::memory::MAX_ALLOCATION_BYTES as u32 + 1] {
            let mut args = immediate(size);
            args.extend([12, 0, 0]);
            let mut vm = BinaryVm::new("allocate.scn", instruction(0x2bc, &args)).unwrap();
            assert!(vm.step().is_err());
            assert!(vm.allocations.is_empty());
            assert_eq!(vm.pc, 0);
        }
        let mut vm = BinaryVm::new("return.scn", instruction(0x26c, &[])).unwrap();
        assert!(vm.step().unwrap_err().to_string().contains("underflow"));
        assert_eq!(vm.sp, CELLS);
    }
}
