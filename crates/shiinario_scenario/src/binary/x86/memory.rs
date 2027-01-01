use super::super::{BinaryVm, CELLS, MemoryRange, bank_base};
use super::Write;
use anyhow::{Context, Result, ensure};
use std::cell::Ref;
use std::collections::BTreeMap;

pub(super) const STACK_BASE: u32 = 0xf000_0000;
pub(super) const STACK_SIZE: usize = 64 * 1024;
pub(super) const FLAGS_BASE: u32 = STACK_BASE + STACK_SIZE as u32;
const MAPPED_LIMIT: usize = 256 * 1024 * 1024;

pub(super) const PAGE_SHIFT: u32 = 12;
pub(super) const COW_PAGE_SIZE: usize = 1 << PAGE_SHIFT;
const PAGE_POOL_CAP: usize = 256;
const DENSE_PROMOTE_MIN_PAGES: usize = 4;

// On x86-64 the JIT uses inline per-register SegCacheEntry, so the interpreter TLB stays compact (4 KiB).
#[cfg(target_arch = "x86_64")]
const TLB_BITS: u32 = 8;
#[cfg(not(target_arch = "x86_64"))]
const TLB_BITS: u32 = 11;
pub(super) const TLB_SIZE: usize = 1 << TLB_BITS;
const INVALID_PAGE_BASE: u32 = u32::MAX;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum Width {
    Byte = 1,
    Word = 2,
    Dword = 4,
    Qword = 8,
}
impl Width {
    #[inline(always)]
    pub const fn bytes(self) -> usize {
        self as usize
    }
    pub const fn from_bytes(size: usize) -> Option<Self> {
        match size {
            1 => Some(Self::Byte),
            2 => Some(Self::Word),
            4 => Some(Self::Dword),
            8 => Some(Self::Qword),
            _ => None,
        }
    }
}

/// Memory access width for JIT TLB probes (includes 128-bit XMM loads/stores).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum AccessWidth {
    Byte = 1,
    Word = 2,
    Dword = 4,
    Qword = 8,
    Oword = 16,
}
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl AccessWidth {
    #[inline(always)]
    pub const fn bytes(self) -> usize {
        self as usize
    }
    #[inline(always)]
    pub const fn from_width(width: Width) -> Self {
        match width {
            Width::Byte => Self::Byte,
            Width::Word => Self::Word,
            Width::Dword => Self::Dword,
            Width::Qword => Self::Qword,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SegmentId(usize);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
struct CowPageIndex(u32);
impl CowPageIndex {
    #[inline(always)]
    const fn from_offset(offset: usize) -> Self {
        Self((offset >> PAGE_SHIFT) as u32)
    }
    #[inline(always)]
    const fn start_offset(self) -> usize {
        (self.0 as usize) << PAGE_SHIFT
    }
    #[inline(always)]
    fn end_offset(self, seg_len: usize) -> usize {
        self.start_offset()
            .saturating_add(COW_PAGE_SIZE)
            .min(seg_len)
    }
}

#[derive(Clone, Copy)]
enum Backing {
    Vm,
    Stack,
    Flags,
}

/// Read-only view of VM segment storage.
/// Safe-by-construction invariant: exposes no whole-segment clone or mutable slice,
/// so writes to large segments can never accidentally copy the entire backing buffer.
enum ReadOnlyBacking<'a> {
    Borrowed(&'a [u8]),
    Shared(Ref<'a, [u8]>),
}
impl ReadOnlyBacking<'_> {
    #[inline(always)]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(bytes) => bytes,
            Self::Shared(bytes) => bytes,
        }
    }
    #[inline(always)]
    fn len(&self) -> usize {
        self.as_slice().len()
    }
    #[inline(always)]
    fn as_raw_ptr(&self) -> *mut u8 {
        self.as_slice().as_ptr().cast_mut()
    }
}

/// One materialized 4 KiB CoW page owned by a `Paged` segment.
/// Pointer stability invariant: `data` is a fixed-size heap `Box` whose address
/// never moves while the `ShadowPage` remains in `shadows`.
struct ShadowPage {
    data: Box<[u8; COW_PAGE_SIZE]>,
    len: u16,
    dirty_start: u16,
    dirty_end: u16,
}
impl ShadowPage {
    #[inline(always)]
    fn slice(&self) -> &[u8] {
        &self.data[..usize::from(self.len)]
    }
    #[inline(always)]
    fn slice_mut(&mut self) -> &mut [u8] {
        &mut self.data[..usize::from(self.len)]
    }
    #[inline(always)]
    fn is_full_dirty(&self) -> bool {
        self.dirty_start == 0 && self.dirty_end == self.len
    }
    #[inline(always)]
    fn mark_dirty(&mut self, offset: usize, length: usize) {
        let start = offset as u16;
        let end = (offset + length) as u16;
        self.dirty_start = self.dirty_start.min(start);
        self.dirty_end = self.dirty_end.max(end);
    }
    #[inline(always)]
    fn mark_full_dirty(&mut self) {
        self.dirty_start = 0;
        self.dirty_end = self.len;
    }
}

enum SegmentStorage<'a> {
    /// Fixed scratch storage borrowed from `MemoryScratch` (stack & flags).
    DirectMut(&'a mut [u8]),
    /// Contiguous owned VM storage: either a small (`<= 4 KiB`) bank snapshot,
    /// or a `Paged` segment consolidated only after `>= 50%` of its pages were
    /// dirtied (preserving $O(\text{touched bytes})$ copy cost while eliminating
    /// 4 KiB page thrashing on column-major / strided full-frame kernels).
    DenseOwned(Vec<u8>),
    /// Read-only VM backing with lazy 4 KiB CoW shadow pages.
    Paged {
        backing: ReadOnlyBacking<'a>,
        shadows: BTreeMap<CowPageIndex, ShadowPage>,
    },
}
impl<'a> SegmentStorage<'a> {
    fn small_bank(bytes: Vec<u8>) -> Self {
        debug_assert!(bytes.len() <= COW_PAGE_SIZE);
        Self::DenseOwned(bytes)
    }

    fn paged(backing: ReadOnlyBacking<'a>) -> Self {
        Self::Paged {
            backing,
            shadows: BTreeMap::new(),
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        match self {
            Self::DirectMut(bytes) => bytes.len(),
            Self::DenseOwned(bytes) => bytes.len(),
            Self::Paged { backing, .. } => backing.len(),
        }
    }

    #[inline(always)]
    fn direct_mut_ptr(&mut self) -> Option<*mut u8> {
        match self {
            Self::DirectMut(bytes) => Some(bytes.as_mut_ptr()),
            Self::DenseOwned(bytes) => Some(bytes.as_mut_ptr()),
            Self::Paged { .. } => None,
        }
    }

    /// Read a contiguous slice within a single 4 KiB page for `Paged`, or the whole slice otherwise.
    #[inline(always)]
    fn page_slice(&self, page: CowPageIndex) -> &[u8] {
        match self {
            Self::DirectMut(bytes) => {
                let start = page.start_offset();
                let end = page.end_offset(bytes.len());
                &bytes[start..end]
            }
            Self::DenseOwned(bytes) => {
                let start = page.start_offset();
                let end = page.end_offset(bytes.len());
                &bytes[start..end]
            }
            Self::Paged { backing, shadows } => match shadows.get(&page) {
                Some(shadow) => shadow.slice(),
                None => {
                    let start = page.start_offset();
                    let end = page.end_offset(backing.len());
                    &backing.as_slice()[start..end]
                }
            },
        }
    }

    /// Copy `[offset, offset + out.len())` across arbitrary clean/shadowed page boundaries.
    fn copy_out(&self, offset: usize, out: &mut [u8]) {
        match self {
            Self::DirectMut(bytes) => out.copy_from_slice(&bytes[offset..offset + out.len()]),
            Self::DenseOwned(bytes) => out.copy_from_slice(&bytes[offset..offset + out.len()]),
            Self::Paged { .. } => {
                let mut pos = 0usize;
                while pos < out.len() {
                    let cur = offset + pos;
                    let page = CowPageIndex::from_offset(cur);
                    let in_page = cur & (COW_PAGE_SIZE - 1);
                    let src = self.page_slice(page);
                    let take = (src.len() - in_page).min(out.len() - pos);
                    out[pos..pos + take].copy_from_slice(&src[in_page..in_page + take]);
                    pos += take;
                }
            }
        }
    }

    /// Compare `[offset, offset + expected.len())` against `expected` across page boundaries.
    fn matches_bytes(&self, offset: usize, expected: &[u8]) -> bool {
        match self {
            Self::DirectMut(bytes) => &bytes[offset..offset + expected.len()] == expected,
            Self::DenseOwned(bytes) => &bytes[offset..offset + expected.len()] == expected,
            Self::Paged { .. } => {
                let mut pos = 0usize;
                let mut matched = true;
                while matched && pos < expected.len() {
                    let cur = offset + pos;
                    let page = CowPageIndex::from_offset(cur);
                    let in_page = cur & (COW_PAGE_SIZE - 1);
                    let src = self.page_slice(page);
                    let take = (src.len() - in_page).min(expected.len() - pos);
                    matched = src[in_page..in_page + take] == expected[pos..pos + take];
                    pos += take;
                }
                matched
            }
        }
    }
}

/// Exact byte intervals within a `Segment` that have been decoded or verified
/// as executable x86 instructions. Writes outside these intervals cannot alter
/// cached code, even when data buffers share the same segment or 4 KiB page.
#[derive(Default)]
struct CodeCoverage {
    /// Sorted, disjoint, non-adjacent half-open `[start, end)` segment byte ranges.
    ranges: Vec<(usize, usize)>,
}
impl CodeCoverage {
    fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    fn clear(&mut self) {
        self.ranges.clear();
    }

    fn mark(&mut self, start: usize, end: usize) -> bool {
        if start >= end {
            return false;
        }
        let first = self.ranges.partition_point(|&(_, r_end)| r_end < start);
        if let Some(&(r_start, r_end)) = self.ranges.get(first)
            && r_start <= start
            && end <= r_end
        {
            return false;
        }
        let last = self.ranges.partition_point(|&(r_start, _)| r_start <= end);
        let (merged_start, merged_end) = if first < last {
            (
                self.ranges[first].0.min(start),
                self.ranges[last - 1].1.max(end),
            )
        } else {
            (start, end)
        };
        self.ranges
            .splice(first..last, [(merged_start, merged_end)]);
        true
    }

    #[inline]
    fn overlaps(&self, start: usize, end: usize) -> bool {
        if self.ranges.is_empty() || start >= end {
            return false;
        }
        let idx = self.ranges.partition_point(|&(_, r_end)| r_end <= start);
        self.ranges
            .get(idx)
            .is_some_and(|&(r_start, _)| r_start < end)
    }

    #[inline]
    fn next_covered_at_or_after(&self, offset: usize) -> Option<usize> {
        let idx = self.ranges.partition_point(|&(_, r_end)| r_end <= offset);
        self.ranges
            .get(idx)
            .map(|&(r_start, _)| r_start.max(offset))
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline]
    fn non_code_window(&self, offset: usize, segment_len: usize) -> Option<(usize, usize)> {
        if offset >= segment_len {
            return None;
        }
        let idx = self.ranges.partition_point(|&(_, r_end)| r_end <= offset);
        let safe_end = match self.ranges.get(idx) {
            Some(&(r_start, _)) if r_start <= offset => return None,
            Some(&(r_start, _)) => r_start.min(segment_len),
            None => segment_len,
        };
        let safe_start = idx.checked_sub(1).map_or(0, |prev| self.ranges[prev].1);
        Some((safe_start, safe_end))
    }
}

struct Segment<'a> {
    base: u32,
    storage: SegmentStorage<'a>,
    backing: Backing,
    code: CodeCoverage,
    /// Used only for `DirectMut` / `SmallOwned` segments.
    dirty_start: usize,
    dirty_end: usize,
}
impl Segment<'_> {
    #[inline(always)]
    fn contains(&self, address: u32, length: usize) -> Option<usize> {
        let offset = address.checked_sub(self.base)? as usize;
        let len = self.storage.len();
        (offset <= len && length <= len - offset).then_some(offset)
    }
    #[inline(always)]
    fn mark_direct_dirty(&mut self, offset: usize, length: usize) {
        self.dirty_start = self.dirty_start.min(offset);
        self.dirty_end = self.dirty_end.max(offset + length);
    }
    #[inline(always)]
    fn mark_dirty_in_writable_page(&mut self, offset: usize, length: usize) {
        match &mut self.storage {
            SegmentStorage::DirectMut(_) | SegmentStorage::DenseOwned(_) => {
                self.mark_direct_dirty(offset, length);
            }
            SegmentStorage::Paged { shadows, .. } => {
                let page = CowPageIndex::from_offset(offset);
                let in_page = offset & (COW_PAGE_SIZE - 1);
                if let Some(shadow) = shadows.get_mut(&page) {
                    shadow.mark_dirty(in_page, length);
                }
            }
        }
    }
    #[inline(always)]
    fn direct_jit_writable(&self) -> bool {
        match self.backing {
            Backing::Stack => true,
            Backing::Vm => self.dirty_start == 0 && self.dirty_end == self.storage.len(),
            Backing::Flags => false,
        }
    }
}

/// Compact 16-byte direct-mapped software TLB entry shared by interpreter and JIT.
///
/// Layout invariant (verified at compile time on 64-bit JIT targets):
/// - offset 0: `page_base` (`page << 12`, or `u32::MAX` when empty)
/// - offset 4: `read_limit` (`0..=4096`: max valid `(addr - page_base) + width` for reads)
/// - offset 6: `write_limit` (`<= read_limit` when writable without dirty-tracking, else `0`)
/// - offset 8: `page_host_ptr` (live pointer to byte 0 of `page_base`, valid for `read_limit` bytes)
///
/// Safety invariant: whenever `read_limit > 0`, `page_base` is a 4096-aligned guest address with
/// `u64::from(page_base) + u64::from(read_limit) <= 2^32`, and `page_host_ptr` points to byte 0 of
/// `page_base` inside `segments[meta.seg_index]` (either its read-only backing or a pinned
/// `Box<[u8; COW_PAGE_SIZE]>` shadow page) with at least `read_limit` live bytes.
/// Any clean->shadowed transition or `code.mark` invalidates all TLB entries for that segment.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct TlbEntry {
    pub page_base: u32,
    pub read_limit: u16,
    pub write_limit: u16,
    pub page_host_ptr: *mut u8,
}
impl TlbEntry {
    const EMPTY: Self = Self {
        page_base: INVALID_PAGE_BASE,
        read_limit: 0,
        write_limit: 0,
        page_host_ptr: std::ptr::null_mut(),
    };
}
#[derive(Clone, Copy)]
struct TlbMeta {
    seg_index: u32,
    seg_page_offset: u32,
    fast_writable: bool,
}
impl TlbMeta {
    const EMPTY: Self = Self {
        seg_index: 0,
        seg_page_offset: 0,
        fast_writable: false,
    };
}
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(super) type JitTlbEntry = TlbEntry;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const _: () = assert!(std::mem::size_of::<TlbEntry>() == 16);

/// Contiguous segment/page direct cache entry indexed by guest base register in JIT.
///
/// Layout invariant (16 bytes):
/// - offset 0: `guest_base` (window start address)
/// - offset 4: `fast_limit` (`limit - 15` when `limit >= 16`, else `0`: any `offset < fast_limit`
///   satisfies `offset + 16 <= limit`, guaranteeing 16 live contiguous bytes from `host_ptr + offset`,
///   covering all widths `1..=16`)
/// - offset 8: `host_ptr` (live pointer to byte 0 of `guest_base`)
///
/// Safety invariant: whenever `fast_limit > 0`, `u64::from(guest_base) + u64::from(fast_limit) + 15 <= 2^32`,
/// `[guest_base, guest_base + fast_limit + 15)` is disjoint from the flag bank, and `host_ptr` remains
/// valid until `Memory::storage_epoch` increments.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct SegCacheEntry {
    pub guest_base: u32,
    pub fast_limit: u32,
    pub host_ptr: *mut u8,
}
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl SegCacheEntry {
    pub const EMPTY: Self = Self {
        guest_base: 0,
        fast_limit: 0,
        host_ptr: std::ptr::null_mut(),
    };
}
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const _: () = assert!(std::mem::size_of::<SegCacheEntry>() == 16);

/// Reusable per-VM scratch buffers for native x86 execution, eliminating per-call
/// heap allocations for the private 64 KiB stack, flags view, TLB, and 4 KiB CoW pages.
pub(in super::super) struct MemoryScratch {
    stack: Box<[u8; STACK_SIZE]>,
    flags: Vec<u8>,
    tlb: Box<[TlbEntry; TLB_SIZE]>,
    tlb_meta: Box<[TlbMeta; TLB_SIZE]>,
    page_pool: Vec<Box<[u8; COW_PAGE_SIZE]>>,
}
impl Default for MemoryScratch {
    fn default() -> Self {
        Self {
            stack: Box::new([0u8; STACK_SIZE]),
            flags: Vec::with_capacity(CELLS * 4),
            tlb: Box::new([TlbEntry::EMPTY; TLB_SIZE]),
            tlb_meta: Box::new([TlbMeta::EMPTY; TLB_SIZE]),
            page_pool: Vec::new(),
        }
    }
}

#[derive(Clone, Copy)]
enum DirtyPolicy {
    ExactRange,
    /// Promote only the touched 4 KiB page (or `<= 4 KiB` small bank) for fast JIT writes.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    PromotePageForJit,
}

#[inline(always)]
fn tlb_index(page: u32) -> usize {
    ((page ^ (page >> TLB_BITS)) & ((TLB_SIZE as u32) - 1)) as usize
}

#[inline(always)]
fn alloc_page_buf(pool: &mut Vec<Box<[u8; COW_PAGE_SIZE]>>) -> Box<[u8; COW_PAGE_SIZE]> {
    pool.pop().unwrap_or_else(|| Box::new([0u8; COW_PAGE_SIZE]))
}

#[inline(always)]
fn recycle_page_buf(pool: &mut Vec<Box<[u8; COW_PAGE_SIZE]>>, buf: Box<[u8; COW_PAGE_SIZE]>) {
    if pool.len() < PAGE_POOL_CAP {
        pool.push(buf);
    }
}

/// Page-granular copy-on-write snapshot preserving aliasing and bounding copy cost
/// to $O(\text{touched 4 KiB pages})$ regardless of segment size.
/// VM writes commit only after RET succeeds.
pub(super) struct Memory<'a> {
    vm: &'a BinaryVm,
    segments: Vec<Segment<'a>>,
    tlb: &'a mut [TlbEntry; TLB_SIZE],
    tlb_meta: &'a mut [TlbMeta; TLB_SIZE],
    page_pool: &'a mut Vec<Box<[u8; COW_PAGE_SIZE]>>,
    mapped: usize,
    pub code_revision: u64,
    pub cow_bytes_copied: u64,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub storage_epoch: u64,
}
impl Drop for Memory<'_> {
    fn drop(&mut self) {
        for segment in self.segments.drain(..) {
            if let SegmentStorage::Paged { shadows, .. } = segment.storage {
                for (_, shadow) in shadows {
                    recycle_page_buf(self.page_pool, shadow.data);
                }
            }
        }
    }
}
impl<'a> Memory<'a> {
    pub fn new(vm: &'a BinaryVm, scratch: &'a mut MemoryScratch) -> Self {
        let MemoryScratch {
            stack,
            flags,
            tlb,
            tlb_meta,
            page_pool,
        } = scratch;
        stack.fill(0);
        flags.clear();
        flags.reserve(CELLS * 4);
        for &value in &vm.banks[&6] {
            flags.extend_from_slice(&value.to_le_bytes());
        }
        tlb.fill(TlbEntry::EMPTY);
        tlb_meta.fill(TlbMeta::EMPTY);

        Self {
            vm,
            segments: vec![
                Segment {
                    base: STACK_BASE,
                    storage: SegmentStorage::DirectMut(&mut stack[..]),
                    backing: Backing::Stack,
                    code: CodeCoverage::default(),
                    dirty_start: usize::MAX,
                    dirty_end: 0,
                },
                Segment {
                    base: FLAGS_BASE,
                    storage: SegmentStorage::DirectMut(&mut flags[..]),
                    backing: Backing::Flags,
                    code: CodeCoverage::default(),
                    dirty_start: usize::MAX,
                    dirty_end: 0,
                },
            ],
            tlb,
            tlb_meta,
            page_pool,
            mapped: STACK_SIZE + CELLS * 4,
            code_revision: 0,
            cow_bytes_copied: 0,
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            storage_epoch: 0,
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub fn lookup_seg_for_jit(&mut self, address: u32, for_write: bool) -> Option<SegCacheEntry> {
        if !matches!(self.flag_offset(address, 1), Ok(None)) {
            return None;
        }
        let idx = self
            .segments
            .iter()
            .position(|segment| segment.contains(address, 1).is_some())?;
        let segment = &mut self.segments[idx];
        if !matches!(segment.backing, Backing::Vm | Backing::Stack) {
            return None;
        }
        let seg_len = segment.storage.len();
        let offset = (address - segment.base) as usize;
        let direct_writable = segment.direct_jit_writable();

        let (window_start, window_end, host_ptr) = match &mut segment.storage {
            SegmentStorage::DirectMut(bytes) => {
                let (win_start, win_end) = if for_write {
                    if !matches!(segment.backing, Backing::Stack) {
                        return None;
                    }
                    segment.code.non_code_window(offset, seg_len)?
                } else {
                    (0, seg_len)
                };
                // SAFETY: `win_start < win_end <= bytes.len()`.
                let ptr = unsafe { bytes.as_mut_ptr().add(win_start) };
                (win_start, win_end, ptr)
            }
            SegmentStorage::DenseOwned(bytes) => {
                let (win_start, win_end) = if for_write {
                    if !direct_writable {
                        return None;
                    }
                    segment.code.non_code_window(offset, seg_len)?
                } else {
                    (0, seg_len)
                };
                // SAFETY: `win_start < win_end <= bytes.len()`.
                let ptr = unsafe { bytes.as_mut_ptr().add(win_start) };
                (win_start, win_end, ptr)
            }
            SegmentStorage::Paged { backing, shadows } => {
                let page = CowPageIndex::from_offset(offset);
                let page_start = page.start_offset();
                let page_end = page.end_offset(seg_len);
                if for_write {
                    let shadow = shadows.get_mut(&page)?;
                    if !shadow.is_full_dirty() {
                        return None;
                    }
                    let (nc_start, nc_end) = segment.code.non_code_window(offset, seg_len)?;
                    let win_start = page_start.max(nc_start);
                    let win_end = page_end.min(nc_end);
                    if win_start >= win_end {
                        return None;
                    }
                    // SAFETY: `win_start - page_start < shadow.len <= COW_PAGE_SIZE`.
                    let ptr = unsafe { shadow.data.as_mut_ptr().add(win_start - page_start) };
                    (win_start, win_end, ptr)
                } else if let Some(shadow) = shadows.get_mut(&page) {
                    (page_start, page_end, shadow.data.as_mut_ptr())
                } else if shadows.is_empty() {
                    // Whole-segment fast read when segment has zero dirty pages.
                    (0, seg_len, backing.as_raw_ptr())
                } else {
                    // Maximal contiguous clean run around `page`.
                    let clean_start = shadows
                        .range(..page)
                        .next_back()
                        .map_or(0, |(&prev, _)| (prev.0 as usize + 1) << PAGE_SHIFT);
                    let clean_end = shadows
                        .range(page..)
                        .next()
                        .map_or(seg_len, |(&next, _)| next.start_offset().min(seg_len));
                    if clean_start >= clean_end {
                        return None;
                    }
                    // SAFETY: `clean_start < clean_end <= backing.len()`.
                    let ptr = unsafe { backing.as_raw_ptr().add(clean_start) };
                    (clean_start, clean_end, ptr)
                }
            }
        };

        let guest_base = segment
            .base
            .checked_add(u32::try_from(window_start).ok()?)?;
        let limit = u32::try_from(window_end - window_start).ok()?;
        let fast_limit = if limit >= 16 { limit - 15 } else { 0 };
        let seg_start = u64::from(guest_base);
        let seg_end = seg_start + u64::from(limit);
        let flag_start = u64::from(bank_base(6));
        let flag_end = flag_start + (CELLS as u64);
        if fast_limit == 0
            || seg_end > (1u64 << 32)
            || (seg_start < flag_end && flag_start < seg_end)
        {
            return None;
        }
        Some(SegCacheEntry {
            guest_base,
            fast_limit,
            host_ptr,
        })
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    pub fn jit_tlb_ptr(&mut self) -> *mut JitTlbEntry {
        self.tlb.as_mut_ptr()
    }

    /// Raw pointer to the private 64 KiB stack buffer (`segments[0]`).
    /// Invariant: `segments[0]` is always `DirectMut(STACK_SIZE)`, non-executable, and never moves.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    pub fn stack_ptr(&mut self) -> *mut u8 {
        self.segments[0]
            .storage
            .direct_mut_ptr()
            .expect("stack segment must be DirectMut")
    }

    #[inline(always)]
    fn insert_tlb(&mut self, address: u32, segment_id: SegmentId) {
        let segment = &mut self.segments[segment_id.0];
        let page = address >> PAGE_SHIFT;
        let page_start = page << PAGE_SHIFT;
        if page_start < segment.base {
            return;
        }
        let seg_page_offset = (page_start - segment.base) as usize;
        let seg_len = segment.storage.len();
        if seg_page_offset >= seg_len {
            return;
        }

        let cow_page = CowPageIndex::from_offset(seg_page_offset);
        let chunk_end = cow_page.end_offset(seg_len);
        let avail = chunk_end - seg_page_offset;
        let read_limit = avail.min(COW_PAGE_SIZE) as u16;
        let non_code_prefix = segment
            .code
            .next_covered_at_or_after(seg_page_offset)
            .map_or(avail, |code_start| code_start - seg_page_offset);
        let direct_writable = segment.direct_jit_writable();

        let (page_host_ptr, is_owned_page, jit_writable) = match &mut segment.storage {
            SegmentStorage::DirectMut(bytes) => {
                // SAFETY: `seg_page_offset < bytes.len()`.
                let ptr = unsafe { bytes.as_mut_ptr().add(seg_page_offset) };
                (ptr, true, direct_writable)
            }
            SegmentStorage::DenseOwned(bytes) => {
                // SAFETY: `seg_page_offset < bytes.len()`.
                let ptr = unsafe { bytes.as_mut_ptr().add(seg_page_offset) };
                (ptr, true, direct_writable)
            }
            SegmentStorage::Paged { backing, shadows } => match shadows.get_mut(&cow_page) {
                Some(shadow) => {
                    let in_chunk = seg_page_offset & (COW_PAGE_SIZE - 1);
                    // SAFETY: `in_chunk < shadow.len`.
                    let ptr = unsafe { shadow.data.as_mut_ptr().add(in_chunk) };
                    (ptr, true, shadow.is_full_dirty())
                }
                None => {
                    // SAFETY: `seg_page_offset < backing.len()`.
                    let ptr = unsafe { backing.as_raw_ptr().add(seg_page_offset) };
                    (ptr, false, false)
                }
            },
        };

        let write_limit = if jit_writable {
            non_code_prefix.min(usize::from(read_limit)) as u16
        } else {
            0
        };
        let fast_writable = is_owned_page && non_code_prefix >= usize::from(read_limit);

        let idx = tlb_index(page);
        self.tlb[idx] = TlbEntry {
            page_base: page_start,
            read_limit,
            write_limit,
            page_host_ptr,
        };
        self.tlb_meta[idx] = TlbMeta {
            seg_index: segment_id.0 as u32,
            seg_page_offset: seg_page_offset as u32,
            fast_writable,
        };
    }

    fn invalidate_tlb_for(&mut self, segment_id: SegmentId) {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            self.storage_epoch = self.storage_epoch.wrapping_add(1);
        }
        let target = segment_id.0 as u32;
        for (entry, meta) in self.tlb.iter_mut().zip(self.tlb_meta.iter_mut()) {
            if entry.page_base != INVALID_PAGE_BASE && meta.seg_index == target {
                *entry = TlbEntry::EMPTY;
                *meta = TlbMeta::EMPTY;
            }
        }
    }

    /// Ensure `cow_page` in a `Paged` segment has a materialized `ShadowPage`.
    /// When `skip_cow_copy` is true (full-page overwrite), skips copying old bytes from backing.
    /// Returns `true` if the page transitioned from clean to shadowed.
    fn write_paged_range(
        &mut self,
        segment_id: SegmentId,
        offset: usize,
        src_bytes: &[u8],
        policy: DirtyPolicy,
        touches_code: bool,
    ) {
        let mut transitioned = false;
        let mut pos = 0usize;
        while pos < src_bytes.len() {
            let cur = offset + pos;
            let page = CowPageIndex::from_offset(cur);
            let in_page = cur & (COW_PAGE_SIZE - 1);
            let seg_len = self.segments[segment_id.0].storage.len();
            let page_start = page.start_offset();
            let page_end = page.end_offset(seg_len);
            let page_len = page_end - page_start;
            let take = (page_len - in_page).min(src_bytes.len() - pos);
            let overwrites_full_page = in_page == 0 && take == page_len;

            let segment = &mut self.segments[segment_id.0];
            match &mut segment.storage {
                SegmentStorage::DirectMut(bytes) => {
                    bytes[cur..cur + take].copy_from_slice(&src_bytes[pos..pos + take]);
                    segment.mark_direct_dirty(cur, take);
                }
                SegmentStorage::DenseOwned(bytes) => {
                    bytes[cur..cur + take].copy_from_slice(&src_bytes[pos..pos + take]);
                    if touches_code {
                        segment.mark_direct_dirty(cur, take);
                    } else {
                        match policy {
                            DirtyPolicy::ExactRange => segment.mark_direct_dirty(cur, take),
                            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                            DirtyPolicy::PromotePageForJit => {
                                let len = bytes.len();
                                segment.mark_direct_dirty(0, len);
                            }
                        }
                    }
                }
                SegmentStorage::Paged { backing, shadows } => {
                    let is_new = !shadows.contains_key(&page);
                    if is_new {
                        let mut buf = alloc_page_buf(self.page_pool);
                        if !overwrites_full_page {
                            buf[..page_len]
                                .copy_from_slice(&backing.as_slice()[page_start..page_end]);
                            self.cow_bytes_copied += page_len as u64;
                        }
                        shadows.insert(
                            page,
                            ShadowPage {
                                data: buf,
                                len: page_len as u16,
                                dirty_start: u16::MAX,
                                dirty_end: 0,
                            },
                        );
                        transitioned = true;
                    }
                    let shadow = shadows.get_mut(&page).expect("shadow page inserted");
                    shadow.slice_mut()[in_page..in_page + take]
                        .copy_from_slice(&src_bytes[pos..pos + take]);
                    if touches_code {
                        shadow.mark_dirty(in_page, take);
                    } else {
                        match policy {
                            DirtyPolicy::ExactRange => shadow.mark_dirty(in_page, take),
                            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                            DirtyPolicy::PromotePageForJit => shadow.mark_full_dirty(),
                        }
                    }
                    let total_pages = seg_len.div_ceil(COW_PAGE_SIZE);
                    let should_consolidate = shadows.len() >= DENSE_PROMOTE_MIN_PAGES
                        && shadows.len() * 2 >= total_pages;
                    if should_consolidate {
                        let mut dense = backing.as_slice().to_vec();
                        let mut shadowed_bytes = 0usize;
                        let mut dirty_min = usize::MAX;
                        let mut dirty_max = 0usize;
                        let old_shadows = std::mem::take(shadows);
                        for (p_idx, sh) in old_shadows {
                            let p_start = p_idx.start_offset();
                            let p_len = usize::from(sh.len);
                            dense[p_start..p_start + p_len].copy_from_slice(&sh.data[..p_len]);
                            shadowed_bytes += p_len;
                            if sh.dirty_start < sh.dirty_end {
                                dirty_min = dirty_min.min(p_start + usize::from(sh.dirty_start));
                                dirty_max = dirty_max.max(p_start + usize::from(sh.dirty_end));
                            }
                            recycle_page_buf(self.page_pool, sh.data);
                        }
                        self.cow_bytes_copied += seg_len.saturating_sub(shadowed_bytes) as u64;
                        segment.storage = SegmentStorage::DenseOwned(dense);
                        match policy {
                            DirtyPolicy::ExactRange => {
                                if dirty_min < dirty_max {
                                    segment.mark_direct_dirty(dirty_min, dirty_max - dirty_min);
                                }
                            }
                            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                            DirtyPolicy::PromotePageForJit => {
                                segment.mark_direct_dirty(0, seg_len);
                            }
                        }
                        transitioned = true;
                    }
                }
            }
            pos += take;
        }
        if transitioned {
            self.invalidate_tlb_for(segment_id);
        }
    }

    fn locate_slow(&mut self, address: u32, length: usize) -> Result<(SegmentId, usize)> {
        if let Some((index, offset)) = self
            .segments
            .iter()
            .enumerate()
            .find_map(|(index, segment)| segment.contains(address, length).map(|off| (index, off)))
        {
            let id = SegmentId(index);
            self.insert_tlb(address, id);
            return Ok((id, offset));
        }

        let (base, storage) = match self.vm.memory_range(address, length)? {
            MemoryRange::Script(range) => (
                address - range.start as u32,
                SegmentStorage::paged(ReadOnlyBacking::Borrowed(&self.vm.data)),
            ),
            MemoryRange::Scenario(base, _) => (
                base,
                SegmentStorage::paged(ReadOnlyBacking::Borrowed(&self.vm.scenarios[&base].data)),
            ),
            MemoryRange::Heap(base, _) => (
                base,
                SegmentStorage::paged(ReadOnlyBacking::Borrowed(&self.vm.allocations[&base])),
            ),
            MemoryRange::Shared(base, _) => (
                base,
                SegmentStorage::paged(ReadOnlyBacking::Shared(
                    self.vm.shared_regions[&base].borrow(),
                )),
            ),
            MemoryRange::Bank(bank, range) => {
                let base = address - range.start as u32;
                let size = CELLS * if bank == 6 { 1 } else { 4 };
                self.cow_bytes_copied += size as u64;
                (
                    base,
                    SegmentStorage::small_bank(self.vm.memory_read(base, size)?),
                )
            }
            MemoryRange::TaskBank(_, _, range) => {
                let base = address - range.start as u32;
                let size = CELLS * 4;
                self.cow_bytes_copied += size as u64;
                (
                    base,
                    SegmentStorage::small_bank(self.vm.memory_read(base, size)?),
                )
            }
        };
        let size = storage.len();
        ensure!(
            self.mapped
                .checked_add(size)
                .is_some_and(|total| total <= MAPPED_LIMIT),
            "native x86 mapped memory exceeds 256 MiB"
        );
        ensure!(
            u64::from(base) + size as u64 <= u64::from(STACK_BASE),
            "native x86 region overlaps private stack"
        );
        self.mapped += size;
        let id = SegmentId(self.segments.len());
        self.segments.push(Segment {
            base,
            storage,
            backing: Backing::Vm,
            code: CodeCoverage::default(),
            dirty_start: usize::MAX,
            dirty_end: 0,
        });
        self.insert_tlb(address, id);
        Ok((id, (address - base) as usize))
    }

    #[inline(always)]
    fn read_fixed<const N: usize>(&mut self, address: u32, width: Width) -> Result<[u8; N]> {
        let page = address >> PAGE_SHIFT;
        let entry = self.tlb[tlb_index(page)];
        let page_off = u64::from(address.wrapping_sub(entry.page_base));
        if page_off + (N as u64) <= u64::from(entry.read_limit) {
            let mut bytes = [0u8; N];
            // SAFETY: `TlbEntry` invariant guarantees `page_host_ptr` has `read_limit` live bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    entry.page_host_ptr.add(page_off as usize),
                    bytes.as_mut_ptr(),
                    N,
                );
            }
            return Ok(bytes);
        }
        let value = self.read_slow(address, width)?;
        let raw = value.to_le_bytes();
        let mut bytes = [0u8; N];
        bytes.copy_from_slice(&raw[..N]);
        Ok(bytes)
    }

    #[inline(always)]
    pub fn read_u8(&mut self, address: u32) -> Result<u8> {
        self.read_fixed::<1>(address, Width::Byte).map(|b| b[0])
    }

    #[inline(always)]
    pub fn read_u16(&mut self, address: u32) -> Result<u16> {
        self.read_fixed::<2>(address, Width::Word)
            .map(u16::from_le_bytes)
    }

    #[inline(always)]
    pub fn read_u32(&mut self, address: u32) -> Result<u32> {
        self.read_fixed::<4>(address, Width::Dword)
            .map(u32::from_le_bytes)
    }

    #[inline(always)]
    pub fn read_u64(&mut self, address: u32) -> Result<u64> {
        self.read_fixed::<8>(address, Width::Qword)
            .map(u64::from_le_bytes)
    }

    #[inline(always)]
    pub fn read_u128(&mut self, address: u32) -> Result<u128> {
        let page = address >> PAGE_SHIFT;
        let entry = self.tlb[tlb_index(page)];
        let page_off = u64::from(address.wrapping_sub(entry.page_base));
        if page_off + 16 <= u64::from(entry.read_limit) {
            let mut bytes = [0u8; 16];
            // SAFETY: `TlbEntry` invariant guarantees `page_host_ptr` has `read_limit` live bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    entry.page_host_ptr.add(page_off as usize),
                    bytes.as_mut_ptr(),
                    16,
                );
            }
            return Ok(u128::from_le_bytes(bytes));
        }
        let hi_addr = address
            .checked_add(8)
            .context("native x86 128-bit memory address overflow")?;
        let lo = self.read_u64(address)?;
        let hi = self.read_u64(hi_addr)?;
        Ok(u128::from(lo) | (u128::from(hi) << 64))
    }

    #[inline(always)]
    pub fn read(&mut self, address: u32, width: Width) -> Result<u64> {
        match width {
            Width::Byte => self.read_u8(address).map(u64::from),
            Width::Word => self.read_u16(address).map(u64::from),
            Width::Dword => self.read_u32(address).map(u64::from),
            Width::Qword => self.read_u64(address),
        }
    }

    #[cold]
    fn read_slow(&mut self, address: u32, width: Width) -> Result<u64> {
        let len = width.bytes();
        if let Some(offset) = self.flag_offset(address, len)? {
            let mut value = 0u64;
            for byte in 0..len {
                let dword = self.read_u32(FLAGS_BASE + ((offset + byte) * 4) as u32)?;
                value |= u64::from(dword & 255) << (byte * 8);
            }
            return Ok(value);
        }
        let (id, offset) = self.locate_slow(address, len)?;
        let mut buf = [0u8; 8];
        self.segments[id.0]
            .storage
            .copy_out(offset, &mut buf[..len]);
        Ok(match width {
            Width::Byte => u64::from(buf[0]),
            Width::Word => u64::from(u16::from_le_bytes([buf[0], buf[1]])),
            Width::Dword => u64::from(u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]])),
            Width::Qword => u64::from_le_bytes(buf),
        })
    }

    #[inline(always)]
    fn write_fixed<const N: usize>(
        &mut self,
        address: u32,
        width: Width,
        bytes: [u8; N],
        raw_value: u64,
    ) -> Result<()> {
        let page = address >> PAGE_SHIFT;
        let idx = tlb_index(page);
        let entry = self.tlb[idx];
        let meta = self.tlb_meta[idx];
        let page_off = u64::from(address.wrapping_sub(entry.page_base));
        if meta.fast_writable && page_off + (N as u64) <= u64::from(entry.read_limit) {
            let off = page_off as usize;
            // SAFETY: `meta.fast_writable` guarantees owned/shadowed non-executable storage
            // with mutable `page_host_ptr` valid for `read_limit` bytes inside a single page.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), entry.page_host_ptr.add(off), N);
            }
            if entry.write_limit == 0 {
                self.segments[meta.seg_index as usize]
                    .mark_dirty_in_writable_page(meta.seg_page_offset as usize + off, N);
            }
            return Ok(());
        }
        self.write_slow_inner(address, width, raw_value, DirtyPolicy::ExactRange)
    }

    #[inline(always)]
    pub fn write_u8(&mut self, address: u32, value: u8) -> Result<()> {
        self.write_fixed(address, Width::Byte, [value], u64::from(value))
    }

    #[inline(always)]
    pub fn write_u16(&mut self, address: u32, value: u16) -> Result<()> {
        self.write_fixed(address, Width::Word, value.to_le_bytes(), u64::from(value))
    }

    #[inline(always)]
    pub fn write_u32(&mut self, address: u32, value: u32) -> Result<()> {
        self.write_fixed(address, Width::Dword, value.to_le_bytes(), u64::from(value))
    }

    #[inline(always)]
    pub fn write_u64(&mut self, address: u32, value: u64) -> Result<()> {
        self.write_fixed(address, Width::Qword, value.to_le_bytes(), value)
    }

    #[inline(always)]
    pub fn write_u128(&mut self, address: u32, value: u128) -> Result<()> {
        let page = address >> PAGE_SHIFT;
        let idx = tlb_index(page);
        let entry = self.tlb[idx];
        let meta = self.tlb_meta[idx];
        let page_off = u64::from(address.wrapping_sub(entry.page_base));
        if meta.fast_writable && page_off + 16 <= u64::from(entry.read_limit) {
            let off = page_off as usize;
            let bytes = value.to_le_bytes();
            // SAFETY: `meta.fast_writable` guarantees owned/shadowed non-executable storage
            // with mutable `page_host_ptr` valid for `read_limit` bytes inside a single page.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), entry.page_host_ptr.add(off), 16);
            }
            if entry.write_limit == 0 {
                self.segments[meta.seg_index as usize]
                    .mark_dirty_in_writable_page(meta.seg_page_offset as usize + off, 16);
            }
            return Ok(());
        }
        let hi_addr = address
            .checked_add(8)
            .context("native x86 128-bit memory address overflow")?;
        self.write_u64(address, value as u64)?;
        self.write_u64(hi_addr, (value >> 64) as u64)
    }

    #[inline(always)]
    pub fn write(&mut self, address: u32, width: Width, value: u64) -> Result<()> {
        match width {
            Width::Byte => self.write_u8(address, value as u8),
            Width::Word => self.write_u16(address, value as u16),
            Width::Dword => self.write_u32(address, value as u32),
            Width::Qword => self.write_u64(address, value),
        }
    }

    #[cold]
    fn write_slow_inner(
        &mut self,
        address: u32,
        width: Width,
        value: u64,
        policy: DirtyPolicy,
    ) -> Result<()> {
        let len = width.bytes();
        if let Some(offset) = self.flag_offset(address, len)? {
            for byte in 0..len {
                self.write_u32(
                    FLAGS_BASE + ((offset + byte) * 4) as u32,
                    ((value >> (byte * 8)) & 255) as u32,
                )?;
            }
            return Ok(());
        }
        let (id, offset) = self.locate_slow(address, len)?;
        let touches_code = self.segments[id.0].code.overlaps(offset, offset + len);
        let raw = value.to_le_bytes();
        self.write_paged_range(id, offset, &raw[..len], policy, touches_code);
        if touches_code {
            self.code_revision = self.code_revision.wrapping_add(1);
        }
        self.insert_tlb(address, id);
        Ok(())
    }

    /// Slow-path write invoked from JIT code: promotes only the touched 4 KiB page
    /// to a full-dirty shadow page so subsequent writes on that page hit the fast path.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub fn write_for_jit(&mut self, address: u32, width: Width, value: u64) -> Result<()> {
        self.write_slow_inner(address, width, value, DirtyPolicy::PromotePageForJit)
    }

    /// Slow-path 128-bit write invoked from JIT code.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub fn write_u128_for_jit(&mut self, address: u32, value: u128) -> Result<()> {
        let hi_addr = address
            .checked_add(8)
            .context("native x86 128-bit memory address overflow")?;
        self.write_for_jit(address, Width::Qword, value as u64)?;
        self.write_for_jit(hi_addr, Width::Qword, (value >> 64) as u64)
    }

    /// Bulk forward copy for REP MOVS when both ranges lie in non-overlapping,
    /// non-flag, non-executable single segments. Returns `Ok(true)` if handled.
    pub fn try_bulk_copy(&mut self, src: u32, dst: u32, byte_len: usize) -> Result<bool> {
        if byte_len == 0 {
            return Ok(true);
        }
        if self.flag_offset(src, 1)?.is_some() || self.flag_offset(dst, 1)?.is_some() {
            return Ok(false);
        }
        let Ok((src_id, src_off)) = self.locate_slow(src, byte_len) else {
            return Ok(false);
        };
        let Ok((dst_id, dst_off)) = self.locate_slow(dst, byte_len) else {
            return Ok(false);
        };
        if self.segments[dst_id.0]
            .code
            .overlaps(dst_off, dst_off + byte_len)
        {
            return Ok(false);
        }
        if src_id == dst_id {
            let disjoint = dst_off + byte_len <= src_off || src_off + byte_len <= dst_off;
            if !disjoint {
                return Ok(false);
            }
        }
        let mut scratch = alloc_page_buf(self.page_pool);
        let mut copied = 0usize;
        while copied < byte_len {
            let chunk = (byte_len - copied).min(COW_PAGE_SIZE);
            self.segments[src_id.0]
                .storage
                .copy_out(src_off + copied, &mut scratch[..chunk]);
            self.write_paged_range(
                dst_id,
                dst_off + copied,
                &scratch[..chunk],
                DirtyPolicy::ExactRange,
                false,
            );
            copied += chunk;
        }
        recycle_page_buf(self.page_pool, scratch);
        self.insert_tlb(dst, dst_id);
        Ok(true)
    }

    /// Bulk forward fill for REP STOS when destination lies in a single
    /// non-flag, non-executable segment. Returns `Ok(true)` if handled.
    pub fn try_bulk_fill(
        &mut self,
        dst: u32,
        value: u32,
        width: Width,
        count: usize,
    ) -> Result<bool> {
        let Some(byte_len) = count.checked_mul(width.bytes()) else {
            return Ok(false);
        };
        if byte_len == 0 {
            return Ok(true);
        }
        if matches!(width, Width::Qword) {
            return Ok(false);
        }
        if self.flag_offset(dst, 1)?.is_some() {
            return Ok(false);
        }
        let Ok((dst_id, dst_off)) = self.locate_slow(dst, byte_len) else {
            return Ok(false);
        };
        if self.segments[dst_id.0]
            .code
            .overlaps(dst_off, dst_off + byte_len)
        {
            return Ok(false);
        }
        let mut pattern_buf = alloc_page_buf(self.page_pool);
        let fill_len = byte_len.min(COW_PAGE_SIZE);
        match width {
            Width::Byte => pattern_buf[..fill_len].fill(value as u8),
            Width::Word => {
                let pattern = (value as u16).to_le_bytes();
                for chunk in pattern_buf[..fill_len].as_chunks_mut::<2>().0 {
                    *chunk = pattern;
                }
            }
            Width::Dword => {
                let pattern = value.to_le_bytes();
                for chunk in pattern_buf[..fill_len].as_chunks_mut::<4>().0 {
                    *chunk = pattern;
                }
            }
            Width::Qword => unreachable!("qword rejected above"),
        }
        let mut filled = 0usize;
        while filled < byte_len {
            let chunk = (byte_len - filled).min(COW_PAGE_SIZE);
            self.write_paged_range(
                dst_id,
                dst_off + filled,
                &pattern_buf[..chunk],
                DirtyPolicy::ExactRange,
                false,
            );
            filled += chunk;
        }
        recycle_page_buf(self.page_pool, pattern_buf);
        self.insert_tlb(dst, dst_id);
        Ok(true)
    }

    pub fn instruction_bytes(&mut self, address: u32) -> Result<([u8; 15], usize)> {
        ensure!(
            self.flag_offset(address, 1)?.is_none(),
            "native x86 cannot execute flag storage"
        );
        let (id, offset) = self.locate_slow(address, 1)?;
        ensure!(
            matches!(self.segments[id.0].backing, Backing::Vm),
            "native x86 cannot execute stack or flag storage"
        );
        let avail = (self.segments[id.0].storage.len() - offset).min(15);
        let mut buf = [0u8; 15];
        self.segments[id.0]
            .storage
            .copy_out(offset, &mut buf[..avail]);
        Ok((buf, avail))
    }

    /// Record `[address, address + length)` as decoded executable code so any
    /// subsequent write overlapping these bytes triggers SMC invalidation.
    pub fn mark_executable(&mut self, address: u32, length: usize) -> Result<()> {
        if length == 0 {
            return Ok(());
        }
        ensure!(
            self.flag_offset(address, length)?.is_none(),
            "native x86 cannot execute flag storage"
        );
        let (id, offset) = self.locate_slow(address, length)?;
        ensure!(
            matches!(self.segments[id.0].backing, Backing::Vm),
            "native x86 cannot execute stack or flag storage"
        );
        if self.segments[id.0].code.mark(offset, offset + length) {
            self.invalidate_tlb_for(id);
        }
        Ok(())
    }

    /// Drop tracked executable code ranges after `CodeCache::clear()`.
    pub fn clear_executable(&mut self) {
        let mut cleared_ids = Vec::new();
        for (idx, segment) in self.segments.iter_mut().enumerate() {
            if !segment.code.is_empty() {
                segment.code.clear();
                cleared_ids.push(SegmentId(idx));
            }
        }
        for id in cleared_ids {
            self.invalidate_tlb_for(id);
        }
    }

    /// Verify that `expected` matches the current executable VM memory at `address`,
    /// marking the exact verified byte range as executable so SMC is tracked.
    pub fn verify_executable_bytes(&mut self, address: u32, expected: &[u8]) -> bool {
        if expected.is_empty() {
            return true;
        }
        let Ok(None) = self.flag_offset(address, expected.len()) else {
            return false;
        };
        let Ok((id, offset)) = self.locate_slow(address, expected.len()) else {
            return false;
        };
        if !matches!(self.segments[id.0].backing, Backing::Vm) {
            return false;
        }
        if !self.segments[id.0].storage.matches_bytes(offset, expected) {
            return false;
        }
        if self.segments[id.0]
            .code
            .mark(offset, offset + expected.len())
        {
            self.invalidate_tlb_for(id);
        }
        true
    }

    fn flag_offset(&self, address: u32, width: usize) -> Result<Option<usize>> {
        let offset = address.wrapping_sub(bank_base(6)) as usize;
        if offset < CELLS {
            ensure!(
                width <= CELLS - offset,
                "native x86 flag access exceeds bank bounds"
            );
            Ok(Some(offset))
        } else {
            Ok(None)
        }
    }

    /// Commit dirty pages/ranges into minimal coalesced `Write` entries, returning
    /// `(writes, total_commit_bytes)` and recycling shadow pages into `MemoryScratch`.
    pub fn finish(mut self) -> Result<(Vec<Write>, u64)> {
        let segments = std::mem::take(&mut self.segments);
        let mut writes = Vec::new();
        let mut commit_bytes = 0u64;

        for segment in segments {
            let Segment {
                base,
                storage,
                backing,
                dirty_start,
                dirty_end,
                ..
            } = segment;
            if matches!(backing, Backing::Stack) {
                // Stack is private to the native call.
            } else {
                match storage {
                    SegmentStorage::DirectMut(bytes) => {
                        if dirty_start < dirty_end && matches!(backing, Backing::Flags) {
                            let cells = dirty_start / 4..dirty_end.div_ceil(4);
                            let payload = bytes[cells.start * 4..cells.end * 4].to_vec();
                            commit_bytes += payload.len() as u64;
                            writes.push(Write::Flags(cells, payload));
                        }
                    }
                    SegmentStorage::DenseOwned(bytes) => {
                        if dirty_start < dirty_end {
                            let range = dirty_start..dirty_end;
                            let address = base
                                .checked_add(range.start as u32)
                                .context("native x86 write address overflow")?;
                            let memory_range = self.vm.memory_range(address, range.len())?;
                            let payload = if range.start == 0 && range.end == bytes.len() {
                                bytes
                            } else {
                                bytes[range].to_vec()
                            };
                            commit_bytes += payload.len() as u64;
                            writes.push(Write::Memory(memory_range, payload));
                        }
                    }
                    SegmentStorage::Paged { shadows, .. } => {
                        let mut pending: Option<(usize, Vec<u8>)> = None;
                        for (page_idx, shadow) in shadows {
                            let start = usize::from(shadow.dirty_start);
                            let end = usize::from(shadow.dirty_end);
                            if start < end {
                                let seg_start = page_idx.start_offset() + start;
                                let slice = &shadow.data[start..end];
                                let merged = match &mut pending {
                                    Some((run_start, run_bytes))
                                        if *run_start + run_bytes.len() == seg_start =>
                                    {
                                        run_bytes.extend_from_slice(slice);
                                        true
                                    }
                                    _ => false,
                                };
                                if !merged {
                                    if let Some((run_start, run_bytes)) = pending.take() {
                                        let address = base
                                            .checked_add(run_start as u32)
                                            .context("native x86 write address overflow")?;
                                        let memory_range =
                                            self.vm.memory_range(address, run_bytes.len())?;
                                        commit_bytes += run_bytes.len() as u64;
                                        writes.push(Write::Memory(memory_range, run_bytes));
                                    }
                                    pending = Some((seg_start, slice.to_vec()));
                                }
                            }
                            recycle_page_buf(self.page_pool, shadow.data);
                        }
                        if let Some((run_start, run_bytes)) = pending {
                            let address = base
                                .checked_add(run_start as u32)
                                .context("native x86 write address overflow")?;
                            let memory_range = self.vm.memory_range(address, run_bytes.len())?;
                            commit_bytes += run_bytes.len() as u64;
                            writes.push(Write::Memory(memory_range, run_bytes));
                        }
                    }
                }
            }
        }
        Ok((writes, commit_bytes))
    }
}
