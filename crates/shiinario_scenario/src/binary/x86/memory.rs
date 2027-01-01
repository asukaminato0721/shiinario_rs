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

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
/// Monotonic generation counter incremented whenever a segment's backing storage or
/// executable coverage changes, invalidating cached `SegCacheEntry` pointers.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct StorageEpoch(u64);
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl StorageEpoch {
    const INITIAL: Self = Self(0);

    #[inline(always)]
    fn advance(&mut self) {
        self.0 = self.0.wrapping_add(1);
    }
}
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const _: () = assert!(std::mem::size_of::<StorageEpoch>() == 8);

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
    storage_epoch: StorageEpoch,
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
            storage_epoch: StorageEpoch::INITIAL,
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    pub fn storage_epoch(&self) -> StorageEpoch {
        self.storage_epoch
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
            self.storage_epoch.advance();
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

    /// Verify structural, pointer-liveness, CoW, code-coverage, and software-TLB invariants.
    #[cfg(debug_assertions)]
    pub(super) fn assert_invariants(&self) {
        assert!(self.segments.len() >= 2, "stack and flags segments missing");
        let stack_seg = &self.segments[0];
        assert_eq!(stack_seg.base, STACK_BASE);
        assert!(matches!(stack_seg.backing, Backing::Stack));
        assert!(matches!(
            &stack_seg.storage,
            SegmentStorage::DirectMut(bytes) if bytes.len() == STACK_SIZE
        ));
        assert!(stack_seg.code.is_empty());

        let flags_seg = &self.segments[1];
        assert_eq!(flags_seg.base, FLAGS_BASE);
        assert!(matches!(flags_seg.backing, Backing::Flags));
        assert!(matches!(
            &flags_seg.storage,
            SegmentStorage::DirectMut(bytes) if bytes.len() == CELLS * 4
        ));
        assert!(flags_seg.code.is_empty());

        let mut total_mapped = 0usize;
        for (idx, seg) in self.segments.iter().enumerate() {
            let seg_len = seg.storage.len();
            total_mapped += seg_len;
            if idx >= 2 {
                assert!(matches!(seg.backing, Backing::Vm));
                assert!(
                    u64::from(seg.base) + seg_len as u64 <= u64::from(STACK_BASE),
                    "VM segment overlaps private stack"
                );
            }

            // CodeCoverage must be strictly sorted, disjoint, non-adjacent, and within segment.
            let mut prev_end: Option<usize> = None;
            for &(start, end) in &seg.code.ranges {
                assert!(start < end && end <= seg_len, "invalid code range");
                if let Some(prev) = prev_end {
                    assert!(prev < start, "code ranges not strictly disjoint/coalesced");
                }
                prev_end = Some(end);
            }

            match &seg.storage {
                SegmentStorage::DirectMut(_) | SegmentStorage::DenseOwned(_) => {
                    let untouched = seg.dirty_start == usize::MAX && seg.dirty_end == 0;
                    let valid_dirty = seg.dirty_start < seg.dirty_end && seg.dirty_end <= seg_len;
                    assert!(
                        untouched || valid_dirty,
                        "invalid dirty bounds {}..{} (len={seg_len})",
                        seg.dirty_start,
                        seg.dirty_end
                    );
                }
                SegmentStorage::Paged { backing, shadows } => {
                    let backing_len = backing.len();
                    let total_pages = backing_len.div_ceil(COW_PAGE_SIZE);
                    assert!(
                        !(shadows.len() >= DENSE_PROMOTE_MIN_PAGES
                            && shadows.len() * 2 >= total_pages),
                        "Paged segment exceeded sparse-to-dense promotion threshold"
                    );
                    for (&page, shadow) in shadows {
                        let page_start = page.start_offset();
                        let expected_len = page.end_offset(backing_len) - page_start;
                        assert!(page_start < backing_len, "shadow page past segment end");
                        assert!(shadow.len > 0 && usize::from(shadow.len) == expected_len);
                        let untouched = shadow.dirty_start == u16::MAX && shadow.dirty_end == 0;
                        let valid_dirty =
                            shadow.dirty_start < shadow.dirty_end && shadow.dirty_end <= shadow.len;
                        assert!(
                            untouched || valid_dirty,
                            "invalid shadow dirty bounds {}..{} (len={})",
                            shadow.dirty_start,
                            shadow.dirty_end,
                            shadow.len
                        );
                    }
                }
            }

            // Segments must be pairwise non-overlapping in guest address space.
            let seg_start = u64::from(seg.base);
            let seg_end = seg_start + seg_len as u64;
            for other in &self.segments[idx + 1..] {
                let other_start = u64::from(other.base);
                let other_end = other_start + other.storage.len() as u64;
                assert!(
                    seg_end <= other_start || other_end <= seg_start,
                    "overlapping segments [{seg_start:#x}, {seg_end:#x}) and [{other_start:#x}, {other_end:#x})"
                );
            }
        }
        assert_eq!(self.mapped, total_mapped);
        assert!(self.mapped <= MAPPED_LIMIT);

        // Software TLB entries must match live storage pointers and code/write invariants.
        for (slot, (entry, meta)) in self.tlb.iter().zip(self.tlb_meta.iter()).enumerate() {
            if entry.page_base == INVALID_PAGE_BASE {
                assert_eq!(entry.read_limit, 0);
                assert_eq!(entry.write_limit, 0);
                assert!(entry.page_host_ptr.is_null());
                assert!(!meta.fast_writable);
            } else {
                assert_eq!(entry.page_base & ((COW_PAGE_SIZE as u32) - 1), 0);
                assert_eq!(tlb_index(entry.page_base >> PAGE_SHIFT), slot);
                assert!(entry.read_limit > 0 && usize::from(entry.read_limit) <= COW_PAGE_SIZE);
                assert!(u64::from(entry.page_base) + u64::from(entry.read_limit) <= (1u64 << 32));
                assert!(entry.write_limit <= entry.read_limit);

                let seg = &self.segments[meta.seg_index as usize];
                assert!(entry.page_base >= seg.base);
                assert_eq!(meta.seg_page_offset, entry.page_base - seg.base);
                let seg_off = meta.seg_page_offset as usize;
                let seg_len = seg.storage.len();
                assert!(seg_off < seg_len);

                let cow_page = CowPageIndex::from_offset(seg_off);
                let avail = cow_page.end_offset(seg_len) - seg_off;
                assert_eq!(usize::from(entry.read_limit), avail.min(COW_PAGE_SIZE));

                let (expected_ptr, expected_owned, expected_jit_writable) = match &seg.storage {
                    SegmentStorage::DirectMut(bytes) => (
                        bytes.as_ptr().wrapping_add(seg_off),
                        true,
                        seg.direct_jit_writable(),
                    ),
                    SegmentStorage::DenseOwned(bytes) => (
                        bytes.as_ptr().wrapping_add(seg_off),
                        true,
                        seg.direct_jit_writable(),
                    ),
                    SegmentStorage::Paged { backing, shadows } => match shadows.get(&cow_page) {
                        Some(shadow) => (
                            shadow
                                .data
                                .as_ptr()
                                .wrapping_add(seg_off & (COW_PAGE_SIZE - 1)),
                            true,
                            shadow.is_full_dirty(),
                        ),
                        None => (
                            backing.as_slice().as_ptr().wrapping_add(seg_off),
                            false,
                            false,
                        ),
                    },
                };
                assert_eq!(
                    entry.page_host_ptr as *const u8, expected_ptr,
                    "stale TLB host pointer for page {:#x}",
                    entry.page_base
                );

                let non_code_prefix = seg
                    .code
                    .next_covered_at_or_after(seg_off)
                    .map_or(avail, |code_start| code_start - seg_off);
                let max_write_limit = if expected_jit_writable {
                    non_code_prefix.min(usize::from(entry.read_limit)) as u16
                } else {
                    0
                };
                assert!(
                    entry.write_limit <= max_write_limit,
                    "TLB write_limit {} exceeds safe limit {}",
                    entry.write_limit,
                    max_write_limit
                );
                if meta.fast_writable {
                    assert!(expected_owned);
                    assert!(non_code_prefix >= usize::from(entry.read_limit));
                }
            }
        }
    }

    /// Verify that a cached JIT `SegCacheEntry` still points to live, up-to-date memory
    /// and obeys flag-bank disjointness and write/code-coverage safety.
    #[cfg(all(debug_assertions, any(target_arch = "x86_64", target_arch = "aarch64")))]
    pub(super) fn assert_seg_cache_entry_valid(&self, entry: SegCacheEntry, for_write: bool) {
        if entry.fast_limit == 0 {
            assert!(entry.host_ptr.is_null());
        } else {
            let limit = u64::from(entry.fast_limit) + 15;
            let seg_start = u64::from(entry.guest_base);
            let seg_end = seg_start + limit;
            assert!(
                seg_end <= (1u64 << 32),
                "SegCacheEntry overflows 32-bit space"
            );

            let flag_start = u64::from(bank_base(6));
            let flag_end = flag_start + (CELLS as u64);
            assert!(
                !(seg_start < flag_end && flag_start < seg_end),
                "SegCacheEntry overlaps flag bank"
            );

            let seg = self
                .segments
                .iter()
                .find(|s| s.contains(entry.guest_base, limit as usize).is_some())
                .expect("SegCacheEntry must belong to a live segment");
            assert!(matches!(seg.backing, Backing::Vm | Backing::Stack));

            let win_start = (entry.guest_base - seg.base) as usize;
            let win_end = win_start + limit as usize;
            if for_write {
                assert!(
                    !seg.code.overlaps(win_start, win_end),
                    "writable SegCacheEntry overlaps executable code"
                );
            }

            let actual_ptr = entry.host_ptr as *const u8;
            match &seg.storage {
                SegmentStorage::DirectMut(bytes) => {
                    if for_write {
                        assert!(matches!(seg.backing, Backing::Stack));
                    }
                    assert_eq!(actual_ptr, bytes.as_ptr().wrapping_add(win_start));
                }
                SegmentStorage::DenseOwned(bytes) => {
                    if for_write {
                        assert!(seg.direct_jit_writable());
                    }
                    assert_eq!(actual_ptr, bytes.as_ptr().wrapping_add(win_start));
                }
                SegmentStorage::Paged { backing, shadows } => {
                    let first_page = CowPageIndex::from_offset(win_start);
                    let last_page = CowPageIndex::from_offset(win_end - 1);
                    if for_write {
                        assert_eq!(
                            first_page, last_page,
                            "writable paged window must stay in one page"
                        );
                        let shadow = shadows
                            .get(&first_page)
                            .expect("writable paged SegCacheEntry must point to a shadow page");
                        assert!(shadow.is_full_dirty());
                        assert_eq!(
                            actual_ptr,
                            shadow
                                .data
                                .as_ptr()
                                .wrapping_add(win_start - first_page.start_offset())
                        );
                    } else if let Some(shadow) = shadows.get(&first_page) {
                        assert_eq!(
                            first_page, last_page,
                            "shadowed read window must stay in one page"
                        );
                        assert_eq!(
                            actual_ptr,
                            shadow
                                .data
                                .as_ptr()
                                .wrapping_add(win_start - first_page.start_offset())
                        );
                    } else {
                        let any_shadow = shadows.range(first_page..=last_page).next().is_some();
                        assert!(
                            !any_shadow,
                            "clean read SegCacheEntry spans a newly shadowed page"
                        );
                        assert_eq!(
                            actual_ptr,
                            backing.as_slice().as_ptr().wrapping_add(win_start)
                        );
                    }
                }
            }
        }
    }

    /// Commit dirty pages/ranges into minimal coalesced `Write` entries, returning
    /// `(writes, total_commit_bytes)` and recycling shadow pages into `MemoryScratch`.
    pub fn finish(mut self) -> Result<(Vec<Write>, u64)> {
        #[cfg(debug_assertions)]
        self.assert_invariants();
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    struct XorShift64(u64);
    impl XorShift64 {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn range(&mut self, upper: usize) -> usize {
            (self.next() as usize) % upper
        }
    }

    struct OracleRegion {
        base: u32,
        bytes: Vec<u8>,
        executable_allowed: bool,
    }
    impl OracleRegion {
        fn end(&self) -> u64 {
            u64::from(self.base) + self.bytes.len() as u64
        }
    }

    /// Reference flat-memory specification for `Memory` (refinement oracle).
    struct FlatOracle {
        regions: Vec<OracleRegion>,
        flags: Vec<u8>,
        executable: BTreeSet<u32>,
        code_revision: u64,
    }
    impl FlatOracle {
        fn read_bytes(&self, addr: u32, out: &mut [u8]) {
            let flag_base = bank_base(6);
            let flag_off = addr.wrapping_sub(flag_base) as usize;
            if flag_off < self.flags.len() {
                out.copy_from_slice(&self.flags[flag_off..flag_off + out.len()]);
            } else {
                let region = self
                    .regions
                    .iter()
                    .find(|r| {
                        u64::from(addr) >= u64::from(r.base)
                            && u64::from(addr) + out.len() as u64 <= r.end()
                    })
                    .expect("oracle address in bounds");
                let off = (addr - region.base) as usize;
                out.copy_from_slice(&region.bytes[off..off + out.len()]);
            }
        }

        fn write_bytes(&mut self, addr: u32, data: &[u8]) {
            let flag_base = bank_base(6);
            let flag_off = addr.wrapping_sub(flag_base) as usize;
            if flag_off < self.flags.len() {
                self.flags[flag_off..flag_off + data.len()].copy_from_slice(data);
            } else {
                let touches_code =
                    (0..data.len()).any(|i| self.executable.contains(&(addr + i as u32)));
                if touches_code {
                    self.code_revision = self.code_revision.wrapping_add(1);
                }
                let region = self
                    .regions
                    .iter_mut()
                    .find(|r| {
                        u64::from(addr) >= u64::from(r.base)
                            && u64::from(addr) + data.len() as u64 <= r.end()
                    })
                    .expect("oracle write in bounds");
                let off = (addr - region.base) as usize;
                region.bytes[off..off + data.len()].copy_from_slice(data);
            }
        }

        fn mark_executable(&mut self, addr: u32, len: usize) {
            for i in 0..len {
                self.executable.insert(addr + i as u32);
            }
        }

        fn overlaps_executable(&self, addr: u32, len: usize) -> bool {
            (0..len).any(|i| self.executable.contains(&(addr + i as u32)))
        }
    }

    fn pick_width(rng: &mut XorShift64) -> Width {
        match rng.range(4) {
            0 => Width::Byte,
            1 => Width::Word,
            2 => Width::Dword,
            _ => Width::Qword,
        }
    }

    fn pick_offset_near_boundary(
        rng: &mut XorShift64,
        region_len: usize,
        access_len: usize,
    ) -> usize {
        let max_off = region_len - access_len;
        if max_off == 0 {
            0
        } else if rng.range(3) == 0 {
            // Bias toward 4 KiB page boundaries and tail edges.
            let pages = region_len.div_ceil(COW_PAGE_SIZE);
            let boundary = rng.range(pages + 1) * COW_PAGE_SIZE;
            let jitter = rng.range(33);
            boundary
                .saturating_sub(16)
                .saturating_add(jitter)
                .min(max_off)
        } else {
            rng.range(max_off + 1)
        }
    }

    #[test]
    fn memory_differential_refinement_against_flat_oracle() {
        const SCRIPT_BASE: u32 = 0x1000_0000;
        const HEAP_LARGE: u32 = 0x2100_0000;
        const HEAP_SMALL: u32 = 0x2200_0000;
        const HEAP_UNALIGNED: u32 = 0x2300_0123;

        let script_len = 5 * COW_PAGE_SIZE + 37;
        let large_len = 10 * COW_PAGE_SIZE + 113;
        let small_len = 300;
        let unaligned_len = 6 * COW_PAGE_SIZE + 77;

        let mut rng = XorShift64(0x9e37_79b9_7f4a_7c15);
        let mut fill_pattern =
            |len: usize| -> Vec<u8> { (0..len).map(|_| (rng.next() & 0xff) as u8).collect() };

        let script_init = fill_pattern(script_len);
        let large_init = fill_pattern(large_len);
        let small_init = fill_pattern(small_len);
        let unaligned_init = fill_pattern(unaligned_len);
        let flags_init: Vec<u8> = (0..CELLS).map(|i| ((i * 37 + 11) & 0xff) as u8).collect();

        let mut vm = BinaryVm::new("oracle.scn", script_init.clone()).unwrap();
        vm.allocations.insert(HEAP_LARGE, large_init.clone());
        vm.allocations.insert(HEAP_SMALL, small_init.clone());
        vm.allocations
            .insert(HEAP_UNALIGNED, unaligned_init.clone());
        for (slot, &val) in vm.banks.get_mut(&6).unwrap().iter_mut().zip(&flags_init) {
            *slot = u32::from(val);
        }

        let mut oracle = FlatOracle {
            regions: vec![
                OracleRegion {
                    base: SCRIPT_BASE,
                    bytes: script_init,
                    executable_allowed: true,
                },
                OracleRegion {
                    base: HEAP_LARGE,
                    bytes: large_init,
                    executable_allowed: true,
                },
                OracleRegion {
                    base: HEAP_SMALL,
                    bytes: small_init,
                    executable_allowed: true,
                },
                OracleRegion {
                    base: HEAP_UNALIGNED,
                    bytes: unaligned_init,
                    executable_allowed: true,
                },
                OracleRegion {
                    base: STACK_BASE,
                    bytes: vec![0u8; STACK_SIZE],
                    executable_allowed: false,
                },
            ],
            flags: flags_init,
            executable: BTreeSet::new(),
            code_revision: 0,
        };

        let mut scratch = MemoryScratch::default();
        let mut memory = Memory::new(&vm, &mut scratch);
        #[cfg(debug_assertions)]
        memory.assert_invariants();

        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let mut sim_epoch = memory.storage_epoch();
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let mut cached_read = SegCacheEntry::EMPTY;
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let mut cached_write = SegCacheEntry::EMPTY;
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let mut fast_read_hits = 0usize;
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let mut fast_write_hits = 0usize;

        for _ in 0..2500 {
            let op = rng.range(100);
            let region_idx = rng.range(oracle.regions.len() + 1);
            let is_flag = region_idx == oracle.regions.len();

            if is_flag {
                let width = pick_width(&mut rng);
                let len = width.bytes();
                let off = rng.range(CELLS - len + 1);
                let addr = bank_base(6) + off as u32;
                if op < 50 {
                    let actual = memory.read(addr, width).unwrap();
                    let mut expected_bytes = [0u8; 8];
                    oracle.read_bytes(addr, &mut expected_bytes[..len]);
                    let expected = u64::from_le_bytes(expected_bytes);
                    assert_eq!(actual, expected, "flag read mismatch at {addr:#x}");
                } else {
                    let val = rng.next();
                    memory.write(addr, width, val).unwrap();
                    let raw = val.to_le_bytes();
                    oracle.write_bytes(addr, &raw[..len]);
                }
            } else {
                let r_base = oracle.regions[region_idx].base;
                let r_len = oracle.regions[region_idx].bytes.len();
                let r_exec = oracle.regions[region_idx].executable_allowed;

                if op < 24 {
                    // Scalar read (1/2/4/8 bytes).
                    let width = pick_width(&mut rng);
                    let len = width.bytes();
                    let off = pick_offset_near_boundary(&mut rng, r_len, len);
                    let addr = r_base + off as u32;
                    let actual = memory.read(addr, width).unwrap();
                    let mut expected_bytes = [0u8; 8];
                    oracle.read_bytes(addr, &mut expected_bytes[..len]);
                    assert_eq!(actual, u64::from_le_bytes(expected_bytes));
                } else if op < 32 {
                    // 128-bit read.
                    let off = pick_offset_near_boundary(&mut rng, r_len, 16);
                    let addr = r_base + off as u32;
                    let actual = memory.read_u128(addr).unwrap();
                    let mut expected_bytes = [0u8; 16];
                    oracle.read_bytes(addr, &mut expected_bytes);
                    assert_eq!(actual, u128::from_le_bytes(expected_bytes));
                } else if op < 52 {
                    // Interpreter exact-range write (1/2/4/8 bytes).
                    let width = pick_width(&mut rng);
                    let len = width.bytes();
                    let off = pick_offset_near_boundary(&mut rng, r_len, len);
                    let addr = r_base + off as u32;
                    let val = rng.next();
                    memory.write(addr, width, val).unwrap();
                    let raw = val.to_le_bytes();
                    oracle.write_bytes(addr, &raw[..len]);
                } else if op < 60 {
                    // Interpreter 128-bit write.
                    let off = pick_offset_near_boundary(&mut rng, r_len, 16);
                    let addr = r_base + off as u32;
                    let val = u128::from(rng.next()) | (u128::from(rng.next()) << 64);
                    memory.write_u128(addr, val).unwrap();
                    let raw = val.to_le_bytes();
                    oracle.write_bytes(addr, &raw[..8]);
                    oracle.write_bytes(addr + 8, &raw[8..]);
                } else if op < 76 {
                    // JIT slow-path write (PromotePageForJit + dense consolidation).
                    let width = pick_width(&mut rng);
                    let len = width.bytes();
                    let off = pick_offset_near_boundary(&mut rng, r_len, len);
                    let addr = r_base + off as u32;
                    let val = rng.next();
                    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                    memory.write_for_jit(addr, width, val).unwrap();
                    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                    memory.write(addr, width, val).unwrap();
                    let raw = val.to_le_bytes();
                    oracle.write_bytes(addr, &raw[..len]);
                } else if op < 82 {
                    // Bulk fill (Byte/Word/Dword).
                    let width = match rng.range(3) {
                        0 => Width::Byte,
                        1 => Width::Word,
                        _ => Width::Dword,
                    };
                    let max_count = (r_len / width.bytes()).min(1500);
                    let count = rng.range(max_count + 1);
                    let byte_len = count * width.bytes();
                    let off = pick_offset_near_boundary(&mut rng, r_len, byte_len.max(1));
                    let safe_count = ((r_len - off) / width.bytes()).min(count);
                    let safe_bytes = safe_count * width.bytes();
                    let addr = r_base + off as u32;
                    let pattern = rng.next() as u32;
                    let handled = memory
                        .try_bulk_fill(addr, pattern, width, safe_count)
                        .unwrap();
                    if safe_bytes == 0 {
                        assert!(handled);
                    } else if oracle.overlaps_executable(addr, safe_bytes) {
                        assert!(!handled);
                    } else {
                        assert!(handled);
                        let mut fill_buf = Vec::with_capacity(safe_bytes);
                        let pat_bytes = pattern.to_le_bytes();
                        for _ in 0..safe_count {
                            fill_buf.extend_from_slice(&pat_bytes[..width.bytes()]);
                        }
                        oracle.write_bytes(addr, &fill_buf);
                    }
                } else if op < 88 {
                    // Bulk copy between regions (or non-overlapping same region).
                    let dst_idx = rng.range(oracle.regions.len());
                    let dst_base = oracle.regions[dst_idx].base;
                    let dst_len = oracle.regions[dst_idx].bytes.len();
                    let max_len = r_len.min(dst_len).min(2048);
                    let copy_len = rng.range(max_len + 1);
                    let src_off = pick_offset_near_boundary(&mut rng, r_len, copy_len.max(1));
                    let dst_off = pick_offset_near_boundary(&mut rng, dst_len, copy_len.max(1));
                    let safe_len = copy_len.min(r_len - src_off).min(dst_len - dst_off);
                    let src_addr = r_base + src_off as u32;
                    let dst_addr = dst_base + dst_off as u32;
                    let handled = memory.try_bulk_copy(src_addr, dst_addr, safe_len).unwrap();
                    let same_overlap = region_idx == dst_idx
                        && !(dst_off + safe_len <= src_off || src_off + safe_len <= dst_off);
                    if safe_len == 0 {
                        assert!(handled);
                    } else if same_overlap || oracle.overlaps_executable(dst_addr, safe_len) {
                        assert!(!handled);
                    } else {
                        assert!(handled);
                        let mut tmp = vec![0u8; safe_len];
                        oracle.read_bytes(src_addr, &mut tmp);
                        oracle.write_bytes(dst_addr, &tmp);
                    }
                } else if op < 96 && r_exec {
                    // Executable marking, instruction fetch, verification, and periodic clearing.
                    let sub = rng.range(4);
                    if sub == 0 {
                        let code_len = rng.range(32.min(r_len)) + 1;
                        let off = pick_offset_near_boundary(&mut rng, r_len, code_len);
                        let addr = r_base + off as u32;
                        memory.mark_executable(addr, code_len).unwrap();
                        oracle.mark_executable(addr, code_len);
                    } else if sub == 1 {
                        let off = pick_offset_near_boundary(&mut rng, r_len, 1);
                        let addr = r_base + off as u32;
                        let (actual_buf, actual_len) = memory.instruction_bytes(addr).unwrap();
                        let expected_len = (r_len - off).min(15);
                        let mut expected_buf = [0u8; 15];
                        oracle.read_bytes(addr, &mut expected_buf[..expected_len]);
                        assert_eq!(actual_len, expected_len);
                        assert_eq!(&actual_buf[..actual_len], &expected_buf[..expected_len]);
                    } else if sub == 2 {
                        let ver_len = rng.range(24.min(r_len)) + 1;
                        let off = pick_offset_near_boundary(&mut rng, r_len, ver_len);
                        let addr = r_base + off as u32;
                        let mut expected = vec![0u8; ver_len];
                        oracle.read_bytes(addr, &mut expected);
                        assert!(memory.verify_executable_bytes(addr, &expected));
                        oracle.mark_executable(addr, ver_len);
                        expected[0] ^= 0xff;
                        assert!(!memory.verify_executable_bytes(addr, &expected));
                    } else {
                        memory.clear_executable();
                        oracle.executable.clear();
                    }
                } else {
                    // Simulated JIT SegCache lookup + direct host pointer read/write.
                    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                    {
                        let off = pick_offset_near_boundary(&mut rng, r_len, 16);
                        let addr = r_base + off as u32;
                        if let Some(entry) = memory.lookup_seg_for_jit(addr, false) {
                            cached_read = entry;
                        }
                        if let Some(entry) = memory.lookup_seg_for_jit(addr, true) {
                            cached_write = entry;
                        }
                    }
                }
            }

            assert_eq!(
                memory.code_revision, oracle.code_revision,
                "SMC code_revision diverged from oracle"
            );

            // Model `JitContext::sync_storage_epoch` and exercise direct host-pointer hits.
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            {
                let cur_epoch = memory.storage_epoch();
                if sim_epoch != cur_epoch {
                    cached_read = SegCacheEntry::EMPTY;
                    cached_write = SegCacheEntry::EMPTY;
                    sim_epoch = cur_epoch;
                }
                #[cfg(debug_assertions)]
                {
                    memory.assert_seg_cache_entry_valid(cached_read, false);
                    memory.assert_seg_cache_entry_valid(cached_write, true);
                }

                if cached_read.fast_limit > 0 {
                    let probe = rng.range(cached_read.fast_limit as usize);
                    let addr = cached_read.guest_base + probe as u32;
                    let mut actual = [0u8; 16];
                    // SAFETY: validated above by `assert_seg_cache_entry_valid` and `probe < fast_limit`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            cached_read.host_ptr.add(probe),
                            actual.as_mut_ptr(),
                            16,
                        );
                    }
                    let mut expected = [0u8; 16];
                    oracle.read_bytes(addr, &mut expected);
                    assert_eq!(
                        actual, expected,
                        "SegCache direct read mismatch at {addr:#x}"
                    );
                    fast_read_hits += 1;
                }

                if cached_write.fast_limit > 0 {
                    let probe = rng.range(cached_write.fast_limit as usize);
                    let addr = cached_write.guest_base + probe as u32;
                    let payload = rng.next().to_le_bytes();
                    // SAFETY: validated above by `assert_seg_cache_entry_valid` and `probe < fast_limit`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            payload.as_ptr(),
                            cached_write.host_ptr.add(probe),
                            8,
                        );
                    }
                    oracle.write_bytes(addr, &payload);
                    fast_write_hits += 1;
                }
            }

            #[cfg(debug_assertions)]
            memory.assert_invariants();
        }

        assert!(
            oracle.code_revision > 0,
            "expected SMC transitions in differential run"
        );
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            assert!(fast_read_hits > 0, "expected SegCache direct read hits");
            assert!(fast_write_hits > 0, "expected SegCache direct write hits");
            let large_promoted = memory.segments.iter().any(|s| {
                s.base == HEAP_LARGE && matches!(s.storage, SegmentStorage::DenseOwned(_))
            });
            assert!(
                large_promoted,
                "expected HEAP_LARGE to consolidate into DenseOwned"
            );
        }

        let (writes, _commit_bytes) = memory.finish().unwrap();
        for w in writes {
            w.apply(&mut vm);
        }

        assert_eq!(
            vm.data, oracle.regions[0].bytes,
            "committed script bytes mismatch"
        );
        assert_eq!(
            vm.allocations[&HEAP_LARGE], oracle.regions[1].bytes,
            "committed HEAP_LARGE mismatch"
        );
        assert_eq!(
            vm.allocations[&HEAP_SMALL], oracle.regions[2].bytes,
            "committed HEAP_SMALL mismatch"
        );
        assert_eq!(
            vm.allocations[&HEAP_UNALIGNED], oracle.regions[3].bytes,
            "committed HEAP_UNALIGNED mismatch"
        );
        let actual_flags: Vec<u8> = vm.banks[&6].iter().map(|&v| (v & 0xff) as u8).collect();
        assert_eq!(actual_flags, oracle.flags, "committed flags mismatch");
    }
}
