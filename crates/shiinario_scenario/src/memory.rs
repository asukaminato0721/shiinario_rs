//! Fixed-size shared storage for host resources directly addressed by SCN.
use anyhow::{Result, ensure};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

/// Upper bound for a single VM heap allocation or shared host memory region.
/// Real multi-expression S25 character sheets can exceed 16 MiB unpacked
/// (e.g. MAHOST `KURI_02.S25` is 16.13 MiB) while staying well inside the
/// 256 MiB VM heap and resource budgets.
pub(crate) const MAX_ALLOCATION_BYTES: usize = 64 * 1024 * 1024;

/// Hosts and the VM use these regions on the same thread. No borrowed storage
/// escapes an operation, and the size cannot change while pointers are mapped.
#[derive(Clone)]
pub struct SharedMemory(Rc<(RefCell<Vec<u8>>, Cell<u64>)>);
impl SharedMemory {
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        ensure!(
            !bytes.is_empty() && bytes.len() <= MAX_ALLOCATION_BYTES,
            "shared memory size exceeds bounds"
        );
        Ok(Self(Rc::new((RefCell::new(bytes), Cell::new(0)))))
    }
    pub fn zeroed(length: usize) -> Result<Self> {
        ensure!(
            length > 0 && length <= MAX_ALLOCATION_BYTES,
            "shared memory size exceeds bounds"
        );
        Ok(Self(Rc::new((RefCell::new(vec![0; length]), Cell::new(0)))))
    }
    pub fn revision(&self) -> u64 {
        self.0.1.get()
    }
    pub fn len(&self) -> usize {
        self.0.0.borrow().len()
    }
    pub(crate) fn borrow(&self) -> std::cell::Ref<'_, [u8]> {
        std::cell::Ref::map(self.0.0.borrow(), Vec::as_slice)
    }
    pub fn with_bytes<R>(&self, f: impl FnOnce(&[u8]) -> R) -> R {
        let bytes = self.0.0.borrow();
        f(&bytes)
    }
    pub fn with_bytes_mut<R>(&self, f: impl FnOnce(&mut [u8]) -> R) -> R {
        let mut bytes = self.0.0.borrow_mut();
        let out = f(&mut bytes);
        self.0.1.set(self.0.1.get().wrapping_add(1));
        out
    }
    pub fn is_empty(&self) -> bool {
        false
    }
    pub fn same_region(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
    pub fn read(&self, offset: usize, length: usize) -> Result<Vec<u8>> {
        let bytes = self.0.0.borrow();
        ensure!(
            offset <= bytes.len() && length <= bytes.len() - offset,
            "shared memory read outside region"
        );
        Ok(bytes[offset..offset + length].to_vec())
    }
    pub fn write(&self, offset: usize, source: &[u8]) -> Result<()> {
        let mut bytes = self.0.0.borrow_mut();
        ensure!(
            offset <= bytes.len() && source.len() <= bytes.len() - offset,
            "shared memory write outside region"
        );
        bytes[offset..offset + source.len()].copy_from_slice(source);
        self.0.1.set(self.0.1.get().wrapping_add(1));
        Ok(())
    }
}
