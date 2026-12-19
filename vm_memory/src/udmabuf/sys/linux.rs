// Copyright 2021 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#![allow(dead_code)]

use std::fs::File;
use std::fs::OpenOptions;
use std::io::Error as IoError;
use std::os::raw::c_uint;
use std::path::Path;

use base::ioctl_iow_nr;
use base::ioctl_with_ptr;
use base::pagesize;
use base::FromRawDescriptor;
use base::MappedRegion;
use base::SafeDescriptor;
use data_model::flexible_array_impl;
use data_model::FlexibleArrayWrapper;

use crate::udmabuf::UdmabufDriverTrait;
use crate::udmabuf::UdmabufError;
use crate::udmabuf::UdmabufResult;
use crate::udmabuf_bindings::*;
use crate::GuestAddress;
use crate::GuestMemory;
use crate::GuestMemoryError;

const UDMABUF_IOCTL_BASE: c_uint = 0x75;

ioctl_iow_nr!(UDMABUF_CREATE, UDMABUF_IOCTL_BASE, 0x42, udmabuf_create);
ioctl_iow_nr!(
    UDMABUF_CREATE_LIST,
    UDMABUF_IOCTL_BASE,
    0x43,
    udmabuf_create_list
);

flexible_array_impl!(udmabuf_create_list, udmabuf_create_item, count, list);
type UdmabufCreateList = FlexibleArrayWrapper<udmabuf_create_list, udmabuf_create_item>;

/// Most entries this will hand to UDMABUF_CREATE_LIST in one call.
///
/// The entry count arrives from the guest -- it is `nr_entries` on the wire, a Le32, and on the
/// guest side it is bounded only by a writable module parameter. Everything between the two is
/// pass-through: the list allocated below is sized from `iovecs.len()` with no clamp. So without
/// this, the only bound on a single call is whatever the host's udmabuf driver happens to enforce,
/// and a VMM should not be relying on the kernel to sanity-check a number a guest chose.
///
/// 65536 matches the guest driver's own `guest_pool_max_nents` and our udmabuf module's
/// `list_limit`, so this rejects nothing that is expected to work; it exists to make the refusal
/// happen here, with a legible error, rather than as an ENOMEM out of an ioctl.
///
/// This is a PER-CALL bound and deliberately not presented as more than that. It does not limit
/// the total across concurrent dma-bufs, which is a separate gap.
const MAX_UDMABUF_ENTRIES: usize = 65536;

// Returns absolute offset within the memory corresponding to a particular guest address.
// This offset is not relative to a particular mapping.

// # Examples
//
// # fn test_memory_offsets() {
// #    let start_addr1 = GuestAddress(0x100)
// #    let start_addr2 = GuestAddress(0x1100);
// #    let mem = GuestMemory::new(&vec![(start_addr1, 0x1000),(start_addr2, 0x1000)])?;
// #    assert_eq!(memory_offset(&mem, GuestAddress(0x1100), 0x1000).unwrap(),0x1000);
// #}
fn memory_offset(mem: &GuestMemory, guest_addr: GuestAddress, len: u64) -> UdmabufResult<u64> {
    let (mapping, map_offset, memfd_offset) = mem
        .find_region(guest_addr)
        .map_err(UdmabufError::InvalidOffset)?;
    let map_offset = map_offset as u64;
    if map_offset
        .checked_add(len)
        .map_or(true, |a| a > mapping.size() as u64)
    {
        return Err(UdmabufError::InvalidOffset(
            GuestMemoryError::InvalidGuestAddress(guest_addr),
        ));
    }

    Ok(memfd_offset + map_offset)
}

/// A convenience wrapper for the Linux kernel's udmabuf driver.
///
/// udmabuf is a kernel driver that turns memfd pages into dmabufs. It can be used for
/// zero-copy buffer sharing between the guest and host when guest memory is backed by
/// memfd pages.
pub struct UnixUdmabufDriver {
    driver_fd: File,
}

impl UnixUdmabufDriver {
    /// A driver over `/dev/udmabuf` opened by someone else: a process that runs unprivileged
    /// (crosvm's device helpers, as an app uid) cannot open the node, which is root's on Android,
    /// and is handed one the VMM opened before it dropped its privileges.
    pub fn from_file(driver_fd: File) -> UnixUdmabufDriver {
        UnixUdmabufDriver { driver_fd }
    }
}

// BEGIN standalone coalescing tests
// The caller has already resolved every guest address and checked alignment.
// Only combine consecutive ranges of the same backing file. Never reorder.
fn compact_items(items: &mut [udmabuf_create_item]) -> usize {
    let mut used = 0;
    for i in 0..items.len() {
        let next = items[i];
        if used != 0 {
            let prev = &mut items[used - 1];
            if prev.memfd == next.memfd
                && prev.__pad == 0 && next.__pad == 0
                && prev.size != 0 && next.size != 0
                && prev.offset.checked_add(prev.size) == Some(next.offset)
                && next.offset.checked_add(next.size).is_some()
            {
                // The two checked ends above imply the sum fits in u64.
                prev.size += next.size;
                continue;
            }
        }
        items[used] = next;
        used += 1;
    }
    used
}

#[cfg(test)]
mod compact_tests {
    use super::*;
    fn item(fd: u32, off: u64, size: u64) -> udmabuf_create_item {
        udmabuf_create_item { memfd: fd, __pad: 0, offset: off, size }
    }
    #[test]
    fn preserve_boundaries() {
        assert_eq!(compact_items(&mut []), 0);
        for pair in [
            [item(0,0,4096),item(1,4096,4096)],
            [item(0,0,4096),item(0,8192,4096)],
            [item(0,4096,4096),item(0,0,4096)],
            [item(0,0,8192),item(0,4096,4096)],
            [item(0,0,0),item(0,0,4096)],
            [item(0,u64::MAX-4095,4096),item(0,0,4096)],
            [item(0,0,4096),item(0,4096,u64::MAX)],
        ] {
            let mut v = pair;
            assert_eq!(compact_items(&mut v), 2);
        }
    }
    #[test]
    fn identical_page_stream() {
        for stride in [1, 7, 512, 16384, 65536] {
            let mut v: Vec<_> = (0..65536u32).map(|i| item(i/stride, u64::from(i)*4096, 4096)).collect();
            let n = compact_items(&mut v);
            let mut i = 0;
            for r in &v[..n] {
                for p in 0..r.size/4096 {
                    assert_eq!((r.memfd, r.offset+p*4096), (i/stride,u64::from(i)*4096));
                    i += 1;
                }
            }
            assert_eq!(i, 65536);
            assert_eq!(n, (65535/stride+1) as usize);
        }
    }
}
// END standalone coalescing tests


impl UdmabufDriverTrait for UnixUdmabufDriver {
    fn new() -> UdmabufResult<UnixUdmabufDriver> {
        const UDMABUF_PATH: &str = "/dev/udmabuf";
        let path = Path::new(UDMABUF_PATH);
        let fd = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(UdmabufError::DriverOpenFailed)?;

        Ok(UnixUdmabufDriver { driver_fd: fd })
    }

    fn create_udmabuf(
        &self,
        mem: &GuestMemory,
        iovecs: &[(GuestAddress, usize)],
    ) -> UdmabufResult<SafeDescriptor> {
        let pgsize = pagesize();

        if iovecs.len() > MAX_UDMABUF_ENTRIES {
            return Err(UdmabufError::TooManyEntries(
                iovecs.len(),
                MAX_UDMABUF_ENTRIES,
            ));
        }

        let mut list = UdmabufCreateList::new(iovecs.len());
        let items = list.mut_entries_slice();
        for (i, &(addr, len)) in iovecs.iter().enumerate() {
            let offset = memory_offset(mem, addr, len as u64)?;

            if offset as usize % pgsize != 0 || len % pgsize != 0 {
                return Err(UdmabufError::NotPageAligned);
            }

            // `unwrap` can't panic if `memory_offset obove succeeds.
            items[i].memfd = mem.shm_region(addr).unwrap().as_raw_descriptor() as u32;
            items[i].__pad = 0;
            items[i].offset = offset;
            items[i].size = len as u64;
        }

        // Keep the original allocation length for FlexibleArrayWrapper and
        // temporarily expose just the populated prefix to the kernel.
        let total = items.iter().fold(0u64, |n, i| n.saturating_add(i.size));
        let full = items.len();
        let mode = std::env::var("DVM_UDMA_MODE").unwrap_or_default();
        static SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let control = mode == "ab" && seq.wrapping_mul(2654435761) >> 31 == 1;
        let mut count = if control || mode == "off" { full } else { compact_items(items) };
        let mut attempt = 0;
        let fd = loop {
            // SAFETY: count never exceeds the allocation. The kernel copies
            // the list synchronously. Restore the original length on return.
            let fd = unsafe {
                let ptr = list.as_mut_ptr();
                (*ptr).flags = UDMABUF_FLAGS_CLOEXEC;
                (*ptr).count = count as u32;
                let rc = ioctl_with_ptr(&self.driver_fd, UDMABUF_CREATE_LIST, ptr);
                (*ptr).count = full as u32;
                rc
            };
            let err = if fd < 0 { Some(IoError::last_os_error()) } else { None };
            let errno = err.as_ref().and_then(|e| e.raw_os_error()).unwrap_or(0);
            if errno != 0 || mode == "ab" || mode == "trace" {
                base::info!("UDMA seq={} control={} attempt={} full={} count={} bytes={} errno={}",
                    seq, control as u8, attempt, full, count, total, errno);
            }
            if let Some(e) = err {
                if errno == 12 && mode != "off" {
                    if attempt == 0 {
                        attempt = 1;
                        continue;
                    }
                    if attempt == 1 && control {
                        let reduced = compact_items(list.mut_entries_slice());
                        if reduced < count {
                            count = reduced;
                            attempt = 2;
                            continue;
                        }
                    }
                }
                return Err(UdmabufError::DmabufCreationFail(e));
            }
            break fd;
        };

        // SAFETY:
        // Safe because we validated the file exists.
        Ok(unsafe { SafeDescriptor::from_raw_descriptor(fd) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GuestAddress;

    #[test]
    fn test_memory_offsets() {
        let start_addr1 = GuestAddress(0x100);
        let start_addr2 = GuestAddress(0x100 + pagesize() as u64);
        let start_addr3 = GuestAddress(0x100 + 2 * pagesize() as u64);

        let mem = GuestMemory::new(&[
            (start_addr1, pagesize() as u64),
            (start_addr2, pagesize() as u64),
            (start_addr3, pagesize() as u64),
        ])
        .unwrap();

        assert_eq!(memory_offset(&mem, GuestAddress(0x300), 1).unwrap(), 0x200);
        assert_eq!(
            memory_offset(&mem, GuestAddress(0x200 + pagesize() as u64), 1).unwrap(),
            0x100 + pagesize() as u64,
        );
        assert_eq!(
            memory_offset(
                &mem,
                GuestAddress(0x100 + pagesize() as u64),
                pagesize() as u64
            )
            .unwrap(),
            pagesize() as u64,
        );
        assert!(memory_offset(
            &mem,
            GuestAddress(0x100 + pagesize() as u64),
            1 + pagesize() as u64
        )
        .is_err());
    }

    #[test]
    fn test_udmabuf_create() {
        let driver_result = UnixUdmabufDriver::new();

        // Most kernels will not have udmabuf support.
        if driver_result.is_err() {
            return;
        }

        let driver = driver_result.unwrap();

        let start_addr1 = GuestAddress(0x100);
        let start_addr2 = GuestAddress(0x1100);
        let start_addr3 = GuestAddress(0x2100);

        let sg_list = [
            (start_addr1, 0x1000),
            (start_addr2, 0x1000),
            (start_addr3, 0x1000),
        ];

        let mem = GuestMemory::new(&sg_list[..]).unwrap();

        let mut udmabuf_create_list = vec![
            (start_addr3, 0x1000),
            (start_addr2, 0x1000),
            (start_addr1, 0x1000),
            (GuestAddress(0x4000), 0x1000),
        ];

        let result = driver.create_udmabuf(&mem, &udmabuf_create_list[..]);
        assert_eq!(result.is_err(), true);

        udmabuf_create_list.pop();

        let _ = driver
            .create_udmabuf(&mem, &udmabuf_create_list[..])
            .unwrap();

        udmabuf_create_list.pop();

        // Multiple udmabufs with same memory backing is allowed.
        let _ = driver
            .create_udmabuf(&mem, &udmabuf_create_list[..])
            .unwrap();
    }
}
