#![forbid(unsafe_code)]
#![cfg(not(target_arch = "wasm32"))]

//! Behavioral contract tests for `libimg-io` (`zip`, `coalesce`, `meter`, `cursor`).

use libimg_core::{BudgetKind, ImgError, IoErrorKind, ResourceBudget};
use libimg_io::{
    ByteRange, ByteSource, EipEntryRole, IoMeter, MAX_ZIP_ENTRIES, MAX_ZIP_NAME_BYTES,
    RangeCoalescer, SafeCursor, SliceSource, ZipCompression, ZipInspectOptions, inspect_zip_bytes,
    inspect_zip_source, inspect_zip_source_with_options, read_vectored_coalesced,
};

struct FaultySource {
    len: Option<u64>,
    seekable: bool,
    mode: u8, // 0=eof, 1=overread, 2=err
}

impl ByteSource for FaultySource {
    fn len(&self) -> Option<u64> {
        self.len
    }
    fn is_seekable(&self) -> bool {
        self.seekable
    }
    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<usize, ImgError> {
        match self.mode {
            0 => Ok(0),
            1 => Ok(dst.len() + 1),
            _ => Err(ImgError::IoError {
                io_kind: IoErrorKind::Other,
                message: "boom".into(),
                offset: Some(offset),
            }),
        }
    }
}

type ZipEntrySpec<'a> = (&'a [u8], &'a [u8], u16, u16, &'a [u8], u32, u16);

fn build_zip(entries: &[ZipEntrySpec<'_>]) -> Vec<u8> {
    // (name, data, method, flags, cd_extra, ext_attr, ver_made)
    let mut out = Vec::new();
    let mut cd = Vec::new();
    for &(name, data, method, flags, cd_extra, ext_attr, ver_made) in entries {
        let lfh_off = out.len() as u32;
        let crc = 0u32;
        let sz = data.len() as u32;
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // mtime/mdate
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&sz.to_le_bytes());
        out.extend_from_slice(&sz.to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name);
        out.extend_from_slice(data);

        cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        cd.extend_from_slice(&ver_made.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&flags.to_le_bytes());
        cd.extend_from_slice(&method.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&sz.to_le_bytes());
        cd.extend_from_slice(&sz.to_le_bytes());
        cd.extend_from_slice(&(name.len() as u16).to_le_bytes());
        cd.extend_from_slice(&(cd_extra.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes()); // comment
        cd.extend_from_slice(&0u16.to_le_bytes()); // disk
        cd.extend_from_slice(&0u16.to_le_bytes()); // int attr
        cd.extend_from_slice(&ext_attr.to_le_bytes());
        cd.extend_from_slice(&lfh_off.to_le_bytes());
        cd.extend_from_slice(name);
        cd.extend_from_slice(cd_extra);
    }
    let cd_off = out.len() as u32;
    let cd_len = cd.len() as u32;
    out.extend_from_slice(&cd);
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // disk
    out.extend_from_slice(&0u16.to_le_bytes()); // cd_disk
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_len.to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len
    out
}

#[test]
fn zip_options_roles_faulty_sources_and_malformed_records() {
    let budget = ResourceBudget::default();
    for (code, want) in [
        (0, ZipCompression::Stored),
        (8, ZipCompression::Deflate),
        (99, ZipCompression::Other(99)),
    ] {
        let c = ZipCompression::from_raw(code);
        assert_eq!(c, want);
        assert_eq!(c.raw_code(), code);
    }
    assert!(
        ZipInspectOptions {
            max_entries: 0,
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        ZipInspectOptions {
            max_entries: MAX_ZIP_ENTRIES + 1,
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        ZipInspectOptions {
            max_total_uncompressed_bytes: Some(0),
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        ZipInspectOptions {
            max_compression_ratio: Some(0),
            ..Default::default()
        }
        .validate()
        .is_err()
    );

    // All EIP roles including nested Manifest.xml, .lcc, .icm, .comask, .cos, .xmp, dir, other.
    let eip = build_zip(&[
        (b"sub/", b"", 0, 0, b"", 0, 20),
        (b"sub/Manifest.xml", b"<m/>", 0, 0, b"", 0, 20),
        (b"shot.iiq", b"raw", 0, 0, b"", 0, 20),
        (b"shot.cos", b"s", 0, 0, b"", 0, 20),
        (b"shot.comask", b"k", 0, 0, b"", 0, 20),
        (b"prof.icm", b"p", 0, 0, b"", 0, 20),
        (b"lens.lcc", b"l", 0, 0, b"", 0, 20),
        (b"shot.xmp", b"x", 0, 0, b"", 0, 20),
        (b"readme.txt", b"r", 14, 0, b"", 0, 20),
    ]);
    let idx = inspect_zip_bytes(&eip, &budget).unwrap();
    for role in [
        EipEntryRole::Directory,
        EipEntryRole::Manifest,
        EipEntryRole::RawImage,
        EipEntryRole::Settings,
        EipEntryRole::Mask,
        EipEntryRole::ColorProfile,
        EipEntryRole::LensCast,
        EipEntryRole::SidecarXmp,
        EipEntryRole::Other,
    ] {
        assert!(idx.find_eip_role(role).is_some(), "missing {role:?}");
    }
    assert!(idx.get("shot.iiq").unwrap().is_stored());
    assert!(!idx.get("readme.txt").unwrap().is_stored());
    assert!(
        inspect_zip_source_with_options(
            &SliceSource::new(&eip),
            ZipInspectOptions {
                max_total_uncompressed_bytes: Some(2),
                ..Default::default()
            },
            &budget,
        )
        .is_err()
    );

    // Faulty ByteSources (unknown len, non-seekable, EOF, overread, IO error, range request cap).
    assert!(
        inspect_zip_source(
            &FaultySource {
                len: None,
                seekable: true,
                mode: 0
            },
            &budget
        )
        .is_err()
    );
    assert!(
        inspect_zip_source(
            &FaultySource {
                len: Some(64),
                seekable: false,
                mode: 0
            },
            &budget
        )
        .is_err()
    );
    assert!(
        inspect_zip_source(
            &FaultySource {
                len: Some(64),
                seekable: true,
                mode: 0
            },
            &budget
        )
        .is_err()
    );
    assert!(
        inspect_zip_source(
            &FaultySource {
                len: Some(64),
                seekable: true,
                mode: 1
            },
            &budget
        )
        .is_err()
    );
    assert!(
        inspect_zip_source(
            &FaultySource {
                len: Some(64),
                seekable: true,
                mode: 2
            },
            &budget
        )
        .is_err()
    );
    assert!(matches!(
        inspect_zip_source(
            &SliceSource::new(&eip),
            &ResourceBudget {
                max_range_requests: 1,
                ..budget.clone()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::RangeRequests,
            ..
        })
    ));

    // Malformed extra fields, long/non-UTF-8/deep paths, unix special file, multi-disk, cd_end gap.
    assert!(inspect_zip_bytes(&build_zip(&[(b"a", b"", 0, 0, &[1, 2], 0, 20)]), &budget).is_err());
    assert!(
        inspect_zip_bytes(
            &build_zip(&[(b"a", b"", 0, 0, &[1, 0, 8, 0, 0], 0, 20)]),
            &budget
        )
        .is_err()
    );
    assert!(
        inspect_zip_bytes(
            &build_zip(&[(b"a", b"", 0, 0, &[1, 0, 0, 0, 1, 0, 0, 0], 0, 20)]),
            &budget
        )
        .is_err()
    );
    let long_name = vec![b'a'; MAX_ZIP_NAME_BYTES + 1];
    assert!(
        inspect_zip_bytes(&build_zip(&[(&long_name, b"", 0, 0, b"", 0, 20)]), &budget).is_err()
    );
    assert!(
        inspect_zip_bytes(
            &build_zip(&[(&[0xFF, 0xFE], b"", 0, 0, b"", 0, 20)]),
            &budget
        )
        .is_err()
    );
    assert!(
        inspect_zip_bytes(
            &build_zip(&[(b"a/b/c/d", b"", 0, 0, b"", 0, 20)]),
            &ResourceBudget {
                max_recursion_depth: 2,
                ..budget.clone()
            }
        )
        .is_err()
    );
    // Unix FIFO (S_IFIFO = 0o010000) and Unix dir flag mismatch on non-slash name.
    assert!(
        inspect_zip_bytes(
            &build_zip(&[(b"fifo", b"", 0, 0, b"", 0o010000 << 16, 0x0314)]),
            &budget
        )
        .is_err()
    );
    assert!(
        inspect_zip_bytes(
            &build_zip(&[(b"dir_no_slash", b"x", 0, 0, b"", 0o040000 << 16, 0x0314)]),
            &budget
        )
        .is_err()
    );
    // Multi-disk EOCD & cd_end != eocd_offset.
    let mut md = build_zip(&[]);
    md[4] = 1;
    assert!(inspect_zip_bytes(&md, &budget).is_err());
    let mut gap = build_zip(&[]);
    gap[16] = 4; // cd_off=4 != 0
    assert!(inspect_zip_bytes(&gap, &budget).is_err());
    // ZIP64 sentinel without locator.
    let mut z64_bad = build_zip(&[]);
    z64_bad[10..12].copy_from_slice(&u16::MAX.to_le_bytes());
    assert!(inspect_zip_bytes(&z64_bad, &budget).is_err());
}

#[test]
fn coalesce_meter_and_cursor_contracts() {
    let budget = ResourceBudget::default();
    let empty_r = ByteRange::new(5, 0).unwrap();
    assert!(empty_r.is_empty());
    let http = RangeCoalescer::http_range();
    assert_eq!(http.max_gap, 64 * 1024);
    assert!(http.plan(&[empty_r], None).unwrap().is_empty());
    let no_span = RangeCoalescer {
        max_gap: 100,
        max_span: 0,
        align: 1,
    };
    let spans = no_span
        .plan(
            &[
                ByteRange::new(0, 4).unwrap(),
                ByteRange::new(4, 4).unwrap(),
                ByteRange::new(10, 2).unwrap(),
            ],
            None,
        )
        .unwrap();
    assert_eq!(spans.len(), 2);
    let aligned = RangeCoalescer {
        max_gap: 0,
        max_span: 1024,
        align: 16,
    };
    assert!(
        aligned
            .plan(&[ByteRange::new(u64::MAX - 2, 1).unwrap()], None)
            .is_err()
    );
    assert!(
        read_vectored_coalesced(
            &FaultySource {
                len: None,
                seekable: true,
                mode: 0
            },
            &[
                ByteRange::new(0, u64::MAX).unwrap(),
                ByteRange::new(0, 1).unwrap()
            ],
            &http,
            None,
            Some(&budget),
        )
        .is_err()
    );

    // IoMeter 100% contract.
    let m = IoMeter::new();
    assert_eq!(m.read_amplification(0), 1.0);
    m.record_read(10, 20);
    m.record_read(0, 5);
    m.record_coalesced_batch(2, 3);
    assert_eq!(m.read_amplification(0), f64::INFINITY);
    assert_eq!(m.read_amplification(25), 1.0);
    assert_eq!(m.backward_seeks(), 1);
    m.reset();
    assert_eq!(
        (
            m.bytes_read(),
            m.range_requests(),
            m.backward_seeks(),
            m.coalesced_spans(),
            m.wasted_gap_bytes()
        ),
        (0, 0, 0, 0, 0)
    );

    // SafeCursor typed readers & bounds.
    let buf = [0x01u8, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08];
    let mut c = SafeCursor::new(&buf);
    assert_eq!(c.pos(), 0);
    assert_eq!(c.as_slice(), &buf);
    assert_eq!(c.remaining_slice(), &buf);
    assert_eq!(c.read_slice_at(2, 3).unwrap(), &[3, 4, 5]);
    assert!(c.read_slice_at(usize::MAX, 1).is_err());
    assert!(c.read_slice_at(6, 4).is_err());
    c.skip(1).unwrap();
    assert!(c.peek_bytes(usize::MAX).is_err());
    assert!(c.seek(9).is_err());
    c.seek(0).unwrap();
    assert_eq!(c.read_i8().unwrap(), 1);
    c.seek(0).unwrap();
    assert_eq!(c.read_u16_le().unwrap(), 0x0201);
    assert_eq!(c.read_i16_be().unwrap(), 0x0304);
    assert_eq!(c.read_i16_le().unwrap(), 0x0605);
    c.seek(0).unwrap();
    assert_eq!(c.read_i32_be().unwrap(), 0x0102_0304);
    assert_eq!(c.read_i32_le().unwrap(), 0x0807_0605);
    c.seek(0).unwrap();
    assert_eq!(c.read_u64_le().unwrap(), 0x0807_0605_0403_0201);
    c.seek(0).unwrap();
    assert_eq!(c.read_i64_be().unwrap(), 0x0102_0304_0506_0708);
    c.seek(0).unwrap();
    assert_eq!(c.read_i64_le().unwrap(), 0x0807_0605_0403_0201);
    c.seek(0).unwrap();
    assert_eq!(c.read_f32_be().unwrap().to_bits(), 0x0102_0304);
    assert_eq!(c.read_f32_le().unwrap().to_bits(), 0x0807_0605);
    c.seek(0).unwrap();
    assert_eq!(c.read_f64_be().unwrap().to_bits(), 0x0102_0304_0506_0708);
    c.seek(0).unwrap();
    assert_eq!(c.read_f64_le().unwrap().to_bits(), 0x0807_0605_0403_0201);
}
