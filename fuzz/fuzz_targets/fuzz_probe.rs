#![no_main]
#![forbid(unsafe_code)]

use std::io::Cursor;
use std::sync::OnceLock;

use libfuzzer_sys::{Corpus, fuzz_target};
use libimg::ImgContext;
use libimg_agent::{AgentContext, probe_bytes};
use libimg_codec::{
    PREFLIGHT_HEADER_WINDOW, check_container_prefix_preflight, check_container_preflight,
    check_source_preflight, is_avif_brand, sniff_container,
};
use libimg_core::ResourceBudget;
use libimg_fuzz::{
    MAX_FUZZ_INPUT_BYTES, assert_preflight_within_budget, fuzz_budget, tight_fuzz_budget,
};
use libimg_io::{MeteredSource, SliceSource, StreamSource};

struct ProbeContexts {
    budget: ResourceBudget,
    tight: ResourceBudget,
    img: ImgContext,
    agent: AgentContext,
}

fn contexts() -> &'static ProbeContexts {
    static CTXS: OnceLock<ProbeContexts> = OnceLock::new();
    CTXS.get_or_init(|| {
        let budget = fuzz_budget();
        let tight = tight_fuzz_budget();
        let img = ImgContext::new(budget.clone()).expect("valid fuzz budget");
        let agent = AgentContext::new(budget.clone()).expect("valid agent fuzz budget");
        ProbeContexts {
            budget,
            tight,
            img,
            agent,
        }
    })
}

fuzz_target!(|data: &[u8]| -> Corpus {
    if data.len() > MAX_FUZZ_INPUT_BYTES {
        return Corpus::Reject;
    }

    let ctxs = contexts();
    let _ = sniff_container(data);
    let _ = is_avif_brand(data);

    // Complete-slice preflight vs ImgContext::probe and zero-copy SliceSource parity.
    let preflight = check_container_preflight(data, &ctxs.budget);
    let probed = ctxs.img.probe(data);
    match (&preflight, &probed) {
        (Ok(a), Ok(b)) => {
            assert_eq!(
                a, b,
                "check_container_preflight and ImgContext::probe diverged"
            );
            assert_preflight_within_budget(a, &ctxs.budget);
        }
        (Err(_), Err(_)) => {}
        (a, b) => panic!("preflight/probe status mismatch: {a:?} vs {b:?}"),
    }

    let slice_probe = ctxs.img.probe_source(&SliceSource::new(data));
    if let (Ok(a), Ok(b)) = (&preflight, &slice_probe) {
        assert_eq!(a, b, "slice probe_source diverged from preflight");
    }

    // Incomplete leading-window preflight (as used for streaming inputs > 64 KiB).
    if let Ok(report) = check_container_prefix_preflight(data, false, &ctxs.budget) {
        assert_preflight_within_budget(&report, &ctxs.budget);
    }

    // Non-seekable StreamSource preflight must never read past PREFLIGHT_HEADER_WINDOW.
    let metered_unknown = MeteredSource::new(StreamSource::new(Cursor::new(data)));
    if let Ok(report) = check_source_preflight(&metered_unknown, &ctxs.budget) {
        assert_preflight_within_budget(&report, &ctxs.budget);
    }
    let read_unknown = metered_unknown.meter().snapshot().bytes_read;
    assert!(
        read_unknown <= PREFLIGHT_HEADER_WINDOW as u64
            && read_unknown <= ctxs.budget.max_bytes_read,
        "check_source_preflight read {read_unknown} bytes past header window"
    );

    let metered_known =
        MeteredSource::new(StreamSource::with_len(Cursor::new(data), data.len() as u64));
    if let Ok(report) = ctxs.img.probe_source(&metered_known) {
        assert_preflight_within_budget(&report, &ctxs.budget);
    }
    let read_known = metered_known.meter().snapshot().bytes_read;
    assert!(
        read_known <= PREFLIGHT_HEADER_WINDOW as u64 && read_known <= ctxs.budget.max_bytes_read,
        "ImgContext::probe_source read {read_known} bytes past header window"
    );

    // Agent zero-pixel probe (also checks streaming traps & metadata summary).
    let _ = probe_bytes(data, &ctxs.agent);

    // Tight budget rejection paths (complete and incomplete prefix).
    if let Ok(report) = check_container_preflight(data, &ctxs.tight) {
        assert_preflight_within_budget(&report, &ctxs.tight);
    }
    if let Ok(report) = check_container_prefix_preflight(data, false, &ctxs.tight) {
        assert_preflight_within_budget(&report, &ctxs.tight);
    }

    Corpus::Keep
});
