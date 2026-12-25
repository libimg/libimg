#![no_main]
#![forbid(unsafe_code)]

use std::sync::OnceLock;

use libfuzzer_sys::{Corpus, fuzz_target};
use libimg::ImgContext;
use libimg_codec::{
    CodecFormat, decode_auto, decode_gif_frames, decode_ico_entries, decode_tiff_pages,
    decode_webp_frames,
};
use libimg_core::ResourceBudget;
use libimg_fuzz::{
    CONTAINER_FORMATS, MAX_FUZZ_INPUT_BYTES, assert_decoded_within_budget, fuzz_budget,
    tight_fuzz_budget,
};

struct DecodeContexts {
    budget: ResourceBudget,
    tight: ResourceBudget,
    img: ImgContext,
    img_tight: ImgContext,
}

fn contexts() -> &'static DecodeContexts {
    static CTXS: OnceLock<DecodeContexts> = OnceLock::new();
    CTXS.get_or_init(|| {
        let budget = fuzz_budget();
        let tight = tight_fuzz_budget();
        let img = ImgContext::new(budget.clone()).expect("valid fuzz budget");
        let img_tight = ImgContext::new(tight.clone()).expect("valid tight fuzz budget");
        DecodeContexts {
            budget,
            tight,
            img,
            img_tight,
        }
    })
}

fn exercise_multi_image(fmt: CodecFormat, payload: &[u8], budget: &ResourceBudget) {
    match fmt {
        CodecFormat::Gif => {
            if let Ok(frames) = decode_gif_frames(payload, budget) {
                assert!(frames.len() <= budget.max_frames as usize);
                for f in &frames {
                    assert_decoded_within_budget(&f.image, budget);
                }
            }
        }
        CodecFormat::Tiff => {
            if let Ok(pages) = decode_tiff_pages(payload, budget) {
                assert!(pages.len() <= budget.max_frames as usize);
                for p in &pages {
                    assert_decoded_within_budget(p, budget);
                }
            }
        }
        CodecFormat::Webp => {
            if let Ok(frames) = decode_webp_frames(payload, budget) {
                assert!(frames.len() <= budget.max_frames as usize);
                for f in &frames {
                    assert_decoded_within_budget(f, budget);
                }
            }
        }
        CodecFormat::Ico => {
            if let Ok(entries) = decode_ico_entries(payload, budget) {
                assert!(entries.len() <= budget.max_frames as usize);
                for e in &entries {
                    assert_decoded_within_budget(e, budget);
                }
            }
        }
        _ => {}
    }
}

fuzz_target!(|data: &[u8]| -> Corpus {
    if data.len() > MAX_FUZZ_INPUT_BYTES {
        return Corpus::Reject;
    }

    let ctxs = contexts();

    // 1. Direct raw-seed auto decode (so unprefixed valid container seeds hit deep paths).
    let auto_res = decode_auto(data, &ctxs.budget);
    let ctx_res = ctxs.img.decode_bytes(data);
    match (&auto_res, &ctx_res) {
        (Ok((fmt, a)), Ok(b)) => {
            assert_decoded_within_budget(a, &ctxs.budget);
            assert_eq!(
                a.spec, b.spec,
                "decode_auto vs ImgContext::decode_bytes spec mismatch"
            );
            assert_eq!(
                a.data, b.data,
                "decode_auto vs ImgContext::decode_bytes pixel mismatch"
            );
            exercise_multi_image(*fmt, data, &ctxs.budget);
        }
        (Ok((_, a)), Err(e)) => {
            assert_decoded_within_budget(a, &ctxs.budget);
            panic!("decode_auto succeeded while ImgContext::decode_bytes failed: {e}");
        }
        (Err(e), Ok(b)) => {
            assert_decoded_within_budget(b, &ctxs.budget);
            panic!("ImgContext::decode_bytes succeeded while decode_auto failed: {e}");
        }
        (Err(_), Err(_)) => {}
    }

    // 2. Selector-routed explicit decode across all 18 container-capable formats (including
    //    headerless TGA, vendor camera RAW, and explicit DNG/TIFF/AVIF/ICO/BMP/HDR/EXR/WebP/GIF/
    //    PNG/JPEG/PNM/QOI/farbfeld/DDS/PSD), plus tight-budget mode controlled by bit 7.
    if let Some((&selector, tail)) = data.split_first() {
        let fmt = CONTAINER_FORMATS[(selector as usize & 0x1F) % CONTAINER_FORMATS.len()];
        let (ctx, budget) = if selector & 0x80 != 0 {
            (&ctxs.img_tight, &ctxs.tight)
        } else {
            (&ctxs.img, &ctxs.budget)
        };
        let target = if selector & 0x40 != 0 { data } else { tail };
        if let Ok(img) = ctx.decode_bytes_as(target, fmt) {
            assert_decoded_within_budget(&img, budget);
        }
        if selector & 0x20 != 0 {
            exercise_multi_image(fmt, target, budget);
        }
        if selector & 0x10 != 0
            && let Ok((_, img)) = decode_auto(tail, budget)
        {
            assert_decoded_within_budget(&img, budget);
        }
    }

    Corpus::Keep
});
