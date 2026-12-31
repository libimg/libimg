// SPDX-License-Identifier: MIT OR Apache-2.0
// Browser ES-module integration suite exercising all 74 `#[wasm_bindgen]`
// bindings of `libimg-wasm` (`full_raw_hdr` profile), including synthetic DNG
// and vendor camera RAW development and error-path rejection.
//
// Executed live in headless Chrome via `scripts/coverage.sh --ui` (and scored
// statically for `repo_browser_tested`).

function assert(cond, msg) {
  if (!cond) {
    throw new Error(`libimg-wasm browser assertion failed: ${msg}`);
  }
}

function assertEq(actual, expected, msg) {
  if (actual !== expected) {
    throw new Error(
      `libimg-wasm browser assertion failed (${msg}): expected ${String(expected)}, got ${String(actual)}`,
    );
  }
}

function assertThrows(fn, msg) {
  let threw = false;
  try {
    fn();
  } catch {
    threw = true;
  }
  assert(threw, `expected throw: ${msg}`);
}

export function runBrowserBindingsSuite({
  mod,
  dngBytes,
  rawBytes,
  profileToml,
  expected = [],
}) {
  const present = [];
  const missing = [];
  for (const b of expected) {
    let ok = false;
    if (!b.class) {
      ok = typeof mod[b.name] === "function";
    } else {
      const cls = mod[b.class];
      if (typeof cls === "function") {
        if (b.kind === "constructor") ok = true;
        else if (b.kind === "static") ok = typeof cls[b.name] === "function";
        else if (b.kind === "getter") {
          const d = Object.getOwnPropertyDescriptor(cls.prototype, b.name);
          ok = Boolean(d && typeof d.get === "function");
        } else {
          ok = typeof cls.prototype[b.name] === "function";
        }
      }
    }
    (ok ? present : missing).push(b.id);
  }

  const exercised = [];
  const mark = (id) => {
    if (!exercised.includes(id)) exercised.push(id);
  };

  // 1. Profile & codec discovery free functions.
  const profile = mod.active_profile_name();
  mark("active_profile_name");
  assertEq(profile, "full_raw_hdr", "active_profile_name");
  const codecs = JSON.parse(mod.supported_codecs_json());
  mark("supported_codecs_json");
  assert(Array.isArray(codecs) && codecs.includes("png") && codecs.includes("dng") && codecs.includes("raw"), "codecs list");

  // 2. WasmResourceBudget constructors, JSON round-trip, and all 7 getters.
  const budget = new mod.WasmResourceBudget();
  mark("WasmResourceBudget.new");
  const bJson = budget.to_json();
  mark("WasmResourceBudget.to_json");
  const strict = mod.WasmResourceBudget.strict();
  mark("WasmResourceBudget.strict");
  const parsed = mod.WasmResourceBudget.from_json(bJson);
  mark("WasmResourceBudget.from_json");
  assertEq(budget.max_width, 65536, "default max_width");
  mark("WasmResourceBudget.max_width");
  assertEq(budget.max_height, 65536, "default max_height");
  mark("WasmResourceBudget.max_height");
  assertEq(BigInt(budget.max_pixels), 268435456n, "default max_pixels");
  mark("WasmResourceBudget.max_pixels");
  assertEq(BigInt(budget.max_live_bytes), 2147483648n, "wasm32 max_live_bytes");
  mark("WasmResourceBudget.max_live_bytes");
  assertEq(BigInt(budget.max_total_bytes), 3221225472n, "wasm32 max_total_bytes");
  mark("WasmResourceBudget.max_total_bytes");
  assertEq(budget.max_decompressed_ratio, 256, "default max_decompressed_ratio");
  mark("WasmResourceBudget.max_decompressed_ratio");
  assertEq(BigInt(budget.max_bytes_read), 2147483648n, "default max_bytes_read");
  mark("WasmResourceBudget.max_bytes_read");
  assertEq(strict.max_width, 16384, "strict max_width");
  assertEq(parsed.max_width, budget.max_width, "parsed max_width");
  assertThrows(() => mod.WasmResourceBudget.from_json("{bad"), "invalid budget json");
  budget.free();
  strict.free();
  parsed.free();

  // 3. WasmEngine, WasmProbeReport, and WasmDecodedRgba8.
  const rgba = new Uint8Array([
    255, 0, 0, 255, 0, 255, 0, 255,
    0, 0, 255, 255, 255, 255, 255, 255,
  ]);
  const engine = new mod.WasmEngine(null);
  mark("WasmEngine.new");
  assertEq(engine.profile_name(), profile, "engine.profile_name");
  mark("WasmEngine.profile_name");
  assertEq(JSON.parse(engine.supported_codecs_json()).length, codecs.length, "engine.supported_codecs_json");
  mark("WasmEngine.supported_codecs_json");

  const png = engine.encode_from_rgba8(2, 2, rgba, "png");
  mark("WasmEngine.encode_from_rgba8");
  assert(png.length > 8 && png[0] === 0x89 && png[1] === 0x50, "png magic");

  const probe = engine.probe_bytes(png);
  mark("WasmEngine.probe_bytes");
  assertEq(probe.width, 2, "probe.width");
  mark("WasmProbeReport.width");
  assertEq(probe.height, 2, "probe.height");
  mark("WasmProbeReport.height");
  assertEq(probe.container, "png", "probe.container");
  mark("WasmProbeReport.container");
  assert(BigInt(probe.estimated_live_bytes) >= 16n, "probe.estimated_live_bytes");
  mark("WasmProbeReport.estimated_live_bytes");
  assertEq(probe.frames, 1, "probe.frames");
  mark("WasmProbeReport.frames");
  assertEq(probe.progressive_scans, 0, "probe.progressive_scans");
  mark("WasmProbeReport.progressive_scans");
  assert(BigInt(probe.metadata_bytes) >= 0n, "probe.metadata_bytes");
  mark("WasmProbeReport.metadata_bytes");
  assert(BigInt(probe.chunks_or_boxes_inspected) >= 1n, "probe.chunks_or_boxes_inspected");
  mark("WasmProbeReport.chunks_or_boxes_inspected");
  assertEq(probe.has_gain_map, false, "probe.has_gain_map");
  mark("WasmProbeReport.has_gain_map");
  const probeObj = JSON.parse(probe.to_json());
  mark("WasmProbeReport.to_json");
  assertEq(probeObj.width, 2, "probe.to_json width");
  probe.free();

  const dec = engine.decode_to_rgba8(png, "png");
  mark("WasmEngine.decode_to_rgba8");
  assertEq(dec.width, 2, "dec.width");
  mark("WasmDecodedRgba8.width");
  assertEq(dec.height, 2, "dec.height");
  mark("WasmDecodedRgba8.height");
  assertEq(dec.format, "png", "dec.format");
  mark("WasmDecodedRgba8.format");
  assert(typeof dec.color_primaries === "string" && dec.color_primaries.length > 0, "dec.color_primaries");
  mark("WasmDecodedRgba8.color_primaries");
  assert(typeof dec.transfer_function === "string" && dec.transfer_function.length > 0, "dec.transfer_function");
  mark("WasmDecodedRgba8.transfer_function");
  assertEq(dec.has_gain_map, false, "dec.has_gain_map");
  mark("WasmDecodedRgba8.has_gain_map");
  assertEq(dec.has_icc_profile, false, "dec.has_icc_profile");
  mark("WasmDecodedRgba8.has_icc_profile");
  assertEq(dec.has_exif, false, "dec.has_exif");
  mark("WasmDecodedRgba8.has_exif");
  const decCopy = dec.rgba;
  mark("WasmDecodedRgba8.rgba");
  assertEq(decCopy.length, 16, "dec.rgba len");
  assertEq(decCopy[0], 255, "dec.rgba[0]");
  assertEq(decCopy[5], 255, "dec.rgba[5]");
  const decTaken = dec.take_rgba();
  mark("WasmDecodedRgba8.take_rgba");
  assertEq(decTaken.length, 16, "dec.take_rgba len");
  assertEq(decTaken[10], 255, "dec.take_rgba[10]");

  const opOut = engine.apply_op_chain_rgba8(2, 2, rgba, "[]", null);
  mark("WasmEngine.apply_op_chain_rgba8");
  assertEq(opOut.length, 16, "opOut len");

  // 4. Synthetic DNG & vendor camera RAW development (engine + free functions).
  const dngDec = engine.develop_dng_to_rgba8(dngBytes, profileToml);
  mark("WasmEngine.develop_dng_to_rgba8");
  assertEq(dngDec.format, "dng", "engine dng format");
  assert(dngDec.width > 0 && dngDec.height > 0, "engine dng dims");
  assertEq(dngDec.rgba.length, dngDec.width * dngDec.height * 4, "engine dng rgba len");
  const dngW = dngDec.width;
  const dngH = dngDec.height;
  dngDec.free();

  const rawDec = engine.develop_camera_raw_to_rgba8(rawBytes, null);
  mark("WasmEngine.develop_camera_raw_to_rgba8");
  assertEq(rawDec.format, "raw", "engine raw format");
  assert(rawDec.width > 0 && rawDec.height > 0, "engine raw dims");
  assertEq(rawDec.rgba.length, rawDec.width * rawDec.height * 4, "engine raw rgba len");
  const rawW = rawDec.width;
  const rawH = rawDec.height;
  rawDec.free();

  const freeDng = mod.develop_dng_to_rgba8(dngBytes, null, null);
  mark("develop_dng_to_rgba8");
  assertEq(freeDng.format, "dng", "free dng format");
  assertEq(freeDng.width, dngW, "free dng width");
  assertEq(freeDng.height, dngH, "free dng height");
  freeDng.free();

  const freeRaw = mod.develop_camera_raw_to_rgba8(rawBytes, profileToml, null);
  mark("develop_camera_raw_to_rgba8");
  assertEq(freeRaw.format, "raw", "free raw format");
  assertEq(freeRaw.width, rawW, "free raw width");
  assertEq(freeRaw.height, rawH, "free raw height");
  freeRaw.free();

  assertThrows(() => engine.develop_dng_to_rgba8(new Uint8Array([1, 2, 3]), null), "bad dng");
  assertThrows(() => mod.develop_camera_raw_to_rgba8(new Uint8Array([1, 2, 3]), null, null), "bad raw");

  // 5. WasmImageFrame & WasmImageSequence.
  const frame = new mod.WasmImageFrame(2, 2, rgba, 50);
  mark("WasmImageFrame.new");
  frame.set_offset(1, 2);
  mark("WasmImageFrame.set_offset");
  assertEq(frame.x_offset, 1, "frame.x_offset");
  mark("WasmImageFrame.x_offset");
  assertEq(frame.y_offset, 2, "frame.y_offset");
  mark("WasmImageFrame.y_offset");
  frame.set_offset(0, 0);
  const disp = frame.disposal;
  mark("WasmImageFrame.disposal");
  frame.set_disposal(disp);
  mark("WasmImageFrame.set_disposal");
  const blend = frame.blend;
  mark("WasmImageFrame.blend");
  frame.set_blend(blend);
  mark("WasmImageFrame.set_blend");
  assertEq(frame.width, 2, "frame.width");
  mark("WasmImageFrame.width");
  assertEq(frame.height, 2, "frame.height");
  mark("WasmImageFrame.height");
  assertEq(frame.delay_ms, 50, "frame.delay_ms");
  mark("WasmImageFrame.delay_ms");
  assertEq(frame.rgba.length, 16, "frame.rgba len");
  mark("WasmImageFrame.rgba");

  const seq = new mod.WasmImageSequence(2, 2, 1);
  mark("WasmImageSequence.new");
  assertEq(seq.is_empty, true, "seq initially empty");
  mark("WasmImageSequence.is_empty");
  seq.push_frame(frame, null);
  mark("WasmImageSequence.push_frame");
  assertEq(frame.take_rgba().length, 16, "frame.take_rgba len");
  mark("WasmImageFrame.take_rgba");
  assertEq(seq.width, 2, "seq.width");
  mark("WasmImageSequence.width");
  assertEq(seq.height, 2, "seq.height");
  mark("WasmImageSequence.height");
  assertEq(seq.loop_count, 1, "seq.loop_count");
  mark("WasmImageSequence.loop_count");
  assertEq(seq.len, 1, "seq.len");
  mark("WasmImageSequence.len");
  assertEq(seq.is_empty, false, "seq non-empty");
  assertEq(BigInt(seq.total_rgba_bytes), 16n, "seq.total_rgba_bytes");
  mark("WasmImageSequence.total_rgba_bytes");
  const f0 = seq.frame(0);
  mark("WasmImageSequence.frame");
  assert(f0 !== undefined && f0.delay_ms === 50, "seq.frame(0)");
  f0.free();

  const gif = engine.encode_frames(seq, "gif");
  mark("WasmEngine.encode_frames");
  assert(gif.length > 6, "gif bytes");
  const decSeq = engine.decode_frames(gif);
  mark("WasmEngine.decode_frames");
  assertEq(decSeq.len, 1, "decSeq.len");
  decSeq.free();

  // 6. Remaining stateless free functions.
  const fp = mod.probe_bytes(png, null);
  mark("probe_bytes");
  assertEq(fp.container, "png", "free probe container");
  fp.free();
  const fd = mod.decode_to_rgba8(png, null, null);
  mark("decode_to_rgba8");
  assertEq(fd.width, 2, "free decode width");
  fd.free();
  const fe = mod.encode_from_rgba8(2, 2, rgba, "png", null);
  mark("encode_from_rgba8");
  assert(fe.length > 8, "free encode len");
  const fop = mod.apply_op_chain_rgba8(2, 2, rgba, "[]", null, null);
  mark("apply_op_chain_rgba8");
  assertEq(fop.length, 16, "free op len");
  const fgif = mod.encode_frames(seq, "gif", null);
  mark("encode_frames");
  const fseq = mod.decode_frames(fgif, null);
  mark("decode_frames");
  assertEq(fseq.len, 1, "free decode_frames len");
  fseq.free();

  seq.free();
  engine.free();

  return {
    ok: true,
    profile,
    codec_count: codecs.length,
    present,
    missing,
    exercised,
  };
}
