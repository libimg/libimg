#![forbid(unsafe_code)]

//! Behavioral contract tests for `libimg-ir` (`dag`, `mask_ops`, `opchain`,
//! `mask_topology`, `mask_filters`, and `mask`), including exact boundary
//! assertions for mutation testing of `dag.rs`.

use libimg_core::{
    BudgetKind, DecodeCapabilities, ImageSpec, ImgError, PixelFormat, ResourceBudget, SampleType,
    SeekTier,
};
use libimg_io::{ByteRange, RangeCoalescer};
use libimg_ir::{
    AlphaPrecision, AlphaSlabVec, BinaryTile, BlendMode, CompiledDagStage, CompiledOpChain,
    Connectivity, DagGraph, DagNode, DagPlan, ImageViewF32, ImageViewF32Mut, MASK_TILE_PIXELS,
    MAX_OPCHAIN_LEN, Mask, MaskBuilder, Op, OpChain, RangePredicate, RectU32, RleRun, StencilMode,
    StencilSpec, TileByteMap, TileTag, ToneMapCurve, active_area, apply_masked, apply_masked_fn,
    blend, boundary, close, connected_components, convolve, crop, difference, dilate, erode,
    feather_gaussian, feather_smoothstep, fill_holes, filter_islands, flip_h, flip_v, from_bitmap,
    from_predicate, from_predicate_fn, from_rect, from_rects, from_rle, gaussian_blur,
    gaussian_kernel_1d, halo_expand, histogram, intersect, intersect_mul, invert, mask_pyramid,
    mean_var, min_max, morph_gradient, open, remap, rotate90, signed_distance, split_islands, sum,
    threshold, to_rle, to_tiles, translate, union, unsharp, xor,
};

#[test]
fn dag_stencil_and_node_validation_and_halo_boundaries() {
    let mode = StencilMode::ReadThrough;

    // GaussianBlur sigma in [0.0, 256.0].
    for (sigma, ok) in [
        (0.0, true),
        (1.0, true),
        (256.0, true),
        (-0.001, false),
        (256.001, false),
        (f32::NAN, false),
        (f32::INFINITY, false),
        (f32::NEG_INFINITY, false),
    ] {
        let s = StencilSpec::GaussianBlur { sigma, mode };
        assert_eq!(s.validate().is_ok(), ok, "gaussian sigma={sigma}");
    }
    assert_eq!(
        StencilSpec::GaussianBlur { sigma: 0.0, mode }.halo_radius(),
        (0, 0)
    );
    assert_eq!(
        StencilSpec::GaussianBlur { sigma: -1.0, mode }.halo_radius(),
        (0, 0)
    );
    let g_r = ((gaussian_kernel_1d(2.0).len() - 1) / 2) as u32;
    assert!(g_r >= 2);
    assert_eq!(
        StencilSpec::GaussianBlur { sigma: 2.0, mode }.halo_radius(),
        (g_r, g_r)
    );

    // Unsharp boundaries.
    for (sigma, amount, threshold, ok) in [
        (0.0, 0.0, 0.0, true),
        (256.0, -1.5, 0.5, true),
        (-0.1, 1.0, 0.0, false),
        (256.1, 1.0, 0.0, false),
        (f32::NAN, 1.0, 0.0, false),
        (1.0, f32::NAN, 0.0, false),
        (1.0, f32::INFINITY, 0.0, false),
        (1.0, 1.0, f32::NAN, false),
        (1.0, 1.0, -0.001, false),
    ] {
        let s = StencilSpec::Unsharp {
            sigma,
            amount,
            threshold,
            mode,
        };
        assert_eq!(
            s.validate().is_ok(),
            ok,
            "unsharp ({sigma},{amount},{threshold})"
        );
    }
    assert_eq!(
        StencilSpec::Unsharp {
            sigma: 0.0,
            amount: 1.0,
            threshold: 0.0,
            mode,
        }
        .halo_radius(),
        (0, 0)
    );
    assert_eq!(
        StencilSpec::Unsharp {
            sigma: 2.0,
            amount: 1.0,
            threshold: 0.0,
            mode,
        }
        .halo_radius(),
        (g_r, g_r)
    );

    // Separable kernel boundaries (non-zero odd, <= 513, finite).
    assert!(
        StencilSpec::Separable {
            kernel_x: vec![],
            kernel_y: vec![1.0],
            mode
        }
        .validate()
        .is_err()
    );
    assert!(
        StencilSpec::Separable {
            kernel_x: vec![1.0],
            kernel_y: vec![],
            mode
        }
        .validate()
        .is_err()
    );
    assert!(
        StencilSpec::Separable {
            kernel_x: vec![0.5, 0.5],
            kernel_y: vec![1.0],
            mode
        }
        .validate()
        .is_err()
    );
    assert!(
        StencilSpec::Separable {
            kernel_x: vec![1.0],
            kernel_y: vec![0.5, 0.5],
            mode
        }
        .validate()
        .is_err()
    );
    assert!(
        StencilSpec::Separable {
            kernel_x: vec![1.0; 513],
            kernel_y: vec![1.0; 513],
            mode
        }
        .validate()
        .is_ok()
    );
    assert!(
        StencilSpec::Separable {
            kernel_x: vec![1.0; 515],
            kernel_y: vec![1.0],
            mode
        }
        .validate()
        .is_err()
    );
    assert!(
        StencilSpec::Separable {
            kernel_x: vec![1.0],
            kernel_y: vec![1.0; 515],
            mode
        }
        .validate()
        .is_err()
    );
    assert!(
        StencilSpec::Separable {
            kernel_x: vec![f32::NAN],
            kernel_y: vec![1.0],
            mode
        }
        .validate()
        .is_err()
    );
    assert!(
        StencilSpec::Separable {
            kernel_x: vec![1.0],
            kernel_y: vec![f32::INFINITY],
            mode
        }
        .validate()
        .is_err()
    );
    let sep = StencilSpec::Separable {
        kernel_x: vec![0.2; 5],
        kernel_y: vec![0.1; 7],
        mode,
    };
    assert!(sep.validate().is_ok());
    assert_eq!(sep.halo_radius(), (2, 3));

    // DagNode validation & halo_radius.
    let op_node = DagNode::OpChain(OpChain::new().push(Op::Invert));
    assert!(op_node.validate().is_ok());
    assert_eq!(op_node.halo_radius(), (0, 0));
    let st_node = DagNode::Stencil(sep);
    assert!(st_node.validate().is_ok());
    assert_eq!(st_node.halo_radius(), (2, 3));

    assert!(
        DagNode::HostSpanHook {
            name: "   ".into(),
            halo_x: 0,
            halo_y: 0
        }
        .validate()
        .is_err()
    );
    assert!(
        DagNode::HostSpanHook {
            name: "h".into(),
            halo_x: 512,
            halo_y: 512
        }
        .validate()
        .is_ok()
    );
    assert!(
        DagNode::HostSpanHook {
            name: "h".into(),
            halo_x: 513,
            halo_y: 0
        }
        .validate()
        .is_err()
    );
    assert!(
        DagNode::HostSpanHook {
            name: "h".into(),
            halo_x: 0,
            halo_y: 513
        }
        .validate()
        .is_err()
    );
    let hook = DagNode::HostSpanHook {
        name: "hook".into(),
        halo_x: 3,
        halo_y: 5,
    };
    assert_eq!(hook.halo_radius(), (3, 5));
}

#[test]
fn dag_compile_fusion_tile_byte_map_and_plan_backward_all_tiers() {
    let budget = ResourceBudget::default();

    // TileByteMap contracts.
    let tight_tiles = ResourceBudget {
        max_tile_count: 3,
        ..budget.clone()
    };
    assert!(matches!(
        TileByteMap::new((2, 2), vec![None; 4], &tight_tiles),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::TileCount,
            ..
        })
    ));
    let exact_tiles = ResourceBudget {
        max_tile_count: 4,
        ..budget.clone()
    };
    assert!(TileByteMap::new((2, 2), vec![None; 3], &exact_tiles).is_err());
    let r0 = ByteRange::new(0, 10).unwrap();
    let r1 = ByteRange::new(20, 10).unwrap();
    let r2 = ByteRange::new(100, 10).unwrap();
    let r3 = ByteRange::new(200, 10).unwrap();
    let tmap = TileByteMap::new(
        (2, 2),
        vec![Some(r0), Some(r1), Some(r2), Some(r3)],
        &exact_tiles,
    )
    .unwrap();
    assert_eq!(tmap.get(0, 0), Some(r0));
    assert_eq!(tmap.get(1, 0), Some(r1));
    assert_eq!(tmap.get(0, 1), Some(r2));
    assert_eq!(tmap.get(1, 1), Some(r3));
    assert_eq!(tmap.get(2, 0), None);
    assert_eq!(tmap.get(0, 2), None);

    // DagGraph::default, version check, depth boundary, adjacent OpChain fusion, HostSpanHook barrier.
    let bad_ver = DagGraph {
        version: "libimg.dag@v999".into(),
        ..DagGraph::default()
    };
    assert!(bad_ver.compile(&budget).is_err());

    let g = DagGraph::default()
        .push(DagNode::OpChain(OpChain::new().push(Op::Invert)))
        .push(DagNode::OpChain(OpChain::new().push(Op::Invert)))
        .push(DagNode::HostSpanHook {
            name: "bar".into(),
            halo_x: 1,
            halo_y: 0,
        })
        .push(DagNode::OpChain(OpChain::new().push(Op::Invert)));
    assert!(matches!(
        g.compile(&ResourceBudget {
            max_recursion_depth: 3,
            ..budget.clone()
        }),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::RecursionDepth,
            ..
        })
    ));
    let compiled = g
        .compile(&ResourceBudget {
            max_recursion_depth: 4,
            ..budget.clone()
        })
        .unwrap();
    assert_eq!(compiled.stages.len(), 3);
    assert_eq!(compiled.stages[0].halo_radius(), (0, 0));
    assert_eq!(compiled.stages[1].halo_radius(), (1, 0));
    assert!(
        matches!(compiled.stages[1], CompiledDagStage::HostSpanHook { ref name, halo_x: 1, halo_y: 0 } if name == "bar")
    );

    // Asymmetric halo_x=1, halo_y=0 and halo_x=0, halo_y=1 both expand (kills && -> || mutant).
    let px_mask = from_rect(
        (64, 64),
        RectU32::new(10, 10, 1, 1).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    let caps_shape = DecodeCapabilities {
        seek_tier: SeekTier::TierATile2D,
        tile_grid: None,
        tile_shape: Some((32, 32)),
        ..DecodeCapabilities::default()
    };
    let plan_x = compiled
        .plan_backward(
            &px_mask,
            &caps_shape,
            None,
            RangeCoalescer::default(),
            None,
            &budget,
        )
        .unwrap();
    assert_eq!(plan_x.stage_masks.len(), 4);
    assert_eq!(active_area(&plan_x.stage_masks[0]), 3); // (9..=11, 10)
    assert_eq!(plan_x.required_source_tiles, vec![(0, 0)]);
    assert_eq!(plan_x.total_source_tiles, 4);
    assert_eq!(plan_x.skipped_source_tiles, 3);
    assert!((plan_x.active_tile_fraction() - 0.25).abs() < 1e-12);
    assert!(plan_x.coalesced_spans.is_empty());

    let gy = DagGraph::new()
        .push(DagNode::HostSpanHook {
            name: "vy".into(),
            halo_x: 0,
            halo_y: 1,
        })
        .compile(&budget)
        .unwrap();
    let plan_y = gy
        .plan_backward(
            &px_mask,
            &caps_shape,
            None,
            RangeCoalescer::default(),
            None,
            &budget,
        )
        .unwrap();
    assert_eq!(active_area(&plan_y.stage_masks[0]), 3); // (10, 9..=11)

    // Sub-64x64 codec tile projection hits exact pixel-level loop (L603-611) for non-full tile.
    let id_dag = DagGraph::new().compile(&budget).unwrap();
    let br_mask = from_rect(
        (64, 64),
        RectU32::new(32, 32, 1, 1).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    let plan_br = id_dag
        .plan_backward(
            &br_mask,
            &caps_shape,
            Some(&tmap),
            RangeCoalescer::default(),
            Some(500),
            &budget,
        )
        .unwrap();
    assert_eq!(plan_br.required_source_tiles, vec![(1, 1)]);
    assert_eq!(plan_br.required_byte_ranges, vec![r3]);

    // Full mask tile spanning 2x2 sub-tiles hits fast path.
    let full_64 = Mask::new_full((64, 64), AlphaPrecision::U8, &budget).unwrap();
    let plan_full = id_dag
        .plan_backward(
            &full_64,
            &caps_shape,
            None,
            RangeCoalescer::default(),
            None,
            &budget,
        )
        .unwrap();
    assert_eq!(
        plan_full.required_source_tiles,
        vec![(0, 0), (1, 0), (0, 1), (1, 1)]
    );
    assert_eq!(plan_full.active_tile_fraction(), 1.0);

    // Empty mask -> 0 required tiles, and zero-total DagPlan fraction == 0.0.
    let empty_64 = Mask::new_empty((64, 64), AlphaPrecision::U8, &budget).unwrap();
    let plan_empty = id_dag
        .plan_backward(
            &empty_64,
            &caps_shape,
            Some(&tmap),
            RangeCoalescer::default(),
            None,
            &budget,
        )
        .unwrap();
    assert!(plan_empty.required_source_tiles.is_empty());
    assert_eq!(plan_empty.active_tile_fraction(), 0.0);
    let zero_plan = DagPlan {
        total_source_tiles: 0,
        ..plan_empty
    };
    assert_eq!(zero_plan.active_tile_fraction(), 0.0);

    // All SeekTier variants.
    let caps_single = DecodeCapabilities {
        seek_tier: SeekTier::TierATile2D,
        tile_grid: None,
        tile_shape: None,
        ..DecodeCapabilities::default()
    };
    let m128 = from_rect(
        (128, 128),
        RectU32::new(10, 10, 1, 1).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    assert_eq!(
        id_dag
            .plan_backward(
                &m128,
                &caps_single,
                None,
                RangeCoalescer::default(),
                None,
                &budget
            )
            .unwrap()
            .required_source_tiles
            .len(),
        4
    );
    let caps_strip = DecodeCapabilities {
        seek_tier: SeekTier::TierBStrip1D,
        tile_grid: Some((2, 2)),
        tile_shape: None,
        ..DecodeCapabilities::default()
    };
    assert_eq!(
        id_dag
            .plan_backward(
                &br_mask,
                &caps_strip,
                None,
                RangeCoalescer::default(),
                None,
                &budget
            )
            .unwrap()
            .required_source_tiles,
        vec![(0, 1), (1, 1)]
    );
    let caps_seq_abort = DecodeCapabilities {
        seek_tier: SeekTier::TierCSequential,
        tile_grid: Some((2, 2)),
        tile_shape: Some((32, 32)),
        early_abort_scanline: true,
        ..DecodeCapabilities::default()
    };
    // Exact bottom boundary y=31 -> row 0 only; y=32 -> rows 0 and 1.
    let m_y31 = from_rect(
        (64, 64),
        RectU32::new(0, 31, 1, 1).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    assert_eq!(
        id_dag
            .plan_backward(
                &m_y31,
                &caps_seq_abort,
                None,
                RangeCoalescer::default(),
                None,
                &budget
            )
            .unwrap()
            .required_source_tiles,
        vec![(0, 0), (1, 0)]
    );
    assert_eq!(
        id_dag
            .plan_backward(
                &br_mask,
                &caps_seq_abort,
                None,
                RangeCoalescer::default(),
                None,
                &budget
            )
            .unwrap()
            .required_source_tiles
            .len(),
        4
    );
    let caps_seq_full = DecodeCapabilities {
        early_abort_scanline: false,
        ..caps_seq_abort
    };
    assert_eq!(
        id_dag
            .plan_backward(
                &m_y31,
                &caps_seq_full,
                None,
                RangeCoalescer::default(),
                None,
                &budget
            )
            .unwrap()
            .required_source_tiles
            .len(),
        4
    );
    let caps_mp = DecodeCapabilities {
        seek_tier: SeekTier::TierCMinusMultiPass,
        ..caps_seq_abort
    };
    assert_eq!(
        id_dag
            .plan_backward(
                &m_y31,
                &caps_mp,
                None,
                RangeCoalescer::default(),
                None,
                &budget
            )
            .unwrap()
            .required_source_tiles
            .len(),
        4
    );

    // Invalid capabilities, grid mismatch, and budget errors.
    for bad_caps in [
        DecodeCapabilities {
            tile_shape: Some((0, 32)),
            ..caps_shape
        },
        DecodeCapabilities {
            tile_shape: Some((32, 0)),
            ..caps_shape
        },
        DecodeCapabilities {
            tile_grid: Some((0, 2)),
            ..caps_shape
        },
        DecodeCapabilities {
            tile_grid: Some((2, 0)),
            ..caps_shape
        },
    ] {
        assert!(
            id_dag
                .plan_backward(
                    &px_mask,
                    &bad_caps,
                    None,
                    RangeCoalescer::default(),
                    None,
                    &budget
                )
                .is_err()
        );
    }
    let bad_tmap = TileByteMap::new((1, 2), vec![None, None], &budget).unwrap();
    assert!(
        id_dag
            .plan_backward(
                &px_mask,
                &caps_shape,
                Some(&bad_tmap),
                RangeCoalescer::default(),
                None,
                &budget
            )
            .is_err()
    );

    let tiny_live = ResourceBudget {
        max_live_bytes: 3,
        max_total_bytes: 10,
        ..budget.clone()
    };
    assert!(matches!(
        id_dag.plan_backward(
            &px_mask,
            &caps_shape,
            None,
            RangeCoalescer::default(),
            None,
            &tiny_live
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    let exact_live = ResourceBudget {
        max_live_bytes: 4,
        max_total_bytes: 10,
        ..budget.clone()
    };
    assert!(
        id_dag
            .plan_backward(
                &px_mask,
                &caps_shape,
                None,
                RangeCoalescer::default(),
                None,
                &exact_live
            )
            .is_ok()
    );

    // Required bytes overflow, required bytes > max_bytes_read, range requests, coalesced bytes > max_bytes_read.
    let ov_map = TileByteMap::new(
        (2, 2),
        vec![
            Some(ByteRange::new(0, u64::MAX).unwrap()),
            Some(ByteRange::new(0, 1).unwrap()),
            None,
            None,
        ],
        &budget,
    )
    .unwrap();
    assert!(matches!(
        id_dag.plan_backward(
            &full_64,
            &caps_shape,
            Some(&ov_map),
            RangeCoalescer::default(),
            None,
            &budget
        ),
        Err(ImgError::IntegerOverflow { .. })
    ));
    let two_mask = from_rect(
        (64, 64),
        RectU32::new(0, 0, 64, 1).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    let no_merge = RangeCoalescer {
        max_gap: 0,
        max_span: 0,
        align: 1,
    };
    let merge = RangeCoalescer {
        max_gap: 64,
        max_span: 1024,
        align: 1,
    };
    // r0=(0,10), r1=(20,10): raw=20, coalesced=30.
    assert!(matches!(
        id_dag.plan_backward(
            &two_mask,
            &caps_shape,
            Some(&tmap),
            no_merge,
            None,
            &ResourceBudget {
                max_bytes_read: 19,
                ..budget.clone()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::BytesRead,
            ..
        })
    ));
    assert!(
        id_dag
            .plan_backward(
                &two_mask,
                &caps_shape,
                Some(&tmap),
                no_merge,
                None,
                &ResourceBudget {
                    max_bytes_read: 20,
                    max_range_requests: 2,
                    ..budget.clone()
                }
            )
            .is_ok()
    );
    assert!(matches!(
        id_dag.plan_backward(
            &two_mask,
            &caps_shape,
            Some(&tmap),
            no_merge,
            None,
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
    assert!(matches!(
        id_dag.plan_backward(
            &two_mask,
            &caps_shape,
            Some(&tmap),
            merge,
            None,
            &ResourceBudget {
                max_bytes_read: 29,
                ..budget.clone()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::BytesRead,
            ..
        })
    ));
    assert!(
        id_dag
            .plan_backward(
                &two_mask,
                &caps_shape,
                Some(&tmap),
                merge,
                None,
                &ResourceBudget {
                    max_bytes_read: 30,
                    ..budget.clone()
                }
            )
            .is_ok()
    );
}

#[test]
fn mask_ops_views_predicates_u16_alpha_and_algebra_contracts() {
    let budget = ResourceBudget::default();
    let mut px = vec![
        [0.1, 0.8, 0.2, 0.5],
        [0.5, 0.5, 0.5, 1.0],
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 0.25],
    ];
    assert!(ImageViewF32::new(0, 2, &px).is_err());
    assert!(ImageViewF32::new(2, 2, &px[..3]).is_err());
    assert!(ImageViewF32Mut::new(2, 2, &mut px[..3]).is_err());
    let rgb_spec = ImageSpec::new(2, 2, PixelFormat::RGB8).unwrap();
    let rgba_spec = ImageSpec::new(2, 2, PixelFormat::RGBA_F32).unwrap();
    assert!(ImageViewF32::from_spec(&rgb_spec, &px).is_err());
    assert!(ImageViewF32Mut::from_spec(&rgb_spec, &mut px).is_err());
    let mv = ImageViewF32Mut::from_spec(&rgba_spec, &mut px).unwrap();
    let view = mv.as_view();
    assert_eq!((view.width, view.height), (2, 2));

    // RangePredicate validation & matching.
    assert!(
        RangePredicate::Luminance { min: 0.8, max: 0.2 }
            .validate()
            .is_err()
    );
    assert!(
        RangePredicate::Luminance {
            min: f32::NAN,
            max: 1.0
        }
        .validate()
        .is_err()
    );
    assert!(
        RangePredicate::Channel {
            channel: 4,
            min: 0.0,
            max: 1.0
        }
        .validate()
        .is_err()
    );
    assert!(
        RangePredicate::Channel {
            channel: 1,
            min: 0.9,
            max: 0.1
        }
        .validate()
        .is_err()
    );
    assert_eq!(
        active_area(
            &from_predicate(
                &view,
                RangePredicate::Channel {
                    channel: 1,
                    min: 0.7,
                    max: 1.0
                },
                AlphaPrecision::U8,
                &budget
            )
            .unwrap()
        ),
        2
    );
    assert_eq!(
        active_area(
            &from_predicate(
                &view,
                RangePredicate::Chroma { min: 0.5, max: 1.0 },
                AlphaPrecision::U8,
                &budget
            )
            .unwrap()
        ),
        1
    );
    assert_eq!(
        active_area(
            &from_predicate(
                &view,
                RangePredicate::Alpha { min: 0.4, max: 0.6 },
                AlphaPrecision::U8,
                &budget
            )
            .unwrap()
        ),
        1
    );

    // from_predicate_fn U8 & U16 partial alpha.
    let pa_u8 = from_predicate_fn(
        &view,
        |x, y, _| {
            if x == 0 && y == 0 {
                0.5
            } else if x == 1 && y == 1 {
                1.0
            } else {
                0.0
            }
        },
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    let pa_u16 = from_predicate_fn(
        &view,
        |x, y, _| {
            if x == 0 && y == 0 {
                0.25
            } else if x == 0 && y == 1 {
                0.75
            } else {
                0.0
            }
        },
        AlphaPrecision::U16,
        &budget,
    )
    .unwrap();
    let pb_u16 = from_predicate_fn(&view, |_, _, _| 0.5, AlphaPrecision::U16, &budget).unwrap();
    assert_eq!(pa_u16.alpha_precision(), AlphaPrecision::U16);

    // from_rects with empty + overlapping full tile.
    let mr = from_rects(
        (64, 64),
        &[
            RectU32::new(0, 0, 0, 0).unwrap(),
            RectU32::new(0, 0, 64, 64).unwrap(),
            RectU32::new(2, 2, 4, 4).unwrap(),
        ],
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    assert_eq!(active_area(&mr), 4096);
    assert_eq!(to_tiles(&mr).len(), 1);

    // from_rle & from_bitmap errors and zero-len/zero-alpha runs.
    let rle_ok = from_rle(
        (4, 4),
        &[
            RleRun {
                y: 0,
                x_start: 0,
                len: 0,
                alpha: 65535,
            },
            RleRun {
                y: 0,
                x_start: 0,
                len: 2,
                alpha: 0,
            },
        ],
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    assert!(to_rle(&rle_ok).is_empty());
    assert!(
        from_rle(
            (4, 4),
            &[RleRun {
                y: 4,
                x_start: 0,
                len: 1,
                alpha: 1
            }],
            AlphaPrecision::U8,
            &budget
        )
        .is_err()
    );
    assert!(
        from_rle(
            (4, 4),
            &[RleRun {
                y: 0,
                x_start: u32::MAX,
                len: 2,
                alpha: 1
            }],
            AlphaPrecision::U8,
            &budget
        )
        .is_err()
    );
    assert!(
        from_rle(
            (4, 4),
            &[RleRun {
                y: 0,
                x_start: 3,
                len: 2,
                alpha: 1
            }],
            AlphaPrecision::U8,
            &budget
        )
        .is_err()
    );
    assert!(from_bitmap((16, 2), &[0; 4], 1, true, AlphaPrecision::U8, &budget).is_err());
    assert!(from_bitmap((8, 2), &[0; 1], 1, false, AlphaPrecision::U8, &budget).is_err());
    assert!(
        from_bitmap(
            (8, 2),
            &[0; 2],
            usize::MAX,
            false,
            AlphaPrecision::U8,
            &budget
        )
        .is_err()
    );
    let bm_lsb = from_bitmap(
        (8, 1),
        &[0b0000_0101],
        1,
        false,
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    assert_eq!(bm_lsb.pixel_alpha_u16(0, 0), 65535);
    assert_eq!(bm_lsb.pixel_alpha_u16(1, 0), 0);
    assert_eq!(bm_lsb.pixel_alpha_u16(2, 0), 65535);

    // Algebra: dim mismatch, U8/U16 partial alpha ops, copy PartialAlpha tile, Empty^Full.
    assert!(union(&pa_u8, &rle_ok, &budget).is_err());
    let u = union(&pa_u16, &pb_u16, &budget).unwrap();
    assert_eq!(u.alpha_precision(), AlphaPrecision::U16);
    assert!(u.pixel_alpha_u16(0, 0) > 30_000);
    assert!(
        intersect(&pa_u16, &pb_u16, &budget)
            .unwrap()
            .pixel_alpha_u16(0, 0)
            < 20_000
    );
    assert!(
        intersect_mul(&pa_u16, &pb_u16, &budget)
            .unwrap()
            .pixel_alpha_u16(0, 0)
            < 10_000
    );
    assert!(
        difference(&pb_u16, &pa_u16, &budget)
            .unwrap()
            .pixel_alpha_u16(0, 0)
            > 20_000
    );
    assert!(
        xor(&pa_u16, &pb_u16, &budget)
            .unwrap()
            .pixel_alpha_u16(0, 0)
            > 0
    );
    let e2 = Mask::new_empty((2, 2), AlphaPrecision::U8, &budget).unwrap();
    let f2 = Mask::new_full((2, 2), AlphaPrecision::U8, &budget).unwrap();
    assert_eq!(active_area(&xor(&e2, &f2, &budget).unwrap()), 4);
    assert_eq!(
        union(&pa_u8, &e2, &budget).unwrap().pixel_alpha_u16(0, 0),
        pa_u8.pixel_alpha_u16(0, 0)
    );
    assert_eq!(
        union(&pa_u16, &e2, &budget).unwrap().pixel_alpha_u16(0, 0),
        pa_u16.pixel_alpha_u16(0, 0)
    );

    // Invert, threshold, remap across Empty/Full/PartialBinary/PartialAlpha (U8 & U16).
    let inv8 = invert(&pa_u8, &budget).unwrap();
    assert_eq!(inv8.pixel_alpha_u16(1, 0), 65535);
    let inv16 = invert(&pa_u16, &budget).unwrap();
    assert_eq!(inv16.pixel_alpha_u16(1, 0), 65535);
    assert_eq!(active_area(&threshold(&pa_u16, 0, &budget).unwrap()), 4);
    assert_eq!(
        active_area(&threshold(&pa_u16, 30_000, &budget).unwrap()),
        1
    );

    let mut b = MaskBuilder::new((128, 128), AlphaPrecision::U16, &budget).unwrap();
    b.set_full(0, 0);
    let mut bin = BinaryTile::EMPTY;
    bin.rows[0] = 0b11;
    b.set_binary(1, 0, bin).unwrap();
    let mut at = [0u16; MASK_TILE_PIXELS];
    at[0] = 40_000;
    at[1] = 10_000;
    b.set_alpha_u16(0, 1, at).unwrap();
    let mixed = b.build(&budget).unwrap();
    let th = threshold(&mixed, 20_000, &budget).unwrap();
    assert_eq!(active_area(&th), 4096 + 2 + 1);
    assert!(remap(&mixed, 0.5, 0.5, 0.0, 1.0, &budget).is_err());
    assert!(remap(&mixed, f32::NAN, 1.0, 0.0, 1.0, &budget).is_err());
    let rm_inv = remap(&mixed, 0.0, 1.0, 1.0, 0.0, &budget).unwrap();
    assert_eq!(rm_inv.pixel_alpha_u16(100, 100), 65535);
    assert_eq!(rm_inv.pixel_alpha_u16(0, 0), 0);
    let rm_mid = remap(&mixed, 0.0, 1.0, 0.25, 0.75, &budget).unwrap();
    assert!(rm_mid.pixel_alpha_u16(100, 100) > 10_000 && rm_mid.pixel_alpha_u16(100, 100) < 20_000);
    assert!(rm_mid.pixel_alpha_u16(0, 0) > 45_000 && rm_mid.pixel_alpha_u16(0, 0) < 55_000);
    let rm_hi = remap(&mixed, 0.0, 1.0, 0.0, 1.0, &budget).unwrap();
    assert_eq!(rm_hi.pixel_alpha_u16(0, 0), 65535);
}

#[test]
fn opchain_topology_and_filters_edge_contracts() {
    let budget = ResourceBudget::default();

    // OpChain & CompiledOpChain.
    let empty_c = CompiledOpChain::empty();
    assert!(empty_c.is_identity());
    assert!(empty_c.stages().is_empty());
    assert!(!empty_c.has_coord_dependent_stage());

    let mut chain = OpChain::from_ops(vec![
        Op::Levels {
            in_min: [0.0; 4],
            in_max: [1.0; 4],
            gamma: [1.0; 4],
            out_min: [0.1; 4],
            out_max: [0.9; 4],
        },
        Op::Swizzle {
            order: [2, 1, 0, 3],
        },
        Op::Swizzle {
            order: [2, 1, 0, 3],
        }, // composes back to identity
        Op::DepthConvert {
            from: SampleType::U8,
            to: SampleType::U8,
        },
        Op::DepthConvert {
            from: SampleType::F32,
            to: SampleType::U8,
        },
        Op::ToneMap {
            curve: ToneMapCurve::default(),
            exposure_ev: 0.0,
            white_point: 4.0,
            chroma_preserve: 0.5,
        },
        Op::MaskLerp {
            target: [1.0, 0.0, 0.0, 1.0],
            amount: 0.25,
        },
    ])
    .unwrap();
    assert!(!chain.is_empty());
    chain
        .try_push(Op::Dither {
            levels: 16,
            seed: 7,
        })
        .unwrap();
    assert_eq!(chain.len(), 8);
    let comp = chain.compile().unwrap();
    assert!(comp.has_coord_dependent_stage());
    assert_eq!(comp.raw_op_count(), 8);
    let mut span = [[0.2, 0.4, 0.6, 1.0]; 4];
    comp.eval_stage_span_inplace(0, 0, 0, &mut span);
    comp.eval_stage_span_inplace(999, 0, 0, &mut span); // out-of-range no-op
    let mut mspan = [[0.2, 0.4, 0.6, 1.0]; 4];
    let orig = mspan[0];
    comp.eval_span_masked_alpha(0, 0, &mut mspan, &[0.0, 0.5, 1.0, 0.25]);
    assert_eq!(mspan[0], orig);
    assert_ne!(mspan[2], orig);
    empty_c.eval_span_masked_alpha(0, 0, &mut mspan, &[1.0, 1.0, 1.0, 1.0]);

    let too_long = OpChain {
        ops: vec![Op::Invert; MAX_OPCHAIN_LEN + 1],
    };
    assert!(too_long.compile().is_err());

    // Topology: cross-tile 8-connected components, partial alpha, boundary, fill_holes, morphology.
    let mut tb = MaskBuilder::new((128, 128), AlphaPrecision::U16, &budget).unwrap();
    let mut a_tile = [0u16; MASK_TILE_PIXELS];
    a_tile[63 * 64 + 63] = 30_000;
    tb.set_alpha_u16(0, 0, a_tile).unwrap();
    let mut b_tile = [0u16; MASK_TILE_PIXELS];
    b_tile[0] = 50_000;
    tb.set_alpha_u16(1, 1, b_tile).unwrap();
    tb.set_full(1, 0);
    let tm = tb.build(&budget).unwrap();
    let ccl4 = connected_components(&tm, Connectivity::Four);
    let ccl8 = connected_components(&tm, Connectivity::Eight);
    assert!(ccl8.components.len() <= ccl4.components.len());
    assert_eq!(ccl8.label_at(200, 200), None);
    assert_eq!(ccl8.label_at(0, 0), None);
    assert!(ccl8.label_at(64, 0).is_some());
    let filt = filter_islands(&tm, Connectivity::Eight, 1, 10_000, &budget).unwrap();
    assert_eq!(active_area(&filt), active_area(&tm));
    let _ = split_islands(&tm, Connectivity::Four, &budget).unwrap();
    let b4 = boundary(&tm, Connectivity::Four, &budget).unwrap();
    let b8 = boundary(&tm, Connectivity::Eight, &budget).unwrap();
    assert!(active_area(&b4) > 0 && active_area(&b8) > 0);
    let e128 = Mask::new_empty((128, 128), AlphaPrecision::U8, &budget).unwrap();
    assert!(
        fill_holes(&e128, Connectivity::Four, &budget)
            .unwrap()
            .is_empty()
    );
    assert!(
        boundary(&e128, Connectivity::Eight, &budget)
            .unwrap()
            .is_empty()
    );
    assert!(halo_expand(&e128, 2, 2, &budget).unwrap().is_empty());
    assert!(dilate(&e128, 2, 2, &budget).unwrap().is_empty());
    assert!(erode(&e128, 2, 2, &budget).unwrap().is_empty());
    let d_alpha = dilate(&tm, 2, 2, &budget).unwrap();
    let e_alpha = erode(&tm, 2, 2, &budget).unwrap();
    assert!(active_area(&d_alpha) > active_area(&e_alpha));
    let _ = open(&tm, 1, 1, &budget).unwrap();
    let _ = close(&tm, 1, 1, &budget).unwrap();
    let _ = morph_gradient(&tm, 1, 1, &budget).unwrap();

    // Filters: U16 & U8 mixed tiles, blend modes, stats, transforms, pyramid, error guards.
    let src_px = vec![[0.5f32, 0.25, 0.75, 1.0]; 128 * 128];
    let mut dst_px = vec![[0.2f32, 0.4, 0.6, 1.0]; 128 * 128];
    let sv = ImageViewF32::new(128, 128, &src_px).unwrap();
    let mut dv = ImageViewF32Mut::new(128, 128, &mut dst_px).unwrap();
    let inv_c = OpChain::new().push(Op::Invert).compile().unwrap();
    apply_masked(&mut dv, &tm, &inv_c).unwrap();
    apply_masked(&mut dv, &e128, &inv_c).unwrap();
    apply_masked_fn(&mut dv, &tm, |_ctx, s| {
        for p in s {
            p[0] = 1.0 - p[0];
        }
    })
    .unwrap();
    apply_masked_fn(&mut dv, &e128, |_, _| {}).unwrap();
    for bm in [
        BlendMode::Normal,
        BlendMode::Add,
        BlendMode::Multiply,
        BlendMode::Screen,
    ] {
        blend(&mut dv, &sv, &tm, bm).unwrap();
    }
    blend(&mut dv, &sv, &e128, BlendMode::Normal).unwrap();

    assert!(sum(&sv, &tm).unwrap()[0] > 2000.0);
    assert_eq!(mean_var(&sv, &e128).unwrap(), ([0.0; 4], [0.0; 4]));
    assert!(min_max(&sv, &e128).unwrap().is_none());
    assert!(histogram(&sv, &tm, 4, 8, 0.0, 1.0).is_err());
    assert!(histogram(&sv, &tm, 0, 0, 0.0, 1.0).is_err());
    assert_eq!(histogram(&sv, &e128, 0, 4, 0.0, 1.0).unwrap(), vec![0.0; 4]);

    assert!(signed_distance(&tm, -1.0, &budget).is_err());
    assert!(feather_smoothstep(&tm, -1.0, 0.0, &budget).is_err());
    assert!(feather_gaussian(&tm, -1.0, &budget).is_err());
    assert!(feather_gaussian(&e128, 2.0, &budget).unwrap().is_empty());
    let _ = feather_gaussian(&tm, 2.0, &budget).unwrap();
    let _ = feather_smoothstep(&tm, 2.0, 0.0, &budget).unwrap();
    assert!(gaussian_blur(&sv, &mut dv, &tm, -1.0, StencilMode::ReadThrough).is_err());
    assert!(unsharp(&sv, &mut dv, &tm, -1.0, 1.0, 0.0, StencilMode::ReadThrough).is_err());
    assert!(
        convolve(
            &sv,
            &mut dv,
            &tm,
            &[0.5, 0.5],
            &[1.0],
            StencilMode::ReadThrough
        )
        .is_err()
    );
    assert!(
        convolve(
            &sv,
            &mut dv,
            &tm,
            &[f32::NAN],
            &[1.0],
            StencilMode::ReadThrough
        )
        .is_err()
    );

    assert!(crop(&tm, RectU32::new(0, 0, 0, 10).unwrap(), &budget).is_err());
    assert!(crop(&tm, RectU32::new(200, 0, 50, 10).unwrap(), &budget).is_err());
    assert_eq!(
        crop(&tm, RectU32::new(100, 0, 50, 10).unwrap(), &budget)
            .unwrap()
            .dims(),
        (28, 10)
    );
    assert_eq!(
        crop(&tm, RectU32::new(64, 0, 64, 64).unwrap(), &budget)
            .unwrap()
            .dims(),
        (64, 64)
    );
    assert!(translate(&e128, 5, -5, &budget).unwrap().is_empty());
    let _ = translate(&tm, -10, 10, &budget).unwrap();
    let _ = flip_h(&tm, &budget).unwrap();
    let _ = flip_v(&tm, &budget).unwrap();
    for qt in 0..4 {
        assert_eq!(
            active_area(&rotate90(&tm, qt, &budget).unwrap()),
            active_area(&tm)
        );
    }
    assert!(mask_pyramid(&tm, 0, &budget).unwrap().levels.is_empty());
    assert!(mask_pyramid(&tm, 3, &budget).unwrap().levels.len() >= 2);

    // Mask::from_parts error path sanity.
    assert!(
        Mask::from_parts(
            (64, 64),
            vec![TileTag::EMPTY, TileTag::EMPTY],
            vec![],
            AlphaSlabVec::U8(vec![]),
            &budget
        )
        .is_err()
    );
}

#[test]
fn dag_multitile_projection_and_mask_rect_tag_boundaries() {
    let budget = ResourceBudget::default();
    let id_dag = DagGraph::new().compile(&budget).unwrap();

    // 192x192 (3x3 mask tiles) with full mask tile (1, 1) = [64..128, 64..128]
    // projected onto 32x32 codec tiles (6x6) -> exact 2x2 block (2..=3, 2..=3).
    let full_mid = from_rect(
        (192, 192),
        RectU32::new(64, 64, 64, 64).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    let caps32 = DecodeCapabilities {
        seek_tier: SeekTier::TierATile2D,
        tile_grid: Some((6, 6)),
        tile_shape: Some((32, 32)),
        ..DecodeCapabilities::default()
    };
    let p = id_dag
        .plan_backward(
            &full_mid,
            &caps32,
            None,
            RangeCoalescer::default(),
            None,
            &budget,
        )
        .unwrap();
    assert_eq!(
        p.required_source_tiles,
        vec![(2, 2), (3, 2), (2, 3), (3, 3)]
    );

    // Partial pixel at (100, 70) with asymmetric 64x32 codec tiles (3x6):
    // single codec col (1), two codec rows (2, 3) -> only (1, 2) is active.
    let one_px = from_rect(
        (192, 192),
        RectU32::new(100, 70, 1, 1).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    let caps_64x32 = DecodeCapabilities {
        seek_tier: SeekTier::TierATile2D,
        tile_grid: Some((3, 6)),
        tile_shape: Some((64, 32)),
        ..DecodeCapabilities::default()
    };
    assert_eq!(
        id_dag
            .plan_backward(
                &one_px,
                &caps_64x32,
                None,
                RangeCoalescer::default(),
                None,
                &budget
            )
            .unwrap()
            .required_source_tiles,
        vec![(1, 2)]
    );
    // Clamped codec grid smaller than image/tile_shape (kills `cols - 1` / `rows - 1` mutants).
    let caps_clamp = DecodeCapabilities {
        seek_tier: SeekTier::TierATile2D,
        tile_grid: Some((2, 2)),
        tile_shape: Some((32, 32)),
        ..DecodeCapabilities::default()
    };
    assert_eq!(
        id_dag
            .plan_backward(
                &full_mid,
                &caps_clamp,
                None,
                RangeCoalescer::default(),
                None,
                &budget
            )
            .unwrap()
            .required_source_tiles,
        vec![(1, 1)]
    );
    let edge_px = from_rect(
        (192, 192),
        RectU32::new(100, 100, 1, 1).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    let caps_clamp3 = DecodeCapabilities {
        seek_tier: SeekTier::TierATile2D,
        tile_grid: Some((3, 3)),
        tile_shape: Some((32, 32)),
        ..DecodeCapabilities::default()
    };
    assert_eq!(
        id_dag
            .plan_backward(
                &edge_px,
                &caps_clamp3,
                None,
                RangeCoalescer::default(),
                None,
                &budget
            )
            .unwrap()
            .required_source_tiles,
        vec![(2, 2)]
    );

    // TileTag & RectU32 boundary contracts.
    assert!(TileTag::partial_binary(libimg_ir::MAX_SLAB_ENTRIES + 1).is_err());
    assert!(TileTag::partial_alpha(libimg_ir::MAX_SLAB_ENTRIES + 1).is_err());
    assert_eq!(TileTag::EMPTY.slab_index(), 0);
    assert_eq!(TileTag::FULL.slab_index(), 0);
    assert_eq!(TileTag::EMPTY.raw(), 0);
    assert!(RectU32::new(u32::MAX, 0, 2, 1).is_err());
    assert!(RectU32::new(0, u32::MAX, 1, 2).is_err());
    let r = RectU32::new(10, 20, 5, 6).unwrap();
    assert_eq!(r.right().unwrap(), 15);
    assert_eq!(r.bottom().unwrap(), 26);
    assert!(
        RectU32 {
            x: u32::MAX,
            y: 0,
            width: 2,
            height: 1
        }
        .right()
        .is_err()
    );
    assert!(
        RectU32 {
            x: 0,
            y: u32::MAX,
            width: 1,
            height: 2
        }
        .bottom()
        .is_err()
    );
    assert!(r.clamp_to(5, 5).is_empty());
    assert!(r.intersect(RectU32::EMPTY).is_empty());
    assert!(
        r.intersect(RectU32::new(100, 100, 2, 2).unwrap())
            .is_empty()
    );
    assert_eq!(r.union(RectU32::EMPTY), r);
}
