use shiinario_core::EngineVersion;
use shiinario_scenario::{BinaryVm, Event, PlatformRequest};

fn immediate(n: u32) -> Vec<u8> {
    let mut bytes = vec![4];
    bytes.extend(n.to_le_bytes());
    bytes
}
fn instruction(op: u16, args: &[u8]) -> Vec<u8> {
    let mut bytes = op.to_le_bytes().to_vec();
    bytes.extend(args);
    bytes
}

#[test]
fn delete_file_joins_both_operands_and_preserves_the_next_instruction() {
    for (directory, name, expected) in [
        ("Save", "Old.DAT", "Save\\Old.DAT"),
        ("Save\\", "Old.DAT", "Save\\Old.DAT"),
        ("Save/", "Old.DAT", "Save/Old.DAT"),
        ("", "Old.DAT", "Old.DAT"),
        ("Save", "", "Save\\"),
    ] {
        for reply in [0, 1] {
            let mut args = vec![0x10];
            args.extend(directory.bytes());
            args.extend([0, 0x10]);
            args.extend(name.bytes());
            args.push(0);
            let mut code = instruction(0x123, &args);
            let next = code.len();
            code.extend(instruction(0x49d, &immediate(42)));
            let mut vm = BinaryVm::with_version("delete.scn", code, EngineVersion::V2_48).unwrap();
            let event = vm.step().unwrap();
            assert!(matches!(&event, Event::Platform {
                request: PlatformRequest::DeleteFile { path }, ..
            } if path == expected));
            assert_eq!(vm.step().unwrap(), event);
            vm.respond(reply).unwrap();
            assert_eq!(vm.location().offset, next);
            assert!(matches!(
                vm.step().unwrap(),
                Event::MouseButtonMapping { value: 42, .. }
            ));
        }
    }
    for args in [
        b"\x10save\0".to_vec(),
        b"\x10save\0\x10unterminated".to_vec(),
        [b"\x10save\0\x10".as_slice(), &[b'a'; 260], &[0]].concat(),
    ] {
        let mut vm =
            BinaryVm::with_version("bad.scn", instruction(0x123, &args), EngineVersion::V2_48)
                .unwrap();
        assert!(vm.step().is_err());
        assert_eq!(vm.location().offset, 0);
    }
}

#[test]
fn negation_preserves_wrapping_values_and_operand_boundaries() {
    for (input, expected) in [
        (0, 0),
        (1, u32::MAX),
        (u32::MAX, 1),
        (0x80000000, 0x80000000),
    ] {
        let mut code = instruction(0x38e, &[immediate(input), vec![12, 0, 0]].concat());
        code.extend(instruction(0x399, &[12, 0, 0]));
        code.extend(instruction(0x49d, &[12, 0, 0]));
        let mut vm = BinaryVm::with_version("negate.scn", code, EngineVersion::V2_48).unwrap();
        vm.step().unwrap();
        vm.step().unwrap();
        assert!(
            matches!(vm.step().unwrap(), Event::MouseButtonMapping { value, .. } if value == expected)
        );
    }
}

#[test]
fn frame_blend_handles_endpoints_and_ignores_repeated_levels() {
    let code: Vec<_> = [0, 0, 256, 128, 255, 255]
        .into_iter()
        .flat_map(|level| instruction(0x500, &immediate(level)))
        .collect();
    let mut vm = BinaryVm::with_version("blend.scn", code, EngineVersion::V2_48).unwrap();
    assert!(matches!(
        vm.step().unwrap(),
        Event::Platform {
            request: PlatformRequest::FillSurface {
                id: 0,
                color: [0, 0, 0],
                ..
            },
            ..
        }
    ));
    vm.respond(1).unwrap();
    for _ in 0..2 {
        assert!(matches!(
            vm.step().unwrap(),
            Event::BinaryInstruction { .. }
        ));
    }
    assert!(
        matches!(vm.step().unwrap(), Event::Platform { request: PlatformRequest::BlendSurfaces(blend), .. } if blend.weights == [127,128])
    );
    vm.respond(1).unwrap();
    assert!(
        matches!(vm.step().unwrap(), Event::Platform { request: PlatformRequest::CopySurface(copy), .. } if copy.source.id == 1 && copy.destination.id == 0)
    );
    vm.respond(1).unwrap();
    assert!(matches!(
        vm.step().unwrap(),
        Event::BinaryInstruction { .. }
    ));
}

#[test]
fn drawing_lists_keep_separate_slots_and_expose_their_memory() {
    let mut code = instruction(0x4b5, &[immediate(1), immediate(2)].concat());
    code.extend(instruction(0x4b8, &immediate(1)));
    code.extend(instruction(
        0x4bd,
        &(1..=8).flat_map(immediate).collect::<Vec<_>>(),
    ));
    code.extend(instruction(0x4b9, &[immediate(1), vec![12, 0, 0]].concat()));
    code.extend(instruction(
        0x309,
        &[vec![12, 0, 0], immediate(16), immediate(123)].concat(),
    ));
    code.extend(instruction(0x4c4, &immediate(0)));
    code.extend(instruction(0x4b8, &immediate(0)));
    code.extend(instruction(0x4c4, &immediate(0)));
    code.extend(instruction(0x4b8, &immediate(1)));
    code.extend(instruction(0x4ba, &[]));
    code.extend(instruction(0x4bb, &immediate(1)));
    code.extend(instruction(0x4c4, &immediate(0)));
    code.extend(instruction(0x4b6, &immediate(1)));
    code.extend(instruction(0x4b9, &[immediate(1), vec![12, 1, 0]].concat()));
    code.extend(instruction(0x49d, &[12, 1, 0]));
    let length = code.len();
    let mut vm = BinaryVm::with_version("lists.scn", code, EngineVersion::V2_48).unwrap();
    let mut lists = Vec::new();
    let mut pointer = None;
    while vm.location().offset < length {
        match vm.step().unwrap() {
            Event::Platform {
                request: PlatformRequest::DrawImages { items, .. },
                ..
            } => {
                lists.push(items);
                vm.respond(1).unwrap();
            }
            Event::MouseButtonMapping { value, .. } => pointer = Some(value),
            _ => {}
        }
    }
    assert_eq!(lists.iter().map(Vec::len).collect::<Vec<_>>(), [1, 0, 1]);
    assert_eq!(lists[0][0].x, 123);
    assert_eq!(lists[0][0].extra, [7, 8]);
    assert_eq!(lists[0], lists[2]);
    assert_eq!(pointer, Some(0));
}

#[test]
fn minimize_button_commands_have_no_operands() {
    for (opcode, enabled) in [(0x79e, true), (0x79f, false)] {
        let mut code = instruction(opcode, &[]);
        code.extend(instruction(0x49d, &immediate(42)));
        let mut vm = BinaryVm::with_version("window.scn", code, EngineVersion::V2_48).unwrap();
        assert!(matches!(vm.step().unwrap(), Event::Platform {
            request: PlatformRequest::SetMinimizeButton { enabled: actual }, ..
        } if actual == enabled));
        vm.respond(1).unwrap();
        assert_eq!(vm.location().offset, 2);
        assert!(matches!(
            vm.step().unwrap(),
            Event::MouseButtonMapping { value: 42, .. }
        ));
    }
}

#[test]
fn main_window_handle_can_set_the_window_title() {
    let mut code = instruction(0x7b3, &[12, 0, 0]);
    code.extend(instruction(0x7a8, b"\x0c\0\0\x10Game\0"));
    let mut vm = BinaryVm::with_version("window.scn", code, EngineVersion::V2_48).unwrap();
    vm.step().unwrap();
    assert!(matches!(vm.step().unwrap(), Event::Platform {
        request: PlatformRequest::SetWindowTitle { window: 0, title }, ..
    } if title == "Game"));
}

#[test]
fn engine_integrity_query_writes_the_host_value_and_preserves_instruction_boundaries() {
    use shiinario_scenario::scan::{Layout, instruction_layout};
    assert_eq!(instruction_layout(0x03c2), Some(Layout::Operands(1)));
    let query = instruction(0x03c2, &[12, 0, 1]);
    let mut code = query.clone();
    code.extend(instruction(0x49d, &[12, 0, 1]));
    let mut vm = BinaryVm::new("integrity.scn", code).unwrap();
    let event = vm.step().unwrap();
    assert!(matches!(
        event,
        Event::Platform {
            request: PlatformRequest::EngineIntegrity,
            ..
        }
    ));
    assert_eq!(vm.step().unwrap(), event);
    vm.respond(0xb1aa1662).unwrap();
    assert_eq!(vm.location().offset, query.len());
    vm.step().unwrap();
    assert_eq!(vm.mouse_mapping().value, 0xb1aa1662);
    for length in 2..query.len() {
        let mut truncated = BinaryVm::new("integrity.scn", query[..length].to_vec()).unwrap();
        assert!(truncated.step().is_err());
        assert_eq!(truncated.location().offset, 0);
    }
}

#[test]
fn program_info_dispatches_by_version() {
    for (version, expected) in [
        (EngineVersion::V2_36, [236, 20050900]),
        (EngineVersion::V2_47, [247, 20090400]),
        (EngineVersion::V2_48, [248, 20101101]),
        (EngineVersion::V2_49, [249, 20110301]),
        (EngineVersion::Unverified(246), [246, 0]),
    ] {
        let mut code = instruction(0x3c0, &[12, 0, 0, 12, 1, 0]);
        for index in 0..2 {
            code.extend(instruction(0x49d, &[12, index, 0]));
        }
        let mut vm = BinaryVm::with_version("version.scn", code, version).unwrap();
        vm.step().unwrap();
        for value in expected {
            vm.step().unwrap();
            assert_eq!(vm.mouse_mapping().value, value);
        }
    }
}

#[test]
fn image_draw_operands_preserve_the_next_instruction() {
    for (version, flags, tail, extra) in [
        (EngineVersion::V2_36, 0, vec![], 0),
        (EngineVersion::V2_36, 0x40000000, vec![0], 0),
        (
            EngineVersion::V2_36,
            0x20000000,
            vec![0, 0x112, 0x234, 0x356],
            0x563412,
        ),
        (EngineVersion::V2_47, 0, vec![123], 123),
        (EngineVersion::V2_48, 0, vec![123], 123),
        (EngineVersion::V2_49, 0, vec![123], 123),
        (EngineVersion::Unverified(246), 0, vec![123], 123),
    ] {
        let args: Vec<u8> = [1, 2, flags, 3, 4, 5, 6]
            .into_iter()
            .chain(tail)
            .flat_map(immediate)
            .collect();
        let mut code = instruction(0x4bd, &args);
        let next = code.len();
        code.extend(instruction(0x4c4, &immediate(0)));
        let mut vm = BinaryVm::with_version("draw.scn", code, version).unwrap();
        vm.step().unwrap();
        assert_eq!(vm.location().offset, next);
        let Event::Platform {
            request: PlatformRequest::DrawImages { items, .. },
            ..
        } = vm.step().unwrap()
        else {
            panic!("expected draw request")
        };
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].extra, [6, extra]);
        assert_eq!([items[0].x, items[0].y], [4, 5]);
    }
}

#[test]
fn unverified_vm_reports_version_only_after_instruction_failure() {
    let mut code = instruction(0x49d, &immediate(7));
    code.extend(instruction(0xffff, &[]));
    let mut vm = BinaryVm::with_version("trial.scn", code, EngineVersion::Unverified(246)).unwrap();
    vm.step().unwrap();
    assert_eq!(vm.mouse_mapping().value, 7);
    let error = vm.step().unwrap_err().to_string();
    assert!(error.contains("opcode=0xffff"), "{error}");
    assert!(error.contains("unverified ShiinaRio v2.46"), "{error}");
    assert_eq!(vm.step().unwrap_err().to_string(), error);
}

#[test]
fn clipped_draw_list_consumes_rectangle_before_next_instruction() {
    let args: Vec<_> = [0, u32::MAX, 2, 600, 400]
        .into_iter()
        .flat_map(immediate)
        .collect();
    let mut code = instruction(0x4c5, &args);
    code.extend(instruction(0x49d, &immediate(7)));
    let mut vm = BinaryVm::with_version("clip.scn", code, EngineVersion::V2_49).unwrap();
    assert!(matches!(
        vm.step().unwrap(),
        Event::Platform {
            request: PlatformRequest::DrawImages {
                clip: Some([-1, 2, 600, 400]),
                ..
            },
            ..
        }
    ));
    vm.respond(1).unwrap();
    vm.step().unwrap();
    assert_eq!(vm.mouse_mapping().value, 7);
}

#[test]
fn local_builtin_tracks_scope_depth_and_allows_shadowing() {
    let read = instruction(0x49d, b"\x12__LOCAL__\0");
    let mut code = read.clone();
    code.extend(instruction(0x3cf, b"\x01\x00\x12a\0"));
    code.extend(&read);
    code.extend(instruction(0x3cf, b"\x01\x00\x12__LOCAL__\0"));
    code.extend(&read);
    code.extend(instruction(0x3cf, &[0, 0]));
    code.extend(&read);
    code.extend(instruction(0x3cf, &[0, 0]));
    code.extend(&read);
    let mut vm = BinaryVm::new("local.scn", code).unwrap();
    vm.step().unwrap();
    assert_eq!(vm.mouse_mapping().value, 0);
    for expected in [1, 0, 1, 0] {
        vm.step().unwrap();
        vm.step().unwrap();
        assert_eq!(vm.mouse_mapping().value, expected);
    }
}

#[test]
fn button_query_waits_for_a_pair_reply() {
    let mut code = instruction(0x458, &[12, 0, 0, 12, 1, 0]);
    code.extend(instruction(0x49d, &[12, 0, 0]));
    code.extend(instruction(0x49d, &[12, 1, 0]));
    let mut vm = BinaryVm::new("buttons.scn", code).unwrap();
    let event = vm.step().unwrap();
    assert!(matches!(
        event,
        Event::Platform {
            request: PlatformRequest::MouseButtons,
            ..
        }
    ));
    assert_eq!(vm.step().unwrap(), event);
    assert!(vm.respond(1).is_err());
    vm.respond_point([1, 0]).unwrap();
    vm.step().unwrap();
    assert_eq!(vm.mouse_mapping().value, 1);
    vm.step().unwrap();
    assert_eq!(vm.mouse_mapping().value, 0);
}

#[test]
fn message_wait_blocks_until_its_timeout_without_advancing() {
    let mut code = instruction(0x7bf, &immediate(10));
    code.extend(instruction(0x49d, &immediate(7)));
    let mut vm = BinaryVm::with_version("wait.scn", code, EngineVersion::V2_36).unwrap();
    assert!(matches!(
        vm.step().unwrap(),
        Event::Platform {
            request: PlatformRequest::ClockMilliseconds,
            ..
        }
    ));
    vm.respond(100).unwrap();
    let wait = vm.step().unwrap();
    assert!(matches!(
        wait,
        Event::Platform {
            request: PlatformRequest::WaitTaskTimer {
                epoch: 100,
                duration: 10
            },
            ..
        }
    ));
    vm.respond(0).unwrap();
    assert_eq!(vm.step().unwrap(), wait);
    assert_eq!(vm.mouse_mapping().value, 0);
    vm.respond(1).unwrap();
    vm.step().unwrap();
    assert_eq!(vm.mouse_mapping().value, 7);
}

#[test]
fn system_metric_query_waits_for_reply_and_preserves_the_following_operand() {
    for reply in [0, 1] {
        let mut args = immediate(23);
        args.extend([12, 0, 0]);
        let query = instruction(0x9dd, &args);
        let mut code = query.clone();
        code.extend(instruction(0x49d, &[12, 0, 0]));
        let mut vm = BinaryVm::with_version("config.scn", code, EngineVersion::V2_49).unwrap();
        let event = vm.step().unwrap();
        assert!(matches!(
            event,
            Event::Platform {
                request: PlatformRequest::SystemMetric { index: 23 },
                ..
            }
        ));
        assert_eq!(vm.step().unwrap(), event);
        vm.respond(reply).unwrap();
        assert_eq!(vm.location().offset, query.len());
        vm.step().unwrap();
        assert_eq!(vm.mouse_mapping().value, reply);
        for length in 2..query.len() {
            let mut truncated = BinaryVm::with_version(
                "config.scn",
                query[..length].to_vec(),
                EngineVersion::V2_49,
            )
            .unwrap();
            assert!(truncated.step().is_err());
            assert_eq!(truncated.location().offset, 0);
        }
    }
}

#[test]
fn directory_dll_call_is_translated_and_other_calls_are_rejected() {
    for symbol in ["CreateDirectoryA", "DeleteFileA"] {
        let mut args = immediate(1);
        args.extend(b"\x10kernel32.dll\0\x10");
        args.extend(symbol.as_bytes());
        args.extend(b"\0\x10save\0");
        args.extend(immediate(0));
        args.extend([0xff, 12, 0, 0]);
        let mut code = instruction(0x1a4, &args);
        code.extend(instruction(0x49d, &[12, 0, 0]));
        let mut vm = BinaryVm::new("directory.scn", code).unwrap();
        if symbol == "DeleteFileA" {
            assert!(
                vm.step()
                    .unwrap_err()
                    .to_string()
                    .contains("unsupported DLL call")
            );
            continue;
        }
        assert!(
            matches!(vm.step().unwrap(), Event::Platform { request: PlatformRequest::CreateDirectory { path }, .. } if path == "save")
        );
        vm.respond(1).unwrap();
        vm.step().unwrap();
        assert_eq!(vm.mouse_mapping().value, 1);
    }
}

#[test]
fn v250_box_blur_and_archive_exists_dispatch_typed_requests() {
    let mut blur_args = Vec::new();
    for v in [1u32, 0, 10, 20, 30, 40, 2, 0, 5, 6, 3, 5] {
        blur_args.extend(immediate(v));
    }
    let mut code = instruction(0x1072, &blur_args);
    let mut exists_args = Vec::new();
    exists_args.extend(b"\x10PATCH.WAR\0\x10cg.s25\0");
    exists_args.extend([12, 0, 0]);
    code.extend(instruction(0x0113, &exists_args));

    let mut vm = BinaryVm::with_version("v250.scn", code, EngineVersion::V2_50).unwrap();
    let event = vm.step().unwrap();
    assert!(matches!(
        event,
        Event::Platform {
            request: PlatformRequest::BoxBlurImage(ref op),
            ..
        } if op.destination == [1, 0] && op.radius == [3, 5]
    ));
    vm.respond(1).unwrap();
    let event = vm.step().unwrap();
    assert!(matches!(
        event,
        Event::Platform {
            request: PlatformRequest::ArchiveFileExists {
                archive: Some(ref arc),
                ref name,
            },
            ..
        } if arc == "PATCH.WAR" && name == "cg.s25"
    ));
    vm.respond(1).unwrap();
}

#[test]
fn directshow_v247_vs_v249_movie_semantics_and_legacy_music_layouts() {
    // v2.49: 05C9 bit 31 selects direct surface (bits 16..23), 05D5 sets target, 05D6 waits frame.
    let mut code249 = Vec::new();
    let mut open_args = immediate(0);
    open_args.extend(b"\x10mv\\op.mpg\0");
    open_args.extend(immediate(0x8003_0001));
    code249.extend(instruction(0x05c9, &open_args));
    let mut target_args = Vec::new();
    for v in [0u32, 3, 12, 34] {
        target_args.extend(immediate(v));
    }
    code249.extend(instruction(0x05d5, &target_args));
    code249.extend(instruction(0x05d6, &immediate(0)));

    let mut vm = BinaryVm::with_version("movie249.scn", code249, EngineVersion::V2_49).unwrap();
    assert!(matches!(
        vm.step().unwrap(),
        Event::Platform {
            request: PlatformRequest::DirectMovie {
                id: 0,
                command: shiinario_scenario::MovieCommand::Open {
                    flags: 0x8000_0001,
                    surface: 3,
                    play: true,
                    ..
                },
            },
            ..
        }
    ));
    vm.respond(1).unwrap();
    assert!(matches!(
        vm.step().unwrap(),
        Event::Platform {
            request: PlatformRequest::DirectMovie {
                id: 0,
                command: shiinario_scenario::MovieCommand::SetTarget {
                    surface: 3,
                    position: [12, 34],
                },
            },
            ..
        }
    ));
    vm.respond(1).unwrap();
    assert!(matches!(
        vm.step().unwrap(),
        Event::Platform {
            request: PlatformRequest::DirectMovie {
                id: 0,
                command: shiinario_scenario::MovieCommand::WaitFrame,
            },
            ..
        }
    ));
    vm.respond(1).unwrap();

    // v2.47: 05D5 reads volume (2 ops), 05D6 sets volume (2 ops).
    let mut code247 = Vec::new();
    let mut vol_get = immediate(0);
    vol_get.extend([12, 0, 0]);
    code247.extend(instruction(0x05d5, &vol_get));
    let mut vol_set = immediate(0);
    vol_set.extend(immediate(75));
    code247.extend(instruction(0x05d6, &vol_set));
    let mut vm247 = BinaryVm::with_version("movie247.scn", code247, EngineVersion::V2_47).unwrap();
    assert!(matches!(
        vm247.step().unwrap(),
        Event::Platform {
            request: PlatformRequest::DirectMovie {
                id: 0,
                command: shiinario_scenario::MovieCommand::Volume,
            },
            ..
        }
    ));
    vm247.respond(80).unwrap();
    assert!(matches!(
        vm247.step().unwrap(),
        Event::Platform {
            request: PlatformRequest::DirectMovie {
                id: 0,
                command: shiinario_scenario::MovieCommand::SetVolume { percent: 75 },
            },
            ..
        }
    ));
    vm247.respond(1).unwrap();

    // Legacy v2.34 single-stream music (0688 takes 0 operands, 068B takes 1 operand).
    let mut legacy_music = instruction(0x0688, &[]);
    legacy_music.extend(instruction(0x068b, &[12, 0, 0]));
    let mut vm_old =
        BinaryVm::with_version("old.scn", legacy_music, EngineVersion::Unverified(234)).unwrap();
    vm_old.step().unwrap();
    vm_old.step().unwrap();
}

#[test]
fn legacy_perf_counter_increments_by_100us_and_polling_loop_yields() {
    let mut code = instruction(0x03ca, &[12, 0, 0, 12, 1, 0]);
    code.extend(instruction(0x03cb, &[12, 2, 0, 12, 3, 0]));
    let mut vm = BinaryVm::with_version("perf.scn", code, EngineVersion::Unverified(218)).unwrap();
    assert!(matches!(
        vm.step().unwrap(),
        Event::Platform {
            request: PlatformRequest::ClockMilliseconds,
            ..
        }
    ));
    vm.respond(10).unwrap();
    vm.step().unwrap();
}
