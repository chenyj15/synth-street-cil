#!/usr/bin/env python3
"""Collect one continuous, right-turn-focused CIL supplement in CARLA 0.9.15.

This script intentionally imports the already-validated collect_cil_fixed.py so
camera decoding, command mapping, synchronization, and QC remain identical to
the original collection. It does not modify or replace the original dataset.

Default formal run:
    1 episode x 1000 continuous frames
    output episode name: episode_03_right
    right-heavy Traffic Manager route
    at least 250 frames labelled Right, or the run remains INCOMPLETE

Quick pipeline check:
    python collect_cil_right_fixed.py --smoke-test
"""

import argparse
import csv
import json
import queue
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import carla
import cv2

import collect_cil_fixed as base


DEFAULT_FRAMES = 1000
DEFAULT_MIN_RIGHT_FRAMES = 250
DEFAULT_EPISODE_NAME = "episode_03_right"
DEFAULT_ROUTE_PATTERN = "Right,Right,Straight,Right"
DEFAULT_ROUTE_REPEATS = 100
DEFAULT_SEED = 20261012


def parse_args():
    parser = argparse.ArgumentParser(
        description="Collect a continuous right-turn-focused CIL supplement."
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="collect 50 frames and skip the formal minimum-Right requirement",
    )
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    parser.add_argument(
        "--min-right-frames", type=int, default=DEFAULT_MIN_RIGHT_FRAMES
    )
    parser.add_argument(
        "--episode-name", type=str, default=DEFAULT_EPISODE_NAME
    )
    parser.add_argument(
        "--route-pattern",
        type=str,
        default=DEFAULT_ROUTE_PATTERN,
        help="comma-separated Traffic Manager junction instructions",
    )
    parser.add_argument(
        "--route-repeats", type=int, default=DEFAULT_ROUTE_REPEATS
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-parent", type=Path, default=Path("."))
    return parser.parse_args()


def parse_route_pattern(raw_pattern, repeats):
    allowed = {"Left", "Right", "Straight"}
    instructions = [item.strip().title() for item in raw_pattern.split(",")]
    instructions = [item for item in instructions if item]
    if not instructions:
        raise ValueError("--route-pattern cannot be empty")
    invalid = [item for item in instructions if item not in allowed]
    if invalid:
        raise ValueError(
            f"Unsupported route instructions {invalid}; use Left, Right, Straight"
        )
    if "Right" not in instructions:
        raise ValueError("The supplemental route must contain at least one Right")
    if repeats < 1:
        raise ValueError("--route-repeats must be positive")
    return instructions * repeats


def safe_episode_name(raw_name):
    if not raw_name:
        raise ValueError("--episode-name cannot be empty")
    if raw_name in {".", ".."}:
        raise ValueError("Unsafe --episode-name")
    if "/" in raw_name or "\\" in raw_name:
        raise ValueError("--episode-name must be a directory name, not a path")
    return raw_name


def spawn_right_route_episode(
    world,
    traffic_manager,
    tm_port,
    vehicle_bp,
    camera_bp,
    spawn_points,
    route,
):
    """Spawn a TM vehicle and assign the right-heavy route before warm-up."""
    last_error = None
    for spawn_point in spawn_points:
        vehicle = world.try_spawn_actor(vehicle_bp, spawn_point)
        if vehicle is None:
            continue
        camera = None
        try:
            vehicle.set_autopilot(True, tm_port)
            traffic_manager.ignore_lights_percentage(vehicle, 0.0)
            traffic_manager.auto_lane_change(vehicle, False)
            traffic_manager.random_left_lanechange_percentage(vehicle, 0.0)
            traffic_manager.random_right_lanechange_percentage(vehicle, 0.0)
            traffic_manager.set_route(vehicle, route)

            image_queue = queue.Queue()
            camera = world.spawn_actor(
                camera_bp, base.CAMERA_TRANSFORM, attach_to=vehicle
            )
            camera.listen(image_queue.put)
            return vehicle, camera, image_queue
        except Exception as exc:
            last_error = exc
            base.destroy_episode(camera, vehicle, tm_port)

    detail = f" Last error: {last_error}" if last_error else ""
    raise RuntimeError(
        f"Could not spawn a vehicle with a custom route in {base.TOWN}.{detail}"
    )


def main():
    args = parse_args()
    episode_name = safe_episode_name(args.episode_name)
    formal_frames = args.frames
    min_right_frames = args.min_right_frames
    if formal_frames < 1:
        raise ValueError("--frames must be positive")
    if min_right_frames < 0 or min_right_frames > formal_frames:
        raise ValueError("--min-right-frames must be between 0 and --frames")

    if args.smoke_test:
        frames_to_save = 50
        required_right_frames = 0
        prefix = "cil_right_smoke_"
    else:
        frames_to_save = formal_frames
        required_right_frames = min_right_frames
        prefix = "cil_right_supplement_"

    route = parse_route_pattern(args.route_pattern, args.route_repeats)
    random.seed(args.seed)

    run_root = args.output_parent.expanduser().resolve() / (
        prefix + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    image_root = run_root / "training_data_cil"
    episode_dir = image_root / episode_name
    csv_path = run_root / "driving_log_cil.csv"
    frame_manifest_path = run_root / "frame_manifest.csv"
    run_manifest_path = run_root / "manifest.json"

    run_root.mkdir(parents=True, exist_ok=False)
    image_root.mkdir()
    episode_dir.mkdir()
    incomplete_marker = run_root / "INCOMPLETE"
    incomplete_marker.write_text(
        "Collection has not passed right-turn QC yet.\n", encoding="utf-8"
    )

    client = None
    world = None
    traffic_manager = None
    original_settings = None
    tm_sync_enabled = False
    vehicle = None
    camera = None
    tm_port = base.TM_PORT
    success = False

    try:
        client = carla.Client(base.HOST, base.PORT)
        client.set_timeout(30.0)
        print("CARLA client:", client.get_client_version())
        print("CARLA server:", client.get_server_version())
        if client.get_client_version() != client.get_server_version():
            raise RuntimeError("CARLA client/server versions do not match")

        world = client.load_world(base.TOWN)
        world.wait_for_tick(30.0)

        original_settings = world.get_settings()
        run_settings = world.get_settings()
        run_settings.synchronous_mode = True
        run_settings.fixed_delta_seconds = base.FIXED_DELTA_SECONDS
        run_settings.no_rendering_mode = False
        world.apply_settings(run_settings)

        traffic_manager = client.get_trafficmanager(base.TM_PORT)
        traffic_manager.set_synchronous_mode(True)
        tm_sync_enabled = True
        traffic_manager.set_random_device_seed(args.seed)
        tm_port = traffic_manager.get_port()

        blueprint_library = world.get_blueprint_library()
        vehicle_bp = blueprint_library.find("vehicle.tesla.model3")
        if vehicle_bp.has_attribute("role_name"):
            vehicle_bp.set_attribute("role_name", "hero")

        camera_bp = blueprint_library.find("sensor.camera.rgb")
        camera_bp.set_attribute("image_size_x", str(base.IMAGE_WIDTH))
        camera_bp.set_attribute("image_size_y", str(base.IMAGE_HEIGHT))
        camera_bp.set_attribute("fov", str(base.CAMERA_FOV))
        if camera_bp.has_attribute("sensor_tick"):
            camera_bp.set_attribute("sensor_tick", "0.0")
        if camera_bp.has_attribute("gamma"):
            camera_bp.set_attribute("gamma", "2.2")

        spawn_points = list(world.get_map().get_spawn_points())
        if not spawn_points:
            raise RuntimeError("Map has no vehicle spawn points")
        random.shuffle(spawn_points)

        print("Episode:", episode_name)
        print("Route pattern:", args.route_pattern)
        print("Frames requested:", frames_to_save)
        if args.smoke_test:
            print("Smoke test: formal minimum-Right QC is disabled")
        else:
            print("Minimum Right frames required:", required_right_frames)

        vehicle, camera, image_queue = spawn_right_route_episode(
            world,
            traffic_manager,
            tm_port,
            vehicle_bp,
            camera_bp,
            spawn_points,
            route,
        )
        base.warm_up(world, image_queue, vehicle, traffic_manager)

        live_counts = Counter()
        with csv_path.open("w", newline="", encoding="utf-8") as data_handle, \
             frame_manifest_path.open(
                 "w", newline="", encoding="utf-8"
             ) as frame_handle:
            data_writer = csv.writer(data_handle)
            data_writer.writerow(
                [
                    "image_path",
                    "steering",
                    "throttle",
                    "brake",
                    "speed_ms",
                    "pos_x",
                    "pos_y",
                    "pos_z",
                    "command",
                ]
            )
            frame_writer = csv.writer(frame_handle)
            frame_writer.writerow(
                [
                    "image_path",
                    "episode",
                    "episode_frame",
                    "carla_frame",
                    "sensor_timestamp",
                    "command_name",
                ]
            )

            for saved_frame in range(frames_to_save):
                target_frame = world.tick()
                image = base.image_for_tick(image_queue, target_frame)
                control = vehicle.get_control()
                current_speed = base.speed_ms(vehicle)
                position = vehicle.get_transform().location
                command = base.get_command(vehicle, traffic_manager)
                if command is None:
                    raise RuntimeError(
                        "Traffic Manager lost its route command mid-episode. "
                        "The run was stopped to avoid a temporal gap."
                    )

                command_id, command_name = command
                live_counts[command_id] += 1
                bgr = base.to_bgr(image)
                filename = f"frame_{saved_frame:06d}.jpg"
                path = episode_dir / filename
                saved = cv2.imwrite(
                    str(path),
                    bgr,
                    [int(cv2.IMWRITE_JPEG_QUALITY), base.JPEG_QUALITY],
                )
                if not saved:
                    raise IOError(f"Could not save {path}")

                relative = str(path.relative_to(run_root))
                data_writer.writerow(
                    [
                        relative,
                        float(control.steer),
                        float(control.throttle),
                        float(control.brake),
                        float(current_speed),
                        float(position.x),
                        float(position.y),
                        float(position.z),
                        command_id,
                    ]
                )
                frame_writer.writerow(
                    [
                        relative,
                        episode_name,
                        saved_frame,
                        int(image.frame),
                        float(image.timestamp),
                        command_name,
                    ]
                )

                completed = saved_frame + 1
                if completed % 100 == 0 or args.smoke_test:
                    data_handle.flush()
                    frame_handle.flush()
                    print(
                        f"Saved {completed}/{frames_to_save} frames; "
                        f"Right so far: {live_counts[base.COMMAND_TO_ID['Right']]}"
                    )

        qc_counts = base.validate_output(
            run_root,
            image_root,
            csv_path,
            frames_to_save,
            strict_turn_qc=not args.smoke_test,
        )
        right_count = int(qc_counts.get(base.COMMAND_TO_ID["Right"], 0))
        if right_count < required_right_frames:
            raise RuntimeError(
                "Right-turn QC failed: "
                f"collected {right_count} Right frames, but "
                f"{required_right_frames} are required. "
                "Do not use this INCOMPLETE supplement for Cosmos rendering."
            )

        manifest = {
            "status": "complete",
            "purpose": "right-turn-focused CIL supplement",
            "smoke_test": args.smoke_test,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "town": base.TOWN,
            "carla_client_version": client.get_client_version(),
            "carla_server_version": client.get_server_version(),
            "episode_name": episode_name,
            "frames": frames_to_save,
            "minimum_right_frames_required": required_right_frames,
            "fixed_delta_seconds": base.FIXED_DELTA_SECONDS,
            "image_width": base.IMAGE_WIDTH,
            "image_height": base.IMAGE_HEIGHT,
            "camera_fov": base.CAMERA_FOV,
            "camera_transform": {"x": 1.5, "y": 0.0, "z": 2.4},
            "command_to_id": base.COMMAND_TO_ID,
            "command_counts_by_id": qc_counts,
            "random_seed": args.seed,
            "traffic_manager_route_pattern": [
                item.strip().title()
                for item in args.route_pattern.split(",")
                if item.strip()
            ],
            "traffic_manager_route_repeats": args.route_repeats,
            "temporal_sampling": "continuous_after_warmup; no dropped ticks",
        }
        run_manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        incomplete_marker.unlink()
        (run_root / "COMPLETE").write_text(
            "Right-turn supplement QC passed.\n", encoding="utf-8"
        )
        success = True
        print("QC passed. Supplement:", run_root)
        print("Command counts:", qc_counts)
        print("Right frames:", right_count)

    finally:
        base.destroy_episode(camera, vehicle, tm_port)
        if traffic_manager is not None and tm_sync_enabled:
            try:
                traffic_manager.set_synchronous_mode(False)
            except RuntimeError:
                pass
        if world is not None and original_settings is not None:
            try:
                world.apply_settings(original_settings)
            except RuntimeError:
                pass
        if not success:
            print(
                "Collection did not complete right-turn QC. "
                "Do not send an INCOMPLETE run."
            )


if __name__ == "__main__":
    main()
