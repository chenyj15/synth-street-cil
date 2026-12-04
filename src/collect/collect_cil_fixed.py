#!/usr/bin/env python3
"""Collect continuous, aligned 224x224 CARLA frames and CIL labels.

Default run: 3 episodes x 1000 saved frames.
Quick validation: python collect_cil_fixed.py --smoke-test

The required six-column driving_log_cil.csv is kept simple for compatibility.
Extra alignment/debug fields are written to frame_manifest.csv.
"""

import argparse
import csv
import json
import math
import queue
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import carla
import cv2
import numpy as np


HOST = "127.0.0.1"
PORT = 2000
TM_PORT = 8000
TOWN = "Town01"
SEED = 20261008

DEFAULT_EPISODES = 3
DEFAULT_FRAMES_PER_EPISODE = 1000
FIXED_DELTA_SECONDS = 0.1  # 10 Hz
WARMUP_TICKS = 20

IMAGE_WIDTH = 224
IMAGE_HEIGHT = 224
CAMERA_FOV = 90.0
CAMERA_TRANSFORM = carla.Transform(carla.Location(x=1.5, y=0.0, z=2.4))
JPEG_QUALITY = 95

# This preserves the convention recorded in the surviving project handoff.
# frame_manifest.csv also stores the readable command name, so the numeric IDs
# can be remapped later if the recovered CIL training loader expects another order.
COMMAND_TO_ID = {
    "Left": 0,
    "Right": 1,
    "Straight": 2,
    "LaneFollow": 3,
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="collect only 20 frames and relax the turn-coverage check",
    )
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument(
        "--frames-per-episode", type=int, default=DEFAULT_FRAMES_PER_EPISODE
    )
    parser.add_argument("--output-parent", type=Path, default=Path("."))
    return parser.parse_args()


def speed_ms(vehicle):
    velocity = vehicle.get_velocity()
    return math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)


def normalized_tm_action(raw_action):
    """Normalize CARLA 0.9.x TM actions, which are documented as strings."""
    tail = str(raw_action).strip().split(".")[-1]
    key = "".join(ch for ch in tail.lower() if ch.isalnum())
    names = {
        "left": "Left",
        "right": "Right",
        "straight": "Straight",
        "lanefollow": "LaneFollow",
        "changelaneleft": "LaneFollow",
        "changelaneright": "LaneFollow",
    }
    return names.get(key)


def get_command(vehicle, traffic_manager):
    try:
        action = traffic_manager.get_next_action(vehicle)
    except (IndexError, RuntimeError):
        # TM can briefly have no plan immediately after actor registration.
        return None
    except AttributeError as exc:
        raise RuntimeError(
            "TrafficManager.get_next_action is unavailable. Confirm that both "
            "the CARLA server and Python client are version 0.9.15."
        ) from exc

    if not action or len(action) < 1:
        return None

    command_name = normalized_tm_action(action[0])
    if command_name is None:
        raise RuntimeError(f"Unknown Traffic Manager action: {action[0]!r}")
    return COMMAND_TO_ID[command_name], command_name


def image_for_tick(image_queue, target_frame, timeout=10.0):
    """Return only the camera image belonging to this exact simulation tick."""
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"No RGB image for CARLA frame {target_frame}")
        try:
            image = image_queue.get(timeout=remaining)
        except queue.Empty as exc:
            raise TimeoutError(
                f"No RGB image for CARLA frame {target_frame}"
            ) from exc

        if image.frame < target_frame:
            continue
        if image.frame > target_frame:
            raise RuntimeError(
                f"RGB sensor skipped frame {target_frame} and returned {image.frame}"
            )
        return image


def to_bgr(image):
    if image.width != IMAGE_WIDTH or image.height != IMAGE_HEIGHT:
        raise RuntimeError(f"Unexpected RGB size {image.width}x{image.height}")
    bgra = np.frombuffer(image.raw_data, dtype=np.uint8)
    bgra = bgra.reshape((image.height, image.width, 4))
    bgr = bgra[:, :, :3].copy()  # CARLA raw sensor bytes are BGRA.
    if float(bgr.mean()) < 1.0 and float(bgr.std()) < 1.0:
        raise RuntimeError(
            "RGB frame is blank. Start CARLA with -RenderOffScreen, never "
            "-nullrhi or no-rendering mode."
        )
    return bgr


def destroy_episode(camera, vehicle, tm_port):
    if camera is not None:
        try:
            camera.stop()
        except (RuntimeError, AttributeError):
            pass
        try:
            camera.destroy()
        except RuntimeError:
            pass
    if vehicle is not None:
        try:
            vehicle.set_autopilot(False, tm_port)
        except RuntimeError:
            pass
        try:
            vehicle.destroy()
        except RuntimeError:
            pass


def spawn_episode(
    world,
    traffic_manager,
    tm_port,
    vehicle_bp,
    camera_bp,
    spawn_points,
    start_index,
):
    vehicle = None
    camera = None
    for offset in range(len(spawn_points)):
        index = (start_index + offset) % len(spawn_points)
        vehicle = world.try_spawn_actor(vehicle_bp, spawn_points[index])
        if vehicle is not None:
            next_index = index + 1
            break
    if vehicle is None:
        raise RuntimeError(f"No free vehicle spawn point in {TOWN}")

    try:
        vehicle.set_autopilot(True, tm_port)
        traffic_manager.ignore_lights_percentage(vehicle, 0.0)
        traffic_manager.auto_lane_change(vehicle, False)

        image_queue = queue.Queue()
        camera = world.spawn_actor(camera_bp, CAMERA_TRANSFORM, attach_to=vehicle)
        camera.listen(image_queue.put)
        return vehicle, camera, image_queue, next_index
    except Exception:
        destroy_episode(camera, vehicle, tm_port)
        raise


def warm_up(world, image_queue, vehicle, traffic_manager):
    command_ready = False
    for _ in range(WARMUP_TICKS):
        frame_id = world.tick()
        image_for_tick(image_queue, frame_id)
        if get_command(vehicle, traffic_manager) is not None:
            command_ready = True
    if not command_ready:
        raise RuntimeError("Traffic Manager produced no command during warm-up")


def validate_output(run_root, image_root, csv_path, expected_rows, strict_turn_qc):
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        # Preserve the original project's nine-column schema/order.
        required = [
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
        if reader.fieldnames != required:
            raise RuntimeError(f"Unexpected CSV header: {reader.fieldnames}")
        rows = list(reader)

    if len(rows) != expected_rows:
        raise RuntimeError(f"CSV has {len(rows)} rows, expected {expected_rows}")

    seen = set()
    expected_files = set()
    counts = Counter()
    steering_values = []

    for row_number, row in enumerate(rows, start=2):
        relative = row["image_path"]
        if relative in seen:
            raise RuntimeError(f"Duplicate image at CSV row {row_number}: {relative}")
        seen.add(relative)
        expected_files.add(relative)

        path = run_root / relative
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Unreadable image at CSV row {row_number}: {path}")
        if image.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 3):
            raise RuntimeError(f"Wrong image shape for {path}: {image.shape}")

        command = int(row["command"])
        if command not in set(COMMAND_TO_ID.values()):
            raise RuntimeError(f"Invalid command {command} at CSV row {row_number}")
        counts[command] += 1

        steer = float(row["steering"])
        throttle = float(row["throttle"])
        brake = float(row["brake"])
        current_speed = float(row["speed_ms"])
        if not all(
            math.isfinite(value)
            for value in (steer, throttle, brake, current_speed)
        ):
            raise RuntimeError(f"Non-finite label at CSV row {row_number}")
        if not -1.0001 <= steer <= 1.0001:
            raise RuntimeError(f"Steering out of range at CSV row {row_number}")
        if not 0.0 <= throttle <= 1.0001 or not 0.0 <= brake <= 1.0001:
            raise RuntimeError(f"Pedal value out of range at CSV row {row_number}")
        steering_values.append(steer)

    actual_files = {
        str(path.relative_to(run_root)) for path in image_root.rglob("*.jpg")
    }
    if actual_files != expected_files:
        missing = sorted(expected_files - actual_files)[:5]
        extra = sorted(actual_files - expected_files)[:5]
        raise RuntimeError(f"Image/CSV mismatch; missing={missing}, extra={extra}")

    non_follow = sum(counts[command] for command in (0, 1, 2))
    if strict_turn_qc and non_follow == 0:
        raise RuntimeError(
            "QC failed: every command is LaneFollow (3). Do not send this dataset."
        )
    if strict_turn_qc and float(np.std(steering_values)) < 0.01:
        raise RuntimeError("QC failed: steering labels have almost no variation")

    missing_maneuvers = [
        name
        for name in ("Left", "Right", "Straight")
        if counts[COMMAND_TO_ID[name]] == 0
    ]
    if missing_maneuvers:
        print("WARNING: no samples for: " + ", ".join(missing_maneuvers))
    return dict(sorted(counts.items()))


def main():
    args = parse_args()
    if args.smoke_test:
        num_episodes = 1
        frames_per_episode = 20
        prefix = "cil_smoke_"
    else:
        num_episodes = args.episodes
        frames_per_episode = args.frames_per_episode
        prefix = "cil_run_"
    if num_episodes < 1 or frames_per_episode < 1:
        raise ValueError("episodes and frames-per-episode must be positive")

    random.seed(SEED)
    run_root = args.output_parent / (
        prefix + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    image_root = run_root / "training_data_cil"
    csv_path = run_root / "driving_log_cil.csv"
    frame_manifest_path = run_root / "frame_manifest.csv"
    run_manifest_path = run_root / "manifest.json"

    run_root.mkdir(parents=True, exist_ok=False)
    image_root.mkdir()
    incomplete_marker = run_root / "INCOMPLETE"
    incomplete_marker.write_text(
        "Collection has not passed QC yet.\n", encoding="utf-8"
    )

    client = None
    world = None
    traffic_manager = None
    original_settings = None
    tm_sync_enabled = False
    vehicle = None
    camera = None
    tm_port = TM_PORT
    success = False

    try:
        client = carla.Client(HOST, PORT)
        client.set_timeout(30.0)
        print("CARLA client:", client.get_client_version())
        print("CARLA server:", client.get_server_version())
        if client.get_client_version() != client.get_server_version():
            raise RuntimeError("CARLA client/server versions do not match")

        # load_world destroys actors in the active world. Use a dedicated server.
        world = client.load_world(TOWN)
        world.wait_for_tick(30.0)

        original_settings = world.get_settings()
        run_settings = world.get_settings()
        run_settings.synchronous_mode = True
        run_settings.fixed_delta_seconds = FIXED_DELTA_SECONDS
        run_settings.no_rendering_mode = False
        world.apply_settings(run_settings)

        traffic_manager = client.get_trafficmanager(TM_PORT)
        traffic_manager.set_synchronous_mode(True)
        tm_sync_enabled = True
        traffic_manager.set_random_device_seed(SEED)
        tm_port = traffic_manager.get_port()

        blueprint_library = world.get_blueprint_library()
        vehicle_bp = blueprint_library.find("vehicle.tesla.model3")
        if vehicle_bp.has_attribute("role_name"):
            vehicle_bp.set_attribute("role_name", "hero")

        camera_bp = blueprint_library.find("sensor.camera.rgb")
        camera_bp.set_attribute("image_size_x", str(IMAGE_WIDTH))
        camera_bp.set_attribute("image_size_y", str(IMAGE_HEIGHT))
        camera_bp.set_attribute("fov", str(CAMERA_FOV))
        if camera_bp.has_attribute("sensor_tick"):
            camera_bp.set_attribute("sensor_tick", "0.0")
        if camera_bp.has_attribute("gamma"):
            camera_bp.set_attribute("gamma", "2.2")

        spawn_points = list(world.get_map().get_spawn_points())
        if not spawn_points:
            raise RuntimeError("Map has no vehicle spawn points")
        random.shuffle(spawn_points)
        spawn_index = 0
        total_saved = 0

        with csv_path.open("w", newline="", encoding="utf-8") as data_handle, \
             frame_manifest_path.open("w", newline="", encoding="utf-8") as frame_handle:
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

            for episode in range(num_episodes):
                episode_dir = image_root / f"episode_{episode:02d}"
                episode_dir.mkdir()
                vehicle, camera, image_queue, spawn_index = spawn_episode(
                    world,
                    traffic_manager,
                    tm_port,
                    vehicle_bp,
                    camera_bp,
                    spawn_points,
                    spawn_index,
                )
                try:
                    warm_up(world, image_queue, vehicle, traffic_manager)
                    saved_in_episode = 0
                    while saved_in_episode < frames_per_episode:
                        target_frame = world.tick()
                        image = image_for_tick(image_queue, target_frame)
                        control = vehicle.get_control()
                        current_speed = speed_ms(vehicle)
                        position = vehicle.get_transform().location
                        command = get_command(vehicle, traffic_manager)
                        if command is None:
                            raise RuntimeError(
                                "Traffic Manager lost its route command mid-episode. "
                                "The run was stopped to avoid a temporal gap."
                            )

                        command_id, command_name = command
                        bgr = to_bgr(image)
                        filename = f"frame_{saved_in_episode:06d}.jpg"
                        path = episode_dir / filename
                        saved = cv2.imwrite(
                            str(path),
                            bgr,
                            [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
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
                                episode,
                                saved_in_episode,
                                int(image.frame),
                                float(image.timestamp),
                                command_name,
                            ]
                        )
                        saved_in_episode += 1
                        total_saved += 1

                        if total_saved % 100 == 0 or args.smoke_test:
                            data_handle.flush()
                            frame_handle.flush()
                            print(
                                f"Saved {total_saved}/"
                                f"{num_episodes * frames_per_episode} frames"
                            )
                finally:
                    destroy_episode(camera, vehicle, tm_port)
                    camera = None
                    vehicle = None
                    world.tick()

        expected = num_episodes * frames_per_episode
        qc_counts = validate_output(
            run_root,
            image_root,
            csv_path,
            expected,
            strict_turn_qc=not args.smoke_test,
        )
        manifest = {
            "status": "complete",
            "smoke_test": args.smoke_test,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "town": TOWN,
            "carla_client_version": client.get_client_version(),
            "carla_server_version": client.get_server_version(),
            "episodes": num_episodes,
            "frames_per_episode": frames_per_episode,
            "total_frames": expected,
            "fixed_delta_seconds": FIXED_DELTA_SECONDS,
            "image_width": IMAGE_WIDTH,
            "image_height": IMAGE_HEIGHT,
            "camera_fov": CAMERA_FOV,
            "camera_transform": {"x": 1.5, "y": 0.0, "z": 2.4},
            "command_to_id": COMMAND_TO_ID,
            "command_counts_by_id": qc_counts,
            "random_seed": SEED,
            "temporal_sampling": "continuous_after_warmup; no dropped ticks",
        }
        run_manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        incomplete_marker.unlink()
        (run_root / "COMPLETE").write_text("QC passed.\n", encoding="utf-8")
        success = True
        print("QC passed. Dataset:", run_root.resolve())
        print("Command counts:", qc_counts)

    finally:
        destroy_episode(camera, vehicle, tm_port)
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
            print("Collection did not complete. Do not send an INCOMPLETE run.")


if __name__ == "__main__":
    main()
