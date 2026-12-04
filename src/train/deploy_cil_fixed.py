#!/usr/bin/env python3
"""Evaluate a CIL checkpoint in CARLA with exclusive model control and metrics.

This is the CARLA-side evaluator. AlpaSim needs a separate driver-service adapter
because its policy contract expects a trajectory, while this CIL model predicts
only a steering scalar.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import queue
import random
import sys
import time

import carla
import cv2
import numpy as np

from cil_policy import CILPolicy
from model_cil import COMMAND_NAMES


FIXED_DELTA_SECONDS = 0.1
IMAGE_WIDTH = 224
IMAGE_HEIGHT = 224
CAMERA_FOV = 90.0
CAMERA_TRANSFORM = carla.Transform(carla.Location(x=1.5, y=0.0, z=2.4))


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run-label", default="cil_eval")
    parser.add_argument("--output-parent", type=Path, default=Path("evaluation_runs"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--town", default="Town01")
    parser.add_argument("--frames", type=int, default=1000)
    parser.add_argument("--target-speed-ms", type=float, default=5.0)
    parser.add_argument("--turn-speed-ms", type=float, default=3.0)
    parser.add_argument("--turn-gain", type=float, default=1.0)
    parser.add_argument("--steering-smoothing", type=float, default=0.35)
    parser.add_argument("--route-lookahead", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save-frames", action="store_true")
    parser.add_argument(
        "--carla-root",
        type=Path,
        default=Path.home() / "software" / "CARLA_0.9.15",
        help="CARLA package root containing PythonAPI/carla/agents",
    )
    return parser.parse_args()


def load_route_planner(carla_root: Path):
    python_api = carla_root.expanduser().resolve() / "PythonAPI" / "carla"
    if not python_api.is_dir():
        raise FileNotFoundError(
            f"CARLA agents directory not found: {python_api}. Pass --carla-root."
        )
    sys.path.insert(0, str(python_api))
    from agents.navigation.global_route_planner import GlobalRoutePlanner

    return GlobalRoutePlanner


def normalize_road_option(option) -> int:
    name = getattr(option, "name", str(option).split(".")[-1])
    key = "".join(character for character in name.lower() if character.isalnum())
    mapping = {
        "left": 0,
        "right": 1,
        "straight": 2,
        "lanefollow": 3,
        "changelaneleft": 3,
        "changelaneright": 3,
        "void": 3,
    }
    if key not in mapping:
        raise ValueError(f"Unknown CARLA RoadOption: {option!r}")
    return mapping[key]


def distance(a: carla.Location, b: carla.Location) -> float:
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def speed_ms(vehicle: carla.Vehicle) -> float:
    velocity = vehicle.get_velocity()
    return math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)


class RouteTracker:
    def __init__(self, world, planner_class, spawn_points, seed, lookahead):
        self.planner = planner_class(world.get_map(), sampling_resolution=2.0)
        self.spawn_points = list(spawn_points)
        self.random = random.Random(seed)
        self.lookahead = lookahead
        self.route = []
        self.index = 0
        self.routes_completed = 0

    def replan(self, origin: carla.Location) -> None:
        candidates = self.spawn_points[:]
        self.random.shuffle(candidates)
        for destination in candidates:
            if distance(origin, destination.location) < 30.0:
                continue
            route = self.planner.trace_route(origin, destination.location)
            if len(route) >= 20:
                self.route = route
                self.index = 0
                return
        raise RuntimeError("Could not build a valid CARLA route")

    def update(self, location: carla.Location) -> tuple[int, float]:
        if not self.route:
            self.replan(location)
        search_end = min(len(self.route), self.index + 40)
        self.index = min(
            range(self.index, search_end),
            key=lambda idx: distance(location, self.route[idx][0].transform.location),
        )
        if self.index >= len(self.route) - 4:
            self.routes_completed += 1
            self.replan(location)

        command = 3
        end = min(len(self.route), self.index + self.lookahead + 1)
        for _, road_option in self.route[self.index:end]:
            candidate = normalize_road_option(road_option)
            if candidate in (0, 1, 2):
                command = candidate
                break
        progress = self.index / max(1, len(self.route) - 1)
        return command, progress


def image_for_frame(image_queue: queue.Queue, target_frame: int, timeout=10.0):
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"No RGB image for CARLA frame {target_frame}")
        image = image_queue.get(timeout=remaining)
        if image.frame < target_frame:
            continue
        if image.frame > target_frame:
            raise RuntimeError(
                f"RGB sensor skipped frame {target_frame}; next frame is {image.frame}"
            )
        return image


def image_arrays(image) -> tuple[np.ndarray, np.ndarray]:
    bgra = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(
        image.height, image.width, 4
    )
    bgr = bgra[:, :, :3].copy()
    if float(bgr.mean()) < 1.0 and float(bgr.std()) < 1.0:
        raise RuntimeError("Camera frame is blank; do not use -nullrhi")
    return bgr, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def spawn_vehicle(world, spawn_points, seed):
    blueprint = world.get_blueprint_library().find("vehicle.tesla.model3")
    points = list(spawn_points)
    random.Random(seed).shuffle(points)
    for point in points:
        vehicle = world.try_spawn_actor(blueprint, point)
        if vehicle is not None:
            return vehicle
    raise RuntimeError("No free vehicle spawn point")


def longitudinal_control(vehicle, target_speed: float) -> tuple[float, float, bool]:
    traffic_light_stop = False
    if vehicle.is_at_traffic_light():
        light = vehicle.get_traffic_light()
        if light is not None and light.get_state() == carla.TrafficLightState.Red:
            return 0.0, 1.0, True
    error = target_speed - speed_ms(vehicle)
    if error >= 0:
        return min(0.65, max(0.12, 0.18 * error)), 0.0, traffic_light_stop
    return 0.0, min(0.6, -0.22 * error), traffic_light_stop


def destroy(actor) -> None:
    if actor is None:
        return
    try:
        if hasattr(actor, "stop"):
            actor.stop()
    except RuntimeError:
        pass
    try:
        actor.destroy()
    except RuntimeError:
        pass


def main() -> None:
    args = parse_args()
    if args.frames < 1:
        raise ValueError("--frames must be positive")
    if not 0.0 < args.steering_smoothing <= 1.0:
        raise ValueError("--steering-smoothing must be in (0, 1]")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = (
        args.output_parent.expanduser().resolve()
        / f"{args.run_label}_{timestamp}"
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    incomplete = run_dir / "INCOMPLETE"
    incomplete.write_text("Evaluation has not completed.\n", encoding="utf-8")
    frames_dir = run_dir / "frames"
    if args.save_frames:
        frames_dir.mkdir()

    planner_class = load_route_planner(args.carla_root)
    policy = CILPolicy(args.checkpoint, device=args.device)
    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    world = client.get_world()
    if args.town.lower() not in world.get_map().name.lower():
        world = client.load_world(args.town)
        world.wait_for_tick(60.0)

    original_settings = world.get_settings()
    vehicle = camera = collision_sensor = lane_sensor = None
    success = False
    collisions = []
    lane_invasions = []
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = FIXED_DELTA_SECONDS
        settings.no_rendering_mode = False
        world.apply_settings(settings)

        spawn_points = world.get_map().get_spawn_points()
        vehicle = spawn_vehicle(world, spawn_points, args.seed)
        route_tracker = RouteTracker(
            world, planner_class, spawn_points, args.seed, args.route_lookahead
        )
        route_tracker.replan(vehicle.get_location())

        library = world.get_blueprint_library()
        camera_bp = library.find("sensor.camera.rgb")
        camera_bp.set_attribute("image_size_x", str(IMAGE_WIDTH))
        camera_bp.set_attribute("image_size_y", str(IMAGE_HEIGHT))
        camera_bp.set_attribute("fov", str(CAMERA_FOV))
        camera = world.spawn_actor(camera_bp, CAMERA_TRANSFORM, attach_to=vehicle)
        image_queue = queue.Queue()
        camera.listen(image_queue.put)

        collision_sensor = world.spawn_actor(
            library.find("sensor.other.collision"), carla.Transform(), attach_to=vehicle
        )
        collision_sensor.listen(lambda event: collisions.append(int(event.frame)))
        lane_sensor = world.spawn_actor(
            library.find("sensor.other.lane_invasion"),
            carla.Transform(),
            attach_to=vehicle,
        )
        lane_sensor.listen(lambda event: lane_invasions.append(int(event.frame)))

        for _ in range(20):
            frame = world.tick()
            image_for_frame(image_queue, frame)

        telemetry_path = run_dir / "telemetry.csv"
        previous_location = vehicle.get_location()
        distance_travelled = 0.0
        speeds = []
        command_counts = {command: 0 for command in COMMAND_NAMES}
        red_light_stop_frames = 0
        smoothed_steer = 0.0
        final_route_progress = 0.0

        with telemetry_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "evaluation_frame",
                    "carla_frame",
                    "timestamp",
                    "command",
                    "command_name",
                    "predicted_steer",
                    "applied_steer",
                    "throttle",
                    "brake",
                    "speed_ms",
                    "pos_x",
                    "pos_y",
                    "pos_z",
                    "route_progress",
                    "collision_events_so_far",
                    "lane_invasions_so_far",
                ]
            )
            for evaluation_frame in range(args.frames):
                target_frame = world.tick()
                image = image_for_frame(image_queue, target_frame)
                bgr, rgb = image_arrays(image)
                location = vehicle.get_location()
                distance_travelled += distance(previous_location, location)
                previous_location = location
                command, final_route_progress = route_tracker.update(location)
                command_counts[command] += 1

                predicted_steer = policy.predict(rgb, command)
                gain = args.turn_gain if command in (0, 1) else 1.0
                target_steer = max(-1.0, min(1.0, predicted_steer * gain))
                alpha = args.steering_smoothing
                smoothed_steer = alpha * target_steer + (1.0 - alpha) * smoothed_steer

                desired_speed = (
                    args.turn_speed_ms if command in (0, 1) else args.target_speed_ms
                )
                throttle, brake, stopped_for_light = longitudinal_control(
                    vehicle, desired_speed
                )
                red_light_stop_frames += int(stopped_for_light)
                control = carla.VehicleControl(
                    throttle=float(throttle),
                    steer=float(smoothed_steer),
                    brake=float(brake),
                )
                # The learned policy is the only lateral controller. Autopilot is never enabled.
                vehicle.apply_control(control)

                current_speed = speed_ms(vehicle)
                speeds.append(current_speed)
                if args.save_frames:
                    cv2.imwrite(str(frames_dir / f"{evaluation_frame:06d}.jpg"), bgr)
                writer.writerow(
                    [
                        evaluation_frame,
                        int(image.frame),
                        float(image.timestamp),
                        command,
                        COMMAND_NAMES[command],
                        predicted_steer,
                        smoothed_steer,
                        throttle,
                        brake,
                        current_speed,
                        location.x,
                        location.y,
                        location.z,
                        final_route_progress,
                        len(collisions),
                        len(lane_invasions),
                    ]
                )
                if (evaluation_frame + 1) % 100 == 0:
                    handle.flush()
                    print(f"Evaluated {evaluation_frame + 1}/{args.frames} frames")

        kilometers = distance_travelled / 1000.0
        summary = {
            "status": "complete",
            "simulator": "CARLA 0.9.15",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "run_label": args.run_label,
            "checkpoint": str(args.checkpoint.expanduser().resolve()),
            "town": world.get_map().name,
            "frames": args.frames,
            "duration_seconds": args.frames * FIXED_DELTA_SECONDS,
            "distance_m": distance_travelled,
            "average_speed_ms": float(np.mean(speeds)),
            "collision_events": len(set(collisions)),
            "lane_invasion_events": len(set(lane_invasions)),
            "collisions_per_km": len(set(collisions)) / max(kilometers, 1e-9),
            "lane_invasions_per_km": len(set(lane_invasions))
            / max(kilometers, 1e-9),
            "routes_completed": route_tracker.routes_completed,
            "final_route_progress": final_route_progress,
            "red_light_stop_frames": red_light_stop_frames,
            "command_counts": command_counts,
            "control_owner": "CIL steering + local speed controller; no Traffic Manager autopilot",
        }
        (run_dir / "evaluation_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        incomplete.unlink()
        (run_dir / "COMPLETE").write_text("Evaluation complete.\n", encoding="utf-8")
        success = True
        print("Evaluation complete:", run_dir)
        print(json.dumps(summary, indent=2, sort_keys=True))
    finally:
        destroy(lane_sensor)
        destroy(collision_sensor)
        destroy(camera)
        destroy(vehicle)
        try:
            world.apply_settings(original_settings)
        except RuntimeError:
            pass
        if not success:
            print("Evaluation did not complete; do not use an INCOMPLETE run.")


if __name__ == "__main__":
    main()
