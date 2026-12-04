"""Open an Isaac Sim scene with flat ground and an optional URDF robot."""

import argparse
from pathlib import Path
from isaaclab.app import add_launcher_args


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, help="URDF file to import into /World/Robot.")
    parser.add_argument("--output-dir", type=Path, default=Path("output/urdf"), help="Generated USD directory.")
    parser.add_argument("--fix-base", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--position", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "Z"))
    parser.add_argument(
        "--ros-package-path", nargs=2, action="append", default=[], metavar=("NAME", "PATH"),
        help="Resolve package:// mesh paths; repeat for multiple ROS packages.",
    )
    parser.add_argument("--steps", type=int, help="Exit after this many physics steps (default: until window closes).")
    add_launcher_args(parser)
    parser.set_defaults(physics="isaacsim_physx", visualizer="kit")
    args = parser.parse_args(argv)
    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be positive")
    if args.urdf is not None:
        args.urdf = args.urdf.expanduser().resolve()
        if not args.urdf.is_file() or args.urdf.suffix.lower() != ".urdf":
            parser.error(f"--urdf must point to an existing .urdf file: {args.urdf}")
    args.output_dir = args.output_dir.expanduser().resolve()
    packages = []
    for name, path in args.ros_package_path:
        directory = Path(path).expanduser().resolve()
        if not directory.is_dir():
            parser.error(f"ROS package directory does not exist: {directory}")
        packages.append((name, str(directory)))
    args.ros_package_path = tuple(packages)
    return args


def main() -> None:
    args = parse_args()
    from isaaclab.app import launch_simulation
    from isaaclab.sim import SimulationCfg, SimulationContext

    from local_lib.simulation import SceneConfig, build_scene

    config = SimulationCfg(dt=0.01, device=args.device)
    with launch_simulation(config, args):
        sim = SimulationContext(config)
        build_scene(
            SceneConfig(
                urdf=args.urdf,
                output_dir=args.output_dir,
                fix_base=args.fix_base,
                position=tuple(args.position),
                ros_package_paths=args.ros_package_path,
            )
        )
        sim.set_camera_view([2.5, 2.5, 2.0], [0.0, 0.0, 0.5])
        sim.reset()
        print("[INFO] Scene ready. Close the window or press Ctrl+C to exit.")
        step = 0
        while sim.is_running() and (args.steps is None or step < args.steps):
            sim.step()
            step += 1


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
