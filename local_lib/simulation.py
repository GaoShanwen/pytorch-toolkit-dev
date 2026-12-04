"""Scene construction shared by simulation and future policy runners."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SceneConfig:
    urdf: Path | None = None
    output_dir: Path = Path("output/urdf")
    fix_base: bool = True
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ros_package_paths: tuple[tuple[str, str], ...] = ()


def build_scene(config: SceneConfig) -> None:
    """Create a lit flat ground and optionally import a URDF at /World/Robot.

    Call inside ``launch_simulation`` after creating the simulation context.
    The ground surface is at z=0 and supports collision.
    """
    import isaaclab.sim as sim_utils

    ground = sim_utils.GroundPlaneCfg()
    ground.func("/World/Ground", ground)
    light = sim_utils.DomeLightCfg(intensity=3000.0)
    light.func("/World/Light", light)
    if config.urdf is None:
        return

    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

    converter = UrdfConverter(
        UrdfConverterCfg(
            asset_path=str(config.urdf),
            usd_dir=str(config.output_dir),
            fix_base=config.fix_base,
            merge_fixed_joints=False,
            force_usd_conversion=True,
            ros_package_paths=[{"name": name, "path": path} for name, path in config.ros_package_paths],
        )
    )
    robot = sim_utils.UsdFileCfg(usd_path=converter.usd_path)
    robot.func("/World/Robot", robot, translation=config.position)
    print(f"[INFO] URDF: {config.urdf}\n[INFO] USD: {converter.usd_path}")
