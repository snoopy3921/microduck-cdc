"""Mass and battery settings of our HD-1910 duck. Edit the numbers here.

Used only by the HD-1910 stand-up tasks. The shared MJCF files stay untouched:
they model a 737.2 g duck with 18 g XL330 servos.

Measured on our duck on 2026-12-16: 716 g without battery, battery 106 g,
so 822 g in total.

The servo count per body and the 23 g HD-1910 weight are figures from kissqy's
training/recipe.py. Only the numbers were used; the code is ours.
"""

from dataclasses import dataclass, field
from functools import partial
from typing import Callable

import mujoco
import numpy as np

_SERVOS_PER_BODY = {
    "trunk_base": 2,
    "yaw2roll": 1,
    "bearing_roll": 1,
    "upper_leg_left": 2,
    "upper_leg_right": 2,
    "leg": 1,
    "leg_2": 1,
    "neck": 2,
    "yaw_roll_motion": 1,
    "jaw_soft": 2,  # includes the mouth servo
}


@dataclass(frozen=True)
class DuckProfile:
    total_g: float = 822.0
    servo_g: float = 23.0
    stock_servo_g: float = 18.0
    servos_per_body: dict[str, int] = field(default_factory=lambda: dict(_SERVOS_PER_BODY))
    # Extra grams per body. The trunk takes whatever is left to reach total_g.
    extra_g: dict[str, float] = field(default_factory=lambda: {"jaw_soft": 3.0})
    trunk_body: str = "trunk_base"
    # The fan (and anything else the stock head does not have), as one point.
    # Position is measured from the stock head's centre of mass with the head
    # level. The Raspberry Pi board sits about 27 mm in front of that point.
    # 22 g is the value chosen for our duck (fan, 15-30 g). The position is an
    # estimate, not a measurement.
    head_load_g: float = 22.0
    head_load_forward_mm: float = 25.0
    head_load_up_mm: float = 10.0
    head_body: str = "jaw_soft"
    # Shift of the trunk centre of mass, in metres, trunk frame (x forward, z up).
    trunk_com_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)

    # Randomisation around the values above.
    total_mass_scale: tuple[float, float] = (0.95, 1.05)
    # Our battery reads about 7.5-7.6 V at rest and sags during a get-up.
    # This range is an estimate, not a measurement.
    battery_v: tuple[float, float] = (7.0, 8.3)
    battery_min_v: float = 6.6


CDC_DUCK = DuckProfile()


def _add_point_mass(body: mujoco.MjsBody, mass: float, position: np.ndarray) -> None:
    """Add a point mass at ``position`` (body frame, metres)."""
    old_mass, old_com = body.mass, np.array(body.ipos)
    new_mass = old_mass + mass
    new_com = (old_mass * old_com + mass * position) / new_mass

    xx, yy, zz, xy, xz, yz = body.fullinertia
    inertia = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    for m, at in ((old_mass, old_com), (mass, position)):
        r = at - new_com
        inertia += m * (r @ r * np.eye(3) - np.outer(r, r))

    body.mass = new_mass
    body.ipos = new_com
    body.fullinertia = [
        inertia[0, 0], inertia[1, 1], inertia[2, 2],
        inertia[0, 1], inertia[0, 2], inertia[1, 2],
    ]


def apply_profile(spec: mujoco.MjSpec, profile: DuckProfile) -> mujoco.MjSpec:
    """Set body masses from the profile.

    Inertia scales with mass and the centres of mass stay where they are, apart
    from the head load and the optional trunk offset.
    """
    bodies = {body.name: body for body in spec.bodies if body.name != "world"}
    unknown = (set(profile.servos_per_body) | set(profile.extra_g)) - set(bodies)
    if unknown:
        raise ValueError(f"Profile names bodies that are not in the model: {sorted(unknown)}")
    if not all(body.explicitinertial for body in bodies.values()):
        raise ValueError("Every body needs an explicit <inertial> to be rescaled")

    added_per_servo = profile.servo_g - profile.stock_servo_g
    new_g = {
        name: body.mass * 1e3
        + profile.servos_per_body.get(name, 0) * added_per_servo
        + profile.extra_g.get(name, 0.0)
        for name, body in bodies.items()
    }
    new_g[profile.trunk_body] += profile.total_g - sum(new_g.values()) - profile.head_load_g
    if min(new_g.values()) <= 0.0:
        raise ValueError(f"Profile gives a body with no mass: {new_g}")

    for name, body in bodies.items():
        ratio = new_g[name] / (body.mass * 1e3)
        body.mass = new_g[name] / 1e3
        # MJCF stores either fullinertia or diagonal inertia; the unused one is
        # NaN or zero, so scaling both is safe.
        body.fullinertia = body.fullinertia * ratio
        body.inertia = body.inertia * ratio
    if profile.head_load_g > 0.0:
        head = bodies[profile.head_body]
        # In the head's own frame x points up and z points backwards.
        offset = np.array([profile.head_load_up_mm, 0.0, -profile.head_load_forward_mm]) / 1e3
        _add_point_mass(head, profile.head_load_g / 1e3, np.array(head.ipos) + offset)
    trunk = bodies[profile.trunk_body]
    trunk.ipos = trunk.ipos + profile.trunk_com_offset_m
    return spec


def _build_spec(
    base: Callable[[], mujoco.MjSpec], profile: DuckProfile
) -> mujoco.MjSpec:
    return apply_profile(base(), profile)


def with_profile(
    base: Callable[[], mujoco.MjSpec], profile: DuckProfile
) -> Callable[[], mujoco.MjSpec]:
    """Wrap a robot spec_fn so that it returns the model with our masses."""
    return partial(_build_spec, base, profile)


# 2026-12-25 14:50: the trunk's only collision shapes were the NP-F970 battery and its support (|y| < 27 mm); the
# left and right shells (|y| up to ~45 mm) were visual only. On the real duck, lying on its back after a kick,
# walk4 4250 sat still 1-2 s against the hip-roll stop, where the sim duck rolled onto its side in 0.3 s from the
# same pose (scripts/eval_realpose.py). These give the shells collision copies, like the battery's.
SHELL_MESHES = ("left_shell", "right_shell")


def add_shell_collisions(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    added = 0
    for body in spec.bodies:
        geoms = list(body.geoms)
        ref = next((g for g in geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.meshname == "np_f970"
                    and (g.contype or g.conaffinity)), None)
        for g in geoms:
            if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.meshname in SHELL_MESHES and not (g.contype or g.conaffinity):
                c = body.add_geom()
                c.type = mujoco.mjtGeom.mjGEOM_MESH
                c.meshname = g.meshname
                c.pos = g.pos
                c.quat = g.quat
                c.name = f"{g.meshname}_collision"  # named: mjlab disables named geoms its CollisionCfg does not match
                c.contype = ref.contype if ref is not None else 1
                c.conaffinity = ref.conaffinity if ref is not None else 1
                c.condim = ref.condim if ref is not None else 3
                if ref is not None:
                    c.friction = ref.friction
                c.group = 3
                c.mass = 0.0
                c.density = 0.0
                added += 1
    if added != len(SHELL_MESHES):
        raise ValueError(f"expected {len(SHELL_MESHES)} shell geoms, added {added}")
    return spec


def _with_shells(base: Callable[[], mujoco.MjSpec]) -> mujoco.MjSpec:
    return add_shell_collisions(base())


def with_shell_collisions(base: Callable[[], mujoco.MjSpec]) -> Callable[[], mujoco.MjSpec]:
    return partial(_with_shells, base)
