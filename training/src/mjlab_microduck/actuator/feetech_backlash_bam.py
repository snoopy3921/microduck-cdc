"""Feetech servo model for the backlash robot.

Combines two parents: FeetechBamActuator resets the goal-position limiter, and
BacklashEncoderBamActuator feeds the position loop with the joint angle read
through the gear play. Both extend FrictionDRBamActuator cooperatively.
"""

from dataclasses import dataclass

from .feetech_bam import FeetechBamActuator, FeetechBamActuatorCfg
from .friction_dr_bam import BacklashEncoderBamActuator


class FeetechBacklashBamActuator(FeetechBamActuator, BacklashEncoderBamActuator):
    pass


@dataclass(kw_only=True)
class FeetechBacklashBamActuatorCfg(FeetechBamActuatorCfg):
    def build(self, entity, target_ids, target_names) -> FeetechBacklashBamActuator:
        return FeetechBacklashBamActuator(self, entity, target_ids, target_names)
