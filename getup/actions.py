"""Joint-position action with a per-environment delay (P3.7, training of the dr variants).

The delay is a whole number of control steps (20 ms each), drawn uniformly from
`delay_range` at every reset.  The joints receive the action computed `delay` steps earlier
(zeros for the first steps of an episode), exactly like evaluation/perturbations.ActionDelay."""
from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass


class DelayedJointPositionAction(JointPositionAction):
    cfg: "DelayedJointPositionActionCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        lo, hi = cfg.delay_range
        self._hist = torch.zeros(hi + 1, self.num_envs, self.action_dim, device=self.device)
        self.delay = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._rows = torch.arange(self.num_envs, device=self.device)

    def process_actions(self, actions: torch.Tensor):
        self._hist[1:] = self._hist[:-1].clone()            # _hist[k] = action of k steps ago (in place:
        self._hist[0] = actions                             # the buffer must stay a normal tensor)
        super().process_actions(self._hist[self.delay, self._rows])

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = self._rows[slice(None) if env_ids is None else env_ids]
        self._hist[:, env_ids] = 0.0
        lo, hi = self.cfg.delay_range
        self.delay[env_ids] = torch.randint(lo, hi + 1, (len(env_ids),), device=self.device)


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = DelayedJointPositionAction
    delay_range: tuple[int, int] = (0, 0)
