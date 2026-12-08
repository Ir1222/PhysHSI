"""V4 applied-command labels. Pool IDs 0..2 are the three STATIC heights."""

import torch
from legged_gym.decoupled_command import OOD, height_tracking_active

BEHAVIORS = ("STATIC", "FORWARD", "SLOW_FORWARD", "BACKWARD", "LEFT_TURN", "RIGHT_TURN")
HEIGHTS = ("LOW", "MID", "HIGH")
POOLS = ("STATIC_LOW", "STATIC_MID", "STATIC_HIGH", *BEHAVIORS[1:])


def tracking_gate(diag, rewards, floor):
    linear = torch.exp(-diag["student/linear_tracking_error"] / rewards.carry_lin_vel_sigma)
    yaw = torch.exp(-diag["student/yaw_tracking_error"] / rewards.carry_yaw_vel_sigma)
    squared = (diag["pelvis_ground_height"] - diag["executed_height"]).square()
    height = torch.where(diag["height_command_active"], torch.exp(-squared / rewards.carry_height_sigma), 1.0)
    gate = floor + (1.0 - floor) * linear * yaw * height
    diag.update(q_linear=linear, q_yaw=yaw, q_height=height, amp_gate=gate)
    return gate


def yaw_huber(command, measured, scale, threshold, multiplier):
    error = (measured - command) / scale
    penalty = torch.nn.functional.smooth_l1_loss(error, torch.zeros_like(error), reduction="none")
    return penalty * torch.where(command.abs() < threshold, multiplier, 1.0)


def condition_table(device):
    table = torch.zeros(8, 9, device=device)
    table[:3, 0] = 1
    table[:3, 6:] = torch.eye(3, device=device)
    table[3:, 1:6] = torch.eye(5, device=device)
    return table


def command_pool(command, height, mode, settings):
    """-1 excludes unsupported applied commands, including intermediate ramp states."""
    x, y, yaw = command.unbind(-1)
    tol = settings["command_tolerance"]
    low, mid_low, mid_high, high = settings["height_edges"]
    pool = torch.full_like(mode, -1)
    stationary_command = torch.where(command.abs() <= tol, 0.0, command)
    static = height_tracking_active(mode, stationary_command) & (height >= low - tol) & (height <= high + tol)
    height_bin = (height >= mid_low).long() + (height >= mid_high).long()
    pool = torch.where(static, height_bin, pool)
    straight = yaw.abs() <= tol
    forward = settings["forward_boundary"]
    pool = torch.where(straight & (x >= forward) & (x <= 1.2), 3, pool)
    pool = torch.where(straight & (x >= 0.1) & (x < forward), 4, pool)
    pool = torch.where(straight & (x >= -0.6) & (x <= -0.1), 5, pool)
    turning = (x >= forward) & (x <= 1.0) & (yaw.abs() >= 0.1) & (yaw.abs() <= 0.7)
    pool = torch.where(turning, torch.where(yaw > 0, 6, 7), pool)
    supported = (y.abs() <= tol) & (mode != OOD) & ((height == 0) | static)
    return torch.where(supported, pool, -1)


class ConditionalHistory:
    def __init__(self, count, device):
        self.last = torch.full((count,), -1, dtype=torch.long, device=device)
        self.frames = torch.zeros_like(self.last)
        self.table = condition_table(device)

    def reset(self):
        self.last.fill_(-1)
        self.frames.zero_()

    def observe(self, motion, diag, owned, done, settings):
        pool = command_pool(diag["executed_command"], diag["executed_height"], diag["command_mode"], settings)
        eligible = owned & (pool >= 0)
        continuation = (pool == self.last) & ~diag["first_student_step"].bool()
        self.frames = torch.where(eligible, torch.where(continuation, self.frames + 1, 1), 0).clamp_max(10)
        valid = self.frames == 10
        boundary = done.bool() | diag["handoff_trigger"].bool()
        self.last = torch.where(eligible & ~boundary, pool, -1)
        self.frames.masked_fill_(boundary, 0)
        condition = self.table[pool.clamp_min(0)] * eligible[:, None]
        return torch.cat((motion, condition), dim=-1), valid, pool
