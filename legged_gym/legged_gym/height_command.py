"""Opt-in pelvis command state; independent of velocity modes and AMP."""
import math

import torch


def append_height(observations, applied_height):
    """Append once, outside the unchanged 6 x 123 Actor history."""
    return torch.cat((observations, applied_height[:, None]), dim=-1)


def height_features(applied, measured, bounds):
    low, high = bounds
    center, scale = (low + high) / 2, (high - low) / 2
    active = applied != 0
    return torch.stack((active.to(applied.dtype),
                        torch.where(active, (applied-center)/scale, 0.),
                        torch.where(active, (applied-measured)/scale, 0.)), dim=-1)


class HeightCommand:
    def __init__(self, count, device, dt, settings):
        low, high = settings.range_m
        start, end = settings.resampling_time_s
        if (not all(math.isfinite(x) for x in (low, high, start, end, settings.rate_m_s, dt))
                or not 0 < low < high or not 0 < start <= end
                or settings.rate_m_s <= 0 or dt <= 0):
            raise ValueError("Invalid pelvis height range, resampling interval or rate")
        if settings.fixed_height is not None and not low <= settings.fixed_height <= high:
            raise ValueError("Fixed pelvis height must be within range_m")
        self.settings, self.dt = settings, dt
        self.target = torch.zeros(count, device=device)
        self.applied = torch.zeros_like(self.target)
        self.resample_time = torch.zeros_like(self.target)
        self.fixed_heights = None

    def set_fixed_heights(self, heights):
        """Per-environment inference targets; retain the normal gate and ramp."""
        heights = self.target.new_tensor(heights)
        low, high = self.settings.range_m
        if (heights.shape != self.target.shape or not torch.isfinite(heights).all()
                or not ((heights >= low) & (heights <= high)).all()):
            raise ValueError("Fixed heights require finite [num_envs] values within range_m")
        self.fixed_heights = heights.clone()

    def reset(self, ids):
        for value in (self.target, self.applied, self.resample_time):
            value[ids] = 0

    def complete_step(self, switched, student, done, pelvis_height):
        # Gate action belongs to Teacher; first Student obs starts at actual height.
        self.applied[switched] = pelvis_height[switched]
        self.resample_time[student] -= self.dt
        active = (student | switched) & ~done
        due = (active & (self.resample_time <= 0)).nonzero().flatten()
        if len(due):
            low, high = self.settings.range_m
            if self.fixed_heights is not None:
                self.target[due] = self.fixed_heights[due]
            else:
                self.target[due] = (low + (high - low) * torch.rand(len(due), device=self.target.device)
                                    if self.settings.fixed_height is None else self.settings.fixed_height)
            start, end = self.settings.resampling_time_s
            self.resample_time[due] = start + (end - start) * torch.rand(len(due), device=self.target.device)
        moving = active & ~switched
        bound = self.settings.rate_m_s * self.dt
        self.applied[moving] += (self.target - self.applied).clamp(-bound, bound)[moving]
