"""Student-only command transitions for temporal_pose_amp_v3_decoupled_grasp."""
import torch

HOLD, HEIGHT, FORWARD, SLOW, BACKWARD, LEFT, RIGHT, BRAKE, RESTORE, RAMP, OOD = range(11)
MODE_NAMES = ("hold", "height", "forward", "slow", "backward", "left", "right",
              "brake", "restore", "velocity_ramp", "ood")
NOMINAL_HEIGHT = .75


def height_tracking_active(mode, velocity):
    return velocity.eq(0).all(-1) & ((mode == HOLD) | (mode == HEIGHT) | (mode == RESTORE))


class StudentCommandScheduler:
    """Own both targets and applied commands. Time in transition never consumes dwell."""
    def __init__(self, handoff, height):
        self.state, self.height = handoff, height
        self.mode = torch.zeros_like(handoff.phase)
        self.executed_mode = self.mode.clone()  # mode associated with current observation
        self.dwell = torch.zeros_like(height.applied)
        self.transition_time = self.dwell.clone()
        self.transition_limit_s = torch.full_like(self.dwell, 8.)
        self.timeout = torch.zeros_like(self.mode, dtype=torch.bool)
        self.sequence_stage = None  # Allocated only for the scripted evaluation.
        self.probabilities = self.dwell.new_tensor([.15, .15, .15, .10, .20, .125, .125])
        self.vx_low = self.dwell.new_tensor([0, 0, .4, .1, -.6, .4, .4])
        self.vx_high = self.dwell.new_tensor([0, 0, 1.2, .4, -.1, 1., 1.])
        self.velocity_step = self.dwell.new_tensor(handoff.settings.rates) * handoff.dt

    def enable_evaluation_sequence(self):
        self.sequence_stage = torch.full_like(self.mode, -1)

    def reset(self, ids):
        self.transition_limit_s[ids] = 8.
        if self.sequence_stage is not None:
            self.sequence_stage[ids] = -1
        for value in (self.mode, self.executed_mode, self.dwell, self.transition_time, self.timeout):
            value[ids] = 0

    def _select(self, ids):
        state, height = self.state, self.height
        n, device = len(ids), self.mode.device
        if self.sequence_stage is not None:
            # Stop and lower between two forward segments. Use the same
            # rate limiters and settle/dwell logic as mixed training.
            stage = (self.sequence_stage[ids] + 1).clamp(max=2)
            self.sequence_stage[ids] = stage
            lower = stage == 1
            mode = torch.where(lower, HEIGHT, FORWARD)
            velocity = torch.zeros_like(state.student_target_command[ids])
            velocity[:, 0] = torch.where(lower, 0., .6)
            target = torch.where(lower, height.settings.range_m[0], NOMINAL_HEIGHT)
        elif state.settings.mode == "mixed":
            mode = torch.multinomial(self.probabilities, n, replacement=True)
            vx = self.vx_low[mode] + torch.rand(n, device=device) * (self.vx_high - self.vx_low)[mode]
            yaw = (.1 + .6 * torch.rand(n, device=device)) * ((mode == LEFT).int() - (mode == RIGHT).int())
            velocity = torch.stack((vx, torch.zeros_like(vx), yaw), -1)
            low, high = height.settings.range_m
            target = torch.where(mode == HEIGHT, low + (high-low) * torch.rand(n, device=device),
                                 torch.where(mode == HOLD, height.target[ids], NOMINAL_HEIGHT))
        else:
            velocity = torch.zeros_like(state.student_target_command[ids])
            if state.settings.mode == "fixed":
                velocity[:] = (state.fixed_commands[ids] if state.fixed_commands is not None
                               else velocity.new_tensor(state.settings.fixed_command))
            vx, vy, yaw = velocity.unbind(-1)
            if vy.ne(0).any():
                raise ValueError("Decoupled Student commands require vy=0")
            mode = torch.full_like(self.mode[ids], HOLD)
            mode[vx < 0] = BACKWARD
            mode[vx > 0] = SLOW
            mode[vx >= .4] = FORWARD
            mode[yaw > 0] = LEFT
            mode[yaw < 0] = RIGHT
            target = torch.where(mode == HOLD, height.target[ids], NOMINAL_HEIGHT)
            if height.fixed_heights is not None or height.settings.fixed_height is not None:
                target[:] = (height.fixed_heights[ids] if height.fixed_heights is not None
                             else height.settings.fixed_height)
                target = torch.where((target - NOMINAL_HEIGHT).abs() <= 1e-7, NOMINAL_HEIGHT, target)
                mode[mode == HOLD] = HEIGHT
            moving = velocity.ne(0).any(-1)
            valid_speed = ((vx >= -.6) & (vx <= -.1)) | ((vx >= .1) & (vx <= 1.2))
            valid_turn = (vx >= .4) & (vx <= 1.) & (yaw.abs() >= .1) & (yaw.abs() <= .7)
            mode[moving & ((target != NOMINAL_HEIGHT) | ~torch.where(yaw == 0, valid_speed, valid_turn))] = OOD
        self.mode[ids] = mode
        state.student_target_command[ids] = velocity
        height.target[ids] = target
        self.dwell[ids] = 4 + 2 * torch.rand(n, device=device)
        self.transition_time[ids] = 0
        # At handoff applied height is the measured pelvis height, which may
        # be outside the training target range. Budget all three ordered ramps.
        applied = state.student_applied_command[ids]
        height_delta = (target - height.applied[ids]).abs()
        start_velocity = torch.where(height_delta[:, None] > 0, 0., applied)
        brake = ((applied - start_velocity).abs() / self.velocity_step).amax(-1).ceil()
        adjust = (height_delta / (height.settings.rate_m_s * state.dt)).ceil()
        accelerate = ((velocity - start_velocity).abs() / self.velocity_step).amax(-1).ceil()
        # Three ticks cover the initial handoff tick and floating-point rounding.
        limit = ((brake + adjust + accelerate + 3) * state.dt).clamp_min(8.)
        self.transition_limit_s[ids] = torch.where(torch.isfinite(limit), limit, 8.)

    def advance(self, switched, student, done, pelvis):
        state, height = self.state, self.height
        height.applied[switched] = pelvis[switched]
        low, high = height.settings.range_m
        height.target[switched] = pelvis[switched].clamp(low, high)
        active = ((student | switched) & ~done &
                  (state.student_time + 1e-7 >= state.settings.student_initial_stand_duration_s))
        settled_before = ((state.student_applied_command == state.student_target_command).all(-1)
                          & (height.applied == height.target))
        self.dwell[active & student & settled_before] -= state.dt
        due = (active & (self.dwell <= 0)).nonzero().flatten()
        if len(due):
            self._select(due)
        # Finish braking before changing height, finish height ramp before accelerating.
        v, target = state.student_applied_command, state.student_target_command
        height_change = height.applied != height.target
        moving = v.ne(0).any(-1)
        adjust = height_change & ~moving
        v_goal = torch.where(height_change[:, None], 0., target)
        delta = (v_goal - v).clamp(-self.velocity_step, self.velocity_step)
        v[active] += delta[active]
        h_step = height.settings.rate_m_s * state.dt
        adjust &= active & ~switched
        height.applied[adjust] += (height.target - height.applied).clamp(-h_step, h_step)[adjust]
        reached = (v == target).all(-1) & (height.applied == height.target)
        mode = self.mode.clone()
        mode[~reached & ~height_change] = RAMP
        mode[(height_change | target.eq(0).all(-1)) & moving & ~reached] = BRAKE
        mode[height_change & ~moving & (self.mode >= FORWARD)] = RESTORE
        self.executed_mode[active] = mode[active]
        self.transition_time = torch.where(active & ~reached, self.transition_time + state.dt, 0.)
        self.timeout = self.transition_time > self.transition_limit_s
        if self.timeout.any():
            ids = self.timeout.nonzero().flatten()
            raise RuntimeError("Student transition timeout: env={}, mode={}, elapsed_s={}, limit_s={}, "
                               "velocity={}, target_velocity={}, height={}, target_height={}".format(
                ids.tolist(), self.mode[ids].tolist(), self.transition_time[ids].tolist(),
                self.transition_limit_s[ids].tolist(), v[ids].tolist(), target[ids].tolist(),
                height.applied[ids].tolist(), height.target[ids].tolist()))
