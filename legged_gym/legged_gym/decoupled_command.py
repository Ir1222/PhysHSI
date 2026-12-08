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
    locomotion_height = NOMINAL_HEIGHT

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

    def enable_evaluation_sequence(self, command_aware=False):
        self.sequence_programs = None
        if command_aware:
            # Each environment repeats one first-episode scenario. Rows contain
            # mode, vx, yaw and static height. Use the production rate limiters.
            low, high = self.height.settings.range_m
            fwd=(FORWARD,.6,0,0)
            left=(LEFT,.6,.3,0)
            right=(RIGHT,.6,-.3,0)
            programs = [[fwd,(HOLD,0,0,0),(HEIGHT,0,0,low),(HEIGHT,0,0,(low+high)/2),fwd],
                        [fwd,left,right], [fwd,right,left],
                        [fwd,(HEIGHT,0,0,low),(HEIGHT,0,0,(low+high)/2),fwd]]
            lengths=self.mode.new_tensor([len(p) for p in programs])
            self.sequence_end=lengths[torch.arange(len(self.mode),device=self.mode.device)%len(programs)]-1
            self.sequence_programs=self.dwell.new_tensor([p+[p[-1]]*(5-len(p)) for p in programs])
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
        if self.sequence_stage is not None and self.sequence_programs is not None:
            stage = torch.minimum(self.sequence_stage[ids] + 1, self.sequence_end[ids])
            self.sequence_stage[ids] = stage
            row = self.sequence_programs[ids % len(self.sequence_programs),stage]
            mode, target = row[:,0].long(), row[:,3]
            velocity = torch.stack((row[:,1], torch.zeros_like(target), row[:,2]), -1)
            target = torch.where(mode == HOLD, height.target[ids], target)
        elif self.sequence_stage is not None:
            # Stop and lower between two forward segments. Use the same
            # rate limiters and settle/dwell logic as mixed training.
            stage = (self.sequence_stage[ids] + 1).clamp(max=2)
            self.sequence_stage[ids] = stage
            lower = stage == 1
            mode = torch.where(lower, HEIGHT, FORWARD)
            velocity = torch.zeros_like(state.student_target_command[ids])
            velocity[:, 0] = torch.where(lower, 0., .6)
            target = torch.where(lower, height.settings.range_m[0], self.locomotion_height)
        elif state.settings.mode == "mixed":
            mode = torch.multinomial(self.probabilities, n, replacement=True)
            vx = self.vx_low[mode] + torch.rand(n, device=device) * (self.vx_high - self.vx_low)[mode]
            yaw = (.1 + .6 * torch.rand(n, device=device)) * ((mode == LEFT).int() - (mode == RIGHT).int())
            velocity = torch.stack((vx, torch.zeros_like(vx), yaw), -1)
            low, high = height.settings.range_m
            target = torch.where(mode == HEIGHT, low + (high-low) * torch.rand(n, device=device),
                                 torch.where(mode == HOLD, height.target[ids], self.locomotion_height))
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
            moving = velocity.ne(0).any(-1)
            target = torch.where(moving, self.locomotion_height, height.target[ids])
            if height.fixed_heights is not None or height.settings.fixed_height is not None:
                target[:] = (height.fixed_heights[ids] if height.fixed_heights is not None
                             else height.settings.fixed_height)
                target = torch.where((target - NOMINAL_HEIGHT).abs() <= 1e-7, NOMINAL_HEIGHT, target)
                mode[mode == HOLD] = HEIGHT
                if self.locomotion_height == 0.:
                    target[moving] = 0.
            valid_speed = ((vx >= -.6) & (vx <= -.1)) | ((vx >= .1) & (vx <= 1.2))
            valid_turn = (vx >= .4) & (vx <= 1.) & (yaw.abs() >= .1) & (yaw.abs() <= .7)
            mode[moving & ((target != self.locomotion_height) | ~torch.where(yaw == 0, valid_speed, valid_turn))] = OOD
        self.mode[ids] = mode
        state.student_target_command[ids] = velocity
        height.target[ids] = target
        self.dwell[ids] = 4 + 2 * torch.rand(n, device=device)
        self.transition_time[ids] = 0
        self._budget_transition(ids, velocity, target)

    def _budget_transition(self, ids, velocity, target):
        state, height = self.state, self.height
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
        reached, mode = self._apply(active, switched, pelvis)
        self.executed_mode[active] = mode[active]
        self.transition_time = torch.where(active & ~reached, self.transition_time + state.dt, 0.)
        self.timeout = self.transition_time > self.transition_limit_s
        if self.timeout.any():
            ids = self.timeout.nonzero().flatten()
            raise RuntimeError("Student transition timeout: env={}, mode={}, elapsed_s={}, limit_s={}, "
                               "velocity={}, target_velocity={}, height={}, target_height={}".format(
                ids.tolist(), self.mode[ids].tolist(), self.transition_time[ids].tolist(),
                self.transition_limit_s[ids].tolist(), state.student_applied_command[ids].tolist(),
                state.student_target_command[ids].tolist(), height.applied[ids].tolist(), height.target[ids].tolist()))

    def _apply(self, active, switched, pelvis):
        state, height = self.state, self.height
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
        return reached, mode


class StationaryHeightCommandScheduler(StudentCommandScheduler):
    """Zero in the appended observation means height control is inactive."""
    locomotion_height = 0.

    def _budget_transition(self, ids, velocity, target):
        state, height = self.state, self.height
        velocity_ticks = ((velocity - state.student_applied_command[ids]).abs() / self.velocity_step).amax(-1).ceil()
        # After braking, budget the height ramp from the pelvis measured at the stop.
        known = (target > 0) & (height.applied[ids] > 0)
        height_ticks = ((target - height.applied[ids]).abs() / (height.settings.rate_m_s * state.dt)).ceil()
        limit = ((velocity_ticks + torch.where(known, height_ticks, 0.) + 3) * state.dt).clamp_min(8.)
        self.transition_limit_s[ids] = torch.where(torch.isfinite(limit), limit, 8.)

    def _apply(self, active, switched, pelvis):
        state, height = self.state, self.height
        v, target = state.student_applied_command, state.student_target_command
        v[active] += (target - v).clamp(-self.velocity_step, self.velocity_step)[active]
        at_velocity = (v == target).all(-1)
        stationary = (self.mode == HOLD) | (self.mode == HEIGHT)
        enabled = stationary & at_velocity
        height.applied[active & ~enabled] = 0.
        anchor = active & enabled & (height.applied == 0)
        height.applied[anchor] = pelvis[anchor]
        hold = anchor & (self.mode == HOLD)
        height.target[hold] = pelvis[hold].clamp(*height.settings.range_m)
        step = height.settings.rate_m_s * state.dt
        remaining_ticks = ((height.target - height.applied).abs() / step).ceil()
        limit = (self.transition_time + (remaining_ticks + 3) * state.dt).clamp_min(8.)
        self.transition_limit_s[anchor] = torch.where(torch.isfinite(limit), limit, 8.)[anchor]
        adjust = active & enabled & ~anchor & ~switched
        height.applied[adjust] += (height.target - height.applied).clamp(-step, step)[adjust]
        mode = torch.where(at_velocity, self.mode, torch.where(stationary, BRAKE, RAMP))
        return at_velocity & (~stationary | (height.applied == height.target)), mode
