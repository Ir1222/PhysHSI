"""Post-physics metrics indexed by the Student command that owned the action."""
import math

import torch
from legged_gym.decoupled_command import MODE_NAMES


class CommandModeMetrics:
    def __init__(self):
        self.sums = None

    def add(self, diag, owned, valid, score, raw, bonus):
        command = diag["executed_command"]
        measured = diag["student/measured_velocity_yaw"]
        yaw = command[:, 2]
        response = diag["student/measured_yaw_rate_world"]
        yaw_mse = (response - yaw).square()
        reasons = diag["student/termination_reason"]
        ended = diag["robot_reset"]
        ones = torch.ones_like(yaw)
        metrics = {
            "steps": ones, "amp_valid_steps": valid, "terminations": ended,
            "vx_rmse": (command[:, 0] - measured[:, 0]).square(),
            "vy_rmse": (command[:, 1] - measured[:, 1]).square(),
            "yaw_rmse": yaw_mse,
            "pelvis_height_rmse": (diag["pelvis_ground_height"] - diag["executed_height"]).square(),
            "amp_score": score * valid, "amp_raw": raw * valid, "amp_bonus": bonus, "bilateral_contact": diag["student/bilateral_contact"],
        }
        denominators = {"amp_raw": "amp_valid_steps", "amp_score": "amp_valid_steps"}
        if "amp_pool" in diag:
            from legged_gym.command_aware import POOLS
            estimate = diag["estimated_pelvis_height"] - diag["pelvis_ground_height"]
            metrics.update(invalid_amp_ratio=~valid, mean_vx=measured[:,0], mean_vy=measured[:,1],
                           signed_yaw=response, signed_yaw_error=response-yaw, height_active_ratio=diag["height_command_active"],
                           height_estimation_rmse=estimate.square(), mean_height_estimation_error=estimate,
                           measured_height=diag["pelvis_ground_height"], estimated_height=diag["estimated_pelvis_height"],
                           applied_height=diag["executed_height"], target_height=diag["target_height"],
                           soft_grasp=diag["student_reward_raw/carry_soft_grasp"],
                           yaw_huber=diag["student_reward_raw/carry_yaw_error"])
            for k in ("q_linear","q_yaw","q_height","amp_gate"):
                metrics[k] = diag[k]
            for i,axis in enumerate(("vx","vy","yaw")):
                metrics["target_"+axis]=diag["target_command"][:,i]
                metrics["applied_"+axis]=command[:,i]
            metrics["behavior_STATIC"] = (diag["amp_pool"]>=0)&(diag["amp_pool"]<3)
            for i,name in enumerate(POOLS):
                metrics["condition_"+name] = diag["amp_pool"] == i
            metrics["condition_unsupported"] = diag["amp_pool"] < 0
            for k in diag:
                if k.startswith("student_reward_weighted/"):
                    metrics[k]=diag[k]
            if "expert_score" in diag:
                metrics["expert_score"] = diag["expert_score"] * valid
                denominators["expert_score"] = "amp_valid_steps"
        if "height_command_active" in diag:
            active = diag["height_command_active"]
            metrics["height_tracking_steps"] = active
            metrics["pelvis_height_rmse"] *= active
            denominators["pelvis_height_rmse"] = "height_tracking_steps"
        for name, mask in (("zero", yaw == 0), ("positive", yaw > 0), ("negative", yaw < 0)):
            prefix = "yaw_" + name
            count = prefix + "_steps"
            metrics[count] = mask
            for suffix, value in (("_rmse", yaw_mse), ("_response", response), ("_command", yaw)):
                metrics[prefix + suffix] = value * mask
                denominators[prefix + suffix] = count
        for i, side in enumerate(("left", "right")):
            metrics[side + "_grasp_error_m"] = diag["grasp_error"][:, i]
            metrics[side + "_wrong_side_fraction"] = diag["wrong_side"][:, i]
        for bit, name in enumerate(("drop", "separation", "grasp_loss", "tilt", "physical", "timeout")):
            metrics["termination_" + name] = ended & reasons.bitwise_and(1 << bit).ne(0)
        values = torch.stack(list(metrics.values()), dim=-1).double()
        if self.sums is None:
            self.names, self.denominators = list(metrics), denominators
            self.sums = values.new_zeros(len(MODE_NAMES), len(metrics))
        self.sums.index_add_(0, diag["command_mode"], values * owned[:, None])

    def finish(self):
        result = {}
        if self.sums is not None:
            for mode, row in zip(MODE_NAMES, self.sums.cpu().tolist()):
                values = dict(zip(self.names, row))
                if not values["steps"]:
                    continue
                report = {}
                for name, total in values.items():
                    if name.endswith("steps") or name.startswith("termination"):
                        report[name] = int(total)
                        continue
                    count = values[self.denominators.get(name, "steps")]
                    mean = total / count if count else None
                    report[name] = math.sqrt(mean) if count and name.endswith("_rmse") else mean
                result[mode] = report
        self.sums = None
        return result
