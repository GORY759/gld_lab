# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""On-policy runner for GLD locomotion training."""

import os
import statistics
import sys
import time
from collections import deque
from datetime import timedelta

import torch
from torch.utils.tensorboard import SummaryWriter

from gld_lab.algorithms.actor_critic import ActorCriticMLP
from gld_lab.algorithms.algorithms import PPO


def _console_write(msg: str) -> None:
    """Write to the *real* stdout so Isaac Sim's carb logger can't swallow it."""
    sys.__stdout__.write(msg + "\n")
    sys.__stdout__.flush()


def _short_episode_key(key: str) -> str:
    """Map Isaac Lab's slashed group names to the reference's flat prefixes."""
    if "/" not in key:
        return key
    head, tail = key.split("/", 1)
    head_lower = head.lower()
    if "reward" in head_lower:
        return f"rew_{tail}"
    if "termination" in head_lower:
        return f"term_{tail}"
    if "metric" in head_lower:
        return f"metric_{tail}"
    return key.replace("/", "_")


def _episode_tag(key: str) -> str:
    """Keep simulator metrics in their own TensorBoard folder."""
    if key.split("/", 1)[0].lower() == "metrics":
        return key
    return f"Episode/{key}"


class OnPolicyRunner:
    """Collect rollouts and update the configured PPO policy."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        self.cfg = train_cfg["runner"]
        self.device = device
        self.env = env

        actor_critic = ActorCriticMLP(
            num_prop=self.env.policy_obs_shape[-1],
            num_critic_obs=self.env.critic_obs_shape[-1],
            num_actions=self.env.num_actions,
            **train_cfg["policy"],
        ).to(self.device)

        self.alg = PPO(actor_critic, device=self.device, **train_cfg["algorithm"])

        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]

        self.alg.init_storage(
            num_envs=self.env.num_envs,
            num_transitions_per_env=self.num_steps_per_env,
            actor_obs_shape=list(self.env.policy_obs_shape),
            critic_obs_shape=list(self.env.critic_obs_shape),
            action_shape=[self.env.num_actions],
        )

        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0

        self.env.reset()

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        """Record training metrics to TensorBoard for the duration of the run."""
        if self.log_dir is not None:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        try:
            self._learn(num_learning_iterations, init_at_random_ep_len)
        finally:
            if self.writer is not None:
                self.writer.close()
                self.writer = None

    def _learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf,
                high=int(self.env.max_episode_length),
            )

        obs = self.env.get_observations()
        critic_obs = self.env.get_privileged_observations()
        obs, critic_obs = obs.to(self.device), critic_obs.to(self.device)

        self.alg.actor_critic.train()

        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        tot_iter = self.current_learning_iteration + num_learning_iterations

        for it in range(self.current_learning_iteration, tot_iter):
            start = time.time()
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    actions = self.alg.act(obs, critic_obs)
                    obs, critic_obs, rewards, dones, infos = self.env.step(actions)
                    obs = obs.to(self.device)
                    critic_obs = critic_obs.to(self.device)
                    rewards = rewards.to(self.device)
                    dones = dones.to(self.device)
                    self.alg.process_env_step(rewards, dones, infos)

                    if self.log_dir is not None:
                        if "episode" in infos:
                            ep_infos.append(infos["episode"])
                        elif "log" in infos:
                            ep_infos.append(infos["log"])
                        cur_reward_sum += rewards
                        cur_episode_length += 1
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0

            stop = time.time()
            collection_time = stop - start
            start = stop

            self.alg.compute_returns(critic_obs)
            loss_dict = self.alg.update()

            stop = time.time()
            learn_time = stop - start

            if self.log_dir is not None:
                self.log(locals())
            self.current_learning_iteration = it + 1
            if it % self.save_interval == 0 and self.log_dir is not None:
                self.save(os.path.join(self.log_dir, f"model_{it}.pt"))
            ep_infos.clear()

        self.current_learning_iteration = tot_iter
        if self.log_dir is not None:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def log(self, locs, width=80, pad=35):
        samples = self.num_steps_per_env * self.env.num_envs
        self.tot_timesteps += samples
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        ep_string = ""
        if locs["ep_infos"]:
            for key in locs["ep_infos"][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs["ep_infos"]:
                    if key not in ep_info:
                        continue
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                self.writer.add_scalar(_episode_tag(key), value, locs["it"])
                ep_string += f"""{f'Mean episode {_short_episode_key(key)}:':>{pad}} {value:.4f}\n"""

        loss_dict = locs["loss_dict"]
        mean_std = self.alg.actor_critic.action_noise_std.mean()
        fps = int(samples / iteration_time)

        step_reward = self.alg.storage.rewards.mean().item()

        for key, value in loss_dict.items():
            self.writer.add_scalar(f"Loss/{key}", value, locs["it"])
        self.writer.add_scalar("Policy/mean_noise_std", mean_std.item(), locs["it"])
        self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.writer.add_scalar("Perf/collection_time", locs["collection_time"], locs["it"])
        self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])
        self.writer.add_scalar("Train/step_reward_mean", step_reward, locs["it"])

        if len(locs["rewbuffer"]) > 0:
            self.writer.add_scalar("Train/mean_reward", statistics.mean(locs["rewbuffer"]), locs["it"])
            self.writer.add_scalar("Train/mean_episode_length", statistics.mean(locs["lenbuffer"]), locs["it"])

        header = f' \033[1m Learning iteration {locs["it"]}/{locs["tot_iter"]} \033[0m '
        timing = f"collection: {locs['collection_time']:.3f}s, learning: {locs['learn_time']:.3f}s"
        computation_line = f"{fps:.0f} steps/s ({timing})"
        log_string = (
            f"""{'#' * width}\n"""
            f"""{header.center(width, ' ')}\n\n"""
            f"""{'Computation:':>{pad}} {computation_line}\n"""
        )
        for key, value in loss_dict.items():
            log_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""
        log_string += f"""{'Step reward (mean):':>{pad}} {step_reward:.4f}\n"""
        log_string += f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""

        if len(locs["rewbuffer"]) > 0:
            log_string += f"""{'Episode reward (mean):':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"""
            log_string += f"""{'Episode length (mean):':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"""
        log_string += ep_string
        _start = locs["tot_iter"] - locs["num_learning_iterations"]
        iters_done = locs["it"] - _start + 1
        iters_remaining = max(locs["tot_iter"] - locs["it"] - 1, 0)
        eta_seconds = self.tot_time / max(iters_done, 1) * iters_remaining

        log_string += (
            f"""{'-' * width}\n"""
            f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
            f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
            f"""{'Total time:':>{pad}} {self.tot_time:.2f}s\n"""
            f"""{'ETA:':>{pad}} {timedelta(seconds=round(eta_seconds))}\n"""
        )
        _console_write(log_string)

    def save(self, path, infos=None):
        state = {
            "model_state_dict": self.alg.actor_critic.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iter": self.current_learning_iteration,
            "infos": infos,
        }
        temporary_path = f"{path}.tmp-{os.getpid()}"
        try:
            torch.save(state, temporary_path)
            os.replace(temporary_path, path)
        except Exception as error:
            if os.path.exists(temporary_path):
                os.remove(temporary_path)
            stat = os.statvfs(os.path.dirname(path))
            free_gib = stat.f_bavail * stat.f_frsize / 1024**3
            raise RuntimeError(
                f"Failed to save checkpoint '{path}' (filesystem free space: {free_gib:.2f} GiB). "
                "Delete old runs/checkpoints or move the log directory to a larger filesystem."
            ) from error

    def load(self, path, load_optimizer=True):
        loaded_dict = torch.load(path, map_location=self.device)
        self.alg.actor_critic.load_state_dict(loaded_dict["model_state_dict"])
        if load_optimizer:
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
        if "iter" in loaded_dict:
            self.current_learning_iteration = loaded_dict["iter"]
        return loaded_dict.get("infos")

    def get_inference_policy(self, device=None):
        self.alg.actor_critic.eval()
        if device is not None:
            self.alg.actor_critic.to(device)
        return self.alg.actor_critic.act_inference
