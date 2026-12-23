"""Contact-force trace of one policy from four back poses of the test set (P3.7 check).

    ./run.sh scripts/trace_contacts.py

Prints, per control step, the contact force on the base and on the front-left hip and the base
height.  Written to explain why the peak trunk force is 0 in most test episodes: the policies lift
the base off the ground within the first control step and roll on the hips, which the trunk-impact
penalty (base and head only) does not cover.
"""
import argparse, numpy as np, warp as wp
wp.config.enable_backward = False
from isaaclab.app import add_launcher_args, launch_simulation
import getup  # noqa
ap = argparse.ArgumentParser(); add_launcher_args(ap); args = ap.parse_args()
from isaaclab_tasks.utils import resolve_task_config
cfg, _ = resolve_task_config("Getup-Go2-Eval", None, overrides=[]); cfg.scene.num_envs = 4
with launch_simulation(cfg, args):
    import gymnasium as gym, torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg
    from getup.agent_cfg import GetupPrivPPORunnerCfg
    genv = gym.make("Getup-Go2-Eval", cfg=cfg); env = genv.unwrapped
    w = RslRlVecEnvWrapper(genv, clip_actions=6.0)
    r = create_rsl_rl_runner(w, handle_deprecated_rsl_rl_cfg(GetupPrivPPORunnerCfg(), check_rsl_rl_version()))
    r.load("results/policies/priv_seed0/model_2499.pt"); pol = r.get_inference_policy(device=env.device)
    rob, sens = env.scene["robot"], env.scene["contact_forces"]
    P = np.load("configs/fallen_poses_test.npz"); ids = [0, 2, 4, 6]
    env.reset(); t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=env.device)
    pos = env.scene.env_origins.clone(); pos[:, 2] += t(P["height"][ids]) + 0.005
    rob.write_root_pose_to_sim_index(root_pose=torch.cat([pos, t(P["quat"][ids])], 1))
    rob.write_root_velocity_to_sim_index(root_velocity=torch.zeros(4, 6, device=env.device))
    rob.write_joint_position_to_sim_index(position=t(P["joint_pos"][ids]))
    rob.write_joint_velocity_to_sim_index(velocity=torch.zeros(4, 12, device=env.device))
    env.action_manager.reset(); env.obs_buf = env.observation_manager.compute(); obs = w.get_observations()
    with torch.inference_mode():
        for k in range(40):
            obs, _, _, _ = w.step(pol(obs))
            if k < 12 or k % 5 == 0:
                f = sens.data.net_forces_w.torch[:, 0].norm(dim=-1).cpu().numpy()
                fh = sens.data.net_forces_w.torch[:, 1].norm(dim=-1).cpu().numpy()
                z = (rob.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]).cpu().numpy()
                print(f"step {k:2d} base F {np.round(f,1)}  FL_hip F {np.round(fh,1)}  z {np.round(z,3)}")
