"""Can random flailing move the robot out of a given test pose?  (diagnostic)"""
import argparse, sys
import warp as wp
wp.config.enable_backward = False
from isaaclab.app import add_launcher_args, launch_simulation
import numpy as np
import getup  # noqa
ap = argparse.ArgumentParser(); ap.add_argument("--pose_ids", type=int, nargs="+"); add_launcher_args(ap); args = ap.parse_args()
from isaaclab_tasks.utils import resolve_task_config
cfg, _ = resolve_task_config("Getup-Go2-Eval", None, overrides=[]); cfg.scene.num_envs = 256
with launch_simulation(cfg, args):
    import gymnasium as gym, torch
    env = gym.make("Getup-Go2-Eval", cfg=cfg).unwrapped
    rob = env.scene["robot"]; d = np.load("configs/fallen_poses_test.npz")
    for pid in args.pose_ids:
        env.reset(); N = env.num_envs; dev = env.device
        t = lambda a: torch.as_tensor(np.repeat(np.asarray(a)[None], N, 0), dtype=torch.float32, device=dev)
        pos = env.scene.env_origins.clone(); pos[:, 2] += float(d["height"][pid]) + 0.005
        rob.write_root_pose_to_sim_index(root_pose=torch.cat([pos, t(d["quat"][pid])], 1))
        rob.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=dev))
        rob.write_joint_position_to_sim_index(position=t(d["joint_pos"][pid]))
        rob.write_joint_velocity_to_sim_index(velocity=torch.zeros(N, 12, device=dev))
        g0 = rob.data.projected_gravity_b.torch[:, 2].clone()
        gmin = g0.clone(); hmax = torch.zeros(N, device=dev); act = torch.zeros(N, 12, device=dev)
        jmove = torch.zeros(N, device=dev); q0 = rob.data.joint_pos.torch.clone()
        with torch.inference_mode():
            for k in range(150):
                if k % 10 == 0: act = (torch.rand_like(act) * 2 - 1) * 6
                env.step(act)
                gmin = torch.minimum(gmin, rob.data.projected_gravity_b.torch[:, 2])
                hmax = torch.maximum(hmax, rob.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2])
                jmove = torch.maximum(jmove, (rob.data.joint_pos.torch - q0).abs().max(1).values)
        print(f"pose {pid} ({d['category'][pid]}): g_z start {g0[0]:.2f}; best g_z reached median {gmin.median():.2f} min {gmin.min():.2f}; "
              f"max height median {hmax.median():.3f} max {hmax.max():.3f}; max joint excursion median {jmove.median():.2f} rad", flush=True)
