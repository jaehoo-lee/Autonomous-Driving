"""speed while passing beside a vehicle that is not in our path: who slows us down?"""
import sys, os, multiprocessing as mp; sys.dont_write_bytecode = True
sys.path.insert(0, 'rl'); sys.path.insert(0, 'assignment3'); os.environ['RL_TL_STEPS'] = '8000'
import numpy as np

def run(job):
    ck, seeds = job
    import torch; torch.set_num_threads(1)
    from teacher_env import TeacherEnv
    from gtteacher import GTTeacher
    from rlpkg.segnet import SegModel
    from rlpkg.student import StudentPolicy
    from rlpkg.guard import Guard, SteerGuard
    seg = SegModel('assignment3/models/segnet.pt', device='cuda', warmup=3)
    pol = StudentPolicy(ck, 'cuda'); guard = Guard(); sg = SteerGuard()
    env = TeacherEnv(repeat=1, render_camera=True, max_time=150.0)
    rows = []
    for seed in seeds:
        env.reset(seed); pol.reset(); guard.reset(); sg.reset(); e = env.env; m = e.metrics
        T = GTTeacher(e)
        while not (m.finished or m.aborted or e.step_count >= e.max_steps - 1):
            t = e.step_count * 0.02
            vs = e.vehicle_state(); mm = seg.predict(e.camera_image())
            st_t, sp_t = T.command()
            st, sp0 = pol.act(mm, vs['speed_kmh'], vs['steering_deg'])
            c, why = guard.cap(mm, vs['speed_kmh'], vs['steering_deg'])
            st2, sp, sw = sg.filter_cmd(mm, vs['speed_kmh'], vs['steering_deg'], float(np.clip(st, -30, 30)), min(sp0, c))
            # classify: vehicle beside (not in our path) / vehicle ahead in path / free
            beside = ahead = False
            es, d = T.ctx.ego_s, T.d
            for tr in T.tracks_all:
                sr, sf, lo, hi = tr.now(t)
                gap = max(lo - (d + 1.38), (d - 1.38) - hi)
                if sf > es - 2.4 and sr < es + 8.0 and 0.2 < gap < 2.5:
                    beside = True
                if sr > es and sr < es + 25 and gap <= 0.2:
                    ahead = True
            cls = 'ahead' if ahead else ('beside' if beside else 'free')
            rows.append((cls, vs['speed_kmh'], sp0, c, sp, sp_t, why, sw))
            e.step([float(np.clip(st2, -30, 30)), float(np.clip(sp, 0, 100))])
    return rows

if __name__ == '__main__':
    ck, base, n, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), 14
    seeds = [base + i for i in range(n)]
    with mp.get_context('spawn').Pool(w) as p:
        rows = [r for rr in p.map(run, [(ck, seeds[i::w]) for i in range(w)]) for r in rr]
    for cls in ('free', 'beside', 'ahead'):
        R = [r for r in rows if r[0] == cls and r[1] > 20]
        if not R: continue
        a = np.array([r[1:6] for r in R], float)
        vcap = np.mean([r[6] == 'veh' for r in R]); scap = np.mean([r[7] in ('steer', 'block') for r in R])
        print(f'{cls:7s} n={len(R):6d} actual {a[:,0].mean():5.1f} student {a[:,1].mean():5.1f} guardcap<student {np.mean(a[:,2] < a[:,1]):.2f} '
              f'cmd {a[:,3].mean():5.1f} teacher {a[:,4].mean():5.1f} vehcap-active {vcap:.2f} steerguard-active {scap:.2f}')
