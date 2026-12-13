"""lock-step eval of camera-only student (SegNet + student), real rules (no early stop on crash)."""
import sys, os, argparse, multiprocessing as mp
sys.dont_write_bytecode = True
sys.path.insert(0, 'rl'); sys.path.insert(0, 'assignment3')
import numpy as np

def run(job):
    path, seeds, gsig, gveh, gst = job
    import torch; torch.set_num_threads(1)
    from teacher_env import TeacherEnv
    from rlpkg.segnet import SegModel
    from rlpkg.student import StudentPolicy
    from rlpkg.guard import Guard
    guard = Guard(signal=gsig, vehicle=gveh, arc=bool(int(os.environ.get('GARC', '1'))), corridor=float(os.environ.get('GCOR', '1.75')))
    from rlpkg.guard import SteerGuard
    sg = SteerGuard() if gst else None
    seg = SegModel('assignment3/models/segnet.pt', device='cuda', warmup=3)
    from rlpkg.student import EnsemblePolicy
    pol = EnsemblePolicy(path.split(','), 'cuda') if ',' in path else StudentPolicy(path, 'cuda')
    env = TeacherEnv(repeat=1, render_camera=True, max_time=150.0)
    out = []
    for seed in seeds:
        env.reset(seed); pol.reset(); guard.reset(); sg and sg.reset(); e = env.env; m = e.metrics
        DELAY = int(os.environ.get('DELAY', '0')); q = [[0.0, 0.0]] * DELAY
        while not (m.finished or m.aborted or e.step_count >= e.max_steps - 1):
            vs = e.vehicle_state()
            mm = seg.predict(e.camera_image())
            st, sp = pol.act(mm, vs['speed_kmh'], vs['steering_deg'])
            BOOST = float(os.environ.get('ACC_BOOST', '0'))
            if BOOST > 0 and abs(st) < float(os.environ.get('BOOST_STEER', '6')) and abs(vs['steering_deg']) < float(os.environ.get('BOOST_STEER', '6')) and sp > vs['speed_kmh'] + 3:
                sp = max(sp, min(100.0, vs['speed_kmh'] + BOOST))
            sp = sp * float(os.environ.get('SP_MUL', '1')) + float(os.environ.get('SP_ADD', '0'))
            if sg is not None:
                st, sp, _ = guard.command(sg, mm, vs['speed_kmh'], vs['steering_deg'], st, sp)
            else:
                sp = min(sp, guard.cap(mm, vs['speed_kmh'], vs['steering_deg'])[0])
            q.append([float(np.clip(st, -30, 30)), float(np.clip(sp, 0, 100))])
            e.step(q.pop(0))
        r = m.result()
        out.append((seed, r['lap_time'], r['collision_count'], r['traffic_violations'], round(r['lane_reward'], 1), r['termination_reason'], round(r['progress'], 1), e.scenario['weather']))
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('ck'); ap.add_argument('--n', type=int, default=16); ap.add_argument('--w', type=int, default=4); ap.add_argument('--base', type=int, default=6000000); ap.add_argument('--gsig', type=int, default=0); ap.add_argument('--gveh', type=int, default=0); ap.add_argument('--gst', type=int, default=0)
    a = ap.parse_args()
    seeds = [a.base + i for i in range(a.n)]
    jobs = [(a.ck, seeds[i::a.w], bool(a.gsig), bool(a.gveh), bool(a.gst)) for i in range(a.w)]
    with mp.get_context('spawn').Pool(a.w) as p:
        res = sorted(x for r in p.map(run, jobs) for x in r)
    for r in res: print(*r)
    fin = [r for r in res if r[1]]
    clean = [r for r in fin if r[2] == 0 and r[3] == 0 and r[4] >= 99.99]
    print(f'finished {len(fin)}/{len(res)} clean {len(clean)} mean lap {np.mean([r[1] for r in fin]) if fin else 0:.2f} '
          f'clean lap {np.mean([r[1] for r in clean]) if clean else 0:.2f} best clean {min([r[1] for r in clean]) if clean else 0:.2f} '
          f'coll {sum(r[2] for r in res)} red {sum(r[3] for r in res)} lane {np.mean([r[4] for r in res]):.1f}')
