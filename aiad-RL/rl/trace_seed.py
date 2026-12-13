"""trace ensemble (v8) on one seed: student cmd, guard caps, teacher command."""
import sys, os; sys.dont_write_bytecode = True
sys.path.insert(0, 'rl'); sys.path.insert(0, 'assignment3'); os.environ['RL_TL_STEPS'] = '8000'
import numpy as np, glob
from teacher_env import TeacherEnv
from gtteacher import GTTeacher
from rlpkg.segnet import SegModel
from rlpkg.student import EnsemblePolicy
from rlpkg.guard import Guard, SteerGuard
seg = SegModel('assignment3/models/segnet.pt', device='cuda', warmup=3)
pol = EnsemblePolicy(sorted(glob.glob('assignment3/models/student_e*.pt')), 'cuda'); guard = Guard(); sg = SteerGuard()
env = TeacherEnv(repeat=1, render_camera=True, max_time=150.0)
seed, t0, t1 = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
env.reset(seed); pol.reset(); guard.reset(); sg.reset(); e = env.env; m = e.metrics
T = GTTeacher(e)
while not (m.finished or m.aborted or e.step_count >= e.max_steps - 1):
    t = e.step_count * 0.02
    vs = e.vehicle_state(); mm = seg.predict(e.camera_image())
    tst, tsp = T.command()
    st, sp0 = pol.act(mm, vs['speed_kmh'], vs['steering_deg'])
    c, why = guard.cap(mm, vs['speed_kmh'], vs['steering_deg'])
    st2, sp, sw = sg.filter_cmd(mm, vs['speed_kmh'], vs['steering_deg'], float(np.clip(st, -30, 30)), min(sp0, c))
    if t0 <= t <= t1 and e.step_count % 10 == 0:
        print(f't={t:.1f} v={vs["speed_kmh"]:.0f} d={T.d:+.2f} student=({st:+.0f},{sp0:.0f}) cap={c:.0f}{why} sg={sw} out=({st2:+.0f},{sp:.0f}) teacher=({tst:+.0f},{tsp:.0f}) {T.reason} on={int(e._on_road())}')
    e.step([float(np.clip(st2, -30, 30)), float(np.clip(sp, 0, 100))])
r = m.result(); print(seed, r['termination_reason'], r['lap_time'], r['collision_count'], round(r['lane_reward'], 1))
