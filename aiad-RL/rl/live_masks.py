"""Live physics preview with approximate masks. No RGB camera or SegNet."""
from bench_masks import render, pygame, np, root, road_markings, FinalDrivingEnv
from rlpkg.guard import Guard, SteerGuard
from rlpkg.student import StudentPolicy
import argparse
import torch
import subprocess
import sys

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed', type=int)
    parser.add_argument('--video')
    parser.add_argument('--ffmpeg', default='ffmpeg')
    args = parser.parse_args()
    torch.set_num_threads(1)
    pygame.display.init()
    pygame.font.init()
    screen = pygame.display.set_mode((1200, 500))
    pygame.display.set_caption('Assignment 3 | DAgger | Physics + projected masks')
    font = pygame.font.SysFont('Consolas', 21)
    clock = pygame.time.Clock()
    surface = pygame.Surface((320,180),depth=8)
    palette = np.array([[100,130,170],[48,115,85],[63,70,85],[234,233,232],
        [250,194,65],[210,210,204],[81,184,250],[245,57,65],[30,250,124],[80,80,80]],np.uint8)
    model = StudentPolicy(root/'models/student.pt','cpu')
    guard, shield = Guard(), SteerGuard()
    video = None
    if args.video:
        video = subprocess.Popen([args.ffmpeg,'-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
            '-s','1200x500','-r','25','-i','-','-c:v','libx264','-threads','2','-preset','veryfast',
            '-pix_fmt','yuv420p','-movflags','+faststart',args.video],stdin=subprocess.PIPE)
    try:
        with FinalDrivingEnv(render_camera=False) as env:
            env.reset(seed=args.seed)
            env.lines=np.asarray(road_markings(env.track,env.half_width))
            while True:
                for event in pygame.event.get():
                    if event.type==pygame.QUIT or (event.type==pygame.KEYDOWN and event.key==pygame.K_ESCAPE):
                        return
                m=render(env,surface)
                state=env.vehicle_state()
                v,a=state['speed_kmh'],state['steering_deg']
                st,sp,action=guard.command(shield,m,v,a,*model.act(m,v,a))
                _,_,done,timeout,r=env.step([st,sp])
                if env.step_count%2==0 or done or timeout:
                    screen.fill((12,21,36))
                    top=pygame.surfarray.make_surface(env.render().swapaxes(0,1))
                    mask=pygame.surfarray.make_surface(palette[m].swapaxes(0,1))
                    screen.blit(pygame.transform.scale(top,(600,400)),(0,40))
                    screen.blit(pygame.transform.scale(mask,(600,338)),(600,70))
                    for x,y,s in [(16,8,f"PHYSICS   /   Seed {args.seed}"),(615,8,'POLICY INPUT   /   Projected mask (no RGB)'),
                            (615,410,f"{v:5.1f} km/h    Steer {st:+5.1f}    {action or 'student'}"),
                            (15,457,f"{r['elapsed']:6.2f}s   Progress {r['progress']:5.1f}%   Lane {r['lane_reward']:5.1f}%   Collisions {r['collision_count']}   Red {r['traffic_violations']}   {r['termination_reason'] or ''}")]:
                        screen.blit(font.render(s,True,(200,231,255)),(x,y))
                    pygame.display.flip()
                    if video: video.stdin.write(pygame.image.tobytes(screen,'RGB'))
                if done or timeout:
                    print(r,flush=True)
                    break
                clock.tick(50)
    finally:
        pygame.quit()
        if video:
            video.stdin.close()
            if video.wait()!=0: raise RuntimeError('Recording failed')

if __name__=='__main__':
    main()
