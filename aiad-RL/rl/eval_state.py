"""greedy evaluation of the state policy on random maps. python rl/eval_state.py runs/s2/last.pt [temperature 0=greedy]"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if __name__ == '__main__':
    from state_rl import *
    net = StatePolicy().cuda(); net.load_state_dict(torch.load(sys.argv[1], weights_only=True)['model'])
    V = VecRGB(6, 24, guard=3, blind=True, seed0=77); E = []; from collections import Counter
    for t in range(3200):
        with torch.no_grad(): V.v['act'][:] = decode(net.logits(obs_of(V))).cpu().numpy()
        V.send(); V.recv(); E += V.episodes()
    first = {}
    E = E[:288]
    print(sys.argv[1], ep_summary(E), Counter(x[5] for x in E), 'med', np.median([x[1] for x in E if x[1]])); V.close()
