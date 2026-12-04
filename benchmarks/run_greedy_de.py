"""Random-restart greedy + differential-evolution hard-case optimizer."""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from benchmarks.run_optimization import EXPORT_REFERENCE
from benchmarks.build_submission import save_candidate_progress
from src.evaluation.cases import CASE_ORDER, get_case, make_reference_problem
from src.evaluation.constraints import enforce_observation_bounds, is_inside_observation_bounds


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=CASE_ORDER, default='hard')
    p.add_argument('--seed', type=int, default=239817)
    p.add_argument('--batch-size', type=int, default=2048)
    p.add_argument('--stagnation-evaluations', type=int, default=2_000_000)
    p.add_argument('--checkpoint-every', type=int, default=10_000)
    p.add_argument('--target-score', type=float, default=-1.61)
    args = p.parse_args(argv)
    case = args.case; spec = get_case(case); rng = np.random.default_rng(args.seed)
    logdir = Path('results/logs'); logdir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    log = (logdir / f'{case}_greedy-de_{stamp}.log').open('a', buffering=1)
    def emit(message):
        """Write each progress message to both the dedicated log and terminal."""
        print(message, flush=True)
        log.write(message.rstrip('\n') + '\n')

    checkpoint = Path('results/cases') / f'{case}_greedy_de_checkpoint.npz'
    bestfile = Path('results/cases') / f'{case}_min_best.npz'
    with tempfile.TemporaryDirectory(prefix='greedy_de_') as td:
        cache = Path(td) / 'reference.npz'
        subprocess.run([sys.executable, '-c', EXPORT_REFERENCE, case, str(cache)], check=True)
        with np.load(cache) as d:
            n = int(d['n_sat']); lower=d['lower_bounds']; upper=d['upper_bounds']
            stms=d['stms']; grid=int(d['grid_size']); maps=np.stack([s[:3,:]/(float(d['inflation_factor']) if i else 1.) for i,s in enumerate(stms)])
            udp=SimpleNamespace(stms=stms,n_sat=n,grid_size=grid,n_meas=int(d['n_meas']),scaling_factor=float(d['scaling_factor']),inflation_factor=float(d['inflation_factor']))
        import torch
        from src.evaluation.gpu import gpu_fitness_batch
        if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
        def valid(x):
            x=np.asarray(x,dtype=np.float64).copy(); enforce_observation_bounds(x,maps,n); return np.clip(x,lower,upper)
        def score(xs): return gpu_fitness_batch(xs,udp).detach().cpu().numpy()
        global_x=None; global_f=float('inf')
        if bestfile.exists():
            with np.load(bestfile) as z: global_x=z['x'].copy(); global_f=float(z['fitness'])
        run=0; total=0; since=0; last_global=time.time()
        emit(f'greedy-de v1; case={case}; seed={args.seed}; restart threshold={args.stagnation_evaluations}; initial global={global_f}')
        while True:
            run+=1; pop=valid(rng.uniform(lower,upper,(args.batch_size,6*n)))
            fits=score(pop); total+=len(pop); order=np.argsort(fits); pop=pop[order]; fits=fits[order]
            current=pop[0].copy(); current_f=float(fits[0]); run_x=current.copy(); run_f=current_f; since=0
            emit(f'run {run} randomized start={current_f:.12g}; global={global_f:.12g}')
            while since < args.stagnation_evaluations and global_f > args.target_score:
                # Greedy local moves around current plus DE population differences.
                k=min(args.batch_size,len(pop)); a=rng.integers(len(pop),size=k); b=rng.integers(len(pop),size=k); c=rng.integers(len(pop),size=k)
                trials=pop[a]+rng.uniform(.25,1.1,(k,1))*(pop[b]-pop[c])
                greedy_count=k//2
                sat=rng.integers(n,size=(greedy_count, max(1,n//12)))
                for j in range(greedy_count):
                    idx=np.unique(sat[j]); trials[j].reshape(6,n)[:,idx]+=rng.normal(0,.15,(6,len(idx)))
                trials=valid(trials); tf=score(trials); total+=k; since+=k
                for j in np.argsort(tf):
                    if tf[j] < fits[a[j]]: pop[a[j]]=trials[j]; fits[a[j]]=tf[j]
                    if tf[j] < run_f: run_x=trials[j].copy(); run_f=float(tf[j]); since=0
                    if tf[j] < global_f:
                        cpu=float(make_reference_problem(case).fitness(trials[j].tolist())[0])
                        if np.isclose(cpu,tf[j],rtol=1e-8,atol=1e-10) and is_inside_observation_bounds(trials[j],maps,n):
                            global_x=trials[j].copy(); global_f=cpu; last_global=time.time()
                            save_candidate_progress(case,global_x,global_f,replace_if=lambda fields: global_f < float(fields.get('fitness', np.asarray(np.inf))),algorithm='greedy-de',seed=args.seed,iterations=total)
                            emit(f'GLOBAL best={global_f:.12g} unique={total} run={run}')
                if total % args.checkpoint_every < k:
                    np.savez_compressed(checkpoint,run=run,total=total,since=since,run_x=run_x,run_f=run_f,global_x=global_x,global_f=global_f,rng_state=json.dumps(rng.bit_generator.state))
                    emit(f'progress total={total} stagnant={since} current={float(tf.min()):.12g} run_best={run_f:.12g} global_best={global_f:.12g} restarts={run-1} elapsed={time.time()-last_global:.1f}s')
            emit(f'RESTART run={run} run_best={run_f:.12g} global_best={global_f:.12g} unique_since_improvement={since}; randomized next start')
            if global_f <= args.target_score: break
    log.close()

if __name__ == '__main__': main()
