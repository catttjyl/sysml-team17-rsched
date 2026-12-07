"""Replay every scheduling policy on every recorded run (trace replay).

Each real run is a fixed list of rollouts with their recorded commands and timings.
The simulator replays that same list under each policy and system setting, so
differences come from the policy, not from the model sampling other commands.

    python scripts/replay_policies.py   # writes results/replay_3b_tb-easy.json
"""

import sys, json
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..'))
from rsched.sim import Policy, load_run, simulate, summarize
runs = [f'results/phase1_3b_tb-easy/P{i}i_3b_tb-easy' for i in range(1, 8)] + \
       [f'results/phase2_3b_tb-easy/Q{i}i_3b_tb-easy' for i in range(1, 4)]
policies = ['default', 'scout:10', 'hold:10+test:inf']
configs = {'1 start at a time': dict(start_slots=1, prestart=False),
           '4 parallel starts': dict(start_slots=4, prestart=False),
           '4 parallel starts + warm pool': dict(start_slots=4, prestart=True)}
out = []
for path in runs:
    run = load_run(path)
    for cname, c in configs.items():
        for p in policies:
            s = summarize(simulate(run, Policy.parse(p), sandbox='queue', eager=False, **c))
            out.append(dict(trace=path.split('/')[-1].split('_')[0].rstrip('i'), config=cname, policy=p,
                            tool_hit=s['tool']['hit_rate'], tool_timing=s['tool']['timing'], tool_calls=s['tool']['calls'],
                            tool_bound=s['tool']['upper_bound'], test_hit=s['test']['hit_rate'], test_timing=s['test']['timing'],
                            test_bound=s['test']['upper_bound'], total_s=s['makespan_total'], mean_step_s=s['makespan_mean']))
    print(path, flush=True)
json.dump(out, open('results/replay_3b_tb-easy.json', 'w'), indent=1)
