import hashlib
p='/root/arl_env/src/slime/train.py'
src=open(p).read()
assert hashlib.md5(src.encode()).hexdigest().startswith('8ad3611d'), 'train.py changed'
a='''        rollout_data_ref = ray.get(rollout_manager.generate.remote(rollout_id))

        if args.offload_rollout:
            ray.get(rollout_manager.offload.remote())
'''
assert src.count(a)==1
b='''        # STALE (r2 topic experiment, off-policy): the engines keep the weights of the chunk start; the whole
        # chunk of STALE_K batches is sampled before any of them is trained on, so batch j of a chunk is trained
        # on by a policy that is j steps ahead of the one that sampled it (lag 0..STALE_K-1).
        _chunk_first = rollout_id not in _stale_pending
        if _chunk_first:
            for _rid in range(rollout_id, min(rollout_id + _stale_k, args.num_rollout)):
                _stale_pending[_rid] = ray.get(rollout_manager.generate.remote(_rid))
            print(f"finrl_stale: sampled rollouts {rollout_id}..{max(_stale_pending)} with the weights of step {rollout_id}", flush=True)
        rollout_data_ref = _stale_pending.pop(rollout_id)
        _chunk_last = not _stale_pending

        if args.offload_rollout and _chunk_first:
            ray.get(rollout_manager.offload.remote())
'''
src=src.replace(a,b)
c='''        offload_train(actor_trains)
'''
assert src.count(c)==1
src=src.replace(c,c+'''        if not _chunk_last:
            continue  # STALE: engines stay offloaded and un-updated until the whole chunk is trained
''')
d='''    # train loop.
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
'''
assert src.count(d)==1
src=src.replace(d,'''    _stale_k = max(1, int(os.environ.get("STALE_K", "1") or 1))
    _stale_pending = {}
    if _stale_k > 1:
        assert args.start_rollout_id == 0 and not release_train and not args.use_critic
        assert args.eval_interval is None or args.eval_interval % _stale_k == 0, "eval only at chunk ends"
        assert getattr(args, "rollout_data_transport", None) != "straw"
        print(f"finrl_stale: STALE_K={_stale_k} (chunked sampling, v2)", flush=True)
'''+d)
assert src.count('import logging\n')==1
src=src.replace('import logging\n','import logging\nimport os\n',1)
compile(src,'train_stale.py','exec')
open('/root/autodl-tmp/arl/r2/finrl_stale/train_stale.py','w').write(src)
print('written', hashlib.md5(src.encode()).hexdigest())
