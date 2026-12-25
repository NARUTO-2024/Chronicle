"""Scoped integration of a declared AWM engine image with the pinned collector.

Original task/actor image provenance is retained. Only the private engine uses
the derived dependency image; its actual image and group seed are recorded.
"""
import contextlib
import json
from pathlib import Path


@contextlib.contextmanager
def engine_environment(adapter, config, record, directory):
    options=config.get('native',{}).get('awm_engine_image')
    if record['source']!='agent_world_model' or not options:
        yield None
        return
    from .images import ensure_image
    from .runtime import atomic
    original_id=record['sandbox_evidence']['image_id']
    if original_id!=options['base_image_id']:raise ValueError('AWM runtime image has a different base')
    docker_bin=config['docker_bin']
    ensure_image(adapter,docker_bin,directory,options['image_id'],config)
    docker=adapter.Docker(docker_bin,directory)
    actual=docker.inspect_image(options['image_id'])
    base=docker.inspect_image(original_id)
    if actual['RootFS']['Layers'][:len(base['RootFS']['Layers'])]!=base['RootFS']['Layers']:
        raise ValueError('AWM derived image does not preserve the original layers')
    group=config['policy_version']+'-'+record['sample_id']
    prepared=config.get('awm_initial_template')
    if not prepared or prepared['context']['group']!=group:
        raise ValueError('AWM branches require a controller-prepared initial database')
    cache=Path(prepared['host_directory'])
    if not cache.is_dir():raise ValueError('Prepared AWM directory missing')
    seed={'directory':'/grpo-initial-state','group':group,
          'environment_seed':int(config.get('environment_seed',20261106)),
          'runtime_image_id':options['image_id'],'code_sha256':record['environment']['code_sha256']}
    seed.update({key:prepared[key] for key in ('prepared_file','prepared_sha256','receipt_sha256')})
    original_docker=adapter.Docker;original_args=adapter.native_container_arguments
    engine_names=set()
    class EngineDocker(original_docker):
        def __call__(self,*args,**kwargs):
            if args and args[0]=='create' and '--name' in args and args[args.index('--name')+1] in engine_names:
                args=list(args)
                args[args.index(original_id)]=options['image_id']
            return super().__call__(*args,**kwargs)
    def arguments(image_info,**kwargs):
        if kwargs.get('role')!='engine_container':return original_args(image_info,**kwargs)
        engine_names.add(kwargs['name'])
        args,declaration=original_args(actual,**kwargs)
        position=args.index(options['image_id'])
        args[position:position]=['--mount','type=bind,src='+str(cache)+',dst=/grpo-initial-state,readonly']
        # The pinned collector inserts its private mounts at the original ID.
        # Keep that insertion marker until Docker.create; evidence records actual ID.
        args[args.index(options['image_id'])]=original_id
        return args,declaration
    adapter.Docker=EngineDocker;adapter.native_container_arguments=arguments
    try:
        yield {'seed':seed,'image_id':options['image_id'],'base_image_id':original_id,'host_cache':str(cache)}
    finally:
        adapter.Docker=original_docker;adapter.native_container_arguments=original_args
