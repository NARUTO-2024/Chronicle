"""Controller-owned native seed preparation BEFORE any group branches launch.

No distributed filesystem lock is used for election: one controller dispatches
one durable seed worker, and every engine subsequently mounts its output read-only.
"""
import asyncio,hashlib,importlib.util,json,os,shlex,subprocess,sys,time,uuid
from pathlib import Path


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def object_sha(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def write(path,value):
    path=Path(path);temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temporary.open('x') as stream:
        json.dump(value,stream,indent=2);stream.flush();os.fsync(stream.fileno())
    temporary.replace(path)


def inside(request):
    root=Path('/seed');source=read('/source.json')
    if sha('/source.json')!=request['source_sha256']:raise ValueError('Seed source changed')
    native=source['environment']['native']
    def row(key):
        ref=native['sources'][key]
        path=Path('/dataset')/ref['file'].split('/train/dataset/',1)[1]
        with path.open() as stream:
            for i,line in enumerate(stream,1):
                if i==ref['line']:return json.loads(line)
        raise ValueError('Source line missing')
    schema,seed,env=row('gen_db'),row('gen_sample'),row('gen_envs')
    assert len({x['scenario'] for x in [schema,seed,env]})==1
    assert hashlib.sha256(env['full_code'].encode()).hexdigest()==native['code_sha256']
    context={**request['context'],'schema_sha256':object_sha(schema),'seed_sha256':object_sha(seed)}
    if (root/'READY.json').exists():raise RuntimeError('Prepared seed must not be rebuilt')
    spec=importlib.util.spec_from_file_location('seed_probe','/screening/probe_general_native.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    database=root/('initial-'+uuid.uuid4().hex+'.db')
    inserted=module.create_db(database,schema,seed)
    proof={'context':context,'file':database.name,'sha256':sha(database),'inserted':inserted,
           'preparation':'single_controller_native_image_v2'}
    database.chmod(0o444);write(root/'READY.json',proof)
    print(json.dumps(proof),flush=True)


def worker(request_path):
    # Seed creation shares the task workers' image lifecycle lock. Otherwise
    # another completed branch could evict the image between inspect and run.
    from contextlib import nullcontext
    from grl.images import preparation_lock
    lifecycle=read(request_path).get('image_lifecycle')
    with preparation_lock(lifecycle) if lifecycle else nullcontext():
        return _worker(request_path)


def _worker(request_path):
    request=read(request_path);root=Path(request_path).parent;node=request['node']
    from grl.docker_nodes import verify_local_identity
    verify_local_identity(node)
    env={**os.environ,'DOCKER_HOST':node['docker_host']}
    image=request['image'];binary=node['docker_binary']
    result={'at':time.time(),'image':image['image_id']}
    try:
        if subprocess.run([binary,'image','inspect',image['image_id']],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode:
            if sha(request['archive'])!=image['sha256']:raise ValueError('Seed runtime image archive changed')
            subprocess.run([binary,'load','-i',request['archive']],env=env,check=True,timeout=600)
            lifecycle=request.get('image_lifecycle')
            if lifecycle:
                actual=json.loads(subprocess.run([binary,'image','inspect',image['image_id']],
                    env=env,capture_output=True,text=True,check=True,timeout=30).stdout)[0]
                if actual['Id']!=image['image_id']:raise ValueError('Seed image identity changed')
                cache=Path(lifecycle['run_root'])/'image_loads'/lifecycle['_docker_node']
                write(cache/(image['image_id'].split(':')[1]+'.json'),
                    {'status':'ready','image_id':image['image_id'],'archive':request['archive'],
                     'sha256':image['sha256'],'at':time.time(),'source_preserved':True,
                     'cache_owned_by_run':True,'loaded_tags':sorted(actual.get('RepoTags') or []),
                     'layer_count':len(actual.get('RootFS',{}).get('Layers',[]))})
        args=[binary,'run','--name','grpo-awm-seed-'+hashlib.sha256(str(root).encode()).hexdigest()[:24],
              '--label','org.gander.probe=controller-awm-seed-v2','--network','none',
              '--mount','type=bind,src='+str(Path(__file__).resolve())+',dst=/prepare.py,readonly',
              '--mount','type=bind,src='+request['source']+',dst=/source.json,readonly',
              '--mount','type=bind,src='+request['dataset']+',dst=/dataset,readonly',
              '--mount','type=bind,src='+request['screening']+',dst=/screening,readonly',
              '--mount','type=bind,src='+str(root)+',dst=/seed',
              '--entrypoint','python',image['image_id'],'-B','/prepare.py','--inside','/seed/request.json']
        subprocess.run(args,env=env,check=True,timeout=300)
        result['status']='ready'
    except BaseException as error:
        result.update(status='failed',error_type=type(error).__name__,error=str(error)[:1500]);raise
    finally:
        write(root/'WORKER_DONE.json', result)
        # This new seed container has no live task. Preserve its inspected state
        # and prepared database before applying the existing owned-container
        # cleanup authorization; never remove its image or volumes.
        if request.get('cleanup_owned_container') and result.get('status') == 'ready':
            name = 'grpo-awm-seed-' + hashlib.sha256(str(root).encode()).hexdigest()[:24]
            inspected = subprocess.run([binary, 'inspect', name], env=env,
                capture_output=True, text=True, check=True, timeout=30)
            item = json.loads(inspected.stdout)[0]
            if item['State']['Running'] or item['Image'] != image['image_id']:
                raise RuntimeError('Seed cleanup identity or stopped-state mismatch')
            if item['Config']['Labels'].get('org.gander.probe') != 'controller-awm-seed-v2':
                raise RuntimeError('Seed cleanup owner mismatch')
            write(root/'FINAL_CONTAINER_INSPECT.json', item)
            subprocess.run([binary, 'rm', item['Id']], env=env, check=True, timeout=30)
            write(root/'CONTAINER_CLEANED.json', {'id': item['Id'], 'at': time.time(),
                'images_preserved': True, 'volumes_preserved': True})


async def prepare_group(config,task,version,node):
    from grl.docker_nodes import mcp_launch
    root=Path(config['run_root'])/'awm_initial_states_v2'/(version+'-'+task['sample_id'])
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    image=config['native']['awm_engine_image'];source=task['source_ref']
    if sha(source['path'])!=source['sha256']:raise ValueError('Frozen AWM source changed')
    native=read(source['path'])['environment']['native']
    project=Path(__file__).resolve().parents[2] if Path(__file__).parent.name=='grl' else Path(config['run_root']).parents[2]
    # Explicit paths are frozen configuration, independent of deployment location.
    dataset=Path(config['native']['awm_verifier_runtime']['dataset_root'])
    context={'group':version+'-'+task['sample_id'],'environment_seed':int(config.get('environment_seed',20261106)),
             'runtime_image_id':image['image_id'],'code_sha256':native['code_sha256']}
    archives=read(config['docker']['image_archives'])['items']
    archive=next(x['archive_path'] for x in archives if x['image_id']==image['image_id'])
    request={'source':source['path'],'source_sha256':source['sha256'],'context':context,'image':image,
        'archive':archive,'node':node,'dataset':str(dataset),
        'image_lifecycle':{'run_root':config['run_root'],'_docker_node':node['name']},
        'cleanup_owned_container':config['docker'].get('cleanup_owned_containers_authorized',False),
        'screening':str(dataset.parents[1]/'gander_training_30k/screening')}
    ready=root/'READY.json'
    if not ready.exists() and not (root/'DISPATCH_STARTED.json').exists():
        with (root/'request.json').open('x') as f:json.dump(request,f,indent=2)
        with (root/'DISPATCH_STARTED.json').open('x') as f:json.dump({'at':time.time()},f)
        program='''import json,os,pathlib,subprocess,sys,time
p=json.loads(sys.argv[1]);root=pathlib.Path(p['root'])
with (root/'REMOTE_LAUNCH_STARTED.json').open('x') as f:json.dump({'at':time.time()},f)
env=dict(os.environ);env['PYTHONPATH']=p['project']+os.pathsep+env.get('PYTHONPATH','')
with (root/'worker.log').open('xb') as log:
 child=subprocess.Popen(p['command'],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
with (root/'REMOTE_LAUNCH.json').open('x') as f:json.dump({'pid':child.pid,'at':time.time()},f)
print(json.dumps({'pid':child.pid}))
'''
        g=Path(config['run_root']).parents[1]
        data={'root':str(root),'project':str(g),'command':[config['docker']['python'],'-B',str(Path(__file__).resolve()),'--worker',str(root/'request.json')]}
        response=await mcp_launch(node,shlex.join(['python3','-c',program,json.dumps(data)]))
        write(root/'DISPATCH_RESULT.json',response)
        if response['status']=='ambiguous' and not (root/'REMOTE_LAUNCH.json').exists():
            raise RuntimeError('Seed launch outcome uncertain; inspect retained receipt before retry')
    deadline=time.monotonic()+600
    while not (root/'WORKER_DONE.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('AWM seed preparation did not finish; no branches launched')
        await asyncio.sleep(2)
    if read(root/'WORKER_DONE.json')['status']!='ready':raise RuntimeError('AWM seed preparation failed')
    proof=read(ready)
    if any(proof['context'].get(k)!=v for k,v in context.items()):raise ValueError('Prepared seed context changed')
    if sha(root/proof['file'])!=proof['sha256']:raise ValueError('Prepared seed database changed')
    return {'host_directory':str(root),'prepared_file':proof['file'],'prepared_sha256':proof['sha256'],
            'receipt_sha256':sha(ready),'context':proof['context']}


if __name__=='__main__':
    if sys.argv[1]=='--inside':inside(read(sys.argv[2]))
    elif sys.argv[1]=='--worker':worker(sys.argv[2])
    else:raise ValueError('Expected --inside or --worker')
