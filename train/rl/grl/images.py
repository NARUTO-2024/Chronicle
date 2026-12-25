"""Load only the declared original image on demand; reuse verified native IDs."""
import fcntl,json,os,time
from contextlib import contextmanager
from pathlib import Path
from .runtime import atomic,digest


@contextmanager
def preparation_lock(config):
    """Use the benchmark's prepare/cleanup serialization on each Docker daemon.

    Hold through container creation, not just load: a second trajectory must
    not evict an image after inspect but before the first creates its container.
    """
    root=Path(config['run_root'])/'image_loads'/config['_docker_node']
    root.mkdir(parents=True,exist_ok=True)
    with (root/'prepare.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        yield


def release_loaded_cache(config,directory):
    """Evict only proven images loaded by this run, after all container cleanup.

    Preserve preexisting caches, source archives, volumes and other users' tags.
    Docker refuses referenced images; --no-prune preserves unlisted parents.
    """
    if not config['docker'].get('cleanup_loaded_image_cache_authorized'):
        return []
    import subprocess
    root=Path(config['run_root'])/'image_loads'/config['_docker_node']
    def command(*args):
        return subprocess.run([config['docker_bin'],*args],check=True,
                              capture_output=True,text=True,timeout=300).stdout
    outcomes=[]
    with preparation_lock(config):
        proofs=[]
        for path in sorted(root.glob('*.json')):
            proof=json.loads(path.read_text())
            if proof.get('status')=='ready' and proof.get('cache_owned_by_run'):
                proofs.append((path,proof))
        # Derived engine first; its unreferenced base can then be evicted too.
        for path,proof in sorted(proofs,key=lambda p: -p[1].get('layer_count',0)):
            image_id=proof['image_id']
            refs=command('ps','-aq','--filter','ancestor='+image_id).split()
            outcome={'image_id':image_id,'at':time.time(),'source_preserved':True,
                     'force':False,'parent_pruning':False}
            if refs:
                outcome.update(status='retained_referenced',references=refs)
            else:
                actual=json.loads(command('image','inspect',image_id))[0]
                tags=sorted(actual.get('RepoTags') or [])
                if actual['Id']!=image_id or tags!=proof['loaded_tags']:
                    outcome['status']='retained_external_change'
                else:
                    targets=tags or [image_id]
                    command('image','rm','--no-prune',*targets)
                    remaining=command('image','ls','--no-trunc','-aq').split()
                    if image_id in remaining:
                        raise RuntimeError('Owned image cache survived removal: '+image_id)
                    outcome.update(status='removed',targets=targets)
                    atomic(path,{**proof,'status':'removed','removed_at':outcome['at']})
            outcomes.append(outcome)
            with (root/'cleanup.jsonl').open('a') as log:
                log.write(json.dumps(outcome)+'\n')
    atomic(Path(directory)/'image_cache_cleanup.json',{'status':'complete','outcomes':outcomes})
    return outcomes

def ensure_image(adapter,docker_bin,directory,image_id,config):
    docker=adapter.Docker(docker_bin,directory)
    cached=docker.inspect_image(image_id)
    if cached and cached['Id']==image_id:return
    items=json.loads(Path(config['docker']['image_archives']).read_text())['items']
    item=next((i for i in items if i['image_id']==image_id),None)
    if not item:raise ValueError('Original image has no declared immutable archive: '+image_id)
    archive=Path(item['archive_path'])
    if archive.stat().st_size!=item['bytes']:raise ValueError('Original archive size changed')
    lockroot=Path(config['run_root'])/'image_loads'/config['_docker_node'];lockroot.mkdir(parents=True,exist_ok=True)
    # One import at a time per daemon. All task workers recheck after this lock;
    # no repeated loads, pruning, retagging or image rebuilding.
    with (lockroot/'load.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        cached=docker.inspect_image(image_id)
        if cached and cached['Id']==image_id:return
        proof=lockroot/(image_id.split(':')[1]+'.json')
        if digest(archive)!=item['sha256']:raise ValueError('Original archive hash changed')
        atomic(proof,{'status':'loading','image_id':image_id,'archive':str(archive),'sha256':item['sha256'],'at':time.time()})
        docker('load','-i',str(archive),timeout=1800)
        actual=docker.inspect_image(image_id)
        if not actual or actual['Id']!=image_id:raise ValueError('Loaded archive has wrong config identity')
        atomic(proof,{'status':'ready','image_id':image_id,'archive':str(archive),'sha256':item['sha256'],
                     'at':time.time(),'source_preserved':True,'cache_owned_by_run':True,
                     'loaded_tags':sorted(actual.get('RepoTags') or []),
                     'layer_count':len(actual.get('RootFS',{}).get('Layers',[]))})
