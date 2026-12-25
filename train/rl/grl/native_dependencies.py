"""Prepare and preflight AWM's isolated official-verifier runtime."""
import hashlib
import json
from pathlib import Path


def configure_awm(docker, environment, source, config, directory):
    if source != 'agent_world_model':
        return
    if environment.get('awm_engine_runtime'):
        options=config['native']['awm_engine_image']
        container=environment['engine_container']
        helper=options['verifier_helper']
        proof=json.loads(docker('exec',container,'python','-B',helper,'--preflight',timeout=180))
        if proof.get('status')!='ready' or proof.get('manifest_sha256')!=options['verifier_manifest_sha256']:
            raise RuntimeError('Baked AWM verifier preflight failed')
        docker('exec',container,'cp',helper,'/opt/gander-training/awm_verifier_process.py')
        environment['engine_command']=['env','GANDER_AWM_VERIFIER_MANIFEST_SHA256='+options['verifier_manifest_sha256']]+environment['engine_command']
        environment['awm_verifier_runtime']=proof
        from .runtime import atomic
        atomic(Path(directory)/'awm_verifier_preflight.json',proof)
        return
    options = config['native']['awm_verifier_runtime']
    host = Path(options['host_root']).resolve()
    dataset = Path(options['dataset_root']).resolve()
    relative = host.relative_to(dataset)
    target = str(Path('/dataset')/relative)
    manifest = host/'MANIFEST.json'
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != options['manifest_sha256']:
        raise ValueError('Pinned AWM verifier dependency manifest changed')
    container = environment['engine_container']
    helper = Path(__file__).with_name('awm_verifier_process.py')
    docker('cp',str(helper),container+':/opt/gander-training/awm_verifier_process.py')
    env = ['env','GANDER_AWM_VERIFIER_ROOT='+target,
           'GANDER_AWM_VERIFIER_MANIFEST_SHA256='+options['manifest_sha256']]
    proof = json.loads(docker('exec',container,*env,'python','-B',
        '/opt/gander-training/awm_verifier_process.py','--preflight',timeout=180))
    if proof.get('status') != 'ready' or proof.get('manifest_sha256') != options['manifest_sha256']:
        raise RuntimeError('AWM verifier dependency preflight failed')
    # PYTHONPATH is deliberately unchanged for the actual native task engine.
    environment['engine_command'] = env + environment['engine_command']
    environment['awm_verifier_runtime'] = proof
    from .runtime import atomic
    atomic(Path(directory)/'awm_verifier_preflight.json',proof)
