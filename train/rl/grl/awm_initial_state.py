"""One native seed database per policy/script group; private copies per branch.

Executed in the native Docker engine, using its original SQLite and seed SQL.
No time fields are removed from the full-state equality check. This directory is
mounted only in private engines, never in backend or simulator actor containers.
"""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import uuid


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def copy_initial(create_db, destination, schema, seed, options):
    root=Path(options['directory']);root.mkdir(parents=True, exist_ok=True)
    context={'group':options['group'], 'environment_seed':options['environment_seed'],
             'runtime_image_id':options['runtime_image_id'], 'code_sha256':options['code_sha256'],
             'schema_sha256':object_sha(schema), 'seed_sha256':object_sha(seed)}
    if options.get('prepared_file'):
        receipt=root/'READY.json'
        if sha(receipt)!=options['receipt_sha256']:
            raise ValueError('Controller-prepared AWM receipt changed')
        proof=json.loads(receipt.read_text())
        initial=root/options['prepared_file']
        if proof['context']!=context or proof['file']!=options['prepared_file']:
            raise ValueError('Controller-prepared AWM context changed')
        if proof['sha256']!=options['prepared_sha256'] or sha(initial)!=options['prepared_sha256']:
            raise ValueError('Controller-prepared AWM initial state changed')
        destination=Path(destination)
        with initial.open('rb') as source,destination.open('xb') as target:
            shutil.copyfileobj(source,target)
        if sha(destination)!=options['prepared_sha256']:
            raise ValueError('Controller-prepared AWM copy mismatch')
        return proof['inserted']
    with (root/'initialize.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt=root/'READY.json'
        if receipt.exists():
            proof=json.loads(receipt.read_text())
            if proof['context']!=context:raise ValueError('AWM group seed context changed')
            initial=root/proof['file']
            if initial.parent!=root or sha(initial)!=proof['sha256']:
                raise ValueError('AWM canonical initial database changed')
        else:
            # Unique names preserve incomplete initialization evidence on retry.
            initial=root/('initial-'+uuid.uuid4().hex+'.db')
            inserted=create_db(initial,schema,seed)
            with sqlite3.connect('file:'+str(initial)+'?mode=ro',uri=True) as conn:
                if conn.execute('PRAGMA integrity_check').fetchone()!=('ok',):
                    raise ValueError('AWM canonical DB failed integrity check')
                if conn.execute('PRAGMA foreign_key_check').fetchall():
                    raise ValueError('AWM canonical DB has foreign key errors')
            proof={'context':context,'file':initial.name,'sha256':sha(initial),'inserted':inserted}
            initial.chmod(0o444)
            temporary=root/('READY-'+uuid.uuid4().hex+'.json')
            with temporary.open('x') as stream:
                json.dump(proof,stream,indent=2);stream.flush();os.fsync(stream.fileno())
            temporary.replace(receipt)
        destination=Path(destination)
        if destination.exists():raise FileExistsError(destination)
        # Never link writable branch state to a canonical database.
        with initial.open('rb') as source, destination.open('xb') as target:
            shutil.copyfileobj(source,target)
        if sha(destination)!=proof['sha256']:raise ValueError('AWM initial copy hash mismatch')
        return proof['inserted']


@contextlib.contextmanager
def native_seed_hook(base, options):
    original=base.load_module
    def load(name,path):
        module=original(name,path)
        if name=='training_awm_screening':
            create=module.create_db
            module.create_db=lambda destination,schema,seed:copy_initial(create,destination,schema,seed,options)
        return module
    base.load_module=load
    try:yield
    finally:base.load_module=original
