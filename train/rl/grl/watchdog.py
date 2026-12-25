"""A run-local configurable substantive-progress guard, independent of async awaits."""
import errno
import os,signal,threading,time
from pathlib import Path
from .progress_watchdog import observe,trace_progress,PROGRESS_FILES
from .runtime import atomic

def last_progress(directory, last, cursor, *, launch=None):
    try:
        observation, cursor = observe(directory, cursor=cursor, launch=launch)
    except OSError as error:
        if error.errno not in (errno.ENOENT, errno.ESTALE):
            raise
        # Keep the previous deadline and trace position; another evidence file may be readable.
        observation = {}
    if observation.get('state') == 'active':
        last = max(last, observation.get('last_progress_at', 0))
    for relative in (*PROGRESS_FILES, 'NEX_NATIVE_PROGRESS.json'):
        path = directory/relative
        try:
            stamp = path.stat()
        except OSError as error:
            if error.errno not in (errno.ENOENT, errno.ESTALE):
                raise
        else:
            if stamp.st_size:
                last = max(last, stamp.st_mtime)
    for relative in ('attempt/evaluation', 'attempt/final_environment'):
        try:
            for path in (directory/relative).rglob('*'):
                if path.is_file():
                    last = max(last, path.stat().st_mtime)
        except OSError as error:
            if error.errno not in (errno.ENOENT, errno.ESTALE):
                raise
    return max(last, (cursor or {}).get('last_at',0)), cursor

def start(directory,timeout=1200):
    directory=Path(directory);stop=threading.Event()
    def watch():
        cursor=None;last=time.time()
        launch={'at':last,'node':os.uname().nodename,'pid':os.getpid()}
        while not stop.wait(min(5, max(.1, timeout / 12))):
            try:
                if (directory/'PROCESS_FINISHED.json').exists():return
                last,cursor=last_progress(directory,last,cursor,launch=launch)
                if time.time()-last>=timeout:
                    atomic(directory/'NO_PROGRESS_TIMEOUT.json',{'at':time.time(),'last_progress_at':last,
                        'timeout_seconds':timeout,'reason':'no_substantive_progress','pid':os.getpid(),
                        'status':'technical_failed','signal':'SIGINT','scope':'this runtime process only'})
                    os.kill(os.getpid(),signal.SIGINT);return
            except FileNotFoundError:continue
            except Exception as error:
                atomic(directory/'WATCHDOG_ERROR.json',{'at':time.time(),'error_type':type(error).__name__})
    threading.Thread(target=watch,daemon=True,name='trajectory-progress-watchdog').start()
    return stop
