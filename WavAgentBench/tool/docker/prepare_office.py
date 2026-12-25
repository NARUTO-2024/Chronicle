from pathlib import Path
import tarfile
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    import pytz
    src=ROOT.parents[3]/'Omni-Interaction-Agent/dualbrain_coord_bench/data/raw/officebench/utils/env.py'
    with tarfile.open(ROOT/'office-assets.tar','w') as tar:
        tar.add(ROOT/'officebench',arcname='.')
        tar.add(src,arcname='utils/env.py');tar.add(Path(pytz.__file__).parent,arcname='eval-deps/pytz')
