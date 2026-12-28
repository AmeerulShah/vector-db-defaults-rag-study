"""Load the default index of one product (bge-small, full collection) and leave it running, for a clean timing pass with lat_repeat.py. Usage: load_only.py <engine>"""
import os, sys, time
import numpy as np
from engines import ENGINES
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); X=np.load(f"{B}/data/nq/corpus.npy",mmap_mode="r"); t=time.time(); e=ENGINES[sys.argv[1]](); e.load(list(range(len(X))),X,build=None); print(sys.argv[1],"loaded in",round(time.time()-t),"s",flush=True); os._exit(0)
