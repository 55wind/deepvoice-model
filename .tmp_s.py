import numpy as np; from pathlib import Path
for s in ['train','val']:
 p=Path(r'D:/ORCA/Deepvoice_Model/data/external/feats/mlay_fmc18_'+s+'/done.npy'); a=np.load(p); print(s,int(a.sum()),len(a))