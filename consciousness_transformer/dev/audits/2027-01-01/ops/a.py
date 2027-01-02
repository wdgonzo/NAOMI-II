import numpy as np
w=np.load('../naomi_words.npz',allow_pickle=True)
for k in w.files: print(k,w[k].shape,w[k].dtype)
