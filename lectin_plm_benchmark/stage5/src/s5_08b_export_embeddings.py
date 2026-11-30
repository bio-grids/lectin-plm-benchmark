import numpy as np
from safetensors.torch import load_file
P = "/work/lectin_plm_benchmark/"
np.save(P + "stage5/data/e3/bench_layer33.npy", load_file(P + "data/processed/embeddings/esm2_650m_full_layers.safetensors")["layer_33"].numpy())
