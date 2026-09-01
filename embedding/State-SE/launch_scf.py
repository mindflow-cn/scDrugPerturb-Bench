"""Launch scFoundation training: batch_size=16, num_workers=8."""
import os, sys

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from omegaconf import OmegaConf
cfg = OmegaConf.load("/data1/redacted/state_output/state_emb_scfoun_iid_v2/config.yaml")
cfg.training.batch_size = 16
cfg.data.kwargs.num_workers = 8

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

from state._cli._tx._train import run_tx_train
run_tx_train(cfg)
