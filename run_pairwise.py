import sys
path_to_pip_installs = "/tmp/test_env"
if path_to_pip_installs not in sys.path:
    sys.path.insert(0, path_to_pip_installs)

# run_pairwise_hdf5.py
import json, torch.utils.data as data
from network.model import GMARAFT_Denoiser
from train.trainer  import Trainer
from loader.loader_hdf5_pairwise import HDF5PairwiseGMARAFT   # positional version

with open("configs/train_my_pairwise.json") as f:
    cfg = json.load(f)

dl_cfg = cfg['data_loader']
mode   = 'debug' if cfg.get('debug') else 'train'

train_dataset = HDF5PairwiseGMARAFT(
    template_h5      = dl_cfg['template_h5'],
    moving_h5        = dl_cfg.get('moving_h5', dl_cfg['template_h5']),
    template_filter  = dl_cfg['template_filter'],
    moving_filter    = dl_cfg['moving_filter'],
    template_tf      = dl_cfg.get('template_tf'),
    moving_tf        = dl_cfg.get('moving_tf'),
    replicate_mode   = "template" #dl_cfg.get('replicate_mode', 'moving')
)

train_loader  = data.DataLoader(
    train_dataset,
    batch_size   = dl_cfg['batch_size'],
    shuffle      = True,
    num_workers  = dl_cfg['num_workers'],
    pin_memory   = True,
    drop_last    = True
)

print(f'Loader has {len(train_dataset)} image pairs')
print('steps per epoch', len(train_loader))

model   = GMARAFT_Denoiser().cuda().train()
trainer = Trainer(cfg, model=model, data_loader=train_loader)
print("diffeomorphic =", trainer.criterion.diffeomorphic)
trainer.run()

