import torch
import torch.nn as nn
from .normalizer import RunningNorm
from ..configs import Phase1Cfg, Phase2Cfg
from ..models import AdaptationModule, BasePolicy, EnvFactorEncoder

CONFIG_KEY = "cfg"
ENC_DICT_KEY = "enc"
ENC_ARGS_KEY = "enc_args"
POLICY_DICT_KEY = "policy"
POLICY_ARGS_KEY = "policy_args"
ADAPTOR_DICT_KEY = "adaptor"
ADAPTOR_ARGS_KEY = "adaptor_args"
MEAN_KEY = "mean"
VAR_KEY = "var"
COUNT_KEY = "count"

def save_ckpt(cfg: Phase1Cfg | Phase2Cfg,
              enc: EnvFactorEncoder, enc_args: tuple,
              policy: BasePolicy, policy_args: tuple,
              norm: RunningNorm,
              adaptor: AdaptationModule | None = None, adaptor_args: tuple | None = None):
    d = {CONFIG_KEY: cfg,
         ENC_DICT_KEY: enc.state_dict(), ENC_ARGS_KEY: enc_args,
         POLICY_DICT_KEY: policy.state_dict(), POLICY_ARGS_KEY: policy_args,
         MEAN_KEY: norm.mean, VAR_KEY: norm.var, COUNT_KEY: norm.count}
    if (adaptor is not None) and (adaptor_args is not None):
        d[ADAPTOR_DICT_KEY] = adaptor.state_dict()
        d[ADAPTOR_ARGS_KEY] = adaptor_args
    torch.save(d, cfg.checkpoint)

def load_ckpt(path,
              device: torch.device | str | None = None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck[CONFIG_KEY]
    enc = EnvFactorEncoder(*ck[ENC_ARGS_KEY]).to(device)
    enc.load_state_dict(ck[ENC_DICT_KEY])
    policy = BasePolicy(*ck[POLICY_ARGS_KEY]).to(device)
    policy.load_state_dict(ck[POLICY_DICT_KEY])
    norm = RunningNorm(policy.obs_dim, device)
    norm.mean, norm.var, norm.count = ck[MEAN_KEY], ck[VAR_KEY], ck[COUNT_KEY]
    adaptor = None
    if {ADAPTOR_DICT_KEY, ADAPTOR_ARGS_KEY} <= ck.keys():
        adaptor = AdaptationModule(*ck[ADAPTOR_ARGS_KEY]).to(device)
        adaptor.load_state_dict(ck[ADAPTOR_DICT_KEY])
    for m in (enc, policy, adaptor):
        if m is not None:
            m.eval()
    return enc, policy, adaptor, norm