import importlib
from copy import deepcopy
from os import path as osp

from basicsr.utils import get_root_logger, scandir
from basicsr.utils.registry import ARCH_REGISTRY

from ptflops import get_model_complexity_info

__all__ = ['build_network']

# automatically scan and import arch modules for registry
# scan all the files under the 'archs' folder and collect files ending with '_arch.py'
arch_folder = osp.dirname(osp.abspath(__file__))
arch_filenames = [osp.splitext(osp.basename(v))[0] for v in scandir(arch_folder) if v.endswith('_arch.py')]
# import all the arch modules
_arch_modules = [importlib.import_module(f'basicsr.archs.{file_name}') for file_name in arch_filenames]

def get_parameter_number(model):
    total_num = sum(p.numel() for p in model.parameters())
    trainable_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rt = f'Total: {total_num}, Trainable: {trainable_num / 1e6} M.'
    return rt
    # return {'Total': total_num, 'Trainable': trainable_num}

def build_network(opt):
    opt = deepcopy(opt)
    network_type = opt.pop('type')

    net = ARCH_REGISTRY.get(network_type)(**opt)
    logger = get_root_logger()
    logger.info(f'Network [{net.__class__.__name__}] is created.')
    logger.info(f'-------Parameters Start---------')
    for name, parameters in net.named_parameters():
        logger.info(f'{name} : {parameters.size()}.')
    logger.info(f'-------Parameters End---------')
    logger.info(f'{get_parameter_number(net)}')

    input_res = (3, 512, 512)

    macs, params = get_model_complexity_info(net, input_res, as_strings = True, print_per_layer_stat = True)
    # flops, params = profile(net, inputs=(input, ))
    logger.info(f'Flops: {macs}')

    return net
