optpath='/workspace/Dehazing/DDFAN/options/train/DDFAN.yml'
export PYTHONPATH=/workspace/Dehazing/DDFAN:$PYTHONPATH
CUDA_VISIBLE_DEVICES="0" python /workspace/Dehazing/DDFAN/basicsr/train.py -opt $optpath