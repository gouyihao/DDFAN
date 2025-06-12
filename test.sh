optpath='/workspace/Dehazing/DDFAN/options/test/DDFAN.yml'
export PYTHONPATH=/workspace/Dehazing/DDFAN:$PYTHONPATH
CUDA_VISIBLE_DEVICES="0" python /workspace/Dehazing/DDFAN/basicsr/test.py -opt $optpath
