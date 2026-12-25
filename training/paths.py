import os
here=os.path.dirname(os.path.abspath(__file__))
TEACHER=os.environ.get('MEGURU_DIR',os.path.join(here,'base/Meguru-30M'))
ONNX=os.environ.get('MEGURU_ONNX_DIR',os.path.join(here,'base/Meguru-30M-onnx'))
RPC=os.environ.get('RPC_DIR',os.path.join(here,'base/real-persona-chat'))
