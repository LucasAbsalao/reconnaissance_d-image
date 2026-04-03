import os
import sys
import json
import glob
import site

# 1. Mapeia as bibliotecas da NVIDIA
site_packages = site.getsitepackages()[0]
nvidia_libs = glob.glob(os.path.join(site_packages, 'nvidia', '*', 'lib'))
ld_library_path = ':'.join(nvidia_libs) + ':' + os.environ.get('LD_LIBRARY_PATH', '')

# 2. Define onde o kernel do Jupyter será salvo
kernel_dir = os.path.expanduser('~/.local/share/jupyter/kernels/gpu_venv')
os.makedirs(kernel_dir, exist_ok=True)

# 3. Cria a configuração com as variáveis de ambiente embutidas
kernel_json = {
    "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
    "display_name": "Python (GPU Ativada)",
    "language": "python",
    "env": {
        "LD_LIBRARY_PATH": ld_library_path
    }
}

# 4. Salva o arquivo
with open(os.path.join(kernel_dir, 'kernel.json'), 'w') as f:
    json.dump(kernel_json, f, indent=4)

print("Sucesso! O Kernel 'Python (GPU Ativada)' foi criado.")