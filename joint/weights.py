"""Download only the pinned, checksum-verified Small checkpoint."""
import subprocess
from pathlib import Path
from stm.io import digest, atomic

REV = '5426e4f0f36572d16453bbda7a8389317b1bef99'
FILES = {
    'config.json': 'c56698d3643dde1f83ea2212759e6b31a22b8f827246a36dd007ee8a22b3ff75',
    'preprocessor_config.json': 'd41175c0d889477ca8fc67191e540faef14baf6275157b3fdecf78469e6bbf84',
    'model.safetensors': '3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70',
}

def acquire():
    folder = Path('var/models') / REV
    for name, expected in FILES.items():
        path = folder / name
        if path.exists() and digest(path) == expected:
            continue
        url = f'https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/resolve/{REV}/{name}?download=1'
        with atomic(path, 'wb') as stream:
            subprocess.run(['curl','--proto','=https','--retry','2','-fsSL',url], stdout=stream, check=True)
            stream.flush()
            if digest(stream.name) != expected:
                raise ValueError(f'Invalid checksum for {name}')
    return folder
