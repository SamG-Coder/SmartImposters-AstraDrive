"""Package the tested Windows build together with the exact scene it uses."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import shutil
import zipfile

root = Path(__file__).resolve().parents[1]
os.chdir(root)
subprocess.run([sys.executable, 'tools/verify_scene.py'], check=True)
sdk = Path(os.environ['DLSS_SDK'])
exe = root / 'target/release/AstraDrive.exe'
dll = root / 'assets/dlss/nvngx_dlssd.dll'
if not (sdk/'LICENSE.txt').is_file() or not dll.is_file():
    raise SystemExit('Set DLSS_SDK and install the production Ray Reconstruction runtime')
subprocess.run([shutil.which('pwsh') or 'powershell.exe', '-NoProfile', '-Command',
    '$s=Get-AuthenticodeSignature -LiteralPath assets/dlss/nvngx_dlssd.dll;'
    'if($s.Status -ne "Valid" -or $s.SignerCertificate.Subject -notmatch "CN=NVIDIA Corporation"){exit 1}'], check=True)
subprocess.run([str(exe), '--check-drive'], check=True)
out = root/'release'
out.mkdir(exist_ok=True)
archive = out/'AstraDrive-Windows-x64-v1.0.1.zip'
with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    def add(path, rel):
        if not path.is_file() or path.is_symlink():
            raise ValueError(path)
        z.write(path, 'AstraDrive/'+rel)
    add(exe,'AstraDrive.exe')
    add(dll,'assets/dlss/nvngx_dlssd.dll')
    add(sdk/'LICENSE.txt','licenses/NVIDIA-RTX-SDK.txt')
    for rel in ('LICENSE','README.md','NOTICE.md','scene.json','tools/verify_scene.py'):
        add(root/rel,rel)
    for folder in ('scene','licenses','gallery'):
        for p in sorted((root/folder).rglob('*')):
            if p.is_file():
                add(p,p.relative_to(root).as_posix())
with zipfile.ZipFile(archive) as z:
    if z.testzip() is not None:
        raise ValueError('Invalid archive CRC')
with archive.open('rb') as f:
    digest = hashlib.file_digest(f, 'sha256').hexdigest()
(out/'SHA256SUMS.txt').write_text(digest+'  '+archive.name+'\n',encoding='utf-8')
print(archive.name, archive.stat().st_size, digest)
