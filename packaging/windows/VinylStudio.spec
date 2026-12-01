from pathlib import Path
root = Path(SPECPATH).parents[1]
package = root / 'packaging' / 'windows'
a = Analysis([str(root / 'main.py')], pathex=[str(root), str(package)],
    binaries=[], datas=[(str(root / 'models' / 'runtime' / name), 'models/runtime')
        for name in ('best_model_3x512.pt', 'best_model_4x768.pt')],
    hiddenimports=['frozen_smoke', 'winsound'],
    excludes=['matplotlib', 'pandas', 'scipy', 'IPython', 'jupyter', 'pytest',
              'tensorboard', 'torchvision', 'torchaudio', 'triton'],
    noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='VinylStudio',
    debug=False, strip=False, upx=False, console=False,
    icon=str(package / 'vinyl.ico'), version=str(package / 'version.txt'),
    manifest=str(package / 'app.manifest'))
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name='VinylStudio')
