#!/usr/bin/env python3
"""Reconstruct the archived normalized spectral vectors from eight binary parts."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

DATA = Path(__file__).resolve().parent / 'data'
OUTPUT = DATA / 'spectral_means.npz'
SIZE = 1875027
SHA256 = '048b59cf18810dc5badcbb58f68a64015bbdd6c1e2913f5c0ec7ed16ed08f2cb'


def verify(path):
    if path.stat().st_size != SIZE or hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f'Incorrect byte length or SHA-256 for {path.name}')


def prepare():
    if OUTPUT.exists():
        verify(OUTPUT)
        return
    folder = DATA / 'spectral_parts'
    paths = [folder / f'{i:02}.bin' for i in range(8)]
    if sorted(folder.glob('*.bin')) != paths:
        raise ValueError('Expected exactly the eight parts 00.bin through 07.bin')
    with NamedTemporaryFile(dir=DATA) as tmp:
        for part in paths:
            tmp.write(part.read_bytes())
        tmp.flush()
        os.fsync(tmp.fileno())
        verify(Path(tmp.name))
        try:
            os.link(tmp.name, OUTPUT)
        except FileExistsError:
            verify(OUTPUT)


if __name__ == '__main__':
    prepare()
    print(f'Verified {OUTPUT.name} ({SIZE} bytes, SHA-256 {SHA256}).')
