# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Kernarg relayout for the preloaded skinny kernels: the custom kernel's 96-byte layout reordered so that the
operands needed for the first loads (A, B, scales, m, n, k) are the first 11 dwords (kernarg preload)."""
OLD = dict(D=(0, 8), A=(8, 8), B=(16, 8), SA=(24, 8), SB=(32, 8), ws=(40, 8), C=(48, 8), ldD=(56, 4), ldA=(60, 4),
           ldB=(64, 4), m=(68, 4), n=(72, 4), k=(76, 4), ldC=(80, 4), alpha=(84, 4), beta=(88, 4), nwg=(92, 4))
NEW = dict(A=0, B=8, SA=16, SB=24, m=32, n=36, k=40, ldD=44, D=48, C=56, ws=64, ldA=72, ldB=76, ldC=80, alpha=84,
           beta=88, nwg=92)


NEW2 = dict(A=0, B=8, SA=16, SB=24, m=32, n=36, nwg=40, k=44, D=48, C=56, ws=64, ldD=72, ldA=76, ldB=80, ldC=84,
            alpha=88, beta=92)


def apply(cap, version=1):
    NEW_ = NEW if version in (1, True) else NEW2
    ka = bytearray(96)
    for f, (o, sz) in OLD.items():
        ka[NEW_[f]:NEW_[f] + sz] = cap.kernarg[o:o + sz]
    words = []
    for off, kind, key, delta in cap.words:
        f = next(f for f, (o, sz) in OLD.items() if o <= off < o + sz)
        words.append((NEW_[f] + off - OLD[f][0], kind, key, delta))
    cap.kernarg, cap.words = bytes(ka), words
    return cap
